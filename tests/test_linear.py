"""Run with python -m unittest discover -s tests in the training environment."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset

import main_linear


class RecordedDataset(TensorDataset):
    def __init__(self):
        super().__init__(torch.eye(5), torch.arange(5))
        self.visited = []

    def __getitem__(self, index):
        self.visited.append(index)
        return super().__getitem__(index)


class LinearTrainingTest(unittest.TestCase):
    def test_checkpoint_preserves_head_and_validation_tail(self):
        validation = RecordedDataset()
        train = TensorDataset(torch.eye(5).repeat(2, 1), torch.arange(5).repeat(2))
        encoder = nn.Module()
        encoder.encoder = nn.Identity()
        head = nn.Linear(5, 5)
        initial_weight = head.weight.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                gpu=None, distributed=False, seed=1, wandb_enable=False,
                save_folder=directory, log_dir=directory, num_workers=0, batch_size=2,
                accum_iter=2, lr=0.1, momentum=0.9, weight_decay=0, method='LaCViT',
                start_epoch=0, epochs=1, resume=None, cosine=True, lr_decay_rate=0.2,
                warm=False, print_freq=20, trial='test', save_freq=1,
            )
            with patch.object(main_linear, 'set_loader', return_value=(train, validation)), \
                 patch.object(main_linear, 'set_model', return_value=(encoder, head, nn.CrossEntropyLoss())), \
                 patch.object(torch.cuda, 'is_available', return_value=False):
                main_linear.main_worker(0, args)
                self.assertEqual(validation.visited, list(range(5)))
                self.assertFalse(torch.equal(head.weight, initial_weight))
                expected = head.weight.detach().clone()
                for name in ('Best_ckpt_linear_epoch_0.pth', 'ckpt_linear_epoch_0.pth', 'linear_last.pth'):
                    checkpoint = torch.load(Path(directory) / name, map_location='cpu')
                    torch.testing.assert_close(checkpoint['classifier']['weight'], expected)
                    self.assertTrue(checkpoint['optimizer']['state'])

                with torch.no_grad():
                    head.weight.zero_()
                args.resume = str(Path(directory) / 'linear_last.pth')
                main_linear.main_worker(0, args)
                torch.testing.assert_close(head.weight, expected)
                self.assertEqual(validation.visited, list(range(5)))
