import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from dataloaders.datasets import check_bird_checkpoint
from utils.util import set_loader, set_loader_probing


class OfficialCubSplitTest(unittest.TestCase):
    def test_both_training_stages_exclude_the_official_test_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'cal_bird' / 'CUB_200_2011'
            names = ['a/one.jpg', 'a/two.jpg', 'b/three.jpg', 'b/four.jpg']
            for name in names:
                path = root / 'images' / name
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (8, 8)).save(path)
            (root / 'images.txt').write_text(''.join(f'{i + 1} {name}\n' for i, name in enumerate(names)))
            manifest = root / 'train_test_split.txt'
            manifest.write_text('4 0\n2 1\n3 1\n1 0\n')
            args = SimpleNamespace(dataset='bird', bird_split='official', data_folder=directory,
                                   method='LaCViT', train_length=1, size=8, distributed=False)
            first = set_loader(args, return_dataset=True)
            saved = {'opt': SimpleNamespace(**vars(args))}
            second, held_out = set_loader_probing(args)

            def filenames(subset):
                return {Path(subset.dataset.samples[index][0]).name for index in subset.indices}

            self.assertEqual(filenames(first), {'two.jpg', 'three.jpg'})
            self.assertEqual(filenames(second), filenames(first))
            self.assertEqual(filenames(held_out), {'one.jpg', 'four.jpg'})
            self.assertTrue(filenames(first).isdisjoint(filenames(held_out)))
            check_bird_checkpoint(args, saved)
            with self.assertRaisesRegex(ValueError, 'different protocols'):
                check_bird_checkpoint(args, {'opt': SimpleNamespace(dataset='bird')})

            manifest.write_text('1 1\n2 0\n3 1\n4 0\n')
            set_loader_probing(args)
            with self.assertRaisesRegex(ValueError, 'differs from the checkpoint'):
                check_bird_checkpoint(args, saved)
