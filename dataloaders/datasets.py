"""
Original source: https://github.com/adambielski/siamese-triplet
"""

import hashlib
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader
from torch.utils.data.sampler import BatchSampler


class BalancedBatchSampler(BatchSampler):
    """
    BatchSampler - from a MNIST-like dataset, samples n_classes and within these classes samples n_samples.
    Returns batches of size n_classes * n_samples
    """

    def __init__(self, dataset, n_classes, n_samples):
        if n_classes is None or n_samples is None or min(n_classes, n_samples) < 2:
            raise ValueError("Npair requires --batch_n_cls and --batch_n of at least two each.")
        loader = DataLoader(dataset)
        self.labels_list = []
        for _, label in loader:
            self.labels_list.append(label)
        self.labels = torch.LongTensor(self.labels_list)
        self.labels_set = list(set(self.labels.numpy()))
        self.label_to_indices = {label: np.where(self.labels.numpy() == label)[0]
                                 for label in self.labels_set}
        if n_classes > len(self.labels_set) or any(len(indices) < n_samples for indices in self.label_to_indices.values()):
            raise ValueError("The dataset has too few classes or too few examples per class for this batch.")
        for l in self.labels_set:
            np.random.shuffle(self.label_to_indices[l])
        self.used_label_indices_count = {label: 0 for label in self.labels_set}
        self.count = 0
        self.n_classes = n_classes
        self.n_samples = n_samples
        self.dataset = dataset
        self.batch_size = self.n_samples * self.n_classes

    def __iter__(self):
        self.count = 0
        while self.count + self.batch_size <= len(self.dataset):
            classes = np.random.choice(self.labels_set, self.n_classes, replace=False)
            indices = []
            for class_ in classes:
                indices.extend(self.label_to_indices[class_][
                               self.used_label_indices_count[class_]:self.used_label_indices_count[
                                                                         class_] + self.n_samples])
                self.used_label_indices_count[class_] += self.n_samples
                if self.used_label_indices_count[class_] + self.n_samples > len(self.label_to_indices[class_]):
                    np.random.shuffle(self.label_to_indices[class_])
                    self.used_label_indices_count[class_] = 0
            yield indices
            self.count += self.n_classes * self.n_samples

    def __len__(self):
        return len(self.dataset) // self.batch_size


def official_bird_split(opt):
    return getattr(opt, 'dataset', None) == 'bird' and getattr(opt, 'bird_split', 'legacy') == 'official'


def cub_indices(dataset, opt):
    """Map the archive's image IDs to ImageFolder sample indices for both stages."""
    root = Path(dataset.root)

    def read_manifest(filename):
        table = {}
        with (root.parent / filename).open(encoding='utf-8') as source:
            for line in source:
                image_id, value = line.strip().split(maxsplit=1)
                if image_id in table:
                    raise ValueError(f'Duplicate image ID {image_id} in {filename}')
                table[image_id] = value
        return table

    images = read_manifest('images.txt')
    flags = read_manifest('train_test_split.txt')
    if images.keys() != flags.keys() or set(flags.values()) != {'0', '1'}:
        raise ValueError('CUB image IDs and train/test flags do not form a complete split.')
    by_name = {name: flags[image_id] for image_id, name in images.items()}
    paths = [Path(path).relative_to(root).as_posix() for path, _ in dataset.samples]
    if len(by_name) != len(images) or set(paths) != by_name.keys():
        raise ValueError('CUB image paths do not match images.txt.')
    # Bind checkpoints to the assignment itself, independent of manifest row order.
    assignment = ''.join(f'{name}\t{by_name[name]}\n' for name in sorted(by_name))
    opt.bird_split_id = hashlib.sha256(assignment.encode()).hexdigest()
    train = [i for i, name in enumerate(paths) if by_name[name] == '1']
    test = [i for i, name in enumerate(paths) if by_name[name] == '0']
    return train, test


def check_bird_checkpoint(opt, checkpoint):
    if getattr(opt, 'dataset', None) != 'bird':
        return
    previous = checkpoint.get('opt')
    if official_bird_split(opt) or official_bird_split(previous):
        if not official_bird_split(opt) or not official_bird_split(previous):
            raise ValueError('The CUB checkpoint and the requested --bird_split use different protocols.')
        if getattr(previous, 'bird_split_id', None) != opt.bird_split_id:
            raise ValueError('The CUB train/test assignment differs from the checkpoint.')
