import argparse
import random

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

from common_siamese import add_common_arguments, set_seed, train_model


class CIFAR10PairDataset(Dataset):
    """
    Creates positive and negative pairs from CIFAR-10.

    label = 1 means both images are from the same object class.
    label = 0 means images are from different object classes.
    """

    def __init__(self, base_dataset, pairs_per_epoch=20000):
        self.base_dataset = base_dataset
        self.pairs_per_epoch = pairs_per_epoch

        self.class_to_indices = {}
        for idx in range(len(base_dataset)):
            _, label = base_dataset[idx]
            label = int(label)

            if label not in self.class_to_indices:
                self.class_to_indices[label] = []

            self.class_to_indices[label].append(idx)

        self.classes = list(self.class_to_indices.keys())

    def __len__(self):
        return self.pairs_per_epoch

    def __getitem__(self, idx):
        make_positive_pair = random.random() < 0.5

        if make_positive_pair:
            label = 1.0
            selected_class = random.choice(self.classes)
            i1, i2 = random.sample(self.class_to_indices[selected_class], 2)
        else:
            label = 0.0
            class1, class2 = random.sample(self.classes, 2)
            i1 = random.choice(self.class_to_indices[class1])
            i2 = random.choice(self.class_to_indices[class2])

        img1, _ = self.base_dataset[i1]
        img2, _ = self.base_dataset[i2]

        return img1, img2, torch.tensor(label, dtype=torch.float32)


def get_cifar10_loaders(data_root, batch_size, num_workers):
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_base = datasets.CIFAR10(
        root=data_root,
        train=True,
        transform=transform,
        download=True,
    )

    test_base = datasets.CIFAR10(
        root=data_root,
        train=False,
        transform=transform,
        download=True,
    )

    train_dataset = CIFAR10PairDataset(train_base, pairs_per_epoch=20000)
    test_dataset = CIFAR10PairDataset(test_base, pairs_per_epoch=5000)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, test_loader


def parse_args():
    parser = argparse.ArgumentParser(description='Train Siamese Network on CIFAR-10')
    parser = add_common_arguments(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    train_loader, test_loader = get_cifar10_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    train_model(
        dataset_name='cifar10',
        train_loader=train_loader,
        test_loader=test_loader,
        input_channels=3,
        args=args,
    )


if __name__ == '__main__':
    main()
