import argparse
import random

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

from common_siamese import add_common_arguments, set_seed, train_model


class OmniglotPairDataset(Dataset):
    """
    Creates positive and negative pairs from Omniglot.

    label = 1 means both images are from the same handwritten character class.
    label = 0 means images are from different character classes.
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
        self.valid_positive_classes = [
            c for c in self.classes if len(self.class_to_indices[c]) >= 2
        ]

    def __len__(self):
        return self.pairs_per_epoch

    def __getitem__(self, idx):
        make_positive_pair = random.random() < 0.5

        if make_positive_pair:
            label = 1.0
            selected_class = random.choice(self.valid_positive_classes)
            i1, i2 = random.sample(self.class_to_indices[selected_class], 2)
        else:
            label = 0.0
            class1, class2 = random.sample(self.classes, 2)
            i1 = random.choice(self.class_to_indices[class1])
            i2 = random.choice(self.class_to_indices[class2])

        img1, _ = self.base_dataset[i1]
        img2, _ = self.base_dataset[i2]

        return img1, img2, torch.tensor(label, dtype=torch.float32)


def get_omniglot_loaders(data_root, batch_size, num_workers):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    train_base = datasets.Omniglot(
        root=data_root,
        background=True,
        transform=transform,
        download=True,
    )

    test_base = datasets.Omniglot(
        root=data_root,
        background=False,
        transform=transform,
        download=True,
    )

    train_dataset = OmniglotPairDataset(train_base, pairs_per_epoch=20000)
    test_dataset = OmniglotPairDataset(test_base, pairs_per_epoch=5000)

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
    parser = argparse.ArgumentParser(description='Train Siamese Network on Omniglot')
    parser = add_common_arguments(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    train_loader, test_loader = get_omniglot_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    train_model(
        dataset_name='omniglot',
        train_loader=train_loader,
        test_loader=test_loader,
        input_channels=1,
        args=args,
    )


if __name__ == '__main__':
    main()
