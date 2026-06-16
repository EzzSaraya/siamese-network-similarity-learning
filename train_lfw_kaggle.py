import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from common_siamese import add_common_arguments, set_seed, train_model

class KaggleLFWPairsDataset(Dataset):
    """
    Uses the Kaggle LFW archive.

    Expected structure:

    data/
    └── lfw-kaggle/
        ├── lfw-deepfunneled/
        ├── matchpairsDevTrain.csv
        ├── matchpairsDevTest.csv
        ├── mismatchpairsDevTrain.csv
        └── mismatchpairsDevTest.csv

    label = 1 means same person.
    label = 0 means different people.
    """

    def __init__(self, root, split, transform):
        self.root = Path(root) / "lfw-kaggle"
        self.transform = transform
        self.samples = []

        # Some Kaggle extractions have nested folder:
        # lfw-deepfunneled/lfw-deepfunneled/person/image.jpg
        possible_roots = [
            self.root / "lfw-deepfunneled",
            self.root / "lfw-deepfunneled" / "lfw-deepfunneled",
        ]

        self.image_root = None
        for possible_root in possible_roots:
            if possible_root.exists():
                self.image_root = possible_root
                break

        if self.image_root is None:
            raise FileNotFoundError(
                "Could not find lfw-deepfunneled folder. "
                "Put it inside data/lfw-kaggle/"
            )

        # Build lookup for all jpg images, so nested folders are handled safely.
        self.image_lookup = {}
        for image_path in self.image_root.rglob("*.jpg"):
            self.image_lookup[image_path.name] = image_path

        if split == "train":
            match_file = self.root / "matchpairsDevTrain.csv"
            mismatch_file = self.root / "mismatchpairsDevTrain.csv"
        elif split == "test":
            match_file = self.root / "matchpairsDevTest.csv"
            mismatch_file = self.root / "mismatchpairsDevTest.csv"
        else:
            raise ValueError("split must be train or test")

        match_df = pd.read_csv(match_file)
        mismatch_df = pd.read_csv(mismatch_file)

        match_df.columns = [c.strip().lower() for c in match_df.columns]
        mismatch_df.columns = [c.strip().lower() for c in mismatch_df.columns]

        skipped = 0

        # Positive pairs: same person.
        for _, row in match_df.iterrows():
            name = str(row["name"])
            img1_num = int(row["imagenum1"])
            img2_num = int(row["imagenum2"])

            img1 = self.get_image_path(name, img1_num)
            img2 = self.get_image_path(name, img2_num)

            if img1.exists() and img2.exists():
                self.samples.append((img1, img2, 1.0))
            else:
                skipped += 1

        # Negative pairs: different people.
        # In your CSV, Pandas reads the second name column as name.1
        for _, row in mismatch_df.iterrows():
            name1 = str(row["name"])
            name2 = str(row["name.1"])
            img1_num = int(row["imagenum1"])
            img2_num = int(row["imagenum2"])

            img1 = self.get_image_path(name1, img1_num)
            img2 = self.get_image_path(name2, img2_num)

            if img1.exists() and img2.exists():
                self.samples.append((img1, img2, 0.0))
            else:
                skipped += 1

        print(f"LFW {split}: loaded {len(self.samples)} pairs, skipped {skipped} missing pairs")

        if len(self.samples) == 0:
            raise ValueError("No LFW pairs were loaded. Check image folder and CSV files.")

    def get_image_path(self, person_name, image_number):
        filename = f"{person_name}_{image_number:04d}.jpg"

        # First try lookup from all images.
        if filename in self.image_lookup:
            return self.image_lookup[filename]

        # Fallback expected path.
        return self.image_root / person_name / filename

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img1_path, img2_path, label = self.samples[idx]

        img1 = Image.open(img1_path).convert("RGB")
        img2 = Image.open(img2_path).convert("RGB")

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        return img1, img2, torch.tensor(label, dtype=torch.float32)


def get_lfw_loaders(data_root, batch_size, num_workers):
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_dataset = KaggleLFWPairsDataset(
        root=data_root,
        split='train',
        transform=transform,
    )

    test_dataset = KaggleLFWPairsDataset(
        root=data_root,
        split='test',
        transform=transform,
    )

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
    parser = argparse.ArgumentParser(description='Train Siamese Network on LFW Kaggle Dataset')
    parser = add_common_arguments(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    train_loader, test_loader = get_lfw_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    train_model(
        dataset_name='lfw',
        train_loader=train_loader,
        test_loader=test_loader,
        input_channels=3,
        args=args,
    )


if __name__ == '__main__':
    main()
