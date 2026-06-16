import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from sklearn.metrics import accuracy_score, precision_score, recall_score
except Exception:
    accuracy_score = precision_score = recall_score = None


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ConvEmbeddingNet(nn.Module):
    """
    CNN encoder shared by the two branches of the Siamese Network.
    It converts each image into a normalized embedding vector.
    """

    def __init__(self, input_channels=3, embedding_dim=128):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, embedding_dim),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.embedding(x)
        x = F.normalize(x, p=2, dim=1)
        return x


class SiameseNetwork(nn.Module):
    """
    Siamese Network:
    image1 -> shared encoder -> embedding1
    image2 -> shared encoder -> embedding2
    """

    def __init__(self, input_channels=3, embedding_dim=128):
        super().__init__()
        self.encoder = ConvEmbeddingNet(input_channels, embedding_dim)

    def forward(self, img1, img2):
        emb1 = self.encoder(img1)
        emb2 = self.encoder(img2)
        return emb1, emb2


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss.

    label = 1 means similar pair, so distance should be small.
    label = 0 means different pair, so distance should be larger than margin.
    """

    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, emb1, emb2, labels):
        distances = F.pairwise_distance(emb1, emb2)
        positive_loss = labels * torch.pow(distances, 2)
        negative_loss = (1 - labels) * torch.pow(
            torch.clamp(self.margin - distances, min=0.0), 2
        )
        loss = torch.mean(positive_loss + negative_loss)
        return loss, distances


def evaluate(model, loader, criterion, device, threshold):
    model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for img1, img2, labels in loader:
            img1 = img1.to(device)
            img2 = img2.to(device)
            labels = labels.to(device)

            emb1, emb2 = model(img1, img2)
            loss, distances = criterion(emb1, emb2, labels)

            total_loss += loss.item()

            # Smaller Euclidean distance means more similar.
            predictions = (distances < threshold).float()

            all_labels.extend(labels.cpu().numpy().tolist())
            all_predictions.extend(predictions.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader)

    if accuracy_score is not None:
        acc = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, zero_division=0)
        recall = recall_score(all_labels, all_predictions, zero_division=0)
    else:
        correct = sum(int(a == b) for a, b in zip(all_labels, all_predictions))
        acc = correct / len(all_labels)
        precision = 0.0
        recall = 0.0

    return avg_loss, acc, precision, recall


def train_model(dataset_name, train_loader, test_loader, input_channels, args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f'\nDataset: {dataset_name}')
    print(f'Device: {device}')

    model = SiameseNetwork(
        input_channels=input_channels,
        embedding_dim=args.embedding_dim,
    ).to(device)

    criterion = ContrastiveLoss(margin=args.margin)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_test_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_total = 0.0

        progress = tqdm(train_loader, desc=f'{dataset_name} epoch {epoch}/{args.epochs}')

        for img1, img2, labels in progress:
            img1 = img1.to(device)
            img2 = img2.to(device)
            labels = labels.to(device)

            emb1, emb2 = model(img1, img2)
            loss, _ = criterion(emb1, emb2, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item()
            progress.set_postfix(loss=loss.item())

        train_loss = train_loss_total / len(train_loader)
        test_loss, test_acc, precision, recall = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            threshold=args.threshold,
        )

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), output_dir / f'best_{dataset_name}.pt')

        row = {
            'dataset': dataset_name,
            'epoch': epoch,
            'train_loss': train_loss,
            'test_loss': test_loss,
            'accuracy': test_acc,
            'precision': precision,
            'recall': recall,
        }

        history.append(row)

        print(
            f'Epoch {epoch}: '
            f'train_loss={train_loss:.4f}, '
            f'test_loss={test_loss:.4f}, '
            f'acc={test_acc:.4f}, '
            f'precision={precision:.4f}, '
            f'recall={recall:.4f}'
        )

    save_results(dataset_name, history, args.output_dir)
    return history


def save_results(dataset_name, history, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(history)

    csv_path = output_dir / f'{dataset_name}_results.csv'
    df.to_csv(csv_path, index=False)

    plt.figure()
    plt.plot(df['epoch'], df['accuracy'], marker='o', label='Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title(f'{dataset_name} Siamese Network Accuracy')
    plt.legend()
    plt.grid(True)

    plot_path = output_dir / f'{dataset_name}_accuracy_plot.png'
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.close()

    print(f'\nSaved results to: {csv_path}')
    print(f'Saved plot to: {plot_path}')


def add_common_arguments(parser):
    parser.add_argument('--data-root', type=str, default='./data')
    parser.add_argument('--output-dir', type=str, default='./outputs')

    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--embedding-dim', type=int, default=128)

    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--margin', type=float, default=1.0)
    parser.add_argument('--threshold', type=float, default=0.5)

    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-workers', type=int, default=0)

    return parser
