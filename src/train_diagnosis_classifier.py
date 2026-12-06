"""Diş crop'ları üzerinde çok etiketli bulgu sınıflandırması."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import models, transforms


LABELS = ["caries", "deep_caries", "periapical_lesion", "impacted_tooth"]


class ToothCropDataset(Dataset):
    def __init__(self, csv_path: Path, transform):
        self.csv_path = csv_path
        self.root = csv_path.parent / "images"
        self.table = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        row = self.table.iloc[index]
        image = Image.open(self.root / row["image"]).convert("RGB")
        target = torch.tensor(row[LABELS].to_numpy(dtype="float32"))
        return self.transform(image), target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("data/processed/diagnosis_crops/labels.csv"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    dataset = ToothCropDataset(args.csv, transform)
    if len(dataset) < 2:
        raise RuntimeError("En az iki crop gerekli. Önce convert_dentex.py çalıştırın.")
    val_size = max(1, int(len(dataset) * 0.2))
    train_set, val_set = random_split(dataset, [len(dataset) - val_size, val_size], generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(LABELS))
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for images, targets in train_loader:
            images, targets = images.to(args.device), targets.to(args.device)
            optimizer.zero_grad()
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, targets in val_loader:
                outputs = torch.sigmoid(model(images.to(args.device))) >= 0.5
                correct += (outputs.cpu() == targets.bool()).sum().item()
                total += targets.numel()
        print(f"Epoch {epoch + 1:02d}/{args.epochs} | loss={total_loss / len(train_set):.4f} | val_label_acc={correct / total:.4f}")

    output = Path("runs/diagnosis_classifier")
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "labels": LABELS}, output / "resnet18_dentex.pt")
    print(f"[OK] Model kaydedildi: {output / 'resnet18_dentex.pt'}")


if __name__ == "__main__":
    main()
