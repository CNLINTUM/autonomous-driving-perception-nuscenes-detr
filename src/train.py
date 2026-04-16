from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_DYNAMO", "1")

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from dataset.driving_dataset import DrivingDataset
from model import MultiModalDrivingClassifier
from utils import (
    CLASS_NAMES,
    SimpleAdam,
    accuracy_from_logits,
    ensure_parent_dir,
    resolve_device,
    seed_everything,
    split_lengths,
    summarize_predictions,
)


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    predictions = []
    targets = []

    with torch.no_grad():
        for images, states, labels in dataloader:
            images = images.to(device)
            states = states.to(device)
            labels = labels.to(device)

            logits = model(images, states)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)

            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.cpu().tolist())

    metrics = summarize_predictions(predictions, targets)
    metrics["loss"] = total_loss / max(1, len(targets))
    return metrics


def train(args):
    seed_everything(args.seed)
    device = resolve_device(args.device)

    dataset = DrivingDataset(csv_path=args.csv, image_size=(args.image_size, args.image_size))
    train_size, val_size = split_lengths(len(dataset), args.val_split)

    if val_size > 0:
        generator = torch.Generator().manual_seed(args.seed)
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)
    else:
        train_dataset = dataset
        val_dataset = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = (
        DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        if val_dataset is not None
        else None
    )

    model = MultiModalDrivingClassifier(state_dim=dataset.state_dim, num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = SimpleAdam(model.parameters(), lr=args.lr)

    best_metric = -1.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_acc = 0.0
        num_batches = 0

        for images, states, labels in train_loader:
            images = images.to(device)
            states = states.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images, states)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_acc += accuracy_from_logits(logits.detach(), labels)
            num_batches += 1

        train_loss = epoch_loss / max(1, num_batches)
        train_acc = epoch_acc / max(1, num_batches)

        if val_loader is not None:
            val_metrics = evaluate(model, val_loader, criterion, device)
            metric_for_best = val_metrics["accuracy"]
            print(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f}"
            )
        else:
            val_metrics = {"loss": train_loss, "accuracy": train_acc, "per_class_accuracy": {}}
            metric_for_best = train_acc
            print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} train_acc={train_acc:.4f}")

        if metric_for_best >= best_metric:
            best_metric = metric_for_best
            best_epoch = epoch
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "state_dim": dataset.state_dim,
                "state_columns": dataset.state_columns,
                "class_names": CLASS_NAMES,
                "image_size": args.image_size,
                "best_metric": best_metric,
                "epoch": epoch,
            }
            ensure_parent_dir(args.output)
            torch.save(checkpoint, args.output)

    print(f"Saved best checkpoint to {args.output} from epoch {best_epoch} with score {best_metric:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train a multimodal driving classifier.")
    parser.add_argument("--csv", type=Path, default=Path("data/labels.csv"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/best_model.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
