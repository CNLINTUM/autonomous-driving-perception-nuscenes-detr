from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_DYNAMO", "1")

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset.driving_dataset import DrivingDataset
from model import MultiModalDrivingClassifier
from train import evaluate
from utils import resolve_device


def run_evaluation(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    image_size = checkpoint.get("image_size", args.image_size)
    state_columns = checkpoint.get("state_columns")

    dataset = DrivingDataset(
        csv_path=args.csv,
        image_size=(image_size, image_size),
        state_columns=state_columns,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    device = resolve_device(args.device)
    model = MultiModalDrivingClassifier(
        state_dim=checkpoint["state_dim"],
        num_classes=len(checkpoint.get("class_names", [])) or 4,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    criterion = nn.CrossEntropyLoss()
    metrics = evaluate(model, dataloader, criterion, device)

    print(f"loss={metrics['loss']:.4f}")
    print(f"accuracy={metrics['accuracy']:.4f}")
    for class_name, class_acc in metrics["per_class_accuracy"].items():
        print(f"{class_name}_accuracy={class_acc:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a multimodal driving classifier.")
    parser.add_argument("--csv", type=Path, default=Path("data/labels.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_model.pt"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())
