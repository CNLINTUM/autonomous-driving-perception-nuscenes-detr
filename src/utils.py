from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch


CLASS_NAMES: List[str] = ["left", "right", "straight", "brake"]
LABEL_TO_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
INDEX_TO_LABEL: Dict[int, str] = {idx: name for name, idx in LABEL_TO_INDEX.items()}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_lengths(dataset_size: int, val_split: float) -> Tuple[int, int]:
    if dataset_size < 2 or val_split <= 0.0:
        return dataset_size, 0

    val_size = max(1, int(dataset_size * val_split))
    train_size = dataset_size - val_size
    if train_size == 0:
        train_size = dataset_size - 1
        val_size = 1
    return train_size, val_size


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    return (predictions == targets).float().mean().item()


def summarize_predictions(
    predictions: Iterable[int],
    targets: Iterable[int],
) -> Dict[str, object]:
    predictions = list(predictions)
    targets = list(targets)
    total = len(targets)
    correct = sum(int(pred == target) for pred, target in zip(predictions, targets))

    per_class: Dict[str, float] = {}
    for class_index, class_name in enumerate(CLASS_NAMES):
        class_targets = [target for target in targets if target == class_index]
        if not class_targets:
            per_class[class_name] = 0.0
            continue
        class_correct = sum(
            1
            for pred, target in zip(predictions, targets)
            if target == class_index and pred == target
        )
        per_class[class_name] = class_correct / len(class_targets)

    return {
        "accuracy": (correct / total) if total else 0.0,
        "per_class_accuracy": per_class,
        "num_samples": total,
    }


def ensure_parent_dir(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


class SimpleAdam:
    def __init__(
        self,
        parameters,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.parameters = [parameter for parameter in parameters if parameter.requires_grad]
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_count = 0
        self.state = {
            id(parameter): {
                "exp_avg": torch.zeros_like(parameter),
                "exp_avg_sq": torch.zeros_like(parameter),
            }
            for parameter in self.parameters
        }

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            if parameter.grad is not None:
                parameter.grad.zero_()

    def step(self) -> None:
        self.step_count += 1
        beta1_correction = 1.0 - self.beta1 ** self.step_count
        beta2_correction = 1.0 - self.beta2 ** self.step_count

        with torch.no_grad():
            for parameter in self.parameters:
                if parameter.grad is None:
                    continue

                grad = parameter.grad
                if self.weight_decay:
                    grad = grad.add(parameter, alpha=self.weight_decay)

                state = self.state[id(parameter)]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                exp_avg.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
                exp_avg_sq.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)

                denom = exp_avg_sq.sqrt() / (beta2_correction ** 0.5)
                denom = denom.add(self.eps)
                step_size = self.lr / beta1_correction
                parameter.addcdiv_(exp_avg, denom, value=-step_size)
