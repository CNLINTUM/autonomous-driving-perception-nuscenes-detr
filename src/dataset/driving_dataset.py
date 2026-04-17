import os
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import view_points


class NuScenesLoader:
    def __init__(
        self,
        dataroot: str,
        version: str = "v1.0-mini",
        verbose: bool = True,
    ) -> None:
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=verbose)

    def get_camera_samples(self, camera_channel: str = "CAM_FRONT") -> list[str]:
        sample_tokens = []
        for sample in self.nusc.sample:
            if camera_channel in sample["data"]:
                sample_tokens.append(sample["token"])
        return sample_tokens


class DrivingDataset(Dataset):
    def __init__(
        self,
        dataroot: str,
        version: str = "v1.0-mini",
        camera_channel: str = "CAM_FRONT",
        transform=None,
    ) -> None:
        self.loader = NuScenesLoader(dataroot=dataroot, version=version)
        self.camera_channel = camera_channel
        self.sample_tokens = self.loader.get_camera_samples(camera_channel)
        self.transform = transform

        self.category_to_id = self._build_category_mapping()

    def _build_category_mapping(self) -> dict[str, int]:
        categories = sorted([cat["name"] for cat in self.loader.nusc.category])
        return {name: idx + 1 for idx, name in enumerate(categories)}

    def __len__(self) -> int:
        return len(self.sample_tokens)

    def _get_image_and_boxes(self, sample_token: str):
        sample = self.loader.nusc.get("sample", sample_token)
        sample_data_token = sample["data"][self.camera_channel]

        image_path, boxes, camera_intrinsic = self.loader.nusc.get_sample_data(sample_data_token)
        image = Image.open(image_path).convert("RGB")

        return image, boxes, camera_intrinsic

    def _convert_boxes_to_target(
        self,
        boxes: list[Any],
        camera_intrinsic,
        image_size,
    ) -> dict[str, torch.Tensor]:
        img_w, img_h = image_size
        xyxy_boxes = []
        labels = []

        K = np.array(camera_intrinsic)

        for box in boxes:
            corners_3d = box.corners()  # (3, 8)

            z = corners_3d[2, :]
            valid = z > 0.1
            if valid.sum() == 0:
                continue

            corners_2d = view_points(
                corners_3d[:, valid],
                K,
                normalize=True
            )[:2, :]

            xs = corners_2d[0, :]
            ys = corners_2d[1, :]

            x_min_raw = xs.min()
            x_max_raw = xs.max()
            y_min_raw = ys.min()
            y_max_raw = ys.max()

            if x_max_raw < 0 or x_min_raw >= img_w or y_max_raw < 0 or y_min_raw >= img_h:
                continue

            x_min = float(np.clip(x_min_raw, 0, img_w - 1))
            y_min = float(np.clip(y_min_raw, 0, img_h - 1))
            x_max = float(np.clip(x_max_raw, 0, img_w - 1))
            y_max = float(np.clip(y_max_raw, 0, img_h - 1))

            if x_max <= x_min or y_max <= y_min:
                continue

            xyxy_boxes.append([x_min, y_min, x_max, y_max])

            category_name = box.name
            label_id = self.category_to_id.get(category_name, 0)
            labels.append(label_id)

        if len(xyxy_boxes) == 0:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes_tensor = torch.tensor(xyxy_boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64)

        return {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
        }

    def __getitem__(self, index: int):
        sample_token = self.sample_tokens[index]
        image, boxes, camera_intrinsic = self._get_image_and_boxes(sample_token)
        target = self._convert_boxes_to_target(boxes, camera_intrinsic, image.size)

        if self.transform is not None:
            image = self.transform(image)

        return image, target


if __name__ == "__main__":
    dataset = DrivingDataset(
        dataroot="data",
        version="v1.0-mini",
        camera_channel="CAM_FRONT",
        transform=None,
    )

    print(f"Dataset size: {len(dataset)}")
    image, target = dataset[0]
    print("Image size:", image.size if hasattr(image, "size") else image.shape)
    print("Boxes:", target["boxes"])
    print("Labels:", target["labels"])
    for name, idx in dataset.category_to_id.items():
        print(idx, name)