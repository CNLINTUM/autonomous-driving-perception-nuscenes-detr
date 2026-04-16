from typing import Any

import torch
from torch.utils.data import Dataset
from PIL import Image

from nuscenes_loader import NuScenesLoader


class DrivingDataset(Dataset):
    """
    A minimal PyTorch Dataset for nuScenes front-camera detection.

    Current design goals:
    1. use only CAM_FRONT
    2. use only keyframes from scenes
    3. return image + target
    4. keep it simple and debuggable
    """

    def __init__(
        self,
        dataroot: str = "data",
        version: str = "v1.0-mini",
        camera_channel: str = "CAM_FRONT",
    ) -> None:
        super().__init__()

        self.dataroot = dataroot
        self.version = version
        self.camera_channel = camera_channel

        # Reuse the loader you already built
        self.loader = NuScenesLoader(dataroot=dataroot, version=version)

        # Build a category-to-id mapping from nuScenes category table
        self.category_to_id = self._build_category_mapping()

        # Build a flat list of samples for this dataset
        self.samples = self._build_sample_index()

    def _build_category_mapping(self) -> dict[str, int]:
        """
        Build a mapping like:
        {
            'vehicle.car': 1,
            'human.pedestrian.adult': 2,
            ...
        }

        We start labels from 1.
        This is common in detection settings.
        """
        categories = self.loader.nusc.category

        mapping = {}
        for idx, cat in enumerate(categories, start=1):
            mapping[cat["name"]] = idx

        return mapping

    def _build_sample_index(self) -> list[dict[str, Any]]:
        """
        Flatten nuScenes scenes into a list of camera-frame records.

        For now:
        - iterate over all scenes
        - iterate over all samples in each scene
        - store the sample token
        """
        indexed_samples = []

        for scene in self.loader.nusc.scene:
            sample_token = scene["first_sample_token"]

            while sample_token != "":
                sample = self.loader.nusc.get("sample", sample_token)

                indexed_samples.append(
                    {
                        "scene_token": scene["token"],
                        "sample_token": sample["token"],
                    }
                )

                sample_token = sample["next"]

        return indexed_samples

    def __len__(self) -> int:
        """Return number of indexed samples."""
        return len(self.samples)

    def _get_image_and_boxes(self, sample_token: str) -> tuple[Image.Image, list[Any]]:
        """
        Load one image and its visible boxes for the selected camera channel.
        """
        sample = self.loader.nusc.get("sample", sample_token)
        sample_data_token = sample["data"][self.camera_channel]

        image_path, boxes, _ = self.loader.nusc.get_sample_data(sample_data_token)
        image = Image.open(image_path).convert("RGB")

        return image, boxes

    def _convert_boxes_to_target(self, boxes: list[Any]) -> dict[str, torch.Tensor]:
        """
        Convert nuScenes Box objects into a PyTorch target dict.

        Note:
        For now, we build a simplified target.
        We approximate each projected 3D box with a 2D rectangle
        using min/max over projected corners already available in image space.

        This is enough for debugging and dataset construction.
        """
        xyxy_boxes = []
        labels = []

        for box in boxes:
            corners = box.corners()

            # corners shape: (3, 8)
            xs = corners[0, :]
            ys = corners[1, :]

            x_min = float(xs.min())
            y_min = float(ys.min())
            x_max = float(xs.max())
            y_max = float(ys.max())

            # Skip invalid boxes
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

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
        }

        return target

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """
        Return one training sample.

        Output format:
        {
            "image": PIL image,
            "target": {
                "boxes": Tensor[N, 4],
                "labels": Tensor[N]
            },
            "sample_token": str
        }
        """
        sample_record = self.samples[idx]
        sample_token = sample_record["sample_token"]

        image, boxes = self._get_image_and_boxes(sample_token)
        target = self._convert_boxes_to_target(boxes)

        return {
            "image": image,
            "target": target,
            "sample_token": sample_token,
        }


def main() -> None:
    dataset = DrivingDataset(dataroot="data", version="v1.0-mini", camera_channel="CAM_FRONT")

    print("=" * 60)
    print("Dataset length:", len(dataset))
    print("Number of categories:", len(dataset.category_to_id))
    print("=" * 60)

    sample = dataset[0]

    print("Sample token:", sample["sample_token"])
    print("Image type:", type(sample["image"]))
    print("Target keys:", sample["target"].keys())
    print("Boxes shape:", sample["target"]["boxes"].shape)
    print("Labels shape:", sample["target"]["labels"].shape)

    if sample["target"]["labels"].numel() > 0:
        print("First label id:", sample["target"]["labels"][0].item())


if __name__ == "__main__":
    main()