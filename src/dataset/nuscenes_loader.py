from pathlib import Path
from typing import Any

from nuscenes.nuscenes import NuScenes


class NuScenesLoader:
    """
    A minimal loader for nuScenes mini.

    Responsibilities:
    1. connect to the dataset
    2. browse scenes / samples
    3. retrieve front camera image path
    4. retrieve annotation records for one sample
    """

    def __init__(self, dataroot: str = "data", version: str = "v1.0-mini") -> None:
        """
        Args:
            dataroot: folder containing maps/, samples/, sweeps/, v1.0-mini/
            version: nuScenes dataset version
        """
        self.dataroot = dataroot
        self.version = version
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=True)

    def get_scene(self, scene_index: int = 0) -> dict[str, Any]:
        """Get one scene record by index."""
        return self.nusc.scene[scene_index]

    def get_first_sample_in_scene(self, scene_index: int = 0) -> dict[str, Any]:
        """
        Each scene is a short driving clip.
        A scene contains many samples (keyframes).
        This returns the first sample of the selected scene.
        """
        scene = self.get_scene(scene_index)
        first_sample_token = scene["first_sample_token"]
        sample = self.nusc.get("sample", first_sample_token)
        return sample

    def get_camera_data(
        self,
        scene_index: int = 0,
        camera_channel: str = "CAM_FRONT",
    ) -> dict[str, Any]:
        """
        Return basic information for a camera frame.

        Returns:
            {
                "sample": sample record,
                "sample_data": sample_data record,
                "image_path": absolute image path,
                "boxes": visible 3D boxes projected for this camera frame,
                "camera_intrinsic": camera intrinsic matrix
            }
        """
        sample = self.get_first_sample_in_scene(scene_index)       
        sample_data_token = sample["data"][camera_channel]

        sample_data = self.nusc.get("sample_data", sample_data_token)
        image_path, boxes, camera_intrinsic = self.nusc.get_sample_data(sample_data_token)

        return {
            "sample": sample,
            "sample_data": sample_data,
            "image_path": image_path,
            "boxes": boxes,
            "camera_intrinsic": camera_intrinsic,
        }

    def get_annotations_for_sample(self, scene_index: int = 0) -> list[dict[str, Any]]:
        """
        Return raw annotation records for the first sample in a scene.

        Important:
        These are sample-level 3D annotations, not yet filtered by camera visibility.
        """
        sample = self.get_first_sample_in_scene(scene_index)
        ann_tokens = sample["anns"]

        annotations = []
        for ann_token in ann_tokens:
            ann = self.nusc.get("sample_annotation", ann_token)
            annotations.append(ann)

        return annotations

    def print_scene_summary(self, scene_index: int = 0) -> None:
        """Print basic scene information."""
        scene = self.get_scene(scene_index)
        print("=" * 60)
        print(f"Scene index       : {scene_index}")
        print(f"Scene name        : {scene['name']}")
        print(f"Description       : {scene['description']}")
        print(f"Number of samples : {scene['nbr_samples']}")
        print("=" * 60)

    def print_camera_summary(
        self,
        scene_index: int = 0,
        camera_channel: str = "CAM_FRONT",
    ) -> None:
        """Print basic front-camera sample info."""
        camera_data = self.get_camera_data(scene_index, camera_channel)

        print("=" * 60)
        print(f"Camera channel          : {camera_channel}")
        print(f"Image path              : {camera_data['image_path']}")
        print(f"Visible boxes in camera : {len(camera_data['boxes'])}")
        print("Camera intrinsic matrix :")
        print(camera_data["camera_intrinsic"])
        print("=" * 60)

    def print_annotation_summary(self, scene_index: int = 0, max_items: int = 10) -> None:
        """
        Print a few raw annotations for one sample.
        """
        annotations = self.get_annotations_for_sample(scene_index)

        print("=" * 60)
        print(f"Total sample annotations: {len(annotations)}")
        print("=" * 60)
        print("-" * 60)

        for i, ann in enumerate(annotations[:max_items]):
            print(f"[{i}] category   : {ann['category_name']}")
            print(f"    translation: {ann['translation']}")
            print(f"    size       : {ann['size']}")
            print(f"    num_lidar  : {ann['num_lidar_pts']}")
            print(f"    num_radar  : {ann['num_radar_pts']}")
            print("-" * 60)
    
    def render_camera_view(
        self,
        scene_index: int = 0,
        camera_channel: str = "CAM_FRONT",
    ) -> None:
        """
        Render one camera frame with projected 3D boxes.

        This uses the official nuScenes rendering helper.
        """
        sample = self.get_first_sample_in_scene(scene_index)

        # sample["data"] is a dict like:
        # {
        #   "CAM_FRONT": "...token...",
        #   "CAM_BACK": "...token...",
        #   ...
        # }
        sample_data_token = sample["data"][camera_channel]

        # Use the built-in renderer from nuScenes devkit.
        self.nusc.render_sample_data(sample_data_token)


def main() -> None:
    # If your folder structure is:
    # project_root/
    #   data/
    #     maps/
    #     samples/
    #     sweeps/
    #     v1.0-mini/
    #
    # then dataroot should be "data".
    loader = NuScenesLoader(dataroot="data", version="v1.0-mini")

    # Step 1: print scene info
    loader.print_scene_summary(scene_index=0)

    # Step 2: print front camera info
    loader.print_camera_summary(scene_index=0, camera_channel="CAM_FRONT")

    # Step 3: print raw sample annotation info
    loader.print_annotation_summary(scene_index=0, max_items=10)

    # Step 4: render image with boxes
    loader.render_camera_view(scene_index=0, camera_channel="CAM_FRONT")


if __name__ == "__main__":
    main()