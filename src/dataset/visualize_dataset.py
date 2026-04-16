import matplotlib.pyplot as plt
import matplotlib.patches as patches

from driving_dataset import DrivingDataset


def visualize_sample(idx: int = 0) -> None:
    dataset = DrivingDataset(dataroot="data", version="v1.0-mini")

    sample = dataset[idx]
    image = sample["image"]
    target = sample["target"]

    boxes = target["boxes"]

    print("=" * 60)
    print(f"Sample index: {idx}")
    print(f"Number of boxes: {len(boxes)}")
    print("=" * 60)

    # Convert PIL -> matplotlib
    fig, ax = plt.subplots(1, figsize=(10, 6))
    ax.imshow(image)

    for box in boxes:
        x_min, y_min, x_max, y_max = box

        width = x_max - x_min
        height = y_max - y_min

        rect = patches.Rectangle(
            (x_min, y_min),
            width,
            height,
            linewidth=2,
            edgecolor="red",
            facecolor="none",
        )
        ax.add_patch(rect)

    ax.set_title("CAM_FRONT - Dataset Boxes")
    plt.axis("off")
    plt.show()


def main():
    visualize_sample(idx=0)


if __name__ == "__main__":
    main()