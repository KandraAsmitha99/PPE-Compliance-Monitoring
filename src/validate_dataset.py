
from pathlib import Path
import yaml

# Project and dataset locations
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "construction-ppe"
    / "construction-ppe"
)

CONFIG_FILE = DATASET_ROOT / "data.yaml"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_class_names():
    """Read class names from data.yaml."""

    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    names = config["names"]

    # YAML may store names as a dictionary or a list.
    if isinstance(names, dict):
        return {
            int(class_id): class_name
            for class_id, class_name in names.items()
        }

    return {
        class_id: class_name
        for class_id, class_name in enumerate(names)
    }


def validate_split(split_name, class_names):
    """Validate one dataset split: train or val."""

    image_dir = DATASET_ROOT / "images" / split_name
    label_dir = DATASET_ROOT / "labels" / split_name

    print(f"\n{'=' * 50}")
    print(f"Checking: {split_name.upper()}")
    print(f"{'=' * 50}")

    if not image_dir.exists():
        print(f"ERROR: Image directory not found: {image_dir}")
        return

    if not label_dir.exists():
        print(f"ERROR: Label directory not found: {label_dir}")
        return

    images = [
        path for path in image_dir.iterdir()
        if path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    image_stems = {image.stem for image in images}

    label_files = list(label_dir.glob("*.txt"))
    label_stems = {label.stem for label in label_files}

    missing_labels = image_stems - label_stems
    unmatched_labels = label_stems - image_stems

    print(f"Images found: {len(images)}")
    print(f"Label files found: {len(label_files)}")
    print(f"Images without labels: {len(missing_labels)}")
    print(f"Labels without images: {len(unmatched_labels)}")

    invalid_rows = 0
    invalid_class_ids = 0
    invalid_coordinates = 0
    total_boxes = 0

    class_counts = {
        class_id: 0
        for class_id in class_names
    }

    for label_file in label_files:
        with open(label_file, "r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):

                line = line.strip()

                # Empty label files can be valid:
                # they indicate an image with no annotated objects.
                if not line:
                    continue

                values = line.split()

                # YOLO detection format:
                # class_id x_center y_center width height
                if len(values) != 5:
                    invalid_rows += 1
                    print(
                        f"Invalid row: {label_file.name}, "
                        f"line {line_number}"
                    )
                    continue

                try:
                    class_id = int(values[0])
                    coordinates = [
                        float(value) for value in values[1:]
                    ]
                except ValueError:
                    invalid_rows += 1
                    print(
                        f"Non-numeric value: {label_file.name}, "
                        f"line {line_number}"
                    )
                    continue

                total_boxes += 1

                if class_id not in class_names:
                    invalid_class_ids += 1
                    print(
                        f"Unknown class ID {class_id}: "
                        f"{label_file.name}, line {line_number}"
                    )
                    continue

                if any(
                    value < 0 or value > 1
                    for value in coordinates
                ):
                    invalid_coordinates += 1
                    print(
                        f"Coordinates outside 0-1: "
                        f"{label_file.name}, line {line_number}"
                    )
                    continue

                class_counts[class_id] += 1

    print(f"\nTotal bounding boxes: {total_boxes}")
    print(f"Malformed rows: {invalid_rows}")
    print(f"Unknown class IDs: {invalid_class_ids}")
    print(f"Invalid coordinates: {invalid_coordinates}")

    print("\nAnnotations per class:")

    for class_id, class_name in class_names.items():
        print(
            f"  {class_id:2} | "
            f"{class_name:15} | "
            f"{class_counts[class_id]}"
        )


def main():
    if not CONFIG_FILE.exists():
        print(f"ERROR: data.yaml not found: {CONFIG_FILE}")
        return

    class_names = load_class_names()

    print("Dataset validation started.")
    print(f"Dataset location: {DATASET_ROOT}")
    print(f"Number of classes: {len(class_names)}")

    validate_split("train", class_names)
    validate_split("val", class_names)

    print("\nValidation inspection complete.")


if __name__ == "__main__":
    main()
