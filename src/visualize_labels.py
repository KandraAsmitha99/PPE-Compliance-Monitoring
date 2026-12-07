
from pathlib import Path

import cv2
import yaml


# --------------------------------------------------
# 1. Find the project and dataset directories
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "construction-ppe"
    / "construction-ppe"
)

IMAGE_DIR = DATASET_ROOT / "images" / "train"
LABEL_DIR = DATASET_ROOT / "labels" / "train"
CONFIG_FILE = DATASET_ROOT / "data.yaml"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "ground_truth"


# --------------------------------------------------
# 2. Read the class names from data.yaml
# --------------------------------------------------

with open(CONFIG_FILE, "r", encoding="utf-8") as file:
    dataset_config = yaml.safe_load(file)

class_names = dataset_config["names"]


# --------------------------------------------------
# 3. Find an image and its matching label
# --------------------------------------------------

image_extensions = [".jpg", ".jpeg", ".png"]

image_files = []

for extension in image_extensions:
    image_files.extend(IMAGE_DIR.glob(f"*{extension}"))

image_files = sorted(image_files)

selected_image = None
selected_label = None

for image_path in image_files:
    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    if label_path.exists():
        selected_image = image_path
        selected_label = label_path
        break

if selected_image is None:
    raise FileNotFoundError(
        "Could not find an image with a matching label file."
    )


# --------------------------------------------------
# 4. Load the image
# --------------------------------------------------

image = cv2.imread(str(selected_image))

if image is None:
    raise ValueError("Could not read the selected image.")

image_height, image_width = image.shape[:2]

print("Image:", selected_image.name)
print("Image width:", image_width)
print("Image height:", image_height)


# --------------------------------------------------
# 5. Read labels and draw bounding boxes
# --------------------------------------------------

with open(selected_label, "r", encoding="utf-8") as file:
    label_lines = file.readlines()

for line in label_lines:
    values = line.strip().split()

    if len(values) != 5:
        continue

    class_id = int(values[0])

    x_center = float(values[1])
    y_center = float(values[2])
    box_width = float(values[3])
    box_height = float(values[4])

    # Convert normalized coordinates to pixels
    x_center *= image_width
    y_center *= image_height
    box_width *= image_width
    box_height *= image_height

    # Calculate the box corners
    x1 = int(x_center - box_width / 2)
    y1 = int(y_center - box_height / 2)

    x2 = int(x_center + box_width / 2)
    y2 = int(y_center + box_height / 2)

    # Get the class name
    class_name = class_names[class_id]

    # Draw the rectangle
    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    # Draw the class label
    cv2.putText(
        image,
        class_name,
        (x1, max(y1 - 5, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        2
    )


# --------------------------------------------------
# 6. Save the annotated image
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_path = OUTPUT_DIR / f"{selected_image.stem}_ground_truth.jpg"

cv2.imwrite(str(output_path), image)

print("Ground-truth visualization saved to:")
print(output_path)
