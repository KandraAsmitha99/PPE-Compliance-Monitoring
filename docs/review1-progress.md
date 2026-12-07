# PPE Compliance Monitoring — Review 1 Progress

## 1. Project Overview

The objective of this project is to develop a computer vision system that monitors Personal Protective Equipment (PPE) compliance at construction sites.

The system uses object detection to identify workers and PPE-related objects in construction images.

The current Review 1 implementation focuses on a basic pipeline:

**Input Image → Object Detection → PPE Detection Results → Annotated Output**

## 2. Dataset

The project uses the Construction PPE dataset.

Dataset split:

| Split | Images |
|---|---:|
| Training | 800 |
| Validation | 200 |
| Total | 1,000 |

The dataset contains 12 classes:

- helmet
- gloves
- vest
- boots
- goggles
- Person
- no_helmet
- no_goggle
- no_gloves
- no_boots
- forklift
- no_vest

## 3. Dataset Validation

A Python script was developed to validate the dataset before training.

The validation checks:

- Whether every image has a corresponding label file
- Whether YOLO annotation rows contain five values
- Whether class IDs are valid
- Whether bounding-box coordinates are normalized
- Whether any malformed annotations exist

### Validation Results

| Check | Training | Validation |
|---|---:|---:|
| Images | 800 | 200 |
| Label files | 800 | 200 |
| Bounding boxes | 11,902 | 2,961 |
| Unmatched files | 0 | 0 |
| Malformed annotations | 0 | 0 |

The dataset passed the structural validation checks.

## 4. Ground Truth Visualization

A visualization script was developed to display the original images with their ground-truth bounding boxes.

This helped verify that:

- The annotation format was understood correctly
- Bounding-box coordinates were interpreted correctly
- Class IDs were mapped to their corresponding class names
- The labels were visually aligned with the objects

## 5. Model Training

The project uses the YOLO11n object detection model with transfer learning.

The pretrained model was fine-tuned on the Construction PPE dataset.

A short local smoke test was performed to verify that the training pipeline worked.

A longer local training experiment was also completed. However, CPU training was slow and generated significant laptop heat.

Therefore, the longer training experiment was moved to Kaggle using an NVIDIA Tesla T4 GPU.

## 6. Training Environment

| Component | Details |
|---|---|
| Framework | Ultralytics YOLO |
| Model | YOLO11n |
| Training platform | Kaggle |
| Hardware | NVIDIA Tesla T4 GPU |
| Dataset size | 1,000 images |
| Training epochs | 60 |
| Image size | 640 × 640 |

## 7. Model Output

The trained model generates:

- Detected object classes
- Bounding-box coordinates
- Confidence scores
- Annotated images containing detection results

The trained model was tested on a construction-site image to verify that inference worked.

## 8. Current Limitations

The current model detects PPE-related objects independently.

It does not yet reliably associate every missing-PPE detection with a specific worker.

Therefore, the current implementation should be treated as a Review 1 prototype rather than a complete real-world safety monitoring system.

The dataset also does not contain a harness class, so harness compliance is not currently supported by this model.

## 9. Review 1 Status

- [x] Dataset downloaded and organized
- [x] Dataset YAML configured
- [x] Dataset structure validated
- [x] Ground-truth labels visualized
- [x] YOLO training pipeline tested
- [x] Local training experiment completed
- [x] GPU training completed on Kaggle
- [x] Model inference tested
- [x] Dataset validation and visualization scripts committed to Git

## 10. Next Steps

- Download and verify the trained model artifact locally
- Implement the PPE compliance interpretation logic
- Generate color-coded compliant and non-compliant detections
- Test the complete Review 1 pipeline
- Document the final results and limitations
