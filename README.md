# PPE Compliance Monitoring on a Construction Site

A computer vision project to detect Personal Protective Equipment (PPE) in construction-site images and support safety compliance monitoring.

## Project Objective

The goal is to build a system that detects workers and PPE-related objects such as helmets, safety vests, gloves, boots, and goggles.

The project aims to identify PPE-related detections and generate annotated images for visual inspection.

## Current Implementation

- Dataset validation
- Ground-truth bounding-box visualization
- YOLO11n object detection
- Transfer learning on a construction PPE dataset
- GPU training using Kaggle
- Model inference on construction-site images

## Dataset

The project uses the Construction PPE dataset.

- Training images: 800
- Validation images: 200
- Total images: 1,000
- Number of classes: 12

## Technologies Used

- Python
- Ultralytics YOLO
- PyTorch
- OpenCV
- Kaggle GPU
- Git and GitHub

## Repository Structure

```text
PPE/
├── docs/
│   └── review1-progress.md
├── src/
│   ├── validate_dataset.py
│   └── visualize_labels.py
├── data/        # Ignored by Git
├── outputs/     # Ignored by Git
├── .gitignore
└── README.md
```

## Current Status

Review 1 progress:

- Dataset validated
- Ground-truth labels visualized
- Model training completed
- Inference tested
- Progress documented

## Limitations

The current model detects PPE-related objects independently. Reliable assignment of missing PPE to individual workers is not yet implemented.

This project is currently a prototype and should not be treated as a production-ready safety monitoring system.

## Future Work

- PPE compliance interpretation
- Color-coded detection output
- Improved person-to-PPE association
- Privacy-aware processing
- Further evaluation and documentation
