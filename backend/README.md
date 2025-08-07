# YOLOv8 Object Detection Project

A comprehensive, production-ready implementation of YOLOv8 object detection with training, inference, and deployment capabilities. This project provides a complete pipeline from data preparation through model deployment with extensive testing and documentation.

## 🚀 Features

- **Complete Training Pipeline**: End-to-end training with data augmentation, validation, and checkpointing
- **Flexible Configuration**: YAML-based configuration system with dataclass validation
- **Advanced Augmentations**: Mosaic, MixUp, CopyPaste, and standard augmentations
- **Multi-Format Export**: Support for ONNX, TensorRT, CoreML, TFLite, and more
- **Production Inference**: Optimized inference for images, videos, and streams
- **Comprehensive Testing**: 80%+ test coverage with unit and integration tests
- **Deployment Ready**: Examples for edge, cloud, and containerized deployments

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Training](#training)
- [Inference](#inference)
- [Model Export](#model-export)
- [Testing](#testing)
- [Deployment](#deployment)
- [API Reference](#api-reference)
- [Contributing](#contributing)
- [License](#license)

## 🔧 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA 11.7+ (optional, for GPU support)
- 8GB+ RAM recommended
- 50GB+ free disk space for datasets

### Install from Source

```bash
# Clone the repository
git clone https://github.com/yourusername/yolov8-object-detection.git
cd yolov8-object-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

### Docker Installation

```bash
# Build Docker image
docker build -t yolov8-detection .

# Run container
docker run --gpus all -it yolov8-detection
```

## 🚀 Quick Start

### Training a Model

```python
from src.config import Config
from src.models.yolo_wrapper import YOLOv8Wrapper

# Load configuration
config = Config.from_yaml('configs/default.yaml')

# Initialize model
model = YOLOv8Wrapper(config)

# Train
results = model.train(
    data_yaml='path/to/data.yaml',
    epochs=100,
    imgsz=640
)
```

### Running Inference

```python
from src.inference import YOLOInference

# Initialize inference pipeline
inference = YOLOInference(
    model_path='yolov8n.pt',
    device='cuda',
    conf_threshold=0.25
)

# Predict on image
results = inference.predict_image('path/to/image.jpg')

# Predict on video
inference.predict_video(
    'path/to/video.mp4',
    output_path='output.mp4',
    show=True
)
```

### Quick Dataset Preparation

```python
from src.data.preprocessing import DatasetConverter

# Convert dataset to YOLO format
converter = DatasetConverter()
converter.coco_to_yolo(
    coco_path='annotations.json',
    output_dir='dataset/labels'
)
```

## 📁 Project Structure

```
yolov8_project/
├── src/
│   ├── config.py              # Configuration management
│   ├── train.py               # Training script
│   ├── inference.py           # Inference pipeline
│   ├── data/
│   │   ├── dataset.py         # Dataset and dataloader
│   │   ├── preprocessing.py   # Data preprocessing
│   │   └── augmentation.py    # Data augmentations
│   ├── models/
│   │   └── yolo_wrapper.py    # YOLOv8 model wrapper
│   └── utils/
│       ├── helpers.py         # Utility functions
│       ├── metrics.py         # Evaluation metrics
│       └── visualization.py   # Visualization tools
├── configs/
│   ├── default.yaml           # Default configuration
│   ├── train_coco.yaml        # COCO training config
│   └── inference.yaml         # Inference config
├── tests/
│   ├── unit/                  # Unit tests
│   └── integration/           # Integration tests
├── scripts/
│   ├── train.sh              # Training script
│   ├── evaluate.sh           # Evaluation script
│   └── export.sh             # Model export script
├── notebooks/
│   ├── data_exploration.ipynb
│   └── model_analysis.ipynb
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
└── requirements.txt
```

## ⚙️ Configuration

The project uses a hierarchical configuration system with YAML files and dataclasses.

### Configuration Structure

```yaml
# configs/default.yaml
project_name: "yolov8_detection"
experiment_name: "baseline"
seed: 42

data:
  data_root: "/path/to/dataset"
  train_split: "train"
  val_split: "val"
  num_classes: 80
  class_names: ["person", "car", ...]
  img_size: 640
  batch_size: 16

model:
  architecture: "yolov8m"  # n/s/m/l/x
  pretrained: true
  num_classes: 80
  freeze_layers: 0

training:
  epochs: 100
  learning_rate: 0.01
  momentum: 0.937
  weight_decay: 0.0005
  warmup_epochs: 3
  scheduler: "cosine"
  device: "cuda"
  
augmentation:
  mosaic: 1.0
  mixup: 0.15
  copy_paste: 0.1
  hsv_h: 0.015
  hsv_s: 0.7
  hsv_v: 0.4
```

### Loading Configuration

```python
from src.config import Config

# Load from YAML
config = Config.from_yaml('configs/default.yaml')

# Modify configuration
config.training.epochs = 50
config.model.architecture = 'yolov8n'

# Save configuration
config.save('configs/modified.yaml')
```

## 🏋️ Training

### Basic Training

```python
from src.train import main as train_main

# Train with default configuration
train_main(config_path='configs/default.yaml')
```

### Advanced Training Options

```python
from src.models.yolo_wrapper import YOLOv8Wrapper
from src.config import Config

# Load config
config = Config.from_yaml('configs/train_coco.yaml')

# Initialize model with custom settings
model = YOLOv8Wrapper(config)

# Train with specific parameters
results = model.train(
    data_yaml='data/coco.yaml',
    epochs=300,
    imgsz=640,
    batch=16,
    workers=8,
    device='0,1',  # Multi-GPU
    patience=50,
    save_period=10,
    resume=True,   # Resume from checkpoint
    freeze=10,     # Freeze first 10 layers
    optimizer='AdamW',
    lr0=0.001,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    warmup_momentum=0.8,
    warmup_bias_lr=0.1,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    close_mosaic=10,
    amp=True,      # Automatic mixed precision
    project='runs/train',
    name='yolov8m_coco'
)
```

### Training with Custom Dataset

1. Prepare your dataset in YOLO format:
```
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

2. Create data.yaml:
```yaml
path: /path/to/dataset
train: train
val: val
test: test

nc: 3  # number of classes
names: ['person', 'car', 'bicycle']
```

3. Train:
```python
model.train(data_yaml='path/to/data.yaml', epochs=100)
```

## 🔍 Inference

### Image Inference

```python
from src.inference import YOLOInference

# Initialize
inference = YOLOInference(
    model_path='runs/train/exp/weights/best.pt',
    device='cuda',
    conf_threshold=0.25,
    iou_threshold=0.45
)

# Single image
results = inference.predict_image('image.jpg')
print(f"Detected {len(results['boxes'])} objects")

# Batch inference
images = ['img1.jpg', 'img2.jpg', 'img3.jpg']
for img_path in images:
    results = inference.predict_image(
        img_path,
        save=True,
        save_dir='outputs/',
        visualize=True
    )
```

### Video Inference

```python
# Process video
results = inference.predict_video(
    source='input_video.mp4',
    output_path='output_video.mp4',
    show=False,
    save_txt=True,
    save_conf=True
)

print(f"Processed {results['total_frames']} frames")
print(f"Average FPS: {results['fps']:.2f}")
```

### Stream Inference

```python
# Webcam
inference.predict_stream(
    source=0,  # Webcam index
    show=True,
    save=True
)

# RTSP stream
inference.predict_stream(
    source='rtsp://username:password@ip:port/stream',
    show=True
)
```

## 📦 Model Export

### Export to Different Formats

```python
from src.models.yolo_wrapper import YOLOv8Wrapper

model = YOLOv8Wrapper.load_from_checkpoint('best.pt')

# Export to ONNX
model.export(
    format='onnx',
    imgsz=640,
    simplify=True,
    dynamic=True,
    opset=12
)

# Export to TensorRT
model.export(
    format='engine',
    imgsz=640,
    half=True,  # FP16
    workspace=4,  # GB
    device=0
)

# Export to CoreML (iOS)
model.export(
    format='coreml',
    imgsz=640,
    nms=True
)

# Export to TensorFlow Lite
model.export(
    format='tflite',
    imgsz=640,
    int8=True  # INT8 quantization
)
```

### Export Options

| Format | Description | Use Case |
|--------|-------------|----------|
| ONNX | Open Neural Network Exchange | Cross-platform deployment |
| TensorRT | NVIDIA inference optimization | GPU inference |
| CoreML | Apple framework | iOS/macOS apps |
| TFLite | TensorFlow Lite | Mobile/edge devices |
| OpenVINO | Intel optimization | Intel hardware |
| TorchScript | PyTorch serialization | PyTorch deployment |

## 🧪 Testing

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test module
pytest tests/unit/test_dataset.py

# Run integration tests
pytest tests/integration/

# Run with verbose output
pytest -v
```

### Test Coverage

The project maintains 80%+ test coverage:

- Unit tests for all core modules
- Integration tests for end-to-end workflows
- Performance benchmarks
- Edge case handling

## 🚢 Deployment

### Docker Deployment

```bash
# Build image
docker build -t yolov8-api -f docker/Dockerfile .

# Run container
docker run -p 8080:8080 --gpus all yolov8-api
```

### Kubernetes Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: yolov8-deployment
spec:
  replicas: 3
  selector:
    matchLabels:
      app: yolov8
  template:
    metadata:
      labels:
        app: yolov8
    spec:
      containers:
      - name: yolov8
        image: yolov8-api:latest
        ports:
        - containerPort: 8080
        resources:
          limits:
            nvidia.com/gpu: 1
```

### Edge Deployment

For edge devices (Jetson, Raspberry Pi):

```python
# Optimize for edge
model.export(
    format='tflite',
    imgsz=320,  # Smaller input
    int8=True,  # Quantization
    data='calibration_data.yaml'
)
```

### Serverless Deployment

AWS Lambda example:

```python
# handler.py
import json
from src.inference import YOLOInference

inference = YOLOInference('yolov8n.onnx', device='cpu')

def lambda_handler(event, context):
    image_data = event['image']
    results = inference.predict_base64(image_data)
    
    return {
        'statusCode': 200,
        'body': json.dumps(results)
    }
```

## 📊 Performance Benchmarks

### Model Variants

| Model | mAP50 | mAP50-95 | Speed (ms) | Params (M) | FLOPs (G) |
|-------|-------|----------|------------|------------|-----------|
| YOLOv8n | 37.3 | 52.8 | 1.9 | 3.2 | 8.7 |
| YOLOv8s | 44.9 | 61.8 | 2.5 | 11.2 | 28.6 |
| YOLOv8m | 50.2 | 67.2 | 5.0 | 25.9 | 78.9 |
| YOLOv8l | 52.9 | 69.8 | 7.8 | 43.7 | 165.2 |
| YOLOv8x | 53.9 | 70.8 | 12.1 | 68.2 | 257.8 |

*Benchmarked on COCO val2017 dataset with NVIDIA V100 GPU

### Inference Speed

| Platform | YOLOv8n | YOLOv8s | YOLOv8m |
|----------|---------|---------|----------|
| V100 GPU | 1.9ms | 2.5ms | 5.0ms |
| RTX 3090 | 1.5ms | 2.0ms | 3.8ms |
| Jetson Xavier | 15ms | 23ms | 45ms |
| CPU (i7-9700K) | 45ms | 89ms | 198ms |

## 🛠️ Advanced Features

### Multi-Scale Training

```python
config.training.multi_scale = True
config.training.img_size_range = (320, 640)
```

### Class Weights

```python
# Balance class frequencies
config.training.class_weights = [1.0, 2.5, 1.5]  # Per-class weights
```

### Custom Augmentations

```python
from src.data.augmentation import AugmentationPipeline

# Create custom pipeline
aug_pipeline = AugmentationPipeline(
    img_size=640,
    mosaic_prob=0.8,
    mixup_prob=0.2,
    copy_paste_prob=0.1,
    custom_transforms=[
        CustomTransform1(),
        CustomTransform2()
    ]
)
```

### Distributed Training

```bash
# Multi-GPU training
python -m torch.distributed.launch --nproc_per_node=4 src/train.py \
    --config configs/distributed.yaml
```

## 📚 API Reference

Detailed API documentation is available in the [docs/api](docs/api) directory.

### Core Classes

- `Config`: Configuration management
- `YOLOv8Wrapper`: Model wrapper with training/inference methods
- `YOLOInference`: Optimized inference pipeline
- `YOLODataset`: Dataset handling for YOLO format
- `AugmentationPipeline`: Data augmentation pipeline

### Key Functions

- `train_model()`: Main training function
- `evaluate_model()`: Model evaluation
- `export_model()`: Model export to various formats
- `visualize_predictions()`: Visualization utilities

## 🤝 Contributing

Contributions are welcome! Please read our [Contributing Guidelines](CONTRIBUTING.md) first.

### Development Setup

```bash
# Clone repo
git clone https://github.com/yourusername/yolov8-object-detection.git
cd yolov8-object-detection

# Install in development mode
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install

# Run tests
pytest

# Run linting
flake8 src/
black src/
```

### Pull Request Process

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for the base implementation
- [COCO Dataset](https://cocodataset.org/) for training data
- All contributors and maintainers

## 📞 Support

- **Documentation**: [Full documentation](https://yolov8-docs.example.com)
- **Issues**: [GitHub Issues](https://github.com/yourusername/yolov8-object-detection/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/yolov8-object-detection/discussions)
- **Email**: support@example.com

---

<p align="center">
  Made with ❤️ by the YOLOv8 Object Detection Team
</p>