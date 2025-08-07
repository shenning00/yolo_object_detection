# YOLOv8 Object Detection Web Application

A comprehensive, production-ready web application for YOLOv8 object detection featuring a powerful backend API and modern React frontend interface.

> **⚠️ License Notice**: This project uses [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0. If you plan to use this in a commercial setting, please review the [AGPL-3.0 license terms](https://www.gnu.org/licenses/agpl-3.0.en.html) and consider purchasing a commercial license from Ultralytics if required.

## 🚀 Features

### Backend (Python/FastAPI)
- **YOLOv8 Integration**: Complete YOLOv8 model support with training and inference
- **REST API**: FastAPI-based API with comprehensive endpoints
- **Multiple Input Support**: Images, videos, and real-time streams
- **Flexible Configuration**: YAML-based configuration system
- **GPU/CPU Support**: Optimized for both GPU and CPU inference
- **Model Export**: Support for ONNX, TensorRT, CoreML, TFLite formats
- **Comprehensive Testing**: 80%+ test coverage with unit and integration tests

### Frontend (React/TypeScript)
- **Modern UI**: Material-UI based responsive interface
- **Real-time Detection**: Live object detection with interactive results
- **Parameter Controls**: Adjustable confidence, IoU thresholds, and more
- **Visualization**: Advanced result visualization with bounding boxes
- **File Upload**: Drag-and-drop file upload with progress tracking
- **Results Management**: Detailed results table with export capabilities

## 🏗️ Architecture

```
yolo_object_detection/
├── backend/                    # Python FastAPI backend
│   ├── api/                   # API endpoints and application
│   ├── src/                   # Core detection logic
│   ├── models/                # Model files and configurations
│   ├── tests/                 # Comprehensive test suite
│   └── scripts/               # Utility scripts
├── frontend/                  # React TypeScript frontend
│   ├── src/
│   │   ├── components/        # Reusable UI components
│   │   ├── pages/            # Application pages
│   │   ├── services/         # API service layer
│   │   ├── stores/           # State management
│   │   └── types/            # TypeScript definitions
│   └── public/               # Static assets
└── docker-compose*.yml       # Container orchestration
```

## 🚦 Quick Start

### Using Docker Compose (Recommended)

#### GPU Version
```bash
# Clone the repository
git clone https://github.com/shenning00/yolo_object_detection.git
cd yolo_object_detection

# Start with GPU support
docker-compose -f docker-compose.gpu.yml up -d

# Access the application
# Frontend: http://localhost:3000
# Backend API: http://localhost:8000
# API Documentation: http://localhost:8000/docs
```

#### CPU Version
```bash
# Start with CPU-only
docker-compose up -d

# Access the application
# Frontend: http://localhost:3000
# Backend API: http://localhost:8000
```

### Manual Setup

#### Backend Setup
```bash
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the server
python start_server.py
```

#### Frontend Setup
```bash
cd frontend

# Install dependencies
npm install

# Start development server
npm run dev
```

## 🐳 Docker Deployment

### Configuration Options

The application provides two Docker Compose configurations:

- **`docker-compose.yml`** - CPU-only deployment
- **`docker-compose.gpu.yml`** - GPU-accelerated deployment

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `MODEL_PATH` | Path to YOLOv8 model file | `models/checkpoints/yolov8n.pt` |
| `CONFIG_PATH` | Configuration file path | `models/configs/inference_config.yaml` |
| `API_HOST` | Backend API host | `0.0.0.0` |
| `API_PORT` | Backend API port | `8000` |
| `REACT_APP_API_URL` | Frontend API URL | `http://localhost:8000` |

### Custom Model Deployment

1. Place your custom YOLOv8 model in `backend/models/checkpoints/`
2. Update the `MODEL_PATH` environment variable
3. Restart the containers

```bash
docker-compose down
docker-compose up -d
```

## 📊 API Endpoints

### Core Detection Endpoints
- `POST /detect/image` - Detect objects in uploaded image
- `POST /detect/video` - Process video file for object detection
- `POST /detect/stream` - Real-time stream processing

### Management Endpoints
- `GET /health` - Health check endpoint
- `GET /models` - List available models
- `POST /models/load` - Load specific model
- `GET /config` - Get current configuration
- `PUT /config` - Update configuration

### Documentation
- Interactive API documentation available at `http://localhost:8000/docs`
- OpenAPI schema at `http://localhost:8000/openapi.json`

## 🧪 Testing

### Backend Tests
```bash
cd backend

# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test categories
pytest tests/unit/          # Unit tests
pytest tests/api/           # API integration tests
```

### Frontend Tests
```bash
cd frontend

# Run tests
npm test

# Run with coverage
npm run test:coverage

# Lint and format
npm run lint
npm run format
```

## 🔧 Configuration

### Backend Configuration

Configuration is managed through YAML files in `backend/models/configs/`:

```yaml
# inference_config.yaml
model:
  device: "cuda"  # or "cpu"
  confidence_threshold: 0.25
  iou_threshold: 0.45
  max_detections: 100

preprocessing:
  input_size: 640
  normalize: true

postprocessing:
  draw_boxes: true
  draw_labels: true
  box_thickness: 2
```

### Frontend Configuration

Frontend configuration through environment variables or `src/config/`:

```typescript
// config.ts
export const config = {
  apiUrl: process.env.REACT_APP_API_URL || 'http://localhost:8000',
  maxFileSize: 50 * 1024 * 1024, // 50MB
  supportedFormats: ['jpg', 'jpeg', 'png', 'mp4', 'avi']
};
```

## 🚀 Production Deployment

### Docker Swarm
```yaml
version: '3.8'
services:
  yolov8-backend:
    image: yolov8-detection:latest
    deploy:
      replicas: 3
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

### Kubernetes
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: yolov8-detection
spec:
  replicas: 3
  selector:
    matchLabels:
      app: yolov8-detection
  template:
    spec:
      containers:
      - name: backend
        image: yolov8-detection:latest
        resources:
          limits:
            nvidia.com/gpu: 1
```

## 📈 Performance

### Benchmarks
- **YOLOv8n**: ~2ms inference (GPU), ~50ms (CPU)
- **YOLOv8s**: ~3ms inference (GPU), ~100ms (CPU)
- **YOLOv8m**: ~5ms inference (GPU), ~200ms (CPU)

### Optimization Tips
1. Use GPU acceleration when available
2. Batch processing for multiple images
3. Model quantization for edge deployment
4. TensorRT optimization for production

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Guidelines
- Follow PEP 8 for Python code
- Use TypeScript strict mode for frontend
- Write tests for new features
- Update documentation for API changes

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) - Core YOLO implementation
- [FastAPI](https://fastapi.tiangolo.com/) - Backend framework
- [React](https://reactjs.org/) - Frontend framework
- [Material-UI](https://mui.com/) - UI components

## 📞 Support

For issues and questions:
- Create an issue on GitHub
- Check the [API documentation](http://localhost:8000/docs)
- Review the [backend README](backend/README.md) and [frontend README](frontend/README.md)

---

**Made with ❤️ for computer vision and web development**