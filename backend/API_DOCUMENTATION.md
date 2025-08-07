# YOLOv8 Object Detection API Documentation

## Overview

The YOLOv8 Object Detection API provides REST endpoints for performing object detection on images and videos using YOLOv8 models. The API is built with FastAPI and provides both JSON responses and annotated image outputs.

**Base URL**: `http://localhost:8000` (default)  
**API Version**: `1.0.0`  
**Documentation**: Available at `/docs` (Swagger UI) and `/redoc` (ReDoc)

## Quick Reference - Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Root endpoint with API information |
| `/health` | GET | Health check and system status |
| `/model/info` | GET | Model metadata and configuration |
| `/detect` | POST | Single image object detection |
| `/detect/batch` | POST | Batch image processing |
| `/detect/annotated` | POST | Detection with annotated image output |
| `/detect/video` | POST | Video processing (placeholder) |

## Authentication

Currently, no authentication is required. The API accepts requests from all origins with CORS enabled.

## Data Models

### Request Models

#### DetectionRequest
```json
{
  "conf_threshold": 0.25,    // float [0.0-1.0] - Confidence threshold
  "iou_threshold": 0.45,     // float [0.0-1.0] - IoU threshold for NMS
  "max_detections": 300      // int [1-1000] - Maximum detections per image
}
```

### Response Models

#### BoundingBox
```json
{
  "x1": 100.5,    // float - Top-left x coordinate
  "y1": 50.2,     // float - Top-left y coordinate  
  "x2": 200.8,    // float - Bottom-right x coordinate
  "y2": 150.9     // float - Bottom-right y coordinate
}
```

#### Detection
```json
{
  "class_id": 0,                    // int - Class ID
  "class_name": "person",           // string - Class name
  "confidence": 0.85,               // float - Detection confidence
  "bbox": {BoundingBox}             // BoundingBox object
}
```

#### DetectionResponse
```json
{
  "image_id": "uuid-string",        // string - Unique image identifier
  "detections": [Detection],        // array - List of detections
  "num_detections": 3,              // int - Number of detections
  "processing_time_ms": 45.2,       // float - Processing time in milliseconds
  "image_size": {                   // object - Original image dimensions
    "width": 640,
    "height": 480
  }
}
```

#### BatchDetectionResponse
```json
{
  "results": [DetectionResponse],   // array - List of detection results
  "total_processing_time_ms": 120.5 // float - Total processing time
}
```

#### ModelInfo
```json
{
  "model_name": "yolov8n.pt",       // string - Model file name
  "num_classes": 80,                // int - Number of classes
  "class_names": {                  // object - Class ID to name mapping
    "0": "person",
    "1": "bicycle",
    "2": "car"
  },
  "input_size": [640, 640],         // array - Model input dimensions
  "device": "cuda",                 // string - Device (cuda/cpu)
  "version": "1.0.0"                // string - API version
}
```

#### HealthCheck
```json
{
  "status": "healthy",              // string - System status
  "model_loaded": true,             // boolean - Whether model is loaded
  "device": "cuda",                 // string - Device being used
  "api_version": "1.0.0",           // string - API version
  "timestamp": "2024-01-15T10:30:00Z" // string - ISO timestamp
}
```

## API Endpoints

### GET `/`
**Description**: Root endpoint providing basic API information.

**Parameters**: None

**Response**: `200 OK`
```json
{
  "message": "YOLOv8 Object Detection API",
  "version": "1.0.0",
  "docs": "/docs"
}
```

**Example**:
```bash
curl -X GET "http://localhost:8000/"
```

---

### GET `/health`
**Description**: Health check endpoint to verify API and model status.

**Parameters**: None

**Response**: `200 OK` - HealthCheck object

**Example**:
```bash
curl -X GET "http://localhost:8000/health"
```

**Response**:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cuda",
  "api_version": "1.0.0",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

---

### GET `/model/info`
**Description**: Retrieve information about the loaded model.

**Parameters**: None

**Response**: `200 OK` - ModelInfo object

**Error Responses**:
- `503 Service Unavailable` - Model not loaded

**Example**:
```bash
curl -X GET "http://localhost:8000/model/info"
```

**Response**:
```json
{
  "model_name": "yolov8n.pt",
  "num_classes": 80,
  "class_names": {
    "0": "person",
    "1": "bicycle",
    "2": "car"
  },
  "input_size": [640, 640],
  "device": "cuda",
  "version": "1.0.0"
}
```

---

### POST `/detect`
**Description**: Perform object detection on a single image.

**Content-Type**: `multipart/form-data`

**Parameters**:
- `file` (required): Image file (JPEG, PNG, BMP, WebP)
- `conf_threshold` (optional): Confidence threshold (default: 0.25)
- `iou_threshold` (optional): IoU threshold for NMS (default: 0.45)
- `max_detections` (optional): Maximum detections (default: 300)

**Response**: `200 OK` - DetectionResponse object

**Error Responses**:
- `400 Bad Request` - Invalid file type or parameters
- `503 Service Unavailable` - Model not loaded
- `500 Internal Server Error` - Processing error

**Example**:
```bash
curl -X POST "http://localhost:8000/detect" \
  -F "file=@image.jpg" \
  -F "conf_threshold=0.3" \
  -F "iou_threshold=0.5" \
  -F "max_detections=100"
```

**Response**:
```json
{
  "image_id": "123e4567-e89b-12d3-a456-426614174000",
  "detections": [
    {
      "class_id": 0,
      "class_name": "person",
      "confidence": 0.85,
      "bbox": {
        "x1": 100.5,
        "y1": 50.2,
        "x2": 200.8,
        "y2": 150.9
      }
    }
  ],
  "num_detections": 1,
  "processing_time_ms": 45.2,
  "image_size": {
    "width": 640,
    "height": 480
  }
}
```

---

### POST `/detect/batch`
**Description**: Perform object detection on multiple images simultaneously.

**Content-Type**: `multipart/form-data`

**Parameters**:
- `files` (required): Multiple image files (max 100 images)
- `conf_threshold` (optional): Confidence threshold (default: 0.25)
- `iou_threshold` (optional): IoU threshold for NMS (default: 0.45)
- `max_detections` (optional): Maximum detections per image (default: 300)

**Response**: `200 OK` - BatchDetectionResponse object

**Error Responses**:
- `400 Bad Request` - Too many files (>100) or invalid parameters
- `503 Service Unavailable` - Model not loaded
- `500 Internal Server Error` - Processing error

**Example**:
```bash
curl -X POST "http://localhost:8000/detect/batch" \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg" \
  -F "files=@image3.jpg" \
  -F "conf_threshold=0.3"
```

**Response**:
```json
{
  "results": [
    {
      "image_id": "123e4567-e89b-12d3-a456-426614174000",
      "detections": [...],
      "num_detections": 2,
      "processing_time_ms": 45.2,
      "image_size": {"width": 640, "height": 480}
    }
  ],
  "total_processing_time_ms": 120.5
}
```

---

### POST `/detect/annotated`
**Description**: Perform object detection and return the image with bounding boxes and labels drawn.

**Content-Type**: `multipart/form-data`

**Parameters**:
- `file` (required): Image file (JPEG, PNG, BMP, WebP)
- `conf_threshold` (optional): Confidence threshold (default: 0.25)
- `iou_threshold` (optional): IoU threshold for NMS (default: 0.45)
- `max_detections` (optional): Maximum detections (default: 300)
- `line_thickness` (optional): Bounding box line thickness (default: 2)
- `font_scale` (optional): Label font scale (default: 0.5)

**Response**: `200 OK` - JPEG image with annotations

**Content-Type**: `image/jpeg`

**Error Responses**:
- `400 Bad Request` - Invalid file type or parameters
- `503 Service Unavailable` - Model not loaded
- `500 Internal Server Error` - Processing error

**Example**:
```bash
curl -X POST "http://localhost:8000/detect/annotated" \
  -F "file=@image.jpg" \
  -F "conf_threshold=0.3" \
  -F "line_thickness=3" \
  --output annotated_image.jpg
```

---

### POST `/detect/video`
**Description**: Perform object detection on video files (currently not implemented).

**Parameters**: TBD

**Response**: `501 Not Implemented`

**Error Response**:
```json
{
  "detail": "Video processing not implemented in this version. Use /detect for frame-by-frame processing."
}
```

## Error Handling

The API uses standard HTTP status codes and returns error details in JSON format:

```json
{
  "detail": "Error description"
}
```

### Common Error Codes:
- `400 Bad Request` - Invalid input parameters or file format
- `422 Unprocessable Entity` - Validation error in request data
- `500 Internal Server Error` - Server processing error
- `503 Service Unavailable` - Model not loaded or service unavailable

## Rate Limiting

Currently, no rate limiting is implemented. For production use, consider implementing rate limiting based on your requirements.

## File Size Limits

- **Single Image**: No explicit limit set (limited by server configuration)
- **Batch Processing**: Maximum 100 images per request
- **Supported Formats**: JPEG, PNG, BMP, WebP

## Performance Notes

- **GPU Acceleration**: Automatically uses CUDA if available
- **Batch Processing**: More efficient for multiple images
- **Processing Time**: Varies based on image size, model complexity, and hardware
- **Memory Usage**: Proportional to batch size and image dimensions

## CORS Policy

The API currently allows all origins (`*`). For production deployment, configure CORS appropriately:

```python
allow_origins=["https://yourdomain.com"]
```

## Examples

### Python Client Example

```python
import requests
import json

# Health check
response = requests.get("http://localhost:8000/health")
print(response.json())

# Single image detection
with open("image.jpg", "rb") as f:
    files = {"file": f}
    data = {
        "conf_threshold": 0.3,
        "iou_threshold": 0.5,
        "max_detections": 100
    }
    response = requests.post("http://localhost:8000/detect", files=files, data=data)
    results = response.json()
    print(f"Found {results['num_detections']} objects")

# Get annotated image
with open("image.jpg", "rb") as f:
    files = {"file": f}
    response = requests.post("http://localhost:8000/detect/annotated", files=files)
    with open("annotated.jpg", "wb") as out:
        out.write(response.content)
```

### JavaScript/Node.js Example

```javascript
const FormData = require('form-data');
const fs = require('fs');
const axios = require('axios');

async function detectObjects() {
  const form = new FormData();
  form.append('file', fs.createReadStream('image.jpg'));
  form.append('conf_threshold', '0.3');
  
  try {
    const response = await axios.post('http://localhost:8000/detect', form, {
      headers: form.getHeaders()
    });
    console.log(`Found ${response.data.num_detections} objects`);
    console.log(response.data.detections);
  } catch (error) {
    console.error('Error:', error.response.data);
  }
}

detectObjects();
```

### cURL Examples

```bash
# Health check
curl -X GET "http://localhost:8000/health"

# Model info
curl -X GET "http://localhost:8000/model/info"

# Single detection
curl -X POST "http://localhost:8000/detect" \
  -F "file=@image.jpg" \
  -F "conf_threshold=0.25"

# Batch detection
curl -X POST "http://localhost:8000/detect/batch" \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg" \
  -F "conf_threshold=0.3"

# Annotated detection
curl -X POST "http://localhost:8000/detect/annotated" \
  -F "file=@image.jpg" \
  -F "line_thickness=3" \
  --output result.jpg
```

## Deployment

### Docker Deployment

```bash
# Build image
docker build -t yolov8-api .

# Run container
docker run -p 8000:8000 yolov8-api
```

### Environment Variables

- `MODEL_PATH` - Path to YOLO model file (default: "yolov8n.pt")
- `CONFIG_PATH` - Path to configuration file (optional)
- `HOST` - Server host (default: "0.0.0.0")
- `PORT` - Server port (default: 8000)

## Support

For issues and questions:
- Check the API documentation at `/docs`
- Review the error messages in API responses
- Ensure model files are properly loaded
- Verify image formats are supported

---

*Generated for YOLOv8 Object Detection API v1.0.0*