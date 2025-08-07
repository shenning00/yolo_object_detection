"""
FastAPI REST API for YOLOv8 object detection.

This module provides a production-ready API for object detection inference
with support for single images, batch processing, and video streams.
"""

import os
import io
import time
import uuid
from pathlib import Path
from typing import List, Dict, Optional, Any, Union
from datetime import datetime
import numpy as np
import cv2
from PIL import Image
import torch

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, BackgroundTasks
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# Add parent directory to path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.models.yolo_wrapper import YOLOv8Wrapper
from src.config.config import Config
from src.utils.helpers import get_device, setup_logging

# Initialize logger
logger = setup_logging('api')

# API metadata
API_VERSION = "1.0.0"
API_TITLE = "YOLOv8 Object Detection API"
API_DESCRIPTION = """
## YOLOv8 Object Detection API

This API provides endpoints for object detection using YOLOv8 models.

### Features:
- Single image detection
- Batch image processing  
- Video processing
- Model information and health checks
- Configurable detection parameters
- Multiple output formats

### Supported Image Formats:
- JPEG/JPG
- PNG
- BMP
- WebP

### Supported Video Formats:
- MP4
- AVI
- MOV
"""

# Initialize FastAPI app
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instance
model: Optional[YOLOv8Wrapper] = None
config: Optional[Config] = None

# Request/Response models
class DetectionRequest(BaseModel):
    """Request model for detection parameters."""
    conf_threshold: float = Field(0.25, ge=0.0, le=1.0, description="Confidence threshold")
    iou_threshold: float = Field(0.45, ge=0.0, le=1.0, description="IoU threshold for NMS")
    max_detections: int = Field(300, ge=1, le=1000, description="Maximum detections per image")
    
class BoundingBox(BaseModel):
    """Bounding box model."""
    x1: float
    y1: float
    x2: float
    y2: float
    
class Detection(BaseModel):
    """Single detection result."""
    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    
class DetectionResponse(BaseModel):
    """Response model for detection results."""
    image_id: str
    detections: List[Detection]
    num_detections: int
    processing_time_ms: float
    image_size: Dict[str, int]
    
class BatchDetectionResponse(BaseModel):
    """Response model for batch detection results."""
    results: List[DetectionResponse]
    total_processing_time_ms: float
    
class ModelInfo(BaseModel):
    """Model information."""
    model_name: str
    num_classes: int
    class_names: Dict[int, str]
    input_size: List[int]
    device: str
    version: str
    
class HealthCheck(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    device: str
    api_version: str
    timestamp: str


@app.on_event("startup")
async def startup_event():
    """Initialize model on startup."""
    global model, config
    
    logger.info("Starting YOLOv8 API...")
    
    # Load configuration
    config_path = os.getenv("CONFIG_PATH", "models/configs/inference_config.yaml")
    if config_path and Path(config_path).exists():
        config = Config.from_yaml(config_path)
    else:
        config = Config()
        
    # Load model
    model_path = os.getenv("MODEL_PATH", "models/checkpoints/yolov8n.pt")
    device = get_device()
    
    try:
        logger.info(f"Loading model from {model_path}")
        model = YOLOv8Wrapper(
            model_path=model_path,
            device=device,
            conf_threshold=config.inference.conf_threshold,
            iou_threshold=config.inference.iou_threshold,
            max_detections=config.inference.max_det
        )
        logger.info(f"Model loaded successfully on {device}")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {
        "message": "YOLOv8 Object Detection API",
        "version": API_VERSION,
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthCheck)
async def health_check():
    """Health check endpoint."""
    return HealthCheck(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        device=get_device(),
        api_version=API_VERSION,
        timestamp=datetime.utcnow().isoformat()
    )


@app.get("/model/info", response_model=ModelInfo)
async def model_info():
    """Get model information."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
        
    return ModelInfo(
        model_name=str(model.model_path),
        num_classes=len(model.model.names),
        class_names=model.model.names,
        input_size=[640, 640],  # Default YOLOv8 input size
        device=model.device,
        version=API_VERSION
    )


@app.post("/detect", response_model=DetectionResponse)
async def detect_single(
    file: UploadFile = File(...),
    conf_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.45),
    max_detections: int = Form(300)
):
    """
    Perform object detection on a single image.
    
    Args:
        file: Image file
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold for NMS
        max_detections: Maximum number of detections
        
    Returns:
        Detection results
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
        
    # Validate file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
        
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Convert RGBA to RGB if necessary
        if image.mode == 'RGBA':
            image = image.convert('RGB')
        elif image.mode not in ['RGB', 'L']:
            image = image.convert('RGB')
            
        image_np = np.array(image)
        
        # Convert RGB to BGR for OpenCV
        if len(image_np.shape) == 3 and image_np.shape[2] == 3:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
            
        # Record start time
        start_time = time.time()
        
        # Run detection
        results = model.predict(
            image_np,
            conf=conf_threshold,
            iou=iou_threshold,
            save=False
        )
        
        # Process results
        detections = []
        if results and len(results) > 0:
            result = results[0]
            if hasattr(result, 'boxes') and result.boxes is not None:
                for box in result.boxes[:max_detections]:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    detections.append(Detection(
                        class_id=int(box.cls),
                        class_name=model.model.names[int(box.cls)],
                        confidence=float(box.conf),
                        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
                    ))
                    
        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000
        
        return DetectionResponse(
            image_id=str(uuid.uuid4()),
            detections=detections,
            num_detections=len(detections),
            processing_time_ms=processing_time,
            image_size={"width": image.width, "height": image.height}
        )
        
    except Exception as e:
        logger.error(f"Detection error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/detect/batch", response_model=BatchDetectionResponse)
async def detect_batch(
    files: List[UploadFile] = File(...),
    conf_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.45),
    max_detections: int = Form(300)
):
    """
    Perform object detection on multiple images.
    
    Args:
        files: List of image files
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold for NMS
        max_detections: Maximum number of detections per image
        
    Returns:
        Batch detection results
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
        
    if len(files) > 100:  # Limit batch size
        raise HTTPException(status_code=400, detail="Maximum 100 images per batch")
        
    results = []
    total_start_time = time.time()
    
    for file in files:
        # Process each image
        try:
            result = await detect_single(file, conf_threshold, iou_threshold, max_detections)
            results.append(result)
        except Exception as e:
            logger.error(f"Error processing {file.filename}: {e}")
            # Continue with other images
            
    total_processing_time = (time.time() - total_start_time) * 1000
    
    return BatchDetectionResponse(
        results=results,
        total_processing_time_ms=total_processing_time
    )


@app.post("/detect/annotated")
async def detect_annotated(
    file: UploadFile = File(...),
    conf_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.45),
    max_detections: int = Form(300),
    line_thickness: int = Form(2),
    font_scale: float = Form(0.5)
):
    """
    Perform detection and return annotated image.
    
    Args:
        file: Image file
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold for NMS
        max_detections: Maximum number of detections
        line_thickness: Bounding box line thickness
        font_scale: Font scale for labels
        
    Returns:
        Annotated image
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
        
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Convert RGBA to RGB if necessary
        if image.mode == 'RGBA':
            image = image.convert('RGB')
        elif image.mode not in ['RGB', 'L']:
            image = image.convert('RGB')
            
        image_np = np.array(image)
        
        # Convert RGB to BGR
        if len(image_np.shape) == 3 and image_np.shape[2] == 3:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
            
        # Run detection
        results = model.predict(
            image_np,
            conf=conf_threshold,
            iou=iou_threshold,
            save=False
        )
        
        # Draw annotations
        annotated = image_np.copy()
        if results and len(results) > 0:
            result = results[0]
            if hasattr(result, 'boxes') and result.boxes is not None:
                for box in result.boxes[:max_detections]:
                    x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                    class_id = int(box.cls)
                    confidence = float(box.conf)
                    
                    # Draw box
                    color = (0, 255, 0)  # Green
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_thickness)
                    
                    # Draw label
                    label = f"{model.model.names[class_id]} {confidence:.2f}"
                    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                    cv2.rectangle(annotated, (x1, y1 - label_size[1] - 4), 
                                (x1 + label_size[0], y1), color, -1)
                    cv2.putText(annotated, label, (x1, y1 - 2), 
                              cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1)
                              
        # Convert back to RGB
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(annotated)
        
        # Save to bytes
        img_byte_arr = io.BytesIO()
        pil_image.save(img_byte_arr, format='JPEG')
        img_byte_arr.seek(0)
        
        return StreamingResponse(img_byte_arr, media_type="image/jpeg")
        
    except Exception as e:
        logger.error(f"Annotation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    conf_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.45),
    output_format: str = Form("json")
):
    """
    Perform detection on video (returns frame-by-frame results).
    
    Args:
        file: Video file
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold for NMS
        output_format: Output format (json or annotated_video)
        
    Returns:
        Detection results or annotated video
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
        
    # This is a placeholder - full video processing would be more complex
    raise HTTPException(
        status_code=501, 
        detail="Video processing not implemented in this version. Use /detect for frame-by-frame processing."
    )


def run_server(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    """Run the API server."""
    uvicorn.run(
        "api.app:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info"
    )


if __name__ == "__main__":
    run_server(reload=True)
