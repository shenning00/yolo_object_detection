"""
Pytest configuration and fixtures for API tests.
"""
import pytest
import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch
import tempfile
import numpy as np
from PIL import Image
import io
import json
import torch
from fastapi.testclient import TestClient

# Mock the model loading to avoid actual model dependencies
@pytest.fixture(scope="session", autouse=True)
def mock_model_loading():
    """Mock model loading for all API tests."""
    # Mock multiple potential import paths
    with patch('ultralytics.YOLO') as mock_yolo_class, \
         patch('src.models.yolo_wrapper.YOLOv8Wrapper') as mock_wrapper_class, \
         patch('src.config.config.Config') as mock_config_class, \
         patch('src.utils.helpers.get_device', return_value='cpu'), \
         patch('src.utils.helpers.setup_logging'), \
         patch('pathlib.Path.exists', return_value=True):
        # Create a mock wrapper instance
        mock_wrapper = MagicMock()
        mock_wrapper.model_path = "yolov8n.pt"
        mock_wrapper.device = "cpu"
        mock_wrapper.model.names = {i: f"class_{i}" for i in range(80)}
        
        # Mock prediction results
        mock_results = [MagicMock()]
        mock_results[0].boxes.xyxy = [[100, 100, 200, 200]]
        mock_results[0].boxes.conf = [0.85]
        mock_results[0].boxes.cls = [0]
        mock_results[0].orig_shape = (640, 640)
        
        mock_wrapper.predict.return_value = mock_results
        mock_wrapper.predict_batch.return_value = [mock_results] * 3
        
        # Mock annotated image result
        test_img = Image.new('RGB', (640, 640), color='red')
        img_bytes = io.BytesIO()
        test_img.save(img_bytes, format='JPEG')
        mock_wrapper.predict_and_annotate.return_value = img_bytes.getvalue()
        
        # Configure mock wrapper class to return mock instance
        mock_wrapper_class.return_value = mock_wrapper
        
        # Configure mock config
        mock_config = MagicMock()
        mock_config.inference.conf_threshold = 0.25
        mock_config.inference.iou_threshold = 0.45
        mock_config.inference.max_det = 300
        mock_config_class.return_value = mock_config
        mock_config_class.from_yaml.return_value = mock_config
        
        yield mock_wrapper


@pytest.fixture
def client():
    """Create test client."""
    # Import here to ensure mocking is in place
    import sys
    import os
    from pathlib import Path
    
    # Add project root to path
    project_root = Path(__file__).parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    
    # Mock model path and config path to avoid file not found errors
    os.environ.setdefault('MODEL_PATH', 'yolov8n.pt')
    os.environ.setdefault('CONFIG_PATH', '')
    
    # Import directly using full path
    sys.path.insert(0, str(project_root / 'api'))
    import app
    
    # Replace the global model in the app with our mock
    mock_wrapper = MagicMock()
    mock_wrapper.model_path = "yolov8n.pt"
    mock_wrapper.device = "cpu"
    mock_wrapper.model.names = {i: f"class_{i}" for i in range(80)}
    
    # Mock prediction results with proper structure
    mock_results = [MagicMock()]
    
    # Create mock tensor-like objects that behave like torch tensors
    class MockTensor:
        def __init__(self, data):
            self.data = data
        def tolist(self):
            return self.data
        def __iter__(self):
            return iter([self.data])
        def __getitem__(self, item):
            return self.data
    
    # Create properly structured mock boxes
    mock_box1 = MagicMock()
    mock_box1.xyxy = [MockTensor([100, 100, 200, 200])]
    mock_box1.conf = MockTensor(0.85)
    mock_box1.cls = MockTensor(0)
    
    mock_box2 = MagicMock()
    mock_box2.xyxy = [MockTensor([150, 150, 250, 250])]
    mock_box2.conf = MockTensor(0.72)
    mock_box2.cls = MockTensor(1)
    
    mock_results[0].boxes = [mock_box1, mock_box2]
    mock_results[0].orig_shape = (640, 640)
    
    mock_wrapper.predict.return_value = mock_results
    mock_wrapper.predict_batch.return_value = [mock_results] * 3
    
    # Set the global model in the app module
    app.model = mock_wrapper
    
    return TestClient(app.app)


@pytest.fixture
def sample_image():
    """Create a sample test image."""
    img = Image.new('RGB', (640, 640), color='blue')
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='JPEG')
    img_bytes.seek(0)
    return img_bytes


@pytest.fixture
def sample_images():
    """Create multiple sample test images."""
    images = []
    colors = ['red', 'green', 'blue']
    for color in colors:
        img = Image.new('RGB', (640, 640), color=color)
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='JPEG')
        img_bytes.seek(0)
        images.append(img_bytes)
    return images


@pytest.fixture
def invalid_image():
    """Create an invalid image file."""
    return io.BytesIO(b"This is not an image")


@pytest.fixture
def sample_video():
    """Create a sample video file (mock)."""
    # Create a simple "video" file (just bytes for testing)
    return io.BytesIO(b"fake_video_content_for_testing")


@pytest.fixture
def large_image():
    """Create a large test image."""
    img = Image.new('RGB', (4000, 4000), color='yellow')
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='JPEG')
    img_bytes.seek(0)
    return img_bytes


@pytest.fixture
def corrupted_image():
    """Create a corrupted image file."""
    # Start with valid JPEG header but corrupt the data
    valid_start = b'\xff\xd8\xff\xe0'
    corrupted_data = valid_start + b'corrupted_image_data' * 100
    return io.BytesIO(corrupted_data)