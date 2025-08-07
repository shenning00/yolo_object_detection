"""
Pytest configuration and fixtures for YOLOv8 project tests.
"""
import pytest
import torch
import numpy as np
import cv2
import tempfile
import shutil
from pathlib import Path
import yaml
import json
from typing import Dict, List, Tuple, Optional
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


# Common test constants
TEST_IMAGE_SIZE = (640, 640)
TEST_BATCH_SIZE = 4
TEST_NUM_CLASSES = 5
TEST_CLASS_NAMES = ['person', 'car', 'bicycle', 'dog', 'cat']
TEST_CONFIDENCE = 0.25
TEST_IOU_THRESHOLD = 0.45


@pytest.fixture(scope='session')
def device():
    """Get available device for testing."""
    return 'cuda' if torch.cuda.is_available() else 'cpu'


@pytest.fixture(scope='function')
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def sample_image():
    """Create a sample test image."""
    # Create a random RGB image
    image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    
    # Add some rectangles to simulate objects
    cv2.rectangle(image, (100, 100), (200, 200), (255, 0, 0), 2)
    cv2.rectangle(image, (300, 300), (400, 400), (0, 255, 0), 2)
    
    return image


@pytest.fixture
def sample_batch_images():
    """Create a batch of sample images."""
    batch = []
    for i in range(TEST_BATCH_SIZE):
        image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        cv2.rectangle(image, (50*i, 50*i), (100+50*i, 100+50*i), (255, 0, 0), 2)
        batch.append(image)
    return batch


@pytest.fixture
def sample_labels():
    """Create sample YOLO format labels."""
    labels = [
        [0, 0.5, 0.5, 0.3, 0.3],  # class_id, x_center, y_center, width, height
        [1, 0.7, 0.7, 0.2, 0.2],
        [2, 0.3, 0.3, 0.15, 0.15],
    ]
    return np.array(labels)


@pytest.fixture
def sample_detection_results():
    """Create sample detection results."""
    return {
        'boxes': np.array([
            [100, 100, 200, 200],  # xyxy format
            [300, 300, 400, 400],
            [150, 150, 250, 250]
        ], dtype=np.float32),
        'scores': np.array([0.95, 0.87, 0.72], dtype=np.float32),
        'classes': np.array([0, 1, 2], dtype=np.int32)
    }


@pytest.fixture
def sample_dataset_structure(temp_dir):
    """Create a sample dataset directory structure."""
    # Create directories
    for split in ['train', 'val', 'test']:
        (temp_dir / split / 'images').mkdir(parents=True)
        (temp_dir / split / 'labels').mkdir(parents=True)
    
    # Create sample images and labels
    for split in ['train', 'val', 'test']:
        num_samples = {'train': 10, 'val': 3, 'test': 2}[split]
        
        for i in range(num_samples):
            # Create image
            img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            img_path = temp_dir / split / 'images' / f'image_{i:04d}.jpg'
            cv2.imwrite(str(img_path), img)
            
            # Create label
            num_objects = np.random.randint(1, 5)
            labels = []
            for _ in range(num_objects):
                class_id = np.random.randint(0, TEST_NUM_CLASSES)
                x_center = np.random.uniform(0.2, 0.8)
                y_center = np.random.uniform(0.2, 0.8)
                width = np.random.uniform(0.1, 0.3)
                height = np.random.uniform(0.1, 0.3)
                labels.append(f"{class_id} {x_center} {y_center} {width} {height}")
            
            label_path = temp_dir / split / 'labels' / f'image_{i:04d}.txt'
            with open(label_path, 'w') as f:
                f.write('\n'.join(labels))
    
    # Create data.yaml
    data_yaml = {
        'path': str(temp_dir),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': TEST_NUM_CLASSES,
        'names': TEST_CLASS_NAMES
    }
    
    with open(temp_dir / 'data.yaml', 'w') as f:
        yaml.dump(data_yaml, f)
    
    return temp_dir


@pytest.fixture
def sample_config_dict():
    """Create a sample configuration dictionary."""
    return {
        'model_path': 'yolov8n.pt',
        'data_yaml': 'data/data.yaml',
        'epochs': 10,
        'batch_size': 16,
        'image_size': 640,
        'device': 'cuda',
        'learning_rate': 0.01,
        'conf_threshold': 0.25,
        'iou_threshold': 0.45,
        'output_dir': 'outputs',
        'experiment_name': 'test_exp',
        'seed': 42,
        'workers': 4,
        'verbose': True
    }


@pytest.fixture
def sample_model_path(temp_dir):
    """Create a dummy model file for testing."""
    model_path = temp_dir / 'test_model.pt'
    # Create a minimal state dict
    state_dict = {
        'model': {'conv1.weight': torch.randn(64, 3, 7, 7)},
        'epoch': 10,
        'best_fitness': 0.95
    }
    torch.save(state_dict, model_path)
    return model_path


@pytest.fixture
def mock_yolo_results():
    """Create mock YOLO results for testing."""
    class MockBoxes:
        def __init__(self):
            self.xyxy = torch.tensor([
                [100, 100, 200, 200],
                [300, 300, 400, 400]
            ])
            self.conf = torch.tensor([0.95, 0.87])
            self.cls = torch.tensor([0, 1])
            self.xywh = torch.tensor([
                [150, 150, 100, 100],
                [350, 350, 100, 100]
            ])
        
        def cpu(self):
            return self
        
        def numpy(self):
            return self
    
    class MockResult:
        def __init__(self):
            self.boxes = MockBoxes()
            self.names = {0: 'person', 1: 'car'}
            self.orig_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            self.path = 'test_image.jpg'
        
        def plot(self):
            return self.orig_img.copy()
    
    return [MockResult()]


@pytest.fixture
def performance_metrics():
    """Create sample performance metrics."""
    return {
        'precision': 0.85,
        'recall': 0.78,
        'mAP50': 0.82,
        'mAP50-95': 0.65,
        'f1_score': 0.81,
        'inference_time': 15.2,
        'fps': 65.8
    }


# Pytest hooks for custom behavior
def pytest_configure(config):
    """Configure pytest with custom settings."""
    config.addinivalue_line(
        "markers", "requires_gpu: mark test as requiring GPU"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers."""
    for item in items:
        # Add GPU marker
        if 'gpu' in item.nodeid:
            item.add_marker(pytest.mark.gpu)
        
        # Add slow marker for integration tests
        if 'integration' in item.nodeid:
            item.add_marker(pytest.mark.slow)


# Utility functions for tests
def create_test_video(path: Path, num_frames: int = 30, fps: int = 30, size: Tuple[int, int] = (640, 480)):
    """Create a test video file."""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(path), fourcc, fps, size)
    
    for i in range(num_frames):
        frame = np.random.randint(0, 255, (*size[::-1], 3), dtype=np.uint8)
        cv2.putText(frame, f'Frame {i}', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        out.write(frame)
    
    out.release()
    return path


def assert_valid_detection_output(results: Dict):
    """Assert that detection output has valid structure."""
    assert 'boxes' in results
    assert 'scores' in results
    assert 'classes' in results
    
    assert isinstance(results['boxes'], (np.ndarray, torch.Tensor))
    assert isinstance(results['scores'], (np.ndarray, torch.Tensor))
    assert isinstance(results['classes'], (np.ndarray, torch.Tensor))
    
    # Check shapes
    num_detections = len(results['boxes'])
    assert results['boxes'].shape == (num_detections, 4)
    assert results['scores'].shape == (num_detections,)
    assert results['classes'].shape == (num_detections,)
    
    # Check value ranges
    if isinstance(results['scores'], np.ndarray):
        assert np.all(results['scores'] >= 0) and np.all(results['scores'] <= 1)
        assert np.all(results['classes'] >= 0)