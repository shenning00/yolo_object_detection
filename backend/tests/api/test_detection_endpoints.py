"""
Tests for detection endpoints (single, batch, annotated).
"""
import pytest
import json
from io import BytesIO


@pytest.mark.api
class TestDetectionEndpoints:
    """Test detection-related endpoints."""
    
    def test_single_detection_success(self, client, sample_image):
        """Test successful single image detection."""
        response = client.post(
            "/detect",
            files={"file": ("test.jpg", sample_image, "image/jpeg")},
            data={
                "conf_threshold": 0.25,
                "iou_threshold": 0.45,
                "max_detections": 300
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        
        # Validate response structure
        required_fields = ["num_detections", "processing_time_ms", "image_size", "detections"]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"
        
        # Validate field types and values
        assert isinstance(data["num_detections"], int)
        assert data["num_detections"] >= 0
        assert isinstance(data["processing_time_ms"], (int, float))
        assert data["processing_time_ms"] > 0
        assert isinstance(data["image_size"], list)
        assert len(data["image_size"]) == 2
        assert isinstance(data["detections"], list)
        assert len(data["detections"]) == data["num_detections"]
        
        # Validate detection structure if any detections
        if data["detections"]:
            detection = data["detections"][0]
            detection_fields = ["bbox", "confidence", "class_id", "class_name"]
            for field in detection_fields:
                assert field in detection, f"Missing detection field: {field}"
            
            assert isinstance(detection["bbox"], list)
            assert len(detection["bbox"]) == 4
            assert all(isinstance(x, (int, float)) for x in detection["bbox"])
            assert isinstance(detection["confidence"], (int, float))
            assert 0 <= detection["confidence"] <= 1
            assert isinstance(detection["class_id"], int)
            assert detection["class_id"] >= 0
            assert isinstance(detection["class_name"], str)
    
    def test_single_detection_custom_thresholds(self, client, sample_image):
        """Test single detection with custom thresholds."""
        response = client.post(
            "/detect",
            files={"file": ("test.jpg", sample_image, "image/jpeg")},
            data={
                "conf_threshold": 0.5,
                "iou_threshold": 0.3,
                "max_detections": 100
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "detections" in data
    
    def test_single_detection_no_file(self, client):
        """Test single detection without file."""
        response = client.post("/detect", data={"conf_threshold": 0.25})
        
        assert response.status_code == 422  # Unprocessable Entity
    
    def test_single_detection_invalid_thresholds(self, client, sample_image):
        """Test single detection with invalid threshold values."""
        # Test negative confidence threshold
        response = client.post(
            "/detect",
            files={"file": ("test.jpg", sample_image, "image/jpeg")},
            data={"conf_threshold": -0.1}
        )
        assert response.status_code in [400, 422]
        
        # Test confidence threshold > 1
        response = client.post(
            "/detect",
            files={"file": ("test.jpg", sample_image, "image/jpeg")},
            data={"conf_threshold": 1.5}
        )
        assert response.status_code in [400, 422]
        
        # Test negative IoU threshold
        response = client.post(
            "/detect",
            files={"file": ("test.jpg", sample_image, "image/jpeg")},
            data={"iou_threshold": -0.1}
        )
        assert response.status_code in [400, 422]
        
        # Test IoU threshold > 1
        response = client.post(
            "/detect",
            files={"file": ("test.jpg", sample_image, "image/jpeg")},
            data={"iou_threshold": 1.5}
        )
        assert response.status_code in [400, 422]
    
    def test_batch_detection_success(self, client, sample_images):
        """Test successful batch detection."""
        files = [
            ("files", ("test1.jpg", sample_images[0], "image/jpeg")),
            ("files", ("test2.jpg", sample_images[1], "image/jpeg")),
            ("files", ("test3.jpg", sample_images[2], "image/jpeg"))
        ]
        
        response = client.post(
            "/detect/batch",
            files=files,
            data={
                "conf_threshold": 0.25,
                "iou_threshold": 0.45,
                "max_detections": 300
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        
        # Validate response structure
        required_fields = ["results", "total_processing_time_ms"]
        for field in required_fields:
            assert field in data
        
        assert isinstance(data["results"], list)
        assert len(data["results"]) == 3
        assert isinstance(data["total_processing_time_ms"], (int, float))
        assert data["total_processing_time_ms"] > 0
        
        # Validate each result
        for result in data["results"]:
            result_fields = ["num_detections", "processing_time_ms", "image_size", "detections"]
            for field in result_fields:
                assert field in result
    
    def test_batch_detection_empty(self, client):
        """Test batch detection with no files."""
        response = client.post("/detect/batch", data={"conf_threshold": 0.25})
        
        assert response.status_code == 422  # Unprocessable Entity
    
    def test_batch_detection_too_many_files(self, client, sample_images):
        """Test batch detection with too many files."""
        # Create more than 100 files (mocked)
        files = []
        for i in range(101):
            files.append(("files", (f"test{i}.jpg", sample_images[0], "image/jpeg")))
        
        response = client.post(
            "/detect/batch",
            files=files,
            data={"conf_threshold": 0.25}
        )
        
        assert response.status_code == 400
        assert "Maximum 100 images" in response.json()["detail"]
    
    def test_annotated_detection_success(self, client, sample_image):
        """Test successful annotated detection."""
        response = client.post(
            "/detect/annotated",
            files={"file": ("test.jpg", sample_image, "image/jpeg")},
            data={
                "conf_threshold": 0.25,
                "iou_threshold": 0.45,
                "line_thickness": 2,
                "font_scale": 0.5
            }
        )
        
        assert response.status_code == 200
        
        # Should return image data
        assert response.headers["content-type"] == "image/jpeg"
        assert len(response.content) > 0
        
        # Content should be valid JPEG (starts with JPEG header)
        assert response.content.startswith(b'\xff\xd8\xff')
    
    def test_annotated_detection_custom_params(self, client, sample_image):
        """Test annotated detection with custom visualization parameters."""
        response = client.post(
            "/detect/annotated",
            files={"file": ("test.jpg", sample_image, "image/jpeg")},
            data={
                "conf_threshold": 0.3,
                "iou_threshold": 0.5,
                "line_thickness": 5,
                "font_scale": 1.0
            }
        )
        
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
    
    def test_annotated_detection_no_file(self, client):
        """Test annotated detection without file."""
        response = client.post("/detect/annotated", data={"conf_threshold": 0.25})
        
        assert response.status_code == 422
    
    def test_detection_invalid_file_type(self, client):
        """Test detection with invalid file type."""
        text_file = BytesIO(b"This is a text file, not an image")
        
        response = client.post(
            "/detect",
            files={"file": ("test.txt", text_file, "text/plain")},
            data={"conf_threshold": 0.25}
        )
        
        # Should handle gracefully - either 400 or 500 depending on implementation
        assert response.status_code in [400, 422, 500]
    
    def test_detection_corrupted_image(self, client, corrupted_image):
        """Test detection with corrupted image."""
        response = client.post(
            "/detect",
            files={"file": ("corrupted.jpg", corrupted_image, "image/jpeg")},
            data={"conf_threshold": 0.25}
        )
        
        # Should handle gracefully
        assert response.status_code in [400, 422, 500]
    
    def test_detection_large_image(self, client, large_image):
        """Test detection with large image."""
        response = client.post(
            "/detect",
            files={"file": ("large.jpg", large_image, "image/jpeg")},
            data={"conf_threshold": 0.25}
        )
        
        # Should either succeed or return appropriate error
        assert response.status_code in [200, 400, 413, 500]
        
        if response.status_code == 200:
            data = response.json()
            assert "detections" in data
    
    def test_detection_edge_case_parameters(self, client, sample_image):
        """Test detection with edge case parameters."""
        # Zero confidence threshold
        response = client.post(
            "/detect",
            files={"file": ("test.jpg", sample_image, "image/jpeg")},
            data={"conf_threshold": 0.0}
        )
        assert response.status_code in [200, 400, 422]
        
        # Maximum confidence threshold
        response = client.post(
            "/detect",
            files={"file": ("test.jpg", sample_image, "image/jpeg")},
            data={"conf_threshold": 1.0}
        )
        assert response.status_code in [200, 400, 422]
        
        # Zero max detections
        response = client.post(
            "/detect",
            files={"file": ("test.jpg", sample_image, "image/jpeg")},
            data={"max_detections": 0}
        )
        assert response.status_code in [200, 400, 422]
    
    def test_concurrent_detection_requests(self, client, sample_image):
        """Test handling of concurrent detection requests."""
        import threading
        import queue
        
        results = queue.Queue()
        
        def make_request():
            response = client.post(
                "/detect",
                files={"file": ("test.jpg", sample_image, "image/jpeg")},
                data={"conf_threshold": 0.25}
            )
            results.put(response.status_code)
        
        # Start multiple threads
        threads = []
        for _ in range(5):
            thread = threading.Thread(target=make_request)
            threads.append(thread)
            thread.start()
        
        # Wait for all threads
        for thread in threads:
            thread.join()
        
        # All requests should succeed
        for _ in range(5):
            status_code = results.get()
            assert status_code == 200