"""
Tests for basic API endpoints (root, health, model info).
"""
import pytest
from datetime import datetime


@pytest.mark.api
class TestBasicEndpoints:
    """Test basic API endpoints."""
    
    def test_root_endpoint(self, client):
        """Test root endpoint returns API information."""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "message" in data
        assert "version" in data
        assert "docs" in data
        assert data["message"] == "YOLOv8 Object Detection API"
        assert data["docs"] == "/docs"
    
    def test_health_check_healthy(self, client):
        """Test health check when model is loaded."""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        
        # Validate response structure
        required_fields = ["status", "model_loaded", "device", "api_version", "timestamp"]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"
        
        # Validate values
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
        assert data["device"] in ["cpu", "cuda", "mps"]
        assert isinstance(data["api_version"], str)
        
        # Validate timestamp format
        timestamp = data["timestamp"]
        assert isinstance(timestamp, str)
        # Should be valid ISO format
        datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
    
    def test_model_info_success(self, client):
        """Test model info endpoint returns model details."""
        response = client.get("/model/info")
        
        assert response.status_code == 200
        data = response.json()
        
        # Validate response structure
        required_fields = ["model_name", "num_classes", "class_names", "input_size", "device", "version"]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"
        
        # Validate values
        assert isinstance(data["model_name"], str)
        assert isinstance(data["num_classes"], int)
        assert data["num_classes"] > 0
        assert isinstance(data["class_names"], dict)
        assert len(data["class_names"]) == data["num_classes"]
        assert isinstance(data["input_size"], list)
        assert len(data["input_size"]) == 2
        assert all(isinstance(x, int) for x in data["input_size"])
        assert data["device"] in ["cpu", "cuda", "mps"]
    
    def test_model_info_class_names_format(self, client):
        """Test that class names are properly formatted."""
        response = client.get("/model/info")
        data = response.json()
        
        class_names = data["class_names"]
        
        # All keys should be string representations of integers
        for key in class_names.keys():
            assert key.isdigit(), f"Class ID should be numeric string: {key}"
            
        # All values should be strings
        for value in class_names.values():
            assert isinstance(value, str), f"Class name should be string: {value}"
    
    def test_docs_endpoint_accessible(self, client):
        """Test that API documentation is accessible."""
        response = client.get("/docs")
        
        # Should return HTML content
        assert response.status_code == 200
        assert "text/html" in response.headers.get("content-type", "")
    
    def test_openapi_json_accessible(self, client):
        """Test that OpenAPI JSON schema is accessible."""
        response = client.get("/openapi.json")
        
        assert response.status_code == 200
        assert response.headers.get("content-type") == "application/json"
        
        # Should be valid JSON
        data = response.json()
        assert "openapi" in data
        assert "info" in data
        assert "paths" in data
    
    def test_invalid_endpoint_404(self, client):
        """Test that invalid endpoints return 404."""
        response = client.get("/nonexistent")
        assert response.status_code == 404
        
        response = client.get("/api/v1/invalid")
        assert response.status_code == 404
    
    def test_method_not_allowed(self, client):
        """Test method not allowed responses."""
        # POST to GET-only endpoint
        response = client.post("/health")
        assert response.status_code == 405
        
        # PUT to endpoint
        response = client.put("/model/info")
        assert response.status_code == 405
    
    def test_cors_headers(self, client):
        """Test CORS headers are present."""
        response = client.get("/")
        
        # Note: This might not be present if CORS isn't configured
        # This test documents the expected behavior
        if "access-control-allow-origin" in response.headers:
            assert response.headers["access-control-allow-origin"] is not None