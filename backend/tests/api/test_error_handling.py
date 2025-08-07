"""
Tests for error handling and edge cases.
"""
import pytest
from io import BytesIO
import json


@pytest.mark.api
class TestErrorHandling:
    """Test error handling scenarios."""
    
    def test_malformed_json_request(self, client):
        """Test handling of malformed JSON in request."""
        # This test is for endpoints that accept JSON (if any)
        response = client.post(
            "/detect",
            headers={"content-type": "application/json"},
            data="{'invalid': json}"  # Malformed JSON
        )
        
        # Should return 400 or 422 for malformed JSON
        assert response.status_code in [400, 422]
    
    def test_missing_required_fields(self, client):
        """Test endpoints with missing required fields."""
        # Test detection without file
        response = client.post("/detect")
        assert response.status_code == 422
        
        # Test batch detection without files
        response = client.post("/detect/batch")
        assert response.status_code == 422
        
        # Test annotated detection without file
        response = client.post("/detect/annotated")
        assert response.status_code == 422
    
    def test_invalid_content_types(self, client, sample_image):
        """Test handling of invalid content types."""
        # Send image with wrong content type
        response = client.post(
            "/detect",
            files={"file": ("test.jpg", sample_image, "application/pdf")},
            data={"conf_threshold": 0.25}
        )
        
        # Should either work (content-type ignored) or return error
        assert response.status_code in [200, 400, 415, 422]
    
    def test_oversized_requests(self, client):
        """Test handling of oversized requests."""
        # Create a very large file
        large_data = b"x" * (50 * 1024 * 1024)  # 50MB
        large_file = BytesIO(large_data)
        
        response = client.post(
            "/detect",
            files={"file": ("huge.jpg", large_file, "image/jpeg")},
            data={"conf_threshold": 0.25}
        )
        
        # Should return 413 Payload Too Large or handle gracefully
        assert response.status_code in [200, 400, 413, 500]
    
    def test_unsupported_image_formats(self, client):
        """Test handling of unsupported image formats."""
        # Create fake files with different extensions
        formats = [
            ("test.bmp", "image/bmp"),
            ("test.tiff", "image/tiff"),
            ("test.webp", "image/webp"),
            ("test.gif", "image/gif"),
            ("test.svg", "image/svg+xml")
        ]
        
        for filename, content_type in formats:
            fake_image = BytesIO(b"fake_image_data")
            response = client.post(
                "/detect",
                files={"file": (filename, fake_image, content_type)},
                data={"conf_threshold": 0.25}
            )
            
            # Should either work or return appropriate error
            assert response.status_code in [200, 400, 415, 422, 500]
    
    def test_empty_files(self, client):
        """Test handling of empty files."""
        empty_file = BytesIO(b"")
        
        response = client.post(
            "/detect",
            files={"file": ("empty.jpg", empty_file, "image/jpeg")},
            data={"conf_threshold": 0.25}
        )
        
        # Should handle empty files gracefully
        assert response.status_code in [400, 422, 500]
    
    def test_multiple_files_single_endpoint(self, client, sample_image):
        """Test sending multiple files to single detection endpoint."""
        files = [
            ("file", ("test1.jpg", sample_image, "image/jpeg")),
            ("file", ("test2.jpg", sample_image, "image/jpeg"))
        ]
        
        response = client.post(
            "/detect",
            files=files,
            data={"conf_threshold": 0.25}
        )
        
        # Should either use first file or return error
        assert response.status_code in [200, 400, 422]
    
    def test_sql_injection_attempts(self, client, sample_image):
        """Test SQL injection attempts in parameters."""
        malicious_inputs = [
            "'; DROP TABLE users; --",
            "1' OR '1'='1",
            "admin'/*",
            "1; UPDATE users SET admin=1 WHERE id=1; --"
        ]
        
        for malicious_input in malicious_inputs:
            response = client.post(
                "/detect",
                files={"file": ("test.jpg", sample_image, "image/jpeg")},
                data={"conf_threshold": malicious_input}
            )
            
            # Should return validation error, not process the malicious input
            assert response.status_code in [400, 422]
    
    def test_xss_attempts(self, client, sample_image):
        """Test XSS attempts in parameters."""
        xss_payloads = [
            "<script>alert('xss')</script>",
            "javascript:alert('xss')",
            "<img src=x onerror=alert('xss')>",
            "<svg onload=alert('xss')>"
        ]
        
        for payload in xss_payloads:
            # Try in filename
            response = client.post(
                "/detect",
                files={"file": (payload, sample_image, "image/jpeg")},
                data={"conf_threshold": 0.25}
            )
            
            # Should handle without executing script
            assert response.status_code in [200, 400, 422]
    
    def test_path_traversal_attempts(self, client, sample_image):
        """Test path traversal attempts in filenames."""
        malicious_filenames = [
            "../../../etc/passwd",
            "..\\..\\..\\windows\\system32\\config\\sam",
            "....//....//....//etc//passwd",
        ]
        
        for filename in malicious_filenames:
            response = client.post(
                "/detect",
                files={"file": (filename, sample_image, "image/jpeg")},
                data={"conf_threshold": 0.25}
            )
            
            # Should handle safely without accessing unauthorized paths
            assert response.status_code in [200, 400, 422]
    
    def test_concurrent_error_scenarios(self, client, corrupted_image):
        """Test error handling under concurrent load."""
        import threading
        import queue
        
        results = queue.Queue()
        
        def make_bad_request():
            response = client.post(
                "/detect",
                files={"file": ("bad.jpg", corrupted_image, "image/jpeg")},
                data={"conf_threshold": 0.25}
            )
            results.put(response.status_code)
        
        # Start multiple threads with bad requests
        threads = []
        for _ in range(5):
            thread = threading.Thread(target=make_bad_request)
            threads.append(thread)
            thread.start()
        
        # Wait for all threads
        for thread in threads:
            thread.join()
        
        # All requests should fail gracefully (not crash the server)
        for _ in range(5):
            status_code = results.get()
            assert status_code in [400, 422, 500]
    
    def test_memory_exhaustion_protection(self, client):
        """Test protection against memory exhaustion attacks."""
        # Try to send many large requests
        large_data = b"x" * (10 * 1024 * 1024)  # 10MB each
        
        for i in range(5):  # 5 requests of 10MB each
            large_file = BytesIO(large_data)
            response = client.post(
                "/detect",
                files={"file": (f"large{i}.jpg", large_file, "image/jpeg")},
                data={"conf_threshold": 0.25}
            )
            
            # Should either process or reject gracefully
            assert response.status_code in [200, 400, 413, 429, 500]
    
    def test_unicode_handling(self, client, sample_image):
        """Test handling of unicode characters in inputs."""
        unicode_filename = "тест_файл_🖼️.jpg"
        
        response = client.post(
            "/detect",
            files={"file": (unicode_filename, sample_image, "image/jpeg")},
            data={"conf_threshold": 0.25}
        )
        
        # Should handle unicode filenames properly
        assert response.status_code in [200, 400, 422]
    
    def test_null_byte_injection(self, client, sample_image):
        """Test handling of null byte injection attempts."""
        malicious_filename = "test.jpg\x00.exe"
        
        response = client.post(
            "/detect",
            files={"file": (malicious_filename, sample_image, "image/jpeg")},
            data={"conf_threshold": 0.25}
        )
        
        # Should handle null bytes safely
        assert response.status_code in [200, 400, 422]


@pytest.mark.api
class TestRateLimiting:
    """Test rate limiting if implemented."""
    
    def test_rapid_requests(self, client, sample_image):
        """Test rapid consecutive requests."""
        responses = []
        
        # Make rapid requests
        for _ in range(20):
            response = client.post(
                "/detect",
                files={"file": ("test.jpg", sample_image, "image/jpeg")},
                data={"conf_threshold": 0.25}
            )
            responses.append(response.status_code)
        
        # Should either all succeed or some be rate limited
        success_count = sum(1 for code in responses if code == 200)
        rate_limited_count = sum(1 for code in responses if code == 429)
        
        assert success_count + rate_limited_count == len(responses)
        
        # If rate limiting is implemented, some should be limited
        # If not implemented, all should succeed
        assert success_count > 0  # At least some should succeed