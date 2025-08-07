"""
Tests for performance and load testing.
"""
import pytest
import time
import threading
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import statistics


@pytest.mark.api
@pytest.mark.performance
class TestPerformance:
    """Test API performance characteristics."""
    
    def test_single_detection_performance(self, client, sample_image):
        """Test performance of single detection."""
        # Warm up
        client.post(
            "/detect",
            files={"file": ("warmup.jpg", sample_image, "image/jpeg")},
            data={"conf_threshold": 0.25}
        )
        
        # Measure performance
        times = []
        for _ in range(5):
            start_time = time.time()
            response = client.post(
                "/detect",
                files={"file": ("test.jpg", sample_image, "image/jpeg")},
                data={"conf_threshold": 0.25}
            )
            end_time = time.time()
            
            assert response.status_code == 200
            times.append((end_time - start_time) * 1000)  # Convert to ms
        
        # Performance assertions
        avg_time = statistics.mean(times)
        max_time = max(times)
        min_time = min(times)
        
        print(f"Single detection performance:")
        print(f"  Average: {avg_time:.2f}ms")
        print(f"  Min: {min_time:.2f}ms")
        print(f"  Max: {max_time:.2f}ms")
        
        # Reasonable performance expectations
        assert avg_time < 5000, f"Average detection time {avg_time:.2f}ms is too slow"
        assert max_time < 10000, f"Max detection time {max_time:.2f}ms is too slow"
    
    def test_batch_detection_performance(self, client, sample_images):
        """Test performance of batch detection."""
        files = [
            ("files", ("test1.jpg", sample_images[0], "image/jpeg")),
            ("files", ("test2.jpg", sample_images[1], "image/jpeg")),
            ("files", ("test3.jpg", sample_images[2], "image/jpeg"))
        ]
        
        # Measure batch performance
        start_time = time.time()
        response = client.post(
            "/detect/batch",
            files=files,
            data={"conf_threshold": 0.25}
        )
        end_time = time.time()
        
        assert response.status_code == 200
        batch_time = (end_time - start_time) * 1000
        
        data = response.json()
        num_images = len(data["results"])
        avg_per_image = batch_time / num_images
        
        print(f"Batch detection performance:")
        print(f"  Total time: {batch_time:.2f}ms")
        print(f"  Images: {num_images}")
        print(f"  Avg per image: {avg_per_image:.2f}ms")
        
        # Batch should be reasonably efficient
        assert batch_time < 15000, f"Batch time {batch_time:.2f}ms is too slow"
        assert avg_per_image < 10000, f"Avg per image {avg_per_image:.2f}ms is too slow"
    
    def test_memory_usage_stability(self, client, sample_image):
        """Test that memory usage remains stable over multiple requests."""
        # This is a basic test - more sophisticated memory monitoring would be better
        times = []
        
        for i in range(20):
            start_time = time.time()
            response = client.post(
                "/detect",
                files={"file": (f"test{i}.jpg", sample_image, "image/jpeg")},
                data={"conf_threshold": 0.25}
            )
            end_time = time.time()
            
            assert response.status_code == 200
            times.append((end_time - start_time) * 1000)
        
        # Check that performance doesn't degrade significantly
        first_half = statistics.mean(times[:10])
        second_half = statistics.mean(times[10:])
        
        print(f"Memory stability test:")
        print(f"  First 10 requests avg: {first_half:.2f}ms")
        print(f"  Last 10 requests avg: {second_half:.2f}ms")
        print(f"  Degradation: {((second_half - first_half) / first_half * 100):.1f}%")
        
        # Performance shouldn't degrade more than 50%
        degradation = (second_half - first_half) / first_half
        assert degradation < 0.5, f"Performance degraded by {degradation:.1%}"
    
    def test_response_size_efficiency(self, client, sample_image):
        """Test that response sizes are reasonable."""
        response = client.post(
            "/detect",
            files={"file": ("test.jpg", sample_image, "image/jpeg")},
            data={"conf_threshold": 0.25}
        )
        
        assert response.status_code == 200
        response_size = len(response.content)
        
        print(f"Response size: {response_size} bytes ({response_size/1024:.2f} KB)")
        
        # Response should be reasonably sized
        assert response_size < 100 * 1024, f"Response size {response_size} bytes is too large"
    
    def test_annotated_image_performance(self, client, sample_image):
        """Test performance of annotated image generation."""
        start_time = time.time()
        response = client.post(
            "/detect/annotated",
            files={"file": ("test.jpg", sample_image, "image/jpeg")},
            data={"conf_threshold": 0.25}
        )
        end_time = time.time()
        
        assert response.status_code == 200
        annotation_time = (end_time - start_time) * 1000
        
        print(f"Annotated detection time: {annotation_time:.2f}ms")
        
        # Should be faster than 10 seconds
        assert annotation_time < 10000, f"Annotation time {annotation_time:.2f}ms is too slow"


@pytest.mark.api
@pytest.mark.load
@pytest.mark.slow
class TestLoadTesting:
    """Test API under load conditions."""
    
    def test_concurrent_requests(self, client, sample_image):
        """Test handling of concurrent requests."""
        num_threads = 5
        requests_per_thread = 3
        results = queue.Queue()
        
        def make_requests():
            thread_results = []
            for i in range(requests_per_thread):
                try:
                    start_time = time.time()
                    response = client.post(
                        "/detect",
                        files={"file": (f"test{i}.jpg", sample_image, "image/jpeg")},
                        data={"conf_threshold": 0.25}
                    )
                    end_time = time.time()
                    
                    thread_results.append({
                        "status_code": response.status_code,
                        "time": (end_time - start_time) * 1000,
                        "success": response.status_code == 200
                    })
                except Exception as e:
                    thread_results.append({
                        "status_code": 500,
                        "time": 0,
                        "success": False,
                        "error": str(e)
                    })
            
            results.put(thread_results)
        
        # Start threads
        threads = []
        for _ in range(num_threads):
            thread = threading.Thread(target=make_requests)
            threads.append(thread)
            thread.start()
        
        # Wait for completion
        for thread in threads:
            thread.join()
        
        # Collect results
        all_results = []
        while not results.empty():
            thread_results = results.get()
            all_results.extend(thread_results)
        
        # Analyze results
        total_requests = len(all_results)
        successful_requests = sum(1 for r in all_results if r["success"])
        failed_requests = total_requests - successful_requests
        avg_time = statistics.mean([r["time"] for r in all_results if r["success"]])
        
        print(f"Concurrent load test results:")
        print(f"  Total requests: {total_requests}")
        print(f"  Successful: {successful_requests}")
        print(f"  Failed: {failed_requests}")
        print(f"  Success rate: {(successful_requests/total_requests)*100:.1f}%")
        print(f"  Average time: {avg_time:.2f}ms")
        
        # Most requests should succeed
        success_rate = successful_requests / total_requests
        assert success_rate >= 0.8, f"Success rate {success_rate:.1%} is too low"
        
        # Average time shouldn't be too bad under load
        assert avg_time < 15000, f"Average time under load {avg_time:.2f}ms is too slow"
    
    def test_sustained_load(self, client, sample_image):
        """Test sustained load over time."""
        duration_seconds = 10
        request_interval = 0.5  # 2 requests per second
        
        start_time = time.time()
        end_time = start_time + duration_seconds
        results = []
        
        request_count = 0
        while time.time() < end_time:
            try:
                req_start = time.time()
                response = client.post(
                    "/detect",
                    files={"file": (f"sustained{request_count}.jpg", sample_image, "image/jpeg")},
                    data={"conf_threshold": 0.25}
                )
                req_end = time.time()
                
                results.append({
                    "status_code": response.status_code,
                    "time": (req_end - req_start) * 1000,
                    "timestamp": req_end - start_time
                })
                
                request_count += 1
                
                # Wait for next request
                time.sleep(max(0, request_interval - (req_end - req_start)))
                
            except Exception as e:
                results.append({
                    "status_code": 500,
                    "time": 0,
                    "timestamp": time.time() - start_time,
                    "error": str(e)
                })
        
        # Analyze sustained load results
        successful = sum(1 for r in results if r.get("status_code") == 200)
        total = len(results)
        success_rate = successful / total if total > 0 else 0
        
        if successful > 0:
            avg_time = statistics.mean([r["time"] for r in results if r.get("status_code") == 200])
        else:
            avg_time = 0
        
        print(f"Sustained load test results ({duration_seconds}s):")
        print(f"  Total requests: {total}")
        print(f"  Successful: {successful}")
        print(f"  Success rate: {success_rate:.1%}")
        print(f"  Average time: {avg_time:.2f}ms")
        print(f"  Requests per second: {total/duration_seconds:.1f}")
        
        # Should handle sustained load reasonably well
        assert success_rate >= 0.7, f"Sustained load success rate {success_rate:.1%} is too low"
        assert total >= duration_seconds, f"Should process at least 1 request per second"
    
    def test_batch_size_scaling(self, client, sample_images):
        """Test performance scaling with different batch sizes."""
        batch_sizes = [1, 3, 5, 10]
        results = {}
        
        for batch_size in batch_sizes:
            # Create batch
            files = []
            for i in range(min(batch_size, len(sample_images))):
                files.append(("files", (f"batch{i}.jpg", sample_images[i % len(sample_images)], "image/jpeg")))
            
            # If we need more images than samples, repeat
            while len(files) < batch_size:
                idx = len(files) % len(sample_images)
                files.append(("files", (f"batch{len(files)}.jpg", sample_images[idx], "image/jpeg")))
            
            # Measure batch performance
            start_time = time.time()
            response = client.post(
                "/detect/batch",
                files=files,
                data={"conf_threshold": 0.25}
            )
            end_time = time.time()
            
            if response.status_code == 200:
                batch_time = (end_time - start_time) * 1000
                per_image_time = batch_time / batch_size
                
                results[batch_size] = {
                    "total_time": batch_time,
                    "per_image_time": per_image_time,
                    "success": True
                }
            else:
                results[batch_size] = {
                    "total_time": 0,
                    "per_image_time": 0,
                    "success": False,
                    "status_code": response.status_code
                }
        
        print("Batch size scaling results:")
        for size, result in results.items():
            if result["success"]:
                print(f"  Batch size {size}: {result['total_time']:.2f}ms total, {result['per_image_time']:.2f}ms per image")
            else:
                print(f"  Batch size {size}: Failed (status {result.get('status_code', 'unknown')})")
        
        # At least small batches should work
        assert results[1]["success"], "Single image batch should work"
        if len(results) > 1:
            assert any(r["success"] for r in results.values()), "Some batch sizes should work"
    
    def test_error_rate_under_load(self, client, sample_image, corrupted_image):
        """Test error rate when mixing good and bad requests under load."""
        num_requests = 20
        error_rate = 0.3  # 30% bad requests
        
        results = []
        
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = []
            
            for i in range(num_requests):
                # Mix good and bad requests
                if i % int(1/error_rate) == 0:
                    # Bad request
                    future = executor.submit(
                        self._make_request,
                        client,
                        f"bad{i}.jpg",
                        corrupted_image,
                        {"conf_threshold": 0.25}
                    )
                else:
                    # Good request
                    future = executor.submit(
                        self._make_request,
                        client,
                        f"good{i}.jpg",
                        sample_image,
                        {"conf_threshold": 0.25}
                    )
                
                futures.append((future, "bad" if i % int(1/error_rate) == 0 else "good"))
            
            # Collect results
            for future, request_type in futures:
                try:
                    result = future.result(timeout=30)
                    result["expected_type"] = request_type
                    results.append(result)
                except Exception as e:
                    results.append({
                        "status_code": 500,
                        "time": 0,
                        "expected_type": request_type,
                        "error": str(e)
                    })
        
        # Analyze mixed load results
        good_requests = [r for r in results if r["expected_type"] == "good"]
        bad_requests = [r for r in results if r["expected_type"] == "bad"]
        
        good_success_rate = sum(1 for r in good_requests if r["status_code"] == 200) / len(good_requests)
        bad_handled_rate = sum(1 for r in bad_requests if r["status_code"] in [400, 422, 500]) / len(bad_requests)
        
        print(f"Mixed load test results:")
        print(f"  Good requests success rate: {good_success_rate:.1%}")
        print(f"  Bad requests handled rate: {bad_handled_rate:.1%}")
        
        # Good requests should mostly succeed even with bad requests in the mix
        assert good_success_rate >= 0.7, f"Good request success rate {good_success_rate:.1%} too low under mixed load"
        
        # Bad requests should be handled properly (not crash the server)
        assert bad_handled_rate >= 0.8, f"Bad request handling rate {bad_handled_rate:.1%} too low"
    
    def _make_request(self, client, filename, image_data, params):
        """Helper method to make a single request."""
        start_time = time.time()
        try:
            response = client.post(
                "/detect",
                files={"file": (filename, image_data, "image/jpeg")},
                data=params
            )
            end_time = time.time()
            
            return {
                "status_code": response.status_code,
                "time": (end_time - start_time) * 1000,
                "success": response.status_code == 200
            }
        except Exception as e:
            return {
                "status_code": 500,
                "time": 0,
                "success": False,
                "error": str(e)
            }