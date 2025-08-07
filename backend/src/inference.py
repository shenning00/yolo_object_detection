#!/usr/bin/env python3
"""
YOLOv8 Inference Pipeline

This module provides comprehensive inference capabilities for YOLOv8 models including:
- Single image inference
- Batch inference
- Video inference
- Stream inference (webcam/RTSP)
- Results saving and visualization
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple, Any
import logging

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.engine.results import Results

from src.config.config import Config, InferenceConfig
# from src.utils.visualization import Visualizer  # Removed
from src.utils.helpers import setup_logging, get_device


class YOLOInference:
    """YOLOv8 inference wrapper with optimizations and multiple input support."""
    
    def __init__(
        self,
        model_path: str,
        config: Optional[InferenceConfig] = None,
        device: Optional[str] = None,
        verbose: bool = True
    ):
        """
        Initialize YOLOv8 inference engine.
        
        Args:
            model_path: Path to trained model weights
            config: Inference configuration
            device: Device to run inference on (cuda/cpu)
            verbose: Enable verbose logging
        """
        self.logger = setup_logging("inference")
        self.verbose = verbose
        
        # Load model
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Set device
        self.device = device or get_device()
        self.logger.info(f"Using device: {self.device}")
        
        # Load configuration
        self.config = config or InferenceConfig()
        
        # Initialize model
        self.model = YOLO(str(self.model_path))
        self.model.to(self.device)
        
        # Get model info
        self.class_names = self.model.names
        self.num_classes = len(self.class_names)
        
        # Initialize visualizer
        # self.visualizer = Visualizer(class_names=self.class_names)  # Removed
        
        # Warmup flag
        self.warmed_up = False
        
        if self.verbose:
            self.logger.info(f"Loaded model from {self.model_path}")
            self.logger.info(f"Classes: {self.class_names}")
    
    def warmup(self, img_size: int = 640, num_iter: int = 3):
        """
        Warmup model for faster inference.
        
        Args:
            img_size: Size of warmup image
            num_iter: Number of warmup iterations
        """
        if self.warmed_up:
            return
        
        self.logger.info("Warming up model...")
        dummy_img = torch.zeros((1, 3, img_size, img_size)).to(self.device)
        
        for _ in range(num_iter):
            _ = self.model(dummy_img, verbose=False)
        
        self.warmed_up = True
        self.logger.info("Model warmup complete")
    
    def predict_image(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        max_det: Optional[int] = None,
        classes: Optional[List[int]] = None,
        agnostic_nms: bool = False,
        retina_masks: bool = False
    ) -> Results:
        """
        Run inference on a single image.
        
        Args:
            image: Input image (path, numpy array, or PIL Image)
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold for NMS
            max_det: Maximum detections per image
            classes: Filter by class indices
            agnostic_nms: Class-agnostic NMS
            retina_masks: Use high-resolution masks
            
        Returns:
            YOLO Results object
        """
        # Set thresholds
        conf = conf_threshold or self.config.conf_threshold
        iou = iou_threshold or self.config.iou_threshold
        max_det = max_det or self.config.max_det
        
        # Run inference
        results = self.model(
            image,
            conf=conf,
            iou=iou,
            max_det=max_det,
            classes=classes,
            agnostic_nms=agnostic_nms,
            retina_masks=retina_masks,
            verbose=False
        )
        
        return results[0] if isinstance(results, list) else results
    
    def predict_batch(
        self,
        images: List[Union[str, Path, np.ndarray, Image.Image]],
        batch_size: Optional[int] = None,
        **kwargs
    ) -> List[Results]:
        """
        Run inference on multiple images.
        
        Args:
            images: List of input images
            batch_size: Batch size for inference
            **kwargs: Additional arguments for predict_image
            
        Returns:
            List of Results objects
        """
        batch_size = batch_size or self.config.batch_size
        results = []
        
        # Process in batches
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            batch_results = self.model(batch, **kwargs)
            results.extend(batch_results)
        
        return results
    
    def predict_video(
        self,
        video_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        show_fps: bool = True,
        frame_skip: int = 0,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run inference on video file.
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video
            show_fps: Show FPS on video
            frame_skip: Skip N frames between inference
            start_frame: Start processing from frame N
            end_frame: Stop processing at frame N
            **kwargs: Additional arguments for predict_image
            
        Returns:
            Dictionary with inference statistics
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Set frame range
        end_frame = end_frame or total_frames
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        # Initialize video writer if output path provided
        writer = None
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        # Process video
        frame_count = 0
        detection_count = 0
        inference_times = []
        
        pbar = tqdm(total=end_frame - start_frame, desc="Processing video")
        
        while cap.isOpened() and frame_count < end_frame - start_frame:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames if specified
            if frame_skip > 0 and frame_count % (frame_skip + 1) != 0:
                frame_count += 1
                pbar.update(1)
                continue
            
            # Run inference
            start_time = time.time()
            results = self.predict_image(frame, **kwargs)
            inference_time = time.time() - start_time
            inference_times.append(inference_time)
            
            # Count detections
            if results.boxes is not None:
                detection_count += len(results.boxes)
            
            # Visualize results
            annotated_frame = results.plot()
            
            # Add FPS if requested
            if show_fps:
                current_fps = 1.0 / inference_time
                cv2.putText(
                    annotated_frame,
                    f"FPS: {current_fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )
            
            # Write frame
            if writer:
                writer.write(annotated_frame)
            
            frame_count += 1
            pbar.update(1)
        
        pbar.close()
        cap.release()
        if writer:
            writer.release()
        
        # Calculate statistics
        stats = {
            "total_frames": frame_count,
            "total_detections": detection_count,
            "avg_inference_time": np.mean(inference_times),
            "avg_fps": 1.0 / np.mean(inference_times),
            "min_inference_time": np.min(inference_times),
            "max_inference_time": np.max(inference_times)
        }
        
        self.logger.info(f"Video processing complete: {stats}")
        return stats
    
    def predict_stream(
        self,
        source: Union[str, int] = 0,
        show_stream: bool = True,
        save_stream: Optional[str] = None,
        **kwargs
    ):
        """
        Run inference on live stream (webcam/RTSP).
        
        Args:
            source: Stream source (0 for webcam, RTSP URL for network stream)
            show_stream: Display stream in window
            save_stream: Path to save stream recording
            **kwargs: Additional arguments for predict_image
        """
        # Open stream
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise ValueError(f"Cannot open stream: {source}")
        
        # Get stream properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        
        # Initialize video writer if saving
        writer = None
        if save_stream:
            save_path = Path(save_stream)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(save_path), fourcc, fps, (width, height))
        
        self.logger.info(f"Starting stream inference from {source}")
        self.logger.info("Press 'q' to quit")
        
        frame_count = 0
        inference_times = []
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    self.logger.warning("Failed to read frame")
                    continue
                
                # Run inference
                start_time = time.time()
                results = self.predict_image(frame, **kwargs)
                inference_time = time.time() - start_time
                inference_times.append(inference_time)
                
                # Visualize results
                annotated_frame = results.plot()
                
                # Add FPS
                current_fps = 1.0 / inference_time
                cv2.putText(
                    annotated_frame,
                    f"FPS: {current_fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )
                
                # Show stream
                if show_stream:
                    cv2.imshow("YOLOv8 Stream", annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                # Save frame
                if writer:
                    writer.write(annotated_frame)
                
                frame_count += 1
                
                # Log statistics every 100 frames
                if frame_count % 100 == 0:
                    avg_fps = 1.0 / np.mean(inference_times[-100:])
                    self.logger.info(f"Processed {frame_count} frames, Avg FPS: {avg_fps:.1f}")
        
        except KeyboardInterrupt:
            self.logger.info("Stream interrupted by user")
        
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            
            # Final statistics
            if inference_times:
                self.logger.info(f"Stream summary:")
                self.logger.info(f"  Total frames: {frame_count}")
                self.logger.info(f"  Average FPS: {1.0 / np.mean(inference_times):.1f}")
    
    def save_results(
        self,
        results: Union[Results, List[Results]],
        save_dir: Union[str, Path],
        save_images: bool = True,
        save_labels: bool = True,
        save_json: bool = True
    ) -> Dict[str, List[str]]:
        """
        Save inference results in multiple formats.
        
        Args:
            results: YOLO Results object(s)
            save_dir: Directory to save results
            save_images: Save annotated images
            save_labels: Save labels in YOLO format
            save_json: Save results as JSON
            
        Returns:
            Dictionary with paths to saved files
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Ensure results is a list
        if not isinstance(results, list):
            results = [results]
        
        saved_files = {
            "images": [],
            "labels": [],
            "json": []
        }
        
        for idx, result in enumerate(results):
            # Get base filename
            if hasattr(result, 'path') and result.path:
                base_name = Path(result.path).stem
            else:
                base_name = f"result_{idx:04d}"
            
            # Save annotated image
            if save_images:
                img_path = save_dir / f"{base_name}_annotated.jpg"
                annotated = result.plot()
                cv2.imwrite(str(img_path), annotated)
                saved_files["images"].append(str(img_path))
            
            # Save labels
            if save_labels and result.boxes is not None:
                label_path = save_dir / f"{base_name}.txt"
                with open(label_path, 'w') as f:
                    boxes = result.boxes
                    for box in boxes:
                        cls = int(box.cls)
                        conf = float(box.conf)
                        x, y, w, h = box.xywhn[0].tolist()  # Normalized coords
                        f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {conf:.4f}\n")
                saved_files["labels"].append(str(label_path))
            
            # Save JSON
            if save_json:
                json_path = save_dir / f"{base_name}.json"
                result_dict = self._result_to_dict(result)
                with open(json_path, 'w') as f:
                    json.dump(result_dict, f, indent=2)
                saved_files["json"].append(str(json_path))
        
        return saved_files
    
    def _result_to_dict(self, result: Results) -> Dict[str, Any]:
        """Convert YOLO Results to dictionary format."""
        result_dict = {
            "image_path": str(result.path) if hasattr(result, 'path') else None,
            "image_shape": result.orig_shape if hasattr(result, 'orig_shape') else None,
            "detections": []
        }
        
        if result.boxes is not None:
            boxes = result.boxes
            for i in range(len(boxes)):
                detection = {
                    "class_id": int(boxes.cls[i]),
                    "class_name": self.class_names[int(boxes.cls[i])],
                    "confidence": float(boxes.conf[i]),
                    "bbox_xyxy": boxes.xyxy[i].tolist(),
                    "bbox_xywh": boxes.xywh[i].tolist(),
                    "bbox_normalized": boxes.xywhn[i].tolist()
                }
                result_dict["detections"].append(detection)
        
        return result_dict
    
    def benchmark(
        self,
        input_size: Tuple[int, int] = (640, 640),
        batch_sizes: List[int] = [1, 4, 8, 16],
        num_iterations: int = 100,
        use_fp16: bool = False
    ) -> Dict[str, Any]:
        """
        Benchmark inference performance.
        
        Args:
            input_size: Input image size
            batch_sizes: List of batch sizes to test
            num_iterations: Number of iterations per test
            use_fp16: Use FP16 precision
            
        Returns:
            Benchmark results
        """
        self.logger.info("Starting benchmark...")
        results = {}
        
        # Warmup
        self.warmup(img_size=input_size[0])
        
        for batch_size in batch_sizes:
            self.logger.info(f"Testing batch size: {batch_size}")
            
            # Create dummy input (normalized 0-1)
            dummy_input = torch.rand(
                batch_size, 3, input_size[0], input_size[1]
            ).to(self.device)
            
            if use_fp16 and self.device != 'cpu':
                dummy_input = dummy_input.half()
            
            # Time inference
            times = []
            torch.cuda.synchronize() if self.device != 'cpu' else None
            
            for _ in tqdm(range(num_iterations), desc=f"Batch {batch_size}"):
                start = time.time()
                _ = self.model(dummy_input, verbose=False)
                torch.cuda.synchronize() if self.device != 'cpu' else None
                times.append(time.time() - start)
            
            # Calculate statistics
            times = np.array(times[10:])  # Skip first 10 for stability
            if len(times) > 0:
                results[f"batch_{batch_size}"] = {
                    "mean_time": np.mean(times),
                    "std_time": np.std(times),
                    "min_time": np.min(times),
                    "max_time": np.max(times),
                    "fps": batch_size / np.mean(times),
                    "ms_per_image": (np.mean(times) * 1000) / batch_size
                }
            else:
                # Handle case where we have fewer than 10 iterations
                times_all = np.array(times)
                results[f"batch_{batch_size}"] = {
                    "mean_time": np.mean(times_all),
                    "std_time": np.std(times_all),
                    "min_time": np.min(times_all),
                    "max_time": np.max(times_all),
                    "fps": batch_size / np.mean(times_all),
                    "ms_per_image": (np.mean(times_all) * 1000) / batch_size
                }
            
            # Check GPU memory if available
            if self.device != 'cpu':
                memory_stats = check_gpu_memory()
                results[f"batch_{batch_size}"]["gpu_memory_used"] = memory_stats["used"]
                results[f"batch_{batch_size}"]["gpu_memory_percent"] = memory_stats["percent"]
        
        # Summary
        self.logger.info("\nBenchmark Results:")
        for batch, stats in results.items():
            self.logger.info(f"\n{batch}:")
            self.logger.info(f"  FPS: {stats['fps']:.1f}")
            self.logger.info(f"  ms/image: {stats['ms_per_image']:.2f}")
            if "gpu_memory_used" in stats:
                self.logger.info(f"  GPU Memory: {stats['gpu_memory_used']:.1f}MB ({stats['gpu_memory_percent']:.1f}%)")
        
        return results


def main():
    """Example usage of YOLOInference."""
    import argparse
    
    parser = argparse.ArgumentParser(description="YOLOv8 Inference")
    parser.add_argument("model", type=str, help="Path to model weights")
    parser.add_argument("source", type=str, help="Input source (image/video/stream)")
    parser.add_argument("--output", type=str, help="Output directory")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold")
    parser.add_argument("--device", type=str, help="Device (cuda/cpu)")
    parser.add_argument("--show", action="store_true", help="Show results")
    parser.add_argument("--save-json", action="store_true", help="Save results as JSON")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")
    
    args = parser.parse_args()
    
    # Initialize inference engine
    engine = YOLOInference(
        model_path=args.model,
        device=args.device
    )
    
    # Warmup
    engine.warmup()
    
    # Run benchmark if requested
    if args.benchmark:
        results = engine.benchmark()
        return
    
    # Determine source type
    source_path = Path(args.source)
    
    if source_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
        # Image inference
        results = engine.predict_image(
            args.source,
            conf_threshold=args.conf,
            iou_threshold=args.iou
        )
        
        if args.show:
            annotated = results.plot()
            cv2.imshow("Result", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        if args.output:
            saved = engine.save_results(
                results,
                args.output,
                save_json=args.save_json
            )
            print(f"Results saved to {args.output}")
    
    elif source_path.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
        # Video inference
        output_path = None
        if args.output:
            output_path = Path(args.output) / f"{source_path.stem}_output.mp4"
        
        stats = engine.predict_video(
            args.source,
            output_path=output_path,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            show_fps=True
        )
        
        print(f"Video processing complete:")
        print(f"  Average FPS: {stats['avg_fps']:.1f}")
        print(f"  Total detections: {stats['total_detections']}")
    
    elif args.source.isdigit() or args.source.startswith('rtsp://'):
        # Stream inference
        source = int(args.source) if args.source.isdigit() else args.source
        save_path = None
        if args.output:
            save_path = Path(args.output) / "stream_recording.mp4"
        
        engine.predict_stream(
            source=source,
            show_stream=args.show,
            save_stream=save_path,
            conf_threshold=args.conf,
            iou_threshold=args.iou
        )
    
    else:
        print(f"Unsupported source type: {args.source}")


if __name__ == "__main__":
    main()