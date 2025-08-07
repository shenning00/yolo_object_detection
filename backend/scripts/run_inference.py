#!/usr/bin/env python3
"""
YOLOv8 Inference CLI Tool

This script provides a command-line interface for running YOLOv8 inference
on images, videos, and streams with various output options.
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import List, Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.inference import YOLOInference
from src.config.config import InferenceConfig, Config
from src.utils.helpers import setup_logging
import cv2
import numpy as np


class InferenceCLI:
    """Command-line interface for YOLOv8 inference."""
    
    def __init__(self):
        self.logger = setup_logging("inference_cli")
        self.parser = self._create_parser()
    
    def _create_parser(self) -> argparse.ArgumentParser:
        """Create argument parser."""
        parser = argparse.ArgumentParser(
            description="YOLOv8 Inference CLI - Run inference on images, videos, and streams",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Examples:
  # Single image inference
  python run_inference.py model.pt image.jpg --show --save-dir outputs/

  # Batch image inference
  python run_inference.py model.pt images/*.jpg --batch-size 8 --save-json

  # Video inference with custom thresholds
  python run_inference.py model.pt video.mp4 --conf 0.5 --iou 0.4 --output-video result.mp4

  # Webcam inference
  python run_inference.py model.pt 0 --show

  # RTSP stream inference
  python run_inference.py model.pt rtsp://camera.local:554/stream --save-stream recording.mp4

  # Benchmark model performance
  python run_inference.py model.pt --benchmark --batch-sizes 1 4 8 16

  # Using configuration file
  python run_inference.py model.pt image.jpg --config config.yaml
            """
        )
        
        # Required arguments
        parser.add_argument(
            "model",
            type=str,
            help="Path to YOLOv8 model weights (.pt file)"
        )
        
        parser.add_argument(
            "source",
            type=str,
            nargs='*',
            help="Input source(s): image file(s), video file, camera index (0), or RTSP URL"
        )
        
        # Model parameters
        model_group = parser.add_argument_group("Model Parameters")
        model_group.add_argument(
            "--conf",
            type=float,
            default=0.25,
            help="Confidence threshold (default: 0.25)"
        )
        model_group.add_argument(
            "--iou",
            type=float,
            default=0.45,
            help="IoU threshold for NMS (default: 0.45)"
        )
        model_group.add_argument(
            "--max-det",
            type=int,
            default=300,
            help="Maximum detections per image (default: 300)"
        )
        model_group.add_argument(
            "--classes",
            type=int,
            nargs='+',
            help="Filter by class indices (e.g., --classes 0 1 2)"
        )
        model_group.add_argument(
            "--agnostic-nms",
            action="store_true",
            help="Class-agnostic NMS"
        )
        
        # Input/Output options
        io_group = parser.add_argument_group("Input/Output Options")
        io_group.add_argument(
            "--batch-size",
            type=int,
            default=1,
            help="Batch size for inference (default: 1)"
        )
        io_group.add_argument(
            "--save-dir",
            type=str,
            help="Directory to save results"
        )
        io_group.add_argument(
            "--save-images",
            action="store_true",
            help="Save annotated images"
        )
        io_group.add_argument(
            "--save-labels",
            action="store_true",
            help="Save labels in YOLO format"
        )
        io_group.add_argument(
            "--save-json",
            action="store_true",
            help="Save results as JSON"
        )
        io_group.add_argument(
            "--output-video",
            type=str,
            help="Output path for video inference"
        )
        io_group.add_argument(
            "--save-stream",
            type=str,
            help="Save stream recording to file"
        )
        
        # Display options
        display_group = parser.add_argument_group("Display Options")
        display_group.add_argument(
            "--show",
            action="store_true",
            help="Show results (images/video/stream)"
        )
        display_group.add_argument(
            "--show-fps",
            action="store_true",
            default=True,
            help="Show FPS on video/stream (default: True)"
        )
        display_group.add_argument(
            "--no-show-fps",
            dest="show_fps",
            action="store_false",
            help="Hide FPS on video/stream"
        )
        
        # Video options
        video_group = parser.add_argument_group("Video Options")
        video_group.add_argument(
            "--frame-skip",
            type=int,
            default=0,
            help="Skip N frames between inference (default: 0)"
        )
        video_group.add_argument(
            "--start-frame",
            type=int,
            default=0,
            help="Start processing from frame N (default: 0)"
        )
        video_group.add_argument(
            "--end-frame",
            type=int,
            help="Stop processing at frame N"
        )
        
        # Performance options
        perf_group = parser.add_argument_group("Performance Options")
        perf_group.add_argument(
            "--device",
            type=str,
            choices=['cuda', 'cpu'],
            help="Device to use for inference"
        )
        perf_group.add_argument(
            "--fp16",
            action="store_true",
            help="Use FP16 precision (requires CUDA)"
        )
        perf_group.add_argument(
            "--benchmark",
            action="store_true",
            help="Run performance benchmark"
        )
        perf_group.add_argument(
            "--batch-sizes",
            type=int,
            nargs='+',
            default=[1, 4, 8, 16],
            help="Batch sizes for benchmark (default: 1 4 8 16)"
        )
        perf_group.add_argument(
            "--benchmark-iterations",
            type=int,
            default=100,
            help="Number of iterations for benchmark (default: 100)"
        )
        
        # Configuration
        config_group = parser.add_argument_group("Configuration")
        config_group.add_argument(
            "--config",
            type=str,
            help="Path to configuration file (YAML/JSON)"
        )
        config_group.add_argument(
            "--verbose",
            action="store_true",
            help="Enable verbose logging"
        )
        
        return parser
    
    @timer_decorator
    def run_image_inference(
        self,
        engine: YOLOInference,
        images: List[str],
        args: argparse.Namespace
    ):
        """Run inference on images."""
        self.logger.info(f"Running inference on {len(images)} image(s)")
        
        # Single or batch inference
        if len(images) == 1:
            results = [engine.predict_image(
                images[0],
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                max_det=args.max_det,
                classes=args.classes,
                agnostic_nms=args.agnostic_nms
            )]
        else:
            results = engine.predict_batch(
                images,
                batch_size=args.batch_size,
                conf=args.conf,
                iou=args.iou,
                max_det=args.max_det,
                classes=args.classes,
                agnostic_nms=args.agnostic_nms
            )
        
        # Display results
        if args.show:
            for i, result in enumerate(results):
                annotated = result.plot()
                window_name = f"Result {i+1}/{len(results)}"
                cv2.imshow(window_name, annotated)
                self.logger.info(f"Showing {window_name}. Press any key for next, 'q' to quit")
                key = cv2.waitKey(0)
                cv2.destroyWindow(window_name)
                if key == ord('q'):
                    break
        
        # Save results
        if args.save_dir or args.save_images or args.save_labels or args.save_json:
            save_dir = args.save_dir or "outputs/inference"
            saved_files = engine.save_results(
                results,
                save_dir,
                save_images=args.save_images or args.save_dir is not None,
                save_labels=args.save_labels,
                save_json=args.save_json
            )
            self.logger.info(f"Results saved to {save_dir}")
            
            # Print detection summary
            total_detections = sum(
                len(r.boxes) if r.boxes is not None else 0 
                for r in results
            )
            self.logger.info(f"Total detections: {total_detections}")
    
    def run_video_inference(
        self,
        engine: YOLOInference,
        video_path: str,
        args: argparse.Namespace
    ):
        """Run inference on video."""
        self.logger.info(f"Running inference on video: {video_path}")
        
        output_path = args.output_video
        if not output_path and args.save_dir:
            output_path = Path(args.save_dir) / f"{Path(video_path).stem}_output.mp4"
        
        stats = engine.predict_video(
            video_path,
            output_path=output_path,
            show_fps=args.show_fps,
            frame_skip=args.frame_skip,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            classes=args.classes,
            agnostic_nms=args.agnostic_nms
        )
        
        # Print statistics
        self.logger.info("Video processing complete:")
        self.logger.info(f"  Total frames: {stats['total_frames']}")
        self.logger.info(f"  Total detections: {stats['total_detections']}")
        self.logger.info(f"  Average FPS: {stats['avg_fps']:.1f}")
        self.logger.info(f"  Average inference time: {stats['avg_inference_time']*1000:.1f}ms")
        
        if output_path:
            self.logger.info(f"  Output saved to: {output_path}")
    
    def run_stream_inference(
        self,
        engine: YOLOInference,
        source: str,
        args: argparse.Namespace
    ):
        """Run inference on stream."""
        # Parse source
        if source.isdigit():
            source = int(source)
            self.logger.info(f"Running inference on webcam {source}")
        else:
            self.logger.info(f"Running inference on stream: {source}")
        
        engine.predict_stream(
            source=source,
            show_stream=args.show,
            save_stream=args.save_stream,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            classes=args.classes,
            agnostic_nms=args.agnostic_nms
        )
    
    def run_benchmark(
        self,
        engine: YOLOInference,
        args: argparse.Namespace
    ):
        """Run performance benchmark."""
        self.logger.info("Running performance benchmark...")
        
        results = engine.benchmark(
            batch_sizes=args.batch_sizes,
            num_iterations=args.benchmark_iterations,
            use_fp16=args.fp16
        )
        
        # Save benchmark results
        if args.save_dir:
            save_path = Path(args.save_dir) / "benchmark_results.json"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'w') as f:
                json.dump(results, f, indent=2)
            self.logger.info(f"Benchmark results saved to {save_path}")
    
    def run(self):
        """Run the CLI."""
        args = self.parser.parse_args()
        
        # Validate arguments
        if not args.benchmark and not args.source:
            self.parser.error("Source is required unless running benchmark")
        
        # Load configuration if provided
        config = None
        if args.config:
            config = Config.from_yaml(args.config)
            inference_config = config.inference
        else:
            inference_config = InferenceConfig(
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                max_det=args.max_det,
                batch_size=args.batch_size
            )
        
        # Initialize inference engine
        engine = YOLOInference(
            model_path=args.model,
            config=inference_config,
            device=args.device,
            verbose=args.verbose
        )
        
        # Warmup model
        engine.warmup()
        
        # Run benchmark if requested
        if args.benchmark:
            self.run_benchmark(engine, args)
            return
        
        # Determine source type and run inference
        sources = args.source
        
        # Check if sources are images
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        image_sources = []
        
        for source in sources:
            source_path = Path(source)
            if source_path.suffix.lower() in image_extensions:
                if source_path.exists():
                    image_sources.append(source)
                else:
                    self.logger.warning(f"Image not found: {source}")
            elif '*' in source:
                # Handle glob patterns
                import glob
                matched_files = glob.glob(source)
                for f in matched_files:
                    if Path(f).suffix.lower() in image_extensions:
                        image_sources.append(f)
        
        if image_sources:
            # Image inference
            self.run_image_inference(engine, image_sources, args)
        
        elif len(sources) == 1:
            source = sources[0]
            source_path = Path(source)
            
            # Video inference
            video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}
            if source_path.suffix.lower() in video_extensions:
                self.run_video_inference(engine, source, args)
            
            # Stream inference
            elif source.isdigit() or source.startswith(('rtsp://', 'http://', 'https://')):
                self.run_stream_inference(engine, source, args)
            
            else:
                self.logger.error(f"Unknown source type: {source}")
                self.parser.print_help()
        
        else:
            self.logger.error("Multiple sources only supported for images")


def main():
    """Main entry point."""
    cli = InferenceCLI()
    cli.run()


if __name__ == "__main__":
    main()