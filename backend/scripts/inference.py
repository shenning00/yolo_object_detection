#!/usr/bin/env python3
"""
Inference script for YOLOv8 object detection.
Usage: python scripts/inference.py --model best.pt --source image.jpg
"""

import argparse
import sys
from pathlib import Path
import cv2
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.inference import YOLOInference
from src.utils.helpers import setup_logging, get_device
# from src.utils.visualization import visualize_predictions  # Removed


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference")
    
    parser.add_argument(
        "--model", 
        type=str, 
        required=True,
        help="Path to model weights"
    )
    parser.add_argument(
        "--source", 
        type=str, 
        required=True,
        help="Path to image, video, directory, or stream source"
    )
    parser.add_argument(
        "--output", 
        type=str,
        help="Output directory or file path"
    )
    parser.add_argument(
        "--conf", 
        type=float, 
        default=0.25,
        help="Confidence threshold"
    )
    parser.add_argument(
        "--iou", 
        type=float, 
        default=0.45,
        help="IoU threshold for NMS"
    )
    parser.add_argument(
        "--max-det", 
        type=int, 
        default=1000,
        help="Maximum detections per image"
    )
    parser.add_argument(
        "--device", 
        type=str,
        help="Device to use for inference"
    )
    parser.add_argument(
        "--imgsz", 
        type=int, 
        default=640,
        help="Image size for inference"
    )
    parser.add_argument(
        "--half", 
        action="store_true",
        help="Use FP16 inference"
    )
    parser.add_argument(
        "--show", 
        action="store_true",
        help="Show results"
    )
    parser.add_argument(
        "--save", 
        action="store_true",
        help="Save results"
    )
    parser.add_argument(
        "--save-txt", 
        action="store_true",
        help="Save results as text files"
    )
    parser.add_argument(
        "--save-conf", 
        action="store_true",
        help="Save confidence scores in text files"
    )
    parser.add_argument(
        "--save-crop", 
        action="store_true",
        help="Save cropped detection images"
    )
    parser.add_argument(
        "--line-thickness", 
        type=int, 
        default=3,
        help="Bounding box line thickness"
    )
    parser.add_argument(
        "--font-size", 
        type=float, 
        default=0.5,
        help="Font size for labels"
    )
    parser.add_argument(
        "--classes", 
        nargs='+', 
        type=int,
        help="Filter by class IDs"
    )
    parser.add_argument(
        "--agnostic-nms", 
        action="store_true",
        help="Class-agnostic NMS"
    )
    parser.add_argument(
        "--augment", 
        action="store_true",
        help="Test time augmentation"
    )
    parser.add_argument(
        "--visualize", 
        action="store_true",
        help="Visualize features"
    )
    parser.add_argument(
        "--verbose", 
        action="store_true",
        help="Verbose output"
    )
    
    return parser.parse_args()


def process_image(inference, image_path, args):
    """Process a single image."""
    print(f"Processing image: {image_path}")
    
    results = inference.predict_image(
        image_path=str(image_path),
        save=args.save,
        save_dir=args.output,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        save_crop=args.save_crop,
        show=args.show,
        line_thickness=args.line_thickness,
        font_size=args.font_size
    )
    
    if results and len(results.get('boxes', [])) > 0:
        print(f"  Detected {len(results['boxes'])} objects")
        
        # Print detection details if verbose
        if args.verbose:
            for i, (box, score, cls) in enumerate(zip(
                results['boxes'], results['scores'], results['classes']
            )):
                class_name = inference.class_names[cls] if cls < len(inference.class_names) else f"class_{cls}"
                print(f"    {i+1}: {class_name} ({score:.2f}) [{box[0]:.0f}, {box[1]:.0f}, {box[2]:.0f}, {box[3]:.0f}]")
    else:
        print("  No objects detected")
    
    return results


def process_video(inference, video_path, args):
    """Process a video file."""
    print(f"Processing video: {video_path}")
    
    output_path = None
    if args.output:
        output_path = str(Path(args.output) / f"output_{Path(video_path).name}")
    
    results = inference.predict_video(
        video_path=str(video_path),
        output_path=output_path,
        show=args.show,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        line_thickness=args.line_thickness
    )
    
    if results:
        print(f"  Processed {results['total_frames']} frames")
        print(f"  Average FPS: {results['fps']:.1f}")
        print(f"  Processing time: {results['processing_time']:.1f}s")
    
    return results


def process_stream(inference, source, args):
    """Process a stream source."""
    print(f"Processing stream: {source}")
    
    # Convert source to appropriate format
    if source.isdigit():
        source = int(source)
    
    inference.predict_stream(
        source=source,
        show=args.show,
        save=args.save,
        save_dir=args.output,
        save_txt=args.save_txt,
        line_thickness=args.line_thickness
    )


def process_directory(inference, dir_path, args):
    """Process all images in a directory."""
    print(f"Processing directory: {dir_path}")
    
    # Find all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(dir_path.glob(f"*{ext}"))
        image_files.extend(dir_path.glob(f"*{ext.upper()}"))
    
    if not image_files:
        print("  No image files found")
        return []
    
    print(f"  Found {len(image_files)} images")
    
    results = []
    for i, img_path in enumerate(image_files, 1):
        print(f"  [{i}/{len(image_files)}] Processing: {img_path.name}")
        result = process_image(inference, img_path, args)
        results.append(result)
    
    return results


def main():
    """Main inference function."""
    args = parse_args()
    
    # Setup logging
    logger = setup_logging(console=args.verbose)
    
    # Validate inputs
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: Model file not found: {model_path}")
        return 1
    
    # Set device
    if not args.device:
        args.device = get_device()
    
    # Set output directory
    if args.save and not args.output:
        args.output = "runs/inference"
    
    if args.output:
        Path(args.output).mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*50)
    print("INFERENCE CONFIGURATION")
    print("="*50)
    print(f"Model: {model_path}")
    print(f"Source: {args.source}")
    print(f"Output: {args.output}")
    print(f"Confidence threshold: {args.conf}")
    print(f"IoU threshold: {args.iou}")
    print(f"Device: {args.device}")
    print(f"Image size: {args.imgsz}")
    print("="*50 + "\n")
    
    try:
        # Initialize inference pipeline
        logger.info("Loading model...")
        inference = YOLOInference(
            model_path=str(model_path),
            device=args.device,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            max_det=args.max_det,
            agnostic_nms=args.agnostic_nms,
            half=args.half
        )
        
        print(f"Model loaded successfully!")
        print(f"Classes: {len(inference.class_names)} ({', '.join(inference.class_names[:5])}{'...' if len(inference.class_names) > 5 else ''})")
        
        # Determine source type and process accordingly
        source = Path(args.source)
        
        if source.is_file():
            # Check if it's an image or video
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
            video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv'}
            
            if source.suffix.lower() in image_extensions:
                results = process_image(inference, source, args)
            elif source.suffix.lower() in video_extensions:
                results = process_video(inference, source, args)
            else:
                print(f"Error: Unsupported file format: {source.suffix}")
                return 1
                
        elif source.is_dir():
            results = process_directory(inference, source, args)
            
        elif source.as_posix().startswith(('http://', 'https://', 'rtsp://', 'rtmp://')) or source.as_posix().isdigit():
            # Stream source
            process_stream(inference, args.source, args)
            results = None
            
        else:
            print(f"Error: Source not found or unsupported: {source}")
            return 1
        
        print(f"\nInference completed successfully!")
        
        if args.output and args.save:
            print(f"Results saved to: {args.output}")
        
        return 0
        
    except KeyboardInterrupt:
        logger.warning("Inference interrupted by user")
        return 1
        
    except Exception as e:
        logger.error(f"Inference failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)