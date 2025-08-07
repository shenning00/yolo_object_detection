import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Results
import cv2
import json
import yaml
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class YOLOv8Wrapper:
    def __init__(self, 
                 model_path: Union[str, Path] = "yolov8n.pt",
                 device: str = "cuda",
                 conf_threshold: float = 0.25,
                 iou_threshold: float = 0.45,
                 max_detections: int = 300,
                 verbose: bool = True):
        
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self.verbose = verbose
        
        self.model_path = Path(model_path)
        self.model = self._load_model()
        
        self.class_names = self.model.names
        self.num_classes = len(self.class_names)
        
        if self.verbose:
            print(f"Loaded YOLOv8 model from {model_path}")
            print(f"Device: {self.device}")
            print(f"Number of classes: {self.num_classes}")
    
    def _load_model(self) -> YOLO:
        try:
            model = YOLO(str(self.model_path))
            model.to(self.device)
            return model
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Loading default YOLOv8n model...")
            model = YOLO("yolov8n.pt")
            model.to(self.device)
            return model
    
    def warmup(self, img_size: int = 640, num_iterations: int = 3):
        if self.verbose:
            print("Warming up model...")
        
        dummy_img = torch.zeros((1, 3, img_size, img_size)).to(self.device)
        
        for _ in range(num_iterations):
            _ = self.model(dummy_img, verbose=False)
        
        if self.verbose:
            print("Model warmup complete")
    
    def predict(self, 
                source: Union[str, Path, np.ndarray, List],
                conf: Optional[float] = None,
                iou: Optional[float] = None,
                save: bool = False,
                save_txt: bool = False,
                save_conf: bool = False,
                save_crop: bool = False,
                show: bool = False,
                stream: bool = False,
                **kwargs) -> List[Results]:
        
        conf = conf or self.conf_threshold
        iou = iou or self.iou_threshold
        
        results = self.model.predict(
            source=source,
            conf=conf,
            iou=iou,
            max_det=self.max_detections,
            device=self.device,
            save=save,
            save_txt=save_txt,
            save_conf=save_conf,
            save_crop=save_crop,
            show=show,
            stream=stream,
            verbose=False,
            **kwargs
        )
        
        return results
    
    def predict_batch(self, images: List[np.ndarray], **kwargs) -> List[Results]:
        return self.predict(images, stream=False, **kwargs)
    
    def process_results(self, results: List[Results]) -> List[Dict[str, Any]]:
        processed_results = []
        
        for result in results:
            boxes = result.boxes
            processed = {
                'boxes': [],
                'scores': [],
                'class_ids': [],
                'class_names': [],
                'image_shape': result.orig_shape
            }
            
            if boxes is not None and len(boxes) > 0:
                processed['boxes'] = boxes.xyxy.cpu().numpy()
                processed['scores'] = boxes.conf.cpu().numpy()
                processed['class_ids'] = boxes.cls.cpu().numpy().astype(int)
                processed['class_names'] = [self.class_names[int(cls)] for cls in boxes.cls]
            
            processed_results.append(processed)
        
        return processed_results
    
    
    def export(self,
               format: str = "onnx",
               img_size: Union[int, Tuple[int, int]] = 640,
               batch_size: int = 1,
               half: bool = False,
               dynamic: bool = False,
               simplify: bool = True,
               opset: int = 11,
               workspace: int = 4,
               **kwargs) -> Path:
        
        exported_model = self.model.export(
            format=format,
            imgsz=img_size,
            batch=batch_size,
            half=half,
            dynamic=dynamic,
            simplify=simplify,
            opset=opset,
            workspace=workspace,
            device=self.device,
            verbose=self.verbose,
            **kwargs
        )
        
        return Path(exported_model)
    
    def get_model_info(self) -> Dict[str, Any]:
        info = {
            'model_path': str(self.model_path),
            'device': self.device,
            'num_classes': self.num_classes,
            'class_names': self.class_names,
            'conf_threshold': self.conf_threshold,
            'iou_threshold': self.iou_threshold,
            'max_detections': self.max_detections
        }
        
        try:
            model_info = self.model.info(verbose=False)
            if isinstance(model_info, dict):
                info.update(model_info)
            else:
                info['model_info'] = str(model_info)
        except:
            pass
        
        return info
    
    
    def visualize_predictions(self,
                            image: np.ndarray,
                            results: Results,
                            show: bool = True,
                            save_path: Optional[Union[str, Path]] = None,
                            line_thickness: int = 2,
                            font_scale: float = 0.5) -> np.ndarray:
        
        annotated_img = results.plot(
            line_width=line_thickness,
            font_size=font_scale
        )
        
        if save_path:
            cv2.imwrite(str(save_path), cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR))
        
        if show:
            cv2.imshow("YOLOv8 Predictions", cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR))
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        return annotated_img
    
    def benchmark(self,
                  img_size: int = 640,
                  batch_size: int = 1,
                  num_iterations: int = 100,
                  warmup_iterations: int = 10) -> Dict[str, float]:
        
        print(f"Benchmarking model with batch_size={batch_size}, img_size={img_size}")
        
        dummy_img = torch.rand((batch_size, 3, img_size, img_size)).to(self.device)
        
        for _ in range(warmup_iterations):
            _ = self.model(dummy_img, verbose=False)
        
        torch.cuda.synchronize() if self.device == "cuda" else None
        
        import time
        times = []
        
        for _ in tqdm(range(num_iterations), desc="Benchmarking"):
            start = time.time()
            _ = self.model(dummy_img, verbose=False)
            torch.cuda.synchronize() if self.device == "cuda" else None
            end = time.time()
            times.append(end - start)
        
        times = np.array(times)
        
        stats = {
            'mean_time': np.mean(times),
            'std_time': np.std(times),
            'min_time': np.min(times),
            'max_time': np.max(times),
            'fps': batch_size / np.mean(times),
            'ms_per_image': (np.mean(times) * 1000) / batch_size
        }
        
        print(f"\nBenchmark Results:")
        print(f"  Mean time: {stats['mean_time']:.4f}s")
        print(f"  FPS: {stats['fps']:.2f}")
        print(f"  ms/image: {stats['ms_per_image']:.2f}")
        
        return stats
    
    def save_model(self, save_path: Union[str, Path]):
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(save_path))
        if self.verbose:
            print(f"Model saved to {save_path}")
    
    def load_model(self, model_path: Union[str, Path]):
        self.model_path = Path(model_path)
        self.model = self._load_model()
        self.class_names = self.model.names
        self.num_classes = len(self.class_names)
        if self.verbose:
            print(f"Model loaded from {model_path}")


def create_yolo_model(config: Dict[str, Any]) -> YOLOv8Wrapper:
    return YOLOv8Wrapper(
        model_path=config.get('model_path', 'yolov8n.pt'),
        device=config.get('device', 'cuda'),
        conf_threshold=config.get('conf_threshold', 0.25),
        iou_threshold=config.get('iou_threshold', 0.45),
        max_detections=config.get('max_detections', 300),
        verbose=config.get('verbose', True)
    )