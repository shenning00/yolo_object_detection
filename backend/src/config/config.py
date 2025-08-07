from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional, Union
import yaml
import json
from pathlib import Path
import os


@dataclass
class ModelConfig:
    model_name: str = "yolov8n.pt"
    architecture: str = "yolov8n"
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_detections: int = 300
    num_classes: int = 80
    
    def get_model_path(self) -> str:
        if not Path(self.model_name).exists():
            return self.model_name
        return str(Path("models/checkpoints") / self.model_name)


@dataclass
class InferenceConfig:
    source: str = ""
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_det: int = 300
    device: str = "cuda"
    save_img: bool = True
    save_txt: bool = True
    save_conf: bool = False
    save_crop: bool = False
    visualize: bool = True
    batch_size: int = 1
    line_thickness: int = 2
    hide_labels: bool = False
    hide_conf: bool = False
    vid_stride: int = 1
    stream_buffer: bool = False
    
    def __post_init__(self):
        if self.device == "cuda" and not self._cuda_available():
            self.device = "cpu"
    
    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    
    # Convenience properties for backward compatibility
    @property
    def conf_threshold(self) -> float:
        return self.model.conf_threshold
        
    @property
    def iou_threshold(self) -> float:
        return self.model.iou_threshold
        
    @property
    def max_det(self) -> int:
        return self.model.max_detections
    
    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "Config":
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)
    
    @classmethod
    def from_json(cls, json_path: Union[str, Path]) -> "Config":
        with open(json_path, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        model_config = ModelConfig(**data.get('model', {}))
        inference_config = InferenceConfig(**data.get('inference', {}))
        
        config_data = {k: v for k, v in data.items() 
                      if k not in ['model', 'inference']}
        
        return cls(
            model=model_config,
            inference=inference_config,
            **config_data
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'model': asdict(self.model),
            'inference': asdict(self.inference)
        }
    
    def to_yaml(self, yaml_path: Union[str, Path]):
        os.makedirs(os.path.dirname(yaml_path), exist_ok=True)
        with open(yaml_path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
    
    def to_json(self, json_path: Union[str, Path]):
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def validate(self) -> List[str]:
        errors = []
        
        if self.model.conf_threshold < 0 or self.model.conf_threshold > 1:
            errors.append(f"Invalid confidence threshold: {self.model.conf_threshold}")
        
        if self.model.iou_threshold < 0 or self.model.iou_threshold > 1:
            errors.append(f"Invalid IoU threshold: {self.model.iou_threshold}")
        
        return errors