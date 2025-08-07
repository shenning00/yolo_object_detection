import os
import sys
import random
import logging
import torch
import numpy as np
from pathlib import Path
from typing import Union, Optional, List, Dict, Any
import yaml
import json
import shutil
from datetime import datetime
import subprocess
import platform
import psutil
import GPUtil


def get_device() -> str:
    """Get the best available device (cuda or cpu)."""
    if torch.cuda.is_available():
        return 'cuda'
    else:
        return 'cpu'


def check_gpu_memory() -> Dict[str, float]:
    """Check GPU memory usage."""
    if torch.cuda.is_available():
        gpu = GPUtil.getGPUs()[0]
        return {
            'used': gpu.memoryUsed,
            'total': gpu.memoryTotal,
            'free': gpu.memoryFree,
            'percent': (gpu.memoryUsed / gpu.memoryTotal) * 100
        }
    else:
        return {
            'used': 0,
            'total': 0,
            'free': 0,
            'percent': 0
        }


def setup_logging(log_dir: Union[str, Path, None] = None, 
                 log_name: str = "train.log",
                 level: int = logging.INFO,
                 console: bool = True) -> logging.Logger:
    
    logger = logging.getLogger('YOLOv8')
    logger.setLevel(level)
    
    logger.handlers = []
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / log_name
        
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    return logger


def set_random_seed(seed: int, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ['PYTHONHASHSEED'] = str(seed)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        
        if torch.__version__ >= '1.8.0':
            torch.use_deterministic_algorithms(True, warn_only=True)


def get_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def create_experiment_dir(base_dir: Union[str, Path], 
                         experiment_name: Optional[str] = None,
                         timestamp: bool = True) -> Path:
    
    base_dir = Path(base_dir)
    
    if experiment_name is None:
        experiment_name = "exp"
    
    if timestamp:
        experiment_name = f"{experiment_name}_{get_timestamp()}"
    
    exp_dir = base_dir / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    subdirs = ['checkpoints', 'logs', 'visualizations', 'predictions']
    for subdir in subdirs:
        (exp_dir / subdir).mkdir(exist_ok=True)
    
    return exp_dir


def save_config(config: Union[Dict[str, Any], Any], 
               save_path: Union[str, Path],
               format: str = 'yaml'):
    
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    if hasattr(config, 'to_dict'):
        config_dict = config.to_dict()
    elif isinstance(config, dict):
        config_dict = config
    else:
        config_dict = {'config': str(config)}
    
    if format == 'yaml':
        with open(save_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
    elif format == 'json':
        with open(save_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
    else:
        raise ValueError(f"Unsupported format: {format}")


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    config_path = Path(config_path)
    
    if config_path.suffix in ['.yaml', '.yml']:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    elif config_path.suffix == '.json':
        with open(config_path, 'r') as f:
            return json.load(f)
    else:
        raise ValueError(f"Unsupported config format: {config_path.suffix}")


def get_gpu_info() -> Dict[str, Any]:
    gpu_info = {
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
        'cudnn_version': torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        'num_gpus': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'gpus': []
    }
    
    if gpu_info['cuda_available']:
        try:
            gpus = GPUtil.getGPUs()
            for i, gpu in enumerate(gpus):
                gpu_info['gpus'].append({
                    'id': i,
                    'name': gpu.name,
                    'memory_total': f"{gpu.memoryTotal}MB",
                    'memory_used': f"{gpu.memoryUsed}MB",
                    'memory_free': f"{gpu.memoryFree}MB",
                    'gpu_util': f"{gpu.load * 100:.1f}%",
                    'temperature': f"{gpu.temperature}°C"
                })
        except:
            for i in range(gpu_info['num_gpus']):
                gpu_info['gpus'].append({
                    'id': i,
                    'name': torch.cuda.get_device_name(i)
                })
    
    return gpu_info


def get_system_info() -> Dict[str, Any]:
    system_info = {
        'platform': platform.platform(),
        'python_version': platform.python_version(),
        'torch_version': torch.__version__,
        'cpu_count': psutil.cpu_count(),
        'cpu_percent': psutil.cpu_percent(interval=1),
        'memory_total': f"{psutil.virtual_memory().total / (1024**3):.1f}GB",
        'memory_used': f"{psutil.virtual_memory().used / (1024**3):.1f}GB",
        'memory_percent': psutil.virtual_memory().percent
    }
    
    system_info.update(get_gpu_info())
    
    return system_info


def print_system_info():
    info = get_system_info()
    
    print("="*50)
    print("System Information:")
    print("="*50)
    print(f"Platform: {info['platform']}")
    print(f"Python: {info['python_version']}")
    print(f"PyTorch: {info['torch_version']}")
    print(f"CPU: {info['cpu_count']} cores, {info['cpu_percent']}% usage")
    print(f"Memory: {info['memory_used']} / {info['memory_total']} ({info['memory_percent']}%)")
    
    if info['cuda_available']:
        print(f"\nCUDA: {info['cuda_version']}")
        print(f"cuDNN: {info['cudnn_version']}")
        print(f"GPUs: {info['num_gpus']}")
        for gpu in info['gpus']:
            print(f"  GPU {gpu['id']}: {gpu['name']}")
            if 'memory_total' in gpu:
                print(f"    Memory: {gpu['memory_used']} / {gpu['memory_total']}")
                print(f"    Usage: {gpu['gpu_util']}, Temp: {gpu['temperature']}")
    else:
        print("\nCUDA: Not available")
    print("="*50)


def copy_file(src: Union[str, Path], dst: Union[str, Path]):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def move_file(src: Union[str, Path], dst: Union[str, Path]):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))


def remove_dir(path: Union[str, Path]):
    path = Path(path)
    if path.exists() and path.is_dir():
        shutil.rmtree(path)


def get_latest_checkpoint(checkpoint_dir: Union[str, Path], 
                         pattern: str = "*.pt") -> Optional[Path]:
    
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return None
    
    checkpoints = list(checkpoint_dir.glob(pattern))
    if not checkpoints:
        return None
    
    return max(checkpoints, key=lambda x: x.stat().st_mtime)


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params
    }


def format_time(seconds: float) -> str:
    days = int(seconds // 86400)
    hours = int((seconds % 86400) // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if days > 0:
        return f"{days}d {hours}h {minutes}m {seconds}s"
    elif hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"


def get_git_info() -> Dict[str, str]:
    try:
        commit_hash = subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode('ascii').strip()
        branch = subprocess.check_output(['git', 'rev-parse', '--abbrev-ref', 'HEAD']).decode('ascii').strip()
        return {
            'commit': commit_hash[:8],
            'branch': branch
        }
    except:
        return {
            'commit': 'unknown',
            'branch': 'unknown'
        }


class AverageMeter:
    def __init__(self, name: str = "Metric"):
        self.name = name
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0
    
    def __str__(self):
        return f"{self.name}: {self.avg:.4f}"


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.mode == 'min':
            score = -score
        
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
        
        return self.early_stop
    
    def reset(self):
        self.counter = 0
        self.best_score = None
        self.early_stop = False


def download_file(url: str, save_path: Union[str, Path], chunk_size: int = 8192):
    import requests
    from tqdm import tqdm
    
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(save_path, 'wb') as f:
        with tqdm(total=total_size, unit='B', unit_scale=True, desc=save_path.name) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    
    return save_path