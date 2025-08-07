export interface DetectionParameters {
  confidence: number;
  iou: number;
  maxDetections: number;
}

export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Detection {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox: BoundingBox;
}

export interface DetectionResult {
  image_id: string;
  detections: Detection[];
  num_detections: number;
  processing_time_ms: number;
  image_size: {
    width: number;
    height: number;
  };
}

export interface BatchDetectionResult {
  results: DetectionResult[];
  total_processing_time: number;
  successful_count: number;
  failed_count: number;
}

export interface ModelInfo {
  model_name: string;
  num_classes: number;
  class_names: Record<string, string>;
  input_size: number[];
  device: string;
  version: string;
}

export interface HealthStatus {
  status: 'healthy' | 'unhealthy';
  model_loaded: boolean;
  device: string;
  timestamp: string;
}

export interface ApiError {
  error: string;
  details?: string;
}

// Request types
export interface DetectRequest {
  image: File;
  confidence?: number;
  iou?: number;
  max_detections?: number;
}

export interface BatchDetectRequest {
  images: File[];
  confidence?: number;
  iou?: number;
  max_detections?: number;
}