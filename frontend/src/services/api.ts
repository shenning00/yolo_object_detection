import axios from 'axios';
import type {
  DetectionResult,
  BatchDetectionResult,
  ModelInfo,
  HealthStatus,
  DetectRequest,
  BatchDetectRequest,
  ApiError,
} from '../types/api';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api';

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000, // 30 seconds
  headers: {
    'Content-Type': 'multipart/form-data',
  },
});

// Add response interceptor for error handling
api.interceptors.response.use(
  response => response,
  error => {
    const apiError: ApiError = {
      error: error.response?.data?.error || error.message || 'An unexpected error occurred',
      details: error.response?.data?.details,
    };
    throw apiError;
  }
);

export class DetectionAPI {
  /**
   * Health check endpoint
   */
  static async getHealth(): Promise<HealthStatus> {
    const response = await api.get('/health');
    return response.data;
  }

  /**
   * Get model information
   */
  static async getModelInfo(): Promise<ModelInfo> {
    const response = await api.get('/model/info');
    return response.data;
  }

  /**
   * Single image detection
   */
  static async detectImage(request: DetectRequest): Promise<DetectionResult> {
    const formData = new FormData();
    formData.append('file', request.image);
    
    if (request.confidence !== undefined) {
      formData.append('conf_threshold', request.confidence.toString());
    }
    if (request.iou !== undefined) {
      formData.append('iou_threshold', request.iou.toString());
    }
    if (request.max_detections !== undefined) {
      formData.append('max_detections', request.max_detections.toString());
    }

    const response = await api.post('/detect', formData);
    return response.data;
  }

  /**
   * Batch image detection
   */
  static async detectBatch(request: BatchDetectRequest): Promise<BatchDetectionResult> {
    const formData = new FormData();
    
    request.images.forEach((image) => {
      formData.append(`files`, image);
    });
    
    if (request.confidence !== undefined) {
      formData.append('conf_threshold', request.confidence.toString());
    }
    if (request.iou !== undefined) {
      formData.append('iou_threshold', request.iou.toString());
    }
    if (request.max_detections !== undefined) {
      formData.append('max_detections', request.max_detections.toString());
    }

    const response = await api.post('/detect/batch', formData);
    return response.data;
  }

  /**
   * Get annotated image with detections drawn
   */
  static async getAnnotatedImage(request: DetectRequest): Promise<Blob> {
    const formData = new FormData();
    formData.append('file', request.image);
    
    if (request.confidence !== undefined) {
      formData.append('conf_threshold', request.confidence.toString());
    }
    if (request.iou !== undefined) {
      formData.append('iou_threshold', request.iou.toString());
    }
    if (request.max_detections !== undefined) {
      formData.append('max_detections', request.max_detections.toString());
    }

    const response = await api.post('/detect/annotated', formData, {
      responseType: 'blob',
    });
    return response.data;
  }

  /**
   * Check if API is available
   */
  static async isAvailable(): Promise<boolean> {
    try {
      await this.getHealth();
      return true;
    } catch {
      return false;
    }
  }
}