import { create } from 'zustand';
import { DetectionAPI } from '../services/api';
import type { DetectionResult, DetectionParameters, ModelInfo, HealthStatus } from '../types/api';

interface DetectionState {
  // Current detection state
  currentImage: File | null;
  imagePreview: string | null;
  parameters: DetectionParameters;
  results: DetectionResult | null;
  annotatedImageUrl: string | null;
  isProcessing: boolean;
  error: string | null;

  // System information
  modelInfo: ModelInfo | null;
  healthStatus: HealthStatus | null;
  isLoadingSystemInfo: boolean;

  // Actions
  setImage: (file: File) => void;
  setParameters: (params: Partial<DetectionParameters>) => void;
  setResults: (results: DetectionResult | null) => void;
  setAnnotatedImageUrl: (url: string | null) => void;
  setProcessing: (processing: boolean) => void;
  setError: (error: string | null) => void;
  setModelInfo: (info: ModelInfo | null) => void;
  setHealthStatus: (status: HealthStatus | null) => void;
  setLoadingSystemInfo: (loading: boolean) => void;
  processImage: () => Promise<void>;
  clearResults: () => void;
  reset: () => void;
}

const defaultParameters: DetectionParameters = {
  confidence: 0.25,
  iou: 0.45,
  maxDetections: 300,
};

export const useDetectionStore = create<DetectionState>((set, get) => ({
  // Initial state
  currentImage: null,
  imagePreview: null,
  parameters: defaultParameters,
  results: null,
  annotatedImageUrl: null,
  isProcessing: false,
  error: null,
  modelInfo: null,
  healthStatus: null,
  isLoadingSystemInfo: false,

  // Actions
  setImage: (file: File) => {
    // Create preview URL
    const previewUrl = URL.createObjectURL(file);
    
    // Clean up previous preview URL
    const currentPreview = get().imagePreview;
    if (currentPreview) {
      URL.revokeObjectURL(currentPreview);
    }

    set({
      currentImage: file,
      imagePreview: previewUrl,
      results: null,
      annotatedImageUrl: null,
      error: null,
    });
  },

  setParameters: (params: Partial<DetectionParameters>) =>
    set(state => ({
      parameters: { ...state.parameters, ...params },
    })),

  setResults: (results: DetectionResult | null) =>
    set({ results }),

  setAnnotatedImageUrl: (url: string | null) => {
    // Clean up previous annotated image URL
    const currentUrl = get().annotatedImageUrl;
    if (currentUrl && currentUrl !== url) {
      URL.revokeObjectURL(currentUrl);
    }
    set({ annotatedImageUrl: url });
  },

  setProcessing: (processing: boolean) =>
    set({ isProcessing: processing }),

  setError: (error: string | null) =>
    set({ error }),

  setModelInfo: (info: ModelInfo | null) =>
    set({ modelInfo: info }),

  setHealthStatus: (status: HealthStatus | null) =>
    set({ healthStatus: status }),

  setLoadingSystemInfo: (loading: boolean) =>
    set({ isLoadingSystemInfo: loading }),

  processImage: async () => {
    const { currentImage, parameters } = get();
    
    if (!currentImage) {
      throw new Error('No image selected');
    }

    set({ isProcessing: true, error: null });

    try {
      const result = await DetectionAPI.detectImage({
        image: currentImage,
        confidence: parameters.confidence,
        iou: parameters.iou,
        max_detections: parameters.maxDetections,
      });

      set({
        results: result,
        isProcessing: false,
      });
    } catch (error: any) {
      set({
        error: error.error || 'Detection failed',
        isProcessing: false,
      });
      throw error;
    }
  },

  clearResults: () =>
    set({
      results: null,
      annotatedImageUrl: null,
      error: null,
    }),

  reset: () => {
    const { imagePreview, annotatedImageUrl } = get();
    
    // Clean up URLs
    if (imagePreview) URL.revokeObjectURL(imagePreview);
    if (annotatedImageUrl) URL.revokeObjectURL(annotatedImageUrl);

    set({
      currentImage: null,
      imagePreview: null,
      parameters: defaultParameters,
      results: null,
      annotatedImageUrl: null,
      isProcessing: false,
      error: null,
    });
  },
}));