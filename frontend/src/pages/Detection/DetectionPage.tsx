import React, { useState } from 'react';
import {
  Box,
  Paper,
  Typography,
  Accordion,
  AccordionSummary,
  AccordionDetails,
  Divider,
  Button,
  Chip,
  Card,
  CardContent,
  IconButton,
  Tooltip,
  CircularProgress,
  Alert,
  Stepper,
  Step,
  StepLabel,
  LinearProgress,
} from '@mui/material';
import {
  ExpandMore,
  Settings,
  Memory,
  Speed,
  Tune,
  Download,
  ZoomIn,
  Visibility,
  VisibilityOff,
  CloudUpload,
  Clear,
} from '@mui/icons-material';
import { FileUploadZone } from '../../components/upload/FileUploadZone';
import { ParameterControls } from '../../components/upload/ParameterControls';
import { DetectionResultsTable } from '../../components/detection/DetectionResultsTable';
import { ImageViewer } from '../../components/detection/ImageViewer';
import { useDetectionStore } from '../../stores/detectionStore';
import { useSystemStore } from '../../stores/systemStore';
import { DetectionAPI } from '../../services/api';
import toast from 'react-hot-toast';

export const DetectionPage: React.FC = () => {
  const [expandedPanel, setExpandedPanel] = useState<string>('upload');
  const [showAnnotations, setShowAnnotations] = useState(true);
  const [highlightedDetection, setHighlightedDetection] = useState<number | undefined>();
  const [processingStep, setProcessingStep] = useState<number>(0);
  
  // Store states
  const {
    currentImage,
    parameters,
    results,
    isProcessing,
    setImage,
    setParameters,
    processImage,
    reset,
  } = useDetectionStore();
  
  const { 
    modelInfo, 
    isOnline, 
    setOnline, 
    setModelInfo, 
    setHealthStatus,
    setConnectionError 
  } = useSystemStore();

  // Initialize system on component mount
  React.useEffect(() => {
    const initializeSystem = async () => {
      try {
        // Check API health
        const health = await DetectionAPI.getHealth();
        setHealthStatus(health);
        setOnline(true);
        
        // Get model info
        const info = await DetectionAPI.getModelInfo();
        setModelInfo(info);
        
        setConnectionError(null);
      } catch (error: any) {
        console.error('Failed to initialize system:', error);
        setOnline(false);
        setConnectionError(error.error || 'Failed to connect to API');
      }
    };

    initializeSystem();
  }, [setOnline, setModelInfo, setHealthStatus, setConnectionError]);

  const handlePanelChange = (panel: string) => (
    _event: React.SyntheticEvent,
    isExpanded: boolean
  ) => {
    setExpandedPanel(isExpanded ? panel : '');
  };

  const handleFileSelect = (file: File) => {
    setImage(file);
    setExpandedPanel('params');
    toast.success(`Image "${file.name}" uploaded successfully`);
  };

  const handleParameterChange = (param: string, value: number) => {
    setParameters({ ...parameters, [param]: value });
  };

  const handleDetectionRun = async () => {
    if (!currentImage) {
      toast.error('Please upload an image first');
      return;
    }
    
    try {
      setProcessingStep(0);
      toast.loading('Preparing image for detection...', { id: 'detection' });
      
      // Simulate processing steps for better UX
      setTimeout(() => {
        setProcessingStep(1);
        toast.loading('Running AI model inference...', { id: 'detection' });
      }, 500);
      
      setTimeout(() => {
        setProcessingStep(2);
        toast.loading('Processing detection results...', { id: 'detection' });
      }, 1000);
      
      await processImage();
      
      setProcessingStep(3);
      toast.success('Detection completed successfully!', { id: 'detection' });
      setExpandedPanel('');
    } catch (error) {
      toast.error('Detection failed. Please try again.', { id: 'detection' });
      setProcessingStep(0);
    }
  };

  const handleClear = () => {
    reset();
    setProcessingStep(0);
    setExpandedPanel('upload');
    toast.success('Cleared all data. Ready for new image.');
  };

  const handlePresetSelect = (preset: 'fast' | 'balanced' | 'accurate') => {
    const presets = {
      fast: { confidence: 0.5, iou: 0.6, maxDetections: 100 },
      balanced: { confidence: 0.25, iou: 0.45, maxDetections: 300 },
      accurate: { confidence: 0.1, iou: 0.3, maxDetections: 1000 }
    };
    
    setParameters(presets[preset]);
    toast.success(`Applied ${preset} detection preset`);
  };

  const formatFileSize = (bytes: number): string => {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  };

  return (
    <Box sx={{ display: 'flex', height: 'calc(100vh - 64px)', gap: 2, p: 2 }}>
      {/* Left Panel - Configuration */}
      <Box sx={{ width: 400, display: 'flex', flexDirection: 'column' }}>
        <Paper sx={{ flex: 1, p: 2, overflow: 'auto' }}>
          <Typography variant="h5" gutterBottom sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
            <Settings color="primary" />
            Detection Configuration
          </Typography>

          {/* API Status */}
          {!isOnline && (
            <Alert severity="warning" sx={{ mb: 2 }}>
              API connection unavailable. Check backend status.
            </Alert>
          )}

          {/* Upload Section */}
          <Accordion 
            expanded={expandedPanel === 'upload'} 
            onChange={handlePanelChange('upload')}
            sx={{ mb: 1 }}
          >
            <AccordionSummary expandIcon={<ExpandMore />}>
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                <CloudUpload color="primary" />
                <Typography variant="h6">Image Upload</Typography>
                {currentImage && (
                  <Chip label="✓" color="success" size="small" sx={{ ml: 1 }} />
                )}
              </Box>
            </AccordionSummary>
            <AccordionDetails>
              <FileUploadZone 
                onFileSelect={handleFileSelect}
                disabled={isProcessing}
              />
              
              {/* Selected Image Info */}
              {currentImage && (
                <Card variant="outlined" sx={{ mt: 2 }}>
                  <CardContent sx={{ py: 1.5 }}>
                    <Typography variant="subtitle2" gutterBottom>
                      Current Image: {currentImage.name}
                    </Typography>
                    <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap' }}>
                      <Chip label={formatFileSize(currentImage.size)} size="small" />
                      <Chip label={currentImage.type.split('/')[1].toUpperCase()} size="small" />
                    </Box>
                  </CardContent>
                </Card>
              )}
            </AccordionDetails>
          </Accordion>

          {/* Model Information */}
          <Accordion 
            expanded={expandedPanel === 'model'} 
            onChange={handlePanelChange('model')}
            sx={{ mb: 1 }}
          >
            <AccordionSummary expandIcon={<ExpandMore />}>
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                <Memory color="primary" />
                <Typography variant="h6">Model Information</Typography>
              </Box>
            </AccordionSummary>
            <AccordionDetails>
              <Card variant="outlined">
                <CardContent sx={{ py: 2 }}>
                  <Typography variant="subtitle2" gutterBottom>
                    Active Model
                  </Typography>
                  {modelInfo ? (
                    <>
                      <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 1 }}>
                        <Typography variant="body2">Model:</Typography>
                        <Typography variant="body2" fontWeight={500}>{modelInfo.model_name}</Typography>
                      </Box>
                      <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 1 }}>
                        <Typography variant="body2">Classes:</Typography>
                        <Typography variant="body2" fontWeight={500}>{modelInfo.num_classes}</Typography>
                      </Box>
                      {modelInfo.input_size && modelInfo.input_size.length >= 2 && (
                        <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 1 }}>
                          <Typography variant="body2">Input Size:</Typography>
                          <Typography variant="body2" fontWeight={500}>
                            {modelInfo.input_size[0]}×{modelInfo.input_size[1]}
                          </Typography>
                        </Box>
                      )}
                      <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                        <Typography variant="body2">Device:</Typography>
                        <Chip 
                          label={modelInfo.device.toUpperCase()} 
                          color={modelInfo.device.includes('cuda') ? 'success' : 'default'} 
                          size="small" 
                        />
                      </Box>
                    </>
                  ) : (
                    <Typography variant="body2" color="text.secondary">
                      Model information unavailable
                    </Typography>
                  )}
                </CardContent>
              </Card>
            </AccordionDetails>
          </Accordion>

          {/* Detection Parameters */}
          <Accordion 
            expanded={expandedPanel === 'params'} 
            onChange={handlePanelChange('params')}
            sx={{ mb: 1 }}
          >
            <AccordionSummary expandIcon={<ExpandMore />}>
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                <Tune color="primary" />
                <Typography variant="h6">Detection Parameters</Typography>
              </Box>
            </AccordionSummary>
            <AccordionDetails>
              <ParameterControls
                parameters={parameters}
                onChange={handleParameterChange}
                disabled={isProcessing}
              />
            </AccordionDetails>
          </Accordion>

          <Divider sx={{ my: 2 }} />

          {/* Parameter Presets */}
          <Box sx={{ mb: 2 }}>
            <Typography variant="subtitle2" gutterBottom>
              Quick Presets
            </Typography>
            <Box sx={{ display: 'flex', gap: 1 }}>
              <Button 
                variant="outlined" 
                size="small"
                onClick={() => handlePresetSelect('fast')}
                disabled={isProcessing}
                sx={{ flex: 1, fontSize: '0.75rem' }}
              >
                Fast
              </Button>
              <Button 
                variant="outlined" 
                size="small"
                onClick={() => handlePresetSelect('balanced')}
                disabled={isProcessing}
                sx={{ flex: 1, fontSize: '0.75rem' }}
              >
                Balanced
              </Button>
              <Button 
                variant="outlined" 
                size="small"
                onClick={() => handlePresetSelect('accurate')}
                disabled={isProcessing}
                sx={{ flex: 1, fontSize: '0.75rem' }}
              >
                Accurate
              </Button>
            </Box>
          </Box>

          {/* Action Buttons */}
          <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
            <Button 
              variant="contained" 
              size="large" 
              startIcon={isProcessing ? <CircularProgress size={20} /> : <Speed />}
              fullWidth
              sx={{ py: 1.5 }}
              onClick={handleDetectionRun}
              disabled={!currentImage || isProcessing || !isOnline}
            >
              {isProcessing ? 'Processing...' : 'Run Detection'}
            </Button>
            
            <Button 
              variant="outlined" 
              startIcon={<Clear />}
              fullWidth
              onClick={handleClear}
              disabled={isProcessing}
              sx={{ 
                color: 'text.secondary',
                borderColor: 'divider',
                '&:hover': {
                  borderColor: 'text.secondary',
                  backgroundColor: 'action.hover'
                }
              }}
            >
              Clear & Start Over
            </Button>
          </Box>
        </Paper>
      </Box>

      {/* Right Panel - Results */}
      <Box sx={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
        <Paper sx={{ flex: 1, p: 2, display: 'flex', flexDirection: 'column' }}>
          <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 2 }}>
            <Typography variant="h5">Detection Results</Typography>
            <Box sx={{ display: 'flex', gap: 1 }}>
              <Tooltip title="Toggle annotations">
                <IconButton onClick={() => setShowAnnotations(!showAnnotations)}>
                  {showAnnotations ? <Visibility /> : <VisibilityOff />}
                </IconButton>
              </Tooltip>
              <Tooltip title="Zoom image">
                <IconButton disabled={!results}>
                  <ZoomIn />
                </IconButton>
              </Tooltip>
              <Tooltip title="Download results">
                <IconButton disabled={!results}>
                  <Download />
                </IconButton>
              </Tooltip>
            </Box>
          </Box>

          {/* Image Display Area */}
          <Box sx={{ flex: 1, mb: 2, minHeight: 400 }}>
            <Card sx={{ height: '100%', overflow: 'hidden' }}>
              {currentImage && !isProcessing && !results ? (
                <Box sx={{ height: '100%', position: 'relative' }}>
                  <ImageViewer
                    imageFile={currentImage}
                    detections={[]}
                    showAnnotations={false}
                  />
                  <Box
                    sx={{
                      position: 'absolute',
                      bottom: 20,
                      left: '50%',
                      transform: 'translateX(-50%)',
                      bgcolor: 'rgba(0,0,0,0.7)',
                      color: 'white',
                      px: 2,
                      py: 1,
                      borderRadius: 1,
                    }}
                  >
                    <Typography variant="body2">
                      Click "Run Detection" to analyze this image
                    </Typography>
                  </Box>
                </Box>
              ) : isProcessing ? (
                <Box sx={{ height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                  <Box sx={{ textAlign: 'center', width: '80%', maxWidth: 400 }}>
                    <CircularProgress size={60} sx={{ mb: 3 }} />
                    <Typography variant="h6" color="text.secondary" gutterBottom>
                      Processing image...
                    </Typography>
                    
                    {/* Progress Stepper */}
                    <Stepper activeStep={processingStep} sx={{ mt: 3 }}>
                      <Step>
                        <StepLabel>Preparing</StepLabel>
                      </Step>
                      <Step>
                        <StepLabel>AI Inference</StepLabel>
                      </Step>
                      <Step>
                        <StepLabel>Processing Results</StepLabel>
                      </Step>
                      <Step>
                        <StepLabel>Complete</StepLabel>
                      </Step>
                    </Stepper>
                    
                    {/* Progress Bar */}
                    <Box sx={{ mt: 3 }}>
                      <LinearProgress 
                        variant="determinate" 
                        value={(processingStep / 3) * 100} 
                        sx={{ height: 6, borderRadius: 3 }}
                      />
                      <Typography variant="caption" color="text.secondary" sx={{ mt: 1, display: 'block' }}>
                        {Math.round((processingStep / 3) * 100)}% Complete
                      </Typography>
                    </Box>
                  </Box>
                </Box>
              ) : results && currentImage ? (
                <Box sx={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
                  {/* Results Summary */}
                  <Box sx={{ p: 2, borderBottom: 1, borderColor: 'divider' }}>
                    <Box sx={{ display: 'flex', gap: 1, justifyContent: 'center', flexWrap: 'wrap' }}>
                      <Chip 
                        label={`${results.detections.length} objects detected`} 
                        color="success" 
                        size="small"
                      />
                      <Chip 
                        label={`Processing time: ${results.processing_time_ms.toFixed(1)}ms`} 
                        color="info" 
                        size="small"
                      />
                      {results.detections.length > 0 && (
                        <Chip 
                          label={`Confidence range: ${Math.min(...results.detections.map(d => d.confidence * 100)).toFixed(0)}-${Math.max(...results.detections.map(d => d.confidence * 100)).toFixed(0)}%`}
                          color="warning" 
                          size="small"
                        />
                      )}
                    </Box>
                  </Box>
                  
                  {/* Image Viewer */}
                  <Box sx={{ flex: 1 }}>
                    <ImageViewer
                      imageFile={currentImage}
                      detections={results.detections}
                      highlightedDetection={highlightedDetection}
                      onDetectionClick={(detection, index) => {
                        setHighlightedDetection(index);
                        toast(`Highlighted ${detection.class_name} detection`);
                      }}
                      showAnnotations={showAnnotations}
                      onToggleAnnotations={() => setShowAnnotations(!showAnnotations)}
                    />
                  </Box>
                </Box>
              ) : (
                <Box sx={{ height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                  <Typography variant="h6" color="text.secondary">
                    Upload an image to get started
                  </Typography>
                </Box>
              )}
            </Card>
          </Box>

          {/* Results Table */}
          {results && (
            <Box sx={{ minHeight: 200 }}>
              <Typography variant="h6" gutterBottom>
                Detected Objects ({results.detections.length})
              </Typography>
              <DetectionResultsTable 
                detections={results.detections}
                highlightedDetection={highlightedDetection}
                onDetectionClick={(detection, index) => {
                  setHighlightedDetection(index);
                  toast(`Highlighted ${detection.class_name} detection`);
                }}
              />
            </Box>
          )}
        </Paper>
      </Box>
    </Box>
  );
};