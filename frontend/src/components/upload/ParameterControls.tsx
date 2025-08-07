import React from 'react';
import {
  Box,
  Typography,
  Slider,
  TextField,
  Tooltip,
  IconButton,
  Divider,
} from '@mui/material';
import {
  Info,
  RestartAlt,
} from '@mui/icons-material';
import type { DetectionParameters } from '../../types/api';

interface ParameterControlsProps {
  parameters: DetectionParameters;
  onChange: (param: string, value: number) => void;
  disabled?: boolean;
}

const DEFAULT_PARAMETERS: DetectionParameters = {
  confidence: 0.25,
  iou: 0.45,
  maxDetections: 300,
};

export const ParameterControls: React.FC<ParameterControlsProps> = ({
  parameters,
  onChange,
  disabled = false,
}) => {
  const handleSliderChange = (key: string) => (
    _: Event,
    value: number | number[]
  ) => {
    onChange(key, value as number);
  };

  const handleTextFieldChange = (key: string) => (
    event: React.ChangeEvent<HTMLInputElement>
  ) => {
    const value = parseFloat(event.target.value);
    if (!isNaN(value)) {
      onChange(key, value);
    }
  };

  const handleReset = () => {
    onChange('confidence', DEFAULT_PARAMETERS.confidence);
    onChange('iou', DEFAULT_PARAMETERS.iou);
    onChange('max_detections', DEFAULT_PARAMETERS.maxDetections);
  };

  return (
    <Box>
      <Box sx={{ display: 'flex', alignItems: 'center', mb: 2 }}>
        <Typography variant="subtitle1" sx={{ flexGrow: 1 }}>
          Parameters
        </Typography>
        <Tooltip title="Reset to defaults">
          <IconButton onClick={handleReset} disabled={disabled} size="small">
            <RestartAlt />
          </IconButton>
        </Tooltip>
      </Box>

      {/* Confidence Threshold */}
      <Box sx={{ mb: 3 }}>
        <Box sx={{ display: 'flex', alignItems: 'center', mb: 1 }}>
          <Typography variant="subtitle2" sx={{ flexGrow: 1 }}>
            Confidence Threshold
          </Typography>
          <Tooltip title="Only show detections with confidence above this threshold. Higher values = fewer, more confident detections.">
            <IconButton size="small">
              <Info fontSize="small" />
            </IconButton>
          </Tooltip>
        </Box>
        
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
          <Slider
            value={parameters.confidence}
            onChange={handleSliderChange('confidence')}
            min={0.0}
            max={1.0}
            step={0.05}
            disabled={disabled}
            valueLabelDisplay="auto"
            valueLabelFormat={(value) => value.toFixed(2)}
            sx={{ flexGrow: 1 }}
          />
          <TextField
            value={parameters.confidence.toFixed(2)}
            onChange={handleTextFieldChange('confidence')}
            disabled={disabled}
            size="small"
            sx={{ width: 120 }}
            inputProps={{
              min: 0,
              max: 1,
              step: 0.05,
              type: 'number',
            }}
          />
        </Box>
      </Box>

      <Divider sx={{ my: 2 }} />

      {/* IoU Threshold */}
      <Box sx={{ mb: 3 }}>
        <Box sx={{ display: 'flex', alignItems: 'center', mb: 1 }}>
          <Typography variant="subtitle2" sx={{ flexGrow: 1 }}>
            IoU Threshold
          </Typography>
          <Tooltip title="Intersection over Union threshold for Non-Maximum Suppression. Higher values = fewer duplicate detections removed.">
            <IconButton size="small">
              <Info fontSize="small" />
            </IconButton>
          </Tooltip>
        </Box>
        
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
          <Slider
            value={parameters.iou}
            onChange={handleSliderChange('iou')}
            min={0.0}
            max={1.0}
            step={0.05}
            disabled={disabled}
            valueLabelDisplay="auto"
            valueLabelFormat={(value) => value.toFixed(2)}
            sx={{ flexGrow: 1 }}
          />
          <TextField
            value={parameters.iou.toFixed(2)}
            onChange={handleTextFieldChange('iou')}
            disabled={disabled}
            size="small"
            sx={{ width: 120 }}
            inputProps={{
              min: 0,
              max: 1,
              step: 0.05,
              type: 'number',
            }}
          />
        </Box>
      </Box>

      <Divider sx={{ my: 2 }} />

      {/* Max Detections */}
      <Box>
        <Box sx={{ display: 'flex', alignItems: 'center', mb: 1 }}>
          <Typography variant="subtitle2" sx={{ flexGrow: 1 }}>
            Maximum Detections
          </Typography>
          <Tooltip title="Maximum number of objects to detect in the image. Lower values improve processing speed.">
            <IconButton size="small">
              <Info fontSize="small" />
            </IconButton>
          </Tooltip>
        </Box>
        
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
          <Slider
            value={parameters.maxDetections}
            onChange={handleSliderChange('maxDetections')}
            min={1}
            max={1000}
            step={10}
            disabled={disabled}
            valueLabelDisplay="auto"
            marks={[
              { value: 50, label: '50' },
              { value: 300, label: '300' },
              { value: 1000, label: '1000' },
            ]}
            sx={{ flexGrow: 1 }}
          />
          <TextField
            value={parameters.maxDetections}
            onChange={handleTextFieldChange('maxDetections')}
            disabled={disabled}
            size="small"
            sx={{ width: 120 }}
            inputProps={{
              min: 1,
              max: 1000,
              step: 10,
              type: 'number',
            }}
          />
        </Box>
      </Box>

      {/* Parameter Summary */}
      <Box sx={{ mt: 3, p: 2, bgcolor: 'grey.50', borderRadius: 1 }}>
        <Typography variant="caption" color="text.secondary">
          Current settings will detect objects with {(parameters.confidence * 100).toFixed(0)}% 
          confidence or higher, remove overlapping detections with {(parameters.iou * 100).toFixed(0)}% 
          IoU threshold, and show up to {parameters.maxDetections} objects.
        </Typography>
      </Box>
    </Box>
  );
};