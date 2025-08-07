import React from 'react';
import {
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Paper,
  Chip,
  Typography,
  IconButton,
  Tooltip,
  Box,
} from '@mui/material';
import {
  ZoomIn,
  ContentCopy,
} from '@mui/icons-material';
import type { Detection } from '../../types/api';

interface DetectionResultsTableProps {
  detections: Detection[];
  highlightedDetection?: number;
  onDetectionClick?: (detection: Detection, index: number) => void;
}

export const DetectionResultsTable: React.FC<DetectionResultsTableProps> = ({
  detections,
  highlightedDetection,
  onDetectionClick,
}) => {
  const handleCopyBbox = (bbox: any) => {
    const bboxString = `[${bbox.x1}, ${bbox.y1}, ${bbox.x2}, ${bbox.y2}]`;
    navigator.clipboard.writeText(bboxString);
  };

  const formatConfidence = (confidence: number) => {
    return `${(confidence * 100).toFixed(1)}%`;
  };

  const getConfidenceColor = (confidence: number) => {
    if (confidence >= 0.8) return 'success';
    if (confidence >= 0.6) return 'warning';
    return 'error';
  };

  if (detections.length === 0) {
    return (
      <Box sx={{ textAlign: 'center', py: 4 }}>
        <Typography variant="body1" color="text.secondary">
          No objects detected in this image.
        </Typography>
        <Typography variant="body2" color="text.secondary" sx={{ mt: 1 }}>
          Try adjusting the confidence threshold to see more detections.
        </Typography>
      </Box>
    );
  }

  return (
    <TableContainer component={Paper} variant="outlined" sx={{ maxHeight: 400 }}>
      <Table size="small" stickyHeader>
        <TableHead>
          <TableRow>
            <TableCell>#</TableCell>
            <TableCell>Class</TableCell>
            <TableCell align="right">Confidence</TableCell>
            <TableCell align="center">Bounding Box</TableCell>
            <TableCell align="center">Actions</TableCell>
          </TableRow>
        </TableHead>
        <TableBody>
          {detections.map((detection, index) => (
            <TableRow 
              key={index} 
              hover
              selected={highlightedDetection === index}
              sx={{ 
                cursor: onDetectionClick ? 'pointer' : 'default',
                backgroundColor: highlightedDetection === index ? 'primary.50' : 'inherit',
                '&:hover': onDetectionClick ? { backgroundColor: highlightedDetection === index ? 'primary.100' : 'action.hover' } : {},
                '&.Mui-selected': {
                  backgroundColor: 'primary.50',
                  '&:hover': {
                    backgroundColor: 'primary.100',
                  }
                }
              }}
              onClick={() => onDetectionClick?.(detection, index)}
            >
              <TableCell>
                <Typography variant="body2" fontWeight={500}>
                  {index + 1}
                </Typography>
              </TableCell>
              <TableCell>
                <Chip 
                  label={detection.class_name} 
                  size="small" 
                  color="primary" 
                  variant="outlined"
                  sx={{ fontWeight: 500 }}
                />
              </TableCell>
              <TableCell align="right">
                <Chip
                  label={formatConfidence(detection.confidence)}
                  size="small"
                  color={getConfidenceColor(detection.confidence)}
                  variant="filled"
                />
              </TableCell>
              <TableCell align="center">
                <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 1 }}>
                  <Typography 
                    variant="body2" 
                    sx={{ 
                      fontFamily: 'monospace',
                      fontSize: '0.75rem',
                      whiteSpace: 'nowrap'
                    }}
                  >
                    [{detection.bbox.x1}, {detection.bbox.y1}, {detection.bbox.x2}, {detection.bbox.y2}]
                  </Typography>
                  <Tooltip title="Copy coordinates">
                    <IconButton 
                      size="small" 
                      onClick={(e) => {
                        e.stopPropagation();
                        handleCopyBbox(detection.bbox);
                      }}
                    >
                      <ContentCopy fontSize="small" />
                    </IconButton>
                  </Tooltip>
                </Box>
              </TableCell>
              <TableCell align="center">
                {onDetectionClick && (
                  <Tooltip title="Highlight in image">
                    <IconButton size="small">
                      <ZoomIn fontSize="small" />
                    </IconButton>
                  </Tooltip>
                )}
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </TableContainer>
  );
};