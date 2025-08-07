import React, { useState, useEffect, useRef } from 'react';
import { Stage, Layer, Image as KonvaImage, Rect, Text, Group } from 'react-konva';
import {
  Box,
  IconButton,
  Tooltip,
  ButtonGroup,
  Paper,
  Typography,
  Slider,
} from '@mui/material';
import {
  ZoomIn,
  ZoomOut,
  CenterFocusStrong,
  Visibility,
  VisibilityOff,
} from '@mui/icons-material';
import type { Detection } from '../../types/api';

interface ImageViewerProps {
  imageFile: File;
  detections: Detection[];
  highlightedDetection?: number;
  onDetectionClick?: (detection: Detection, index: number) => void;
  showAnnotations?: boolean;
  onToggleAnnotations?: () => void;
}

interface ImageDimensions {
  width: number;
  height: number;
  scale: number;
  x: number;
  y: number;
}

const COLORS = [
  '#FF5722', '#2196F3', '#4CAF50', '#FF9800', '#9C27B0',
  '#F44336', '#00BCD4', '#8BC34A', '#FFC107', '#3F51B5',
];

export const ImageViewer: React.FC<ImageViewerProps> = ({
  imageFile,
  detections,
  highlightedDetection,
  onDetectionClick,
  showAnnotations = true,
  onToggleAnnotations,
}) => {
  const [imageObj, setImageObj] = useState<HTMLImageElement | null>(null);
  const [dimensions, setDimensions] = useState<ImageDimensions>({
    width: 800,
    height: 600,
    scale: 1,
    x: 0,
    y: 0,
  });
  const [containerSize, setContainerSize] = useState({ width: 800, height: 600 });
  const stageRef = useRef<any>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  // Load image when file changes
  useEffect(() => {
    if (imageFile) {
      const img = new window.Image();
      img.onload = () => {
        setImageObj(img);
        // Calculate initial scale to fit container
        if (containerRef.current) {
          const containerWidth = containerRef.current.offsetWidth - 20;
          const containerHeight = containerRef.current.offsetHeight - 100; // Account for controls
          
          const scaleX = containerWidth / img.width;
          const scaleY = containerHeight / img.height;
          const initialScale = Math.min(scaleX, scaleY, 1); // Don't scale up initially
          
          setDimensions({
            width: img.width,
            height: img.height,
            scale: initialScale,
            x: (containerWidth - img.width * initialScale) / 2,
            y: (containerHeight - img.height * initialScale) / 2,
          });
        }
      };
      img.src = URL.createObjectURL(imageFile);
    }
  }, [imageFile]);

  // Handle container resize
  useEffect(() => {
    const updateContainerSize = () => {
      if (containerRef.current) {
        setContainerSize({
          width: containerRef.current.offsetWidth,
          height: containerRef.current.offsetHeight,
        });
      }
    };

    updateContainerSize();
    window.addEventListener('resize', updateContainerSize);
    return () => window.removeEventListener('resize', updateContainerSize);
  }, []);

  const handleZoom = (factor: number) => {
    const stage = stageRef.current;
    if (!stage || !imageObj) return;

    const pointer = stage.getPointerPosition() || { x: containerSize.width / 2, y: containerSize.height / 2 };
    const mousePointTo = {
      x: (pointer.x - dimensions.x) / dimensions.scale,
      y: (pointer.y - dimensions.y) / dimensions.scale,
    };

    const newScale = Math.max(0.1, Math.min(5, dimensions.scale * factor));
    const newPos = {
      x: pointer.x - mousePointTo.x * newScale,
      y: pointer.y - mousePointTo.y * newScale,
    };

    setDimensions(prev => ({
      ...prev,
      scale: newScale,
      x: newPos.x,
      y: newPos.y,
    }));
  };

  const handleReset = () => {
    if (!imageObj) return;
    
    const containerWidth = containerSize.width - 20;
    const containerHeight = containerSize.height - 100;
    
    const scaleX = containerWidth / imageObj.width;
    const scaleY = containerHeight / imageObj.height;
    const initialScale = Math.min(scaleX, scaleY, 1);
    
    setDimensions({
      width: imageObj.width,
      height: imageObj.height,
      scale: initialScale,
      x: (containerWidth - imageObj.width * initialScale) / 2,
      y: (containerHeight - imageObj.height * initialScale) / 2,
    });
  };

  const handleDragEnd = (e: any) => {
    setDimensions(prev => ({
      ...prev,
      x: e.target.x(),
      y: e.target.y(),
    }));
  };

  const getDetectionColor = (index: number) => {
    return COLORS[index % COLORS.length];
  };

  const renderBoundingBoxes = () => {
    if (!showAnnotations || !imageObj) return null;

    return detections.map((detection, index) => {
      const color = getDetectionColor(index);
      const isHighlighted = highlightedDetection === index;
      const opacity = isHighlighted ? 1 : 0.8;
      const strokeWidth = isHighlighted ? 3 : 2;

      // Calculate box coordinates relative to image
      const boxWidth = detection.bbox.x2 - detection.bbox.x1;
      const boxHeight = detection.bbox.y2 - detection.bbox.y1;

      return (
        <Group key={index}>
          {/* Bounding box rectangle */}
          <Rect
            x={detection.bbox.x1}
            y={detection.bbox.y1}
            width={boxWidth}
            height={boxHeight}
            stroke={color}
            strokeWidth={strokeWidth}
            fill="transparent"
            opacity={opacity}
            onClick={() => onDetectionClick?.(detection, index)}
            onTap={() => onDetectionClick?.(detection, index)}
          />
          
          {/* Label background */}
          <Rect
            x={detection.bbox.x1}
            y={detection.bbox.y1 - 25}
            width={Math.max(100, detection.class_name.length * 8 + 40)}
            height={20}
            fill={color}
            opacity={0.8}
            cornerRadius={2}
          />
          
          {/* Label text */}
          <Text
            x={detection.bbox.x1 + 4}
            y={detection.bbox.y1 - 22}
            text={`${detection.class_name} ${(detection.confidence * 100).toFixed(1)}%`}
            fontSize={12}
            fontFamily="Arial"
            fill="white"
            onClick={() => onDetectionClick?.(detection, index)}
            onTap={() => onDetectionClick?.(detection, index)}
          />
        </Group>
      );
    });
  };

  if (!imageObj) {
    return (
      <Box
        ref={containerRef}
        sx={{
          height: '100%',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          minHeight: 400,
        }}
      >
        <Typography variant="h6" color="text.secondary">
          Loading image...
        </Typography>
      </Box>
    );
  }

  return (
    <Box ref={containerRef} sx={{ height: '100%', position: 'relative' }}>
      {/* Controls */}
      <Paper
        sx={{
          position: 'absolute',
          top: 10,
          right: 10,
          zIndex: 10,
          p: 1,
          display: 'flex',
          gap: 1,
          alignItems: 'center',
        }}
      >
        <ButtonGroup size="small" variant="outlined">
          <Tooltip title="Zoom In">
            <IconButton onClick={() => handleZoom(1.2)} size="small">
              <ZoomIn />
            </IconButton>
          </Tooltip>
          <Tooltip title="Zoom Out">
            <IconButton onClick={() => handleZoom(0.8)} size="small">
              <ZoomOut />
            </IconButton>
          </Tooltip>
          <Tooltip title="Reset View">
            <IconButton onClick={handleReset} size="small">
              <CenterFocusStrong />
            </IconButton>
          </Tooltip>
        </ButtonGroup>

        {onToggleAnnotations && (
          <Tooltip title={showAnnotations ? "Hide Annotations" : "Show Annotations"}>
            <IconButton onClick={onToggleAnnotations} size="small">
              {showAnnotations ? <Visibility /> : <VisibilityOff />}
            </IconButton>
          </Tooltip>
        )}

        <Typography variant="caption" sx={{ ml: 1 }}>
          {Math.round(dimensions.scale * 100)}%
        </Typography>
      </Paper>

      {/* Zoom slider */}
      <Paper
        sx={{
          position: 'absolute',
          bottom: 10,
          left: 10,
          zIndex: 10,
          p: 2,
          width: 200,
        }}
      >
        <Typography variant="caption" gutterBottom>
          Zoom: {Math.round(dimensions.scale * 100)}%
        </Typography>
        <Slider
          value={dimensions.scale}
          min={0.1}
          max={3}
          step={0.1}
          onChange={(_, value) => {
            const newScale = value as number;
            setDimensions(prev => ({
              ...prev,
              scale: newScale,
            }));
          }}
          size="small"
        />
      </Paper>

      {/* Konva Stage */}
      <Stage
        ref={stageRef}
        width={containerSize.width}
        height={containerSize.height - 60} // Account for controls
        scaleX={dimensions.scale}
        scaleY={dimensions.scale}
        x={dimensions.x}
        y={dimensions.y}
        draggable
        onDragEnd={handleDragEnd}
        onWheel={(e) => {
          e.evt.preventDefault();
          const scaleBy = 1.1;
          const stage = e.target.getStage();
          if (!stage) return;
          
          const pointer = stage.getPointerPosition();
          if (!pointer) return;
          
          const mousePointTo = {
            x: (pointer.x - dimensions.x) / dimensions.scale,
            y: (pointer.y - dimensions.y) / dimensions.scale,
          };

          const newScale = e.evt.deltaY > 0 
            ? Math.max(0.1, dimensions.scale / scaleBy)
            : Math.min(5, dimensions.scale * scaleBy);

          const newPos = {
            x: pointer.x - mousePointTo.x * newScale,
            y: pointer.y - mousePointTo.y * newScale,
          };

          setDimensions(prev => ({
            ...prev,
            scale: newScale,
            x: newPos.x,
            y: newPos.y,
          }));
        }}
      >
        <Layer>
          {/* Image */}
          <KonvaImage
            image={imageObj}
            width={dimensions.width}
            height={dimensions.height}
          />
          
          {/* Bounding boxes */}
          {renderBoundingBoxes()}
        </Layer>
      </Stage>
    </Box>
  );
};