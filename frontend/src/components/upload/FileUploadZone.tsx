import React, { useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import {
  Box,
  Typography,
  Paper,
  Button,
  Alert,
} from '@mui/material';
import {
  CloudUpload,
  InsertPhoto,
} from '@mui/icons-material';

interface FileUploadZoneProps {
  onFileSelect: (file: File) => void;
  disabled?: boolean;
  maxSize?: number; // in bytes
  acceptedFormats?: string[];
}

const DEFAULT_MAX_SIZE = 10 * 1024 * 1024; // 10MB
const DEFAULT_ACCEPTED_FORMATS = [
  'image/jpeg',
  'image/png',
  'image/bmp',
  'image/webp',
];

export const FileUploadZone: React.FC<FileUploadZoneProps> = ({
  onFileSelect,
  disabled = false,
  maxSize = DEFAULT_MAX_SIZE,
  acceptedFormats = DEFAULT_ACCEPTED_FORMATS,
}) => {
  const onDrop = useCallback(
    (acceptedFiles: File[], rejectedFiles: any[]) => {
      if (rejectedFiles.length > 0) {
        // Handle rejected files - could show error toast
        console.warn('Rejected files:', rejectedFiles);
        return;
      }

      if (acceptedFiles.length > 0) {
        onFileSelect(acceptedFiles[0]);
      }
    },
    [onFileSelect]
  );

  const {
    getRootProps,
    getInputProps,
    isDragActive,
    isDragReject,
    fileRejections,
  } = useDropzone({
    onDrop,
    accept: acceptedFormats.reduce((acc, format) => {
      acc[format] = [];
      return acc;
    }, {} as Record<string, string[]>),
    maxSize,
    multiple: false,
    disabled,
  });

  const formatFileSize = (bytes: number): string => {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  };

  const getErrorMessage = (): string | null => {
    if (fileRejections.length === 0) return null;

    const rejection = fileRejections[0];
    if (rejection.errors.some(e => e.code === 'file-too-large')) {
      return `File size must be less than ${formatFileSize(maxSize)}`;
    }
    if (rejection.errors.some(e => e.code === 'file-invalid-type')) {
      return 'File type not supported. Please use JPEG, PNG, BMP, or WebP format.';
    }
    return 'File upload failed. Please try again.';
  };

  const errorMessage = getErrorMessage();

  return (
    <Box>
      <Paper
        {...getRootProps()}
        sx={{
          p: 4,
          textAlign: 'center',
          cursor: disabled ? 'not-allowed' : 'pointer',
          border: '2px dashed',
          borderColor: isDragReject
            ? 'error.main'
            : isDragActive
            ? 'primary.main'
            : 'grey.300',
          backgroundColor: isDragReject
            ? 'error.50'
            : isDragActive
            ? 'primary.50'
            : disabled
            ? 'grey.100'
            : 'background.paper',
          transition: 'all 0.2s ease-in-out',
          '&:hover': disabled
            ? {}
            : {
                borderColor: 'primary.main',
                backgroundColor: 'primary.50',
              },
        }}
        elevation={0}
      >
        <input {...getInputProps()} />
        
        <Box sx={{ mb: 2 }}>
          {isDragActive ? (
            <CloudUpload
              sx={{
                fontSize: 64,
                color: isDragReject ? 'error.main' : 'primary.main',
              }}
            />
          ) : (
            <InsertPhoto
              sx={{
                fontSize: 64,
                color: disabled ? 'grey.400' : 'grey.500',
              }}
            />
          )}
        </Box>

        <Typography
          variant="h6"
          gutterBottom
          color={
            isDragReject
              ? 'error.main'
              : isDragActive
              ? 'primary.main'
              : 'text.primary'
          }
        >
          {isDragActive
            ? isDragReject
              ? 'File type not supported'
              : 'Drop image here'
            : 'Upload Image for Detection'}
        </Typography>

        <Typography variant="body2" color="text.secondary" sx={{ mb: 3 }}>
          {isDragActive
            ? 'Release to upload'
            : 'Drag and drop an image here, or click to browse'}
        </Typography>

        <Button
          variant="outlined"
          startIcon={<CloudUpload />}
          disabled={disabled}
          sx={{ mb: 2 }}
        >
          Choose File
        </Button>

        <Typography variant="caption" display="block" color="text.secondary">
          Supported formats: JPEG, PNG, BMP, WebP
          <br />
          Maximum file size: {formatFileSize(maxSize)}
        </Typography>
      </Paper>

      {errorMessage && (
        <Alert severity="error" sx={{ mt: 2 }}>
          {errorMessage}
        </Alert>
      )}
    </Box>
  );
};