import React from 'react';
import {
  Box,
  AppBar,
  Toolbar,
  Typography,
  CssBaseline,
  Chip,
  IconButton,
  Tooltip,
} from '@mui/material';
import { ThemeProvider } from '@mui/material/styles';
import { 
  Circle as CircleIcon,
  Refresh as RefreshIcon,
} from '@mui/icons-material';
import { theme } from '../../theme';
import { useSystemStore } from '../../stores/systemStore';

interface LayoutProps {
  children: React.ReactNode;
}

export const Layout: React.FC<LayoutProps> = ({ children }) => {
  const { isOnline, modelInfo, connectionError } = useSystemStore();

  const handleRefresh = () => {
    window.location.reload();
  };

  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <Box sx={{ display: 'flex', flexDirection: 'column', minHeight: '100vh' }}>
        <AppBar position="static" elevation={1}>
          <Toolbar>
            <Typography variant="h6" component="div" sx={{ flexGrow: 1 }}>
              YOLOv8 Object Detection
            </Typography>
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
              {/* API Status Indicator */}
              <Chip
                icon={<CircleIcon sx={{ fontSize: 12 }} />}
                label={isOnline ? 'API Online' : 'API Offline'}
                color={isOnline ? 'success' : 'error'}
                size="small"
                variant="outlined"
                sx={{ 
                  color: 'white',
                  borderColor: 'rgba(255, 255, 255, 0.3)',
                  '& .MuiChip-icon': { color: isOnline ? '#4caf50' : '#f44336' }
                }}
              />
              
              {/* Model Info */}
              {modelInfo && (
                <Chip
                  label={`${modelInfo.model_name} (${modelInfo.device.toUpperCase()})`}
                  size="small"
                  variant="outlined"
                  sx={{ 
                    color: 'white',
                    borderColor: 'rgba(255, 255, 255, 0.3)'
                  }}
                />
              )}
              
              {/* Refresh Button */}
              <Tooltip title={connectionError || 'Refresh page'}>
                <IconButton 
                  color="inherit" 
                  onClick={handleRefresh}
                  size="small"
                >
                  <RefreshIcon />
                </IconButton>
              </Tooltip>
            </Box>
          </Toolbar>
        </AppBar>
        <Box component="main" sx={{ flex: 1 }}>
          {children}
        </Box>
      </Box>
    </ThemeProvider>
  );
};