import { create } from 'zustand';
import type { ModelInfo, HealthStatus } from '../types/api';

interface SystemState {
  // API connection state
  isOnline: boolean;
  lastHealthCheck: Date | null;
  connectionError: string | null;

  // Model information
  modelInfo: ModelInfo | null;
  healthStatus: HealthStatus | null;

  // UI state
  sidebarOpen: boolean;
  theme: 'light' | 'dark';

  // Actions
  setOnline: (online: boolean) => void;
  setLastHealthCheck: (date: Date) => void;
  setConnectionError: (error: string | null) => void;
  setModelInfo: (info: ModelInfo | null) => void;
  setHealthStatus: (status: HealthStatus | null) => void;
  setSidebarOpen: (open: boolean) => void;
  setTheme: (theme: 'light' | 'dark') => void;
  toggleSidebar: () => void;
  toggleTheme: () => void;
}

export const useSystemStore = create<SystemState>((set, get) => ({
  // Initial state
  isOnline: false,
  lastHealthCheck: null,
  connectionError: null,
  modelInfo: null,
  healthStatus: null,
  sidebarOpen: false,
  theme: 'light',

  // Actions
  setOnline: (online: boolean) =>
    set({ isOnline: online, connectionError: online ? null : get().connectionError }),

  setLastHealthCheck: (date: Date) =>
    set({ lastHealthCheck: date }),

  setConnectionError: (error: string | null) =>
    set({ connectionError: error, isOnline: error === null }),

  setModelInfo: (info: ModelInfo | null) =>
    set({ modelInfo: info }),

  setHealthStatus: (status: HealthStatus | null) =>
    set({ healthStatus: status }),

  setSidebarOpen: (open: boolean) =>
    set({ sidebarOpen: open }),

  setTheme: (theme: 'light' | 'dark') =>
    set({ theme }),

  toggleSidebar: () =>
    set(state => ({ sidebarOpen: !state.sidebarOpen })),

  toggleTheme: () =>
    set(state => ({ theme: state.theme === 'light' ? 'dark' : 'light' })),
}));