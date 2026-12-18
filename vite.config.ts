import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  base: process.env.VITE_BASE_PATH || './',
  plugins: [react(), tailwindcss()],
  server: {
    host: '127.0.0.1',
    port: 5178,
    strictPort: false,
  },
  optimizeDeps: {
    exclude: ['wetmap-core'],
  },
  test: {
    environment: 'jsdom',
    globals: true,
  },
});
