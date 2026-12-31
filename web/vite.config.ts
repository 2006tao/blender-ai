import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8765',
      '/state': 'http://127.0.0.1:8765',
      '/commands': 'http://127.0.0.1:8765',
      '/events': 'http://127.0.0.1:8765',
      '/runs': 'http://127.0.0.1:8765',
      '/revisions': 'http://127.0.0.1:8765',
      '/changes': 'http://127.0.0.1:8765',
      '/objects': 'http://127.0.0.1:8765',
      '/assets': 'http://127.0.0.1:8765',
      '/observations': 'http://127.0.0.1:8765',
      '/usage': 'http://127.0.0.1:8765',
      '/projects': 'http://127.0.0.1:8765',
      '/context': 'http://127.0.0.1:8765',
      '/xiangyang': 'http://127.0.0.1:8765',
      '/health': 'http://127.0.0.1:8765',
    },
  },
  build: {
    outDir: 'dist',
    assetsDir: 'static',
    emptyOutDir: true,
  },
});
