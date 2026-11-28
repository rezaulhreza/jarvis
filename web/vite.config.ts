import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// The Python server listens on 7788 in development (`jarvis web --dev`).
const backend = process.env.JARVIS_BACKEND ?? 'http://127.0.0.1:7788'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 3000,
    proxy: {
      '/api': { target: backend, changeOrigin: true },
      '/ws': { target: backend.replace(/^http/, 'ws'), ws: true, changeOrigin: true, rewriteWsOrigin: true },
    },
  },
  build: { chunkSizeWarningLimit: 900 },
})
