import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import cesium from 'vite-plugin-cesium'

export default defineConfig({
  base: process.env.VITE_BASE_PATH || '/',
  plugins: [react(), cesium()],
  server: {
    port: 5173,
  },
})
