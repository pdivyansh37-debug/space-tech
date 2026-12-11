import fs from 'node:fs'
import path from 'node:path'
import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import cesium from 'vite-plugin-cesium'

const basePath = process.env.VITE_BASE_PATH || '/'

function fixCesiumBaseOutDir(): Plugin {
  return {
    name: 'fix-cesium-base-outdir',
    closeBundle() {
      const cleanBase = basePath.replace(/^\/+|\/+$/g, '')
      if (!cleanBase) return
      const distDir = path.resolve(__dirname, 'dist')
      const nestedCesium = path.join(distDir, cleanBase, 'cesium')
      const targetCesium = path.join(distDir, 'cesium')
      if (fs.existsSync(nestedCesium) && !fs.existsSync(targetCesium)) {
        fs.renameSync(nestedCesium, targetCesium)
        const parentDir = path.join(distDir, cleanBase)
        if (fs.existsSync(parentDir) && fs.readdirSync(parentDir).length === 0) {
          fs.rmdirSync(parentDir)
        }
      }
    },
  }
}

export default defineConfig({
  base: basePath,
  plugins: [react(), cesium(), fixCesiumBaseOutDir()],
  worker: {
    format: 'es',
  },
  build: {
    target: 'esnext',
  },
  server: {
    port: 5173,
  },
})
