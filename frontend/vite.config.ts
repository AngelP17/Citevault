import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  // Built into the Python package, so `citevault serve` ships the console with the API.
  build: { outDir: "../src/citevault/console", emptyOutDir: true },
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8765" } }
});
