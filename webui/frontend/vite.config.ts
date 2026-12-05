import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` proxies the API to a running `python -m wrappers webui`.
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: { outDir: "../dist", emptyOutDir: true, chunkSizeWarningLimit: 1500 },
  server: {
    proxy: {
      "/api": { target: "http://127.0.0.1:7860", changeOrigin: true },
      "/v1": { target: "http://127.0.0.1:7860", changeOrigin: true },
    },
  },
});
