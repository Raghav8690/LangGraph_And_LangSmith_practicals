import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const backendTarget = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/chat": backendTarget,
      "/conversations": backendTarget,
      "/memories": backendTarget,
      "/documents": backendTarget,
      "/images": backendTarget,
      "/health": backendTarget,
      "/settings": backendTarget,
    },
  },
});
