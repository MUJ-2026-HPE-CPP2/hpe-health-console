import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { resolve } from "node:path";

// Build the original app and the isolated daily-upload copy as separate HTML entries.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": process.env.WEB_API ?? "http://127.0.0.1:8600" } },
  build: {
    outDir: "dist",
    emptyOutDir: true,
    rollupOptions: {
      input: {
        index: resolve(__dirname, "index.html"),
        daily: resolve(__dirname, "daily.html"),
      },
    },
  },
});
