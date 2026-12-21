import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { resolve } from "node:path";

// Separate config for the copied daily-upload console. Keep the normal Vite config untouched.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": process.env.WEB_API ?? "http://127.0.0.1:8600" } },
  build: {
    outDir: "dist",
    emptyOutDir: false,
    rollupOptions: { input: { daily: resolve("daily.html") } },
  },
});
