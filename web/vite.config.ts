import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` proxies the API to a running backend (make web-demo, default :8600).
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": process.env.WEB_API ?? "http://127.0.0.1:8600" } },
  build: { outDir: "dist", emptyOutDir: true },
});
