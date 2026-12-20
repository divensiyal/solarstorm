import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Served from https://divensiyal.github.io/solarstorm/ -> relative base so the same
// build also works locally (npm run dev) and from any sub-path.
export default defineConfig({
  base: "./",
  plugins: [react()],
  server: { proxy: { "/api": { target: "https://divensiyal.github.io/solarstorm", changeOrigin: true } } },
});
