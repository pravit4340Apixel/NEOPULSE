import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
    plugins: [react()],
    server: {
        port: 5173,
        proxy: {
            "/auth": "http://localhost:8020",
            "/journal": "http://localhost:8020",
            "/medication": "http://localhost:8020",
            "/emotion": { target: "http://localhost:8020", ws: true },
            "/rag": "http://localhost:8020",
            "/drugs": "http://localhost:8020",
            "/mindcast": "http://localhost:8020",
            "/mindguide": "http://localhost:8020",   // ← MindGuide AI chat + voice transcribe
            "/circles": "http://localhost:8020",
            "/activity": "http://localhost:8020",
            "/reports": "http://localhost:8020",
            "/dashboard": "http://localhost:8020",
            "/health": "http://localhost:8020",
            "/ws": { target: "ws://localhost:8020", ws: true },
        },
    },
});
