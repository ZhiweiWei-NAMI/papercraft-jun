/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Absolute backend origin. Empty/undefined = same-origin `/api` (Vite dev proxy → 127.0.0.1:8000). */
  readonly VITE_API_BASE_URL?: string;
  /** `mock` = never touch the network, serve /mock/manifest.json (standalone frontend + Playwright). */
  readonly VITE_API_MODE?: string;
}
interface ImportMeta {
  readonly env: ImportMetaEnv;
}
