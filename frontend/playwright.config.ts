import { defineConfig, devices } from "@playwright/test";
import { existsSync, readdirSync } from "node:fs";
import { join } from "node:path";

/** Reuse an already-installed Chromium (no browser download): PW_CHROMIUM_PATH, else newest ~/.cache/ms-playwright build. */
function findChromium(): string | undefined {
  if (process.env.PW_CHROMIUM_PATH) return process.env.PW_CHROMIUM_PATH;
  const roots = [process.env.PLAYWRIGHT_BROWSERS_PATH, join(process.env.HOME ?? "", ".cache/ms-playwright")].filter(Boolean) as string[];
  for (const root of roots) {
    if (!existsSync(root)) continue;
    const dirs = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort((a, b) => Number(b.split("-")[1]) - Number(a.split("-")[1]));
    for (const d of dirs) {
      const exe = join(root, d, "chrome-linux64", "chrome");
      if (existsSync(exe)) return exe;
    }
  }
  return undefined; // fall back to Playwright's managed browser
}

const PORT = Number(process.env.E2E_PORT ?? 4173); // parallel runs: set E2E_PORT (own build dir per port)

export default defineConfig({
  testDir: "./e2e",
  timeout: 100_000,
  expect: { timeout: 40_000 },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [["list"]],
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    viewport: { width: 1280, height: 800 },
    deviceScaleFactor: 1,
    ...devices["Desktop Chrome"],
    viewport: { width: 1280, height: 800 },
    launchOptions: {
      executablePath: findChromium(),
      // headless Linux: software WebGL2 through SwiftShader
      args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--enable-webgl", "--autoplay-policy=no-user-gesture-required"],
    },
  },
  // Built bundle + `vite preview` (no HMR socket noise). Playwright tears the whole process group down on exit.
  webServer: {
    // plain `node …/vite.js` + `exec` (no npx / timeout wrappers) so Playwright's process-group kill reaches the server
    command: `sh -c "node ./node_modules/vite/bin/vite.js build --outDir dist/e2e-${PORT} --emptyOutDir && exec node ./node_modules/vite/bin/vite.js preview --outDir dist/e2e-${PORT} --host 127.0.0.1 --port ${PORT} --strictPort"`,
    url: `http://127.0.0.1:${PORT}/`,
    reuseExistingServer: false,
    timeout: 240_000,
    stdout: "ignore",
    stderr: "pipe",
  },
});
