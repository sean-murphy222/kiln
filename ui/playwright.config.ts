import { defineConfig, devices } from "@playwright/test";
import os from "os";
import path from "path";

/**
 * Kiln end-to-end smoke suite.
 *
 * Starts the unified FastAPI backend (mock inference, isolated Quarry
 * autosave so a developer's real project is never touched) and the Vite dev
 * server, then drives the real browser UI against them.
 *
 * Locally, an already-running backend/UI on the standard ports is reused so
 * iterating is fast. In CI both are always started fresh.
 */
const repoRoot = path.resolve(__dirname, "..");
const isCI = !!process.env.CI;
const autosavePath = path.join(
  os.tmpdir(),
  "kiln-e2e",
  `quarry-autosave-${process.pid}.chonk`,
);
const pythonCmd = process.env.KILN_E2E_PYTHON ?? "python";

export default defineConfig({
  testDir: "./e2e",
  timeout: 120_000,
  expect: { timeout: 30_000 },
  // The smoke flow is a single serial story (ingest -> ask); keep one worker.
  fullyParallel: false,
  workers: 1,
  retries: isCI ? 1 : 0,
  forbidOnly: isCI,
  reporter: isCI ? [["github"], ["html", { open: "never" }]] : [["list"]],
  use: {
    baseURL: "http://localhost:5173",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    video: "retain-on-failure",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    {
      command: `${pythonCmd} -m uvicorn kiln_server:app --host 127.0.0.1 --port 8420`,
      cwd: repoRoot,
      url: "http://127.0.0.1:8420/api/health",
      reuseExistingServer: !isCI,
      // First start may download the MiniLM embedding model.
      timeout: 240_000,
      stdout: "ignore",
      stderr: "pipe",
      env: {
        KILN_QUARRY_AUTOSAVE: autosavePath,
        KILN_INFERENCE_BACKEND: "mock",
        PYTHONUNBUFFERED: "1",
        TOKENIZERS_PARALLELISM: "false",
      },
    },
    {
      command: "npm run dev",
      cwd: __dirname,
      url: "http://localhost:5173",
      reuseExistingServer: !isCI,
      timeout: 120_000,
      stdout: "ignore",
      stderr: "pipe",
    },
  ],
});
