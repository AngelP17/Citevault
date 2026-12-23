import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "tests",
  use: { baseURL: "http://127.0.0.1:8799" },
  webServer: {
    command: "uv run citevault serve --demo --port 8799",
    cwd: "..",
    env: { CITEVAULT_HOME: ".citevault/console-test" },
    url: "http://127.0.0.1:8799/api/health",
    reuseExistingServer: false,
    timeout: 30_000
  }
});
