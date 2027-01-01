// Browser tests for the demo, served from /goonnx/ as on GitHub Pages.
// Build the site first: make demo.
const { defineConfig, devices } = require("@playwright/test");

const port = 8123;

module.exports = defineConfig({
  testDir: ".",
  testMatch: "*.spec.js",
  timeout: 90000,
  expect: { timeout: 30000 },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [["list"]],
  use: {
    baseURL: `http://127.0.0.1:${port}/goonnx/`,
    trace: "off",
    acceptDownloads: true,
  },
  webServer: {
    command: `node serve.js ${port} ../../bin/site ../models/fetched/smol`,
    url: `http://127.0.0.1:${port}/goonnx/`,
    reuseExistingServer: !process.env.CI,
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
});
