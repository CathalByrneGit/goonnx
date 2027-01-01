// Browser tests for the demo, served from /goonnx/ as on GitHub Pages.
// Build the site first: make demo.
const path = require("path");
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
    command: `node serve.js ${port} ../../bin/site ../models/fetched/smol ../models/fetched/transcribe`,
    url: `http://127.0.0.1:${port}/goonnx/`,
    reuseExistingServer: !process.env.CI,
  },
  projects: [
    { name: "chromium", grepInvert: /@mic/, use: { ...devices["Desktop Chrome"] } },
    // Recording tests use Chromium's fake microphone, which plays speech.wav.
    {
      name: "chromium-mic",
      grep: /@mic/,
      use: {
        ...devices["Desktop Chrome"],
        permissions: ["microphone"],
        launchOptions: {
          args: [
            "--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream",
            `--use-file-for-fake-audio-capture=${path.join(__dirname, "../session/testdata/speech.wav")}`,
          ],
        },
      },
    },
  ],
});
