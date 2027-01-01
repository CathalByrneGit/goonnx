// Browser tests for the goonnx demo.
const { test, expect } = require("@playwright/test");
const fs = require("fs");
const path = require("path");

const fixture = (name) => path.join(__dirname, "fixtures", name);
const mnist = path.join(__dirname, "../models/mnist.onnx");

async function open(page) {
  await page.goto("./");
  await expect(page.locator("#kernel")).not.toHaveText("…");
  await expect(page.locator("#sample")).toBeEnabled();
}

// stroke draws a line on the pad, in fractions of its size.
async function stroke(page, points, steps = 8) {
  await page.locator("#pad").scrollIntoViewIfNeeded();
  const box = await page.locator("#pad").boundingBox();
  const at = ([x, y]) => [box.x + x * box.width, box.y + y * box.height];
  await page.mouse.move(...at(points[0]));
  await page.mouse.down();
  for (const p of points.slice(1)) await page.mouse.move(...at(p), { steps });
  await page.mouse.up();
}

const answer = (page) => page.locator("#answer strong");

test("drawing a vertical stroke reads 1, and Clear empties the result", async ({ page }) => {
  await open(page);
  await stroke(page, [[0.5, 0.2], [0.5, 0.8]]);
  await expect(answer(page)).toHaveText("1");
  await expect(page.locator("#bars li.best")).toContainText("1");
  await expect(page.locator("#answer")).toContainText(" ms");
  await page.click("#clear");
  await expect(answer(page)).toHaveCount(0);
  await expect(page.locator("#answer")).toHaveText("Draw a digit from 0 to 9.");
  await expect(page.locator("#bars li.best")).toHaveCount(0);
});

test("fast scribbling ends with a result for the final drawing, with no backlog", async ({ page }) => {
  await open(page);
  // Scribble a long, fast zigzag, then a clean 1 on a cleared pad.
  const zig = [];
  for (let i = 0; i < 40; i++) zig.push([0.2 + 0.6 * (i % 2), 0.1 + i * 0.02]);
  await stroke(page, zig, 2);
  await page.click("#clear");
  await stroke(page, [[0.5, 0.15], [0.5, 0.85]], 30);
  await expect(answer(page)).toHaveText("1");
  const stats = await page.evaluate(() => window.goonnxDemo.stats);
  expect(stats.maxDigitInFlight).toBe(1);
  await expect.poll(() => page.evaluate(() => window.goonnxDemo.stats.digitInFlight)).toBe(0);
  // Every request was answered once, and none was left waiting.
  expect(stats.digitAnswered).toBe(stats.digitSent);
});

test("Show me one draws a digit the model reads", async ({ page }) => {
  await open(page);
  await page.click("#sample");
  await expect(answer(page)).toHaveText(/^[0-9]$/);
});

test("the text model loads only when asked, and reads typed text", async ({ page }) => {
  const asked = [];
  page.on("request", (r) => asked.push(r.url()));
  await open(page);
  await page.waitForTimeout(500);
  expect(asked.some((u) => u.includes("text.bin"))).toBe(false);
  await page.click("#load-text");
  await expect(page.locator("#text-body")).toBeVisible();
  expect(asked.some((u) => u.includes("text.bin"))).toBe(true);
  await page.fill("#text-input", "Hello goonnx 2027");
  await page.click("#read-typed");
  await expect(page.locator("#text-answer .read-text")).toHaveText("Hello goonnx 2027");
  await expect(page.locator("#text-answer")).toContainText("Confidence");
  await expect(page.locator("#text-figure figcaption")).toHaveText("Reads one line at a time. Crop closely for the best result.");
});

test("a sideways photo with an orientation tag is read the right way up", async ({ page }) => {
  await open(page);
  await page.click("#load-text");
  await expect(page.locator("#text-body")).toBeVisible();
  await page.setInputFiles("#text-photo", fixture("sideways.jpg"));
  await expect(page.locator("#text-answer .read-text")).toHaveText("Hello goonnx 2027");
  const size = await page.locator("#text-picture").evaluate((c) => [c.width, c.height]);
  expect(size[0]).toBeGreaterThan(size[1]);
});

test("your own model: report, random run and .npy download", async ({ page }) => {
  await open(page);
  await page.setInputFiles("#own-file", mnist);
  await expect(page.locator("#own-summary")).toContainText("5,998 parameters");
  await expect(page.locator("#own-summary")).toContainText("goonnx supports it.");
  await expect(page.locator("#own-inputs .io-name")).toHaveText("Input3");
  await page.click("#run");
  const row = page.locator("#own-result .result-table tr").nth(1);
  await expect(row).toContainText("[1, 10]");
  await expect(page.locator("#own-result")).toContainText("Ran in");
  const [download] = await Promise.all([page.waitForEvent("download"), row.getByRole("button").click()]);
  expect(download.suggestedFilename()).toBe("Plus214_Output_0.npy");
  const bytes = fs.readFileSync(await download.path());
  expect(bytes.subarray(0, 6).toString("latin1")).toBe("\x93NUMPY");
  expect(bytes.length).toBe(80 + 40); // header padded to 80 bytes, then ten float32s
});

test("a model with an unsupported operator names it and offers no Run", async ({ page }) => {
  await open(page);
  await page.setInputFiles("#own-file", fixture("unsupported.onnx"));
  await expect(page.locator("#own-summary")).toContainText("doesn't support MaxPoox");
  await expect(page.locator("#own-ops .missing")).toContainText("MaxPoox");
  await expect(page.locator("#run")).toBeHidden();
});

test("a damaged model and a PNG named .onnx give messages, and digits still work", async ({ page }) => {
  await open(page);
  for (const f of ["cut-off.onnx", "picture.onnx"]) {
    await page.setInputFiles("#own-file", fixture(f));
    await expect(page.locator("#own-message")).toHaveText(/not an ONNX model|could not/);
    await expect(page.locator("#own-report")).toBeHidden();
  }
  await stroke(page, [[0.5, 0.2], [0.5, 0.8]]);
  await expect(answer(page)).toHaveText("1");
});

test("Stop during a long run returns control within a second, and digits still work", async ({ page }) => {
  await open(page);
  await page.setInputFiles("#own-file", fixture("slow.onnx"));
  await expect(page.locator("#own-summary")).toContainText("goonnx supports it.");
  await page.fill('#own-inputs input[type="number"]', "60000");
  await page.click("#run");
  await expect(page.locator("#stop")).toBeVisible();
  await page.waitForTimeout(500);
  const t0 = Date.now();
  await page.click("#stop");
  await expect(page.locator("#run")).toBeEnabled({ timeout: 1000 });
  expect(Date.now() - t0).toBeLessThan(1000);
  await expect(page.locator("#own-result")).toContainText("Stopped.");
  await expect(page.locator("#restarted")).toBeHidden();
  await expect(page.locator("#sample")).toBeEnabled();
  await stroke(page, [[0.5, 0.2], [0.5, 0.8]]);
  await expect(answer(page)).toHaveText("1");
  // The visitor's model is still loaded and runs again.
  await page.fill('#own-inputs input[type="number"]', "2");
  await page.click("#run");
  await expect(page.locator("#own-result")).toContainText("[2, 256]");
});

test("running out of memory restarts the demo with a message", async ({ page }) => {
  await open(page);
  await page.setInputFiles("#own-file", fixture("huge.onnx"));
  await expect(page.locator("#own-summary")).toContainText("goonnx supports it.");
  // A 235 MB input repeated 16 times asks for 3.8 GB more.
  await page.fill('#own-inputs input[type="number"]', "230000");
  await page.click("#run");
  await expect(page.locator("#restarted")).toHaveText("That was too big for this browser tab. The demo has restarted.", { timeout: 80000 });
  await expect(page.locator("#sample")).toBeEnabled();
  await stroke(page, [[0.5, 0.2], [0.5, 0.8]]);
  await expect(answer(page)).toHaveText("1");
});

test("HTML in a model's names is shown as text", async ({ page }) => {
  await open(page);
  await page.setInputFiles("#own-file", fixture("html.onnx"));
  await expect(page.locator("#own-summary")).toContainText('<img src=x onerror="window.__pwned=1"><b>bold</b>');
  await expect(page.locator("#own-inputs .io-name")).toHaveText('<img src=x onerror="window.__pwned=1"><b>bold</b>');
  await page.click("#own-meta-box summary");
  await expect(page.locator("#own-meta dt")).toHaveText('<img src=x onerror="window.__pwned=1"><b>bold</b>');
  expect(await page.locator("#own-report img, #own-report b").count()).toBe(0);
  expect(await page.evaluate(() => window.__pwned)).toBeUndefined();
});

test("after loading, using every section makes no network request", async ({ page }) => {
  await open(page);
  await page.click("#load-text");
  await expect(page.locator("#text-body")).toBeVisible();
  await page.waitForLoadState("networkidle");
  const asked = [];
  page.on("request", (r) => {
    if (!r.url().startsWith("blob:") && !r.url().startsWith("data:")) asked.push(r.url());
  });
  await page.click("#sample");
  await expect(answer(page)).toHaveText(/^[0-9]$/);
  await stroke(page, [[0.5, 0.2], [0.5, 0.8]]);
  await page.click("#read-typed");
  await expect(page.locator("#text-answer .read-text")).toHaveText("Hello goonnx 2027");
  await page.setInputFiles("#own-file", mnist);
  await page.click("#run");
  await expect(page.locator("#own-result")).toContainText("Ran in");
  expect(asked).toEqual([]);
});

test("if the program can't load, the failure message and Try again appear", async ({ page }) => {
  await page.route("**/*.bin", (r) => r.abort());
  await page.goto("./");
  await expect(page.locator("#fail")).toBeVisible();
  await expect(page.locator("#fail")).toContainText("The demo could not start. It needs an up-to-date browser and a working connection.");
  await page.unroute("**/*.bin");
  await page.click("#retry");
  await expect(page.locator("#fail")).toBeHidden();
  await expect(page.locator("#sample")).toBeEnabled();
});

test("on a 390 x 844 phone, the canvas, answer and buttons are visible together", async ({ browser }) => {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true });
  await open(page);
  await page.click("#sample");
  await expect(answer(page)).toHaveText(/^[0-9]$/);
  for (const sel of ["#pad", "#answer", "#clear", "#sample", "#bars"]) {
    const b = await page.locator(sel).boundingBox();
    expect(b.y, sel).toBeGreaterThanOrEqual(0);
    expect(b.y + b.height, sel).toBeLessThanOrEqual(844);
    expect(b.x + b.width, sel).toBeLessThanOrEqual(390);
  }
  expect(await page.locator("#pad").evaluate((c) => getComputedStyle(c).touchAction)).toBe("none");
  await page.close();
});

test("digits are answered while your own model is running", async ({ page }) => {
  await open(page);
  await page.setInputFiles("#own-file", fixture("slow.onnx"));
  await expect(page.locator("#own-summary")).toContainText("goonnx supports it.");
  await page.fill('#own-inputs input[type="number"]', "60000");
  await page.click("#run");
  await expect(page.locator("#stop")).toBeVisible();
  await page.waitForTimeout(300);
  await stroke(page, [[0.5, 0.2], [0.5, 0.8]]);
  await expect(answer(page)).toHaveText("1", { timeout: 3000 });
  await expect(page.locator("#stop")).toBeVisible(); // the run is still going
  await page.click("#stop");
});

test("Show me one pressed before the samples have loaded still shows one", async ({ page }) => {
  let release;
  const held = new Promise((r) => (release = r));
  await page.route("**/samples/*.png", async (route) => {
    await held;
    await route.continue();
  });
  await open(page);
  await page.click("#sample");
  await page.waitForTimeout(300);
  release();
  await expect(answer(page)).toHaveText(/^[0-9]$/);
});

test("output names wrap only where they can, and the table fits a phone", async ({ browser }) => {
  for (const viewport of [{ width: 1280, height: 900 }, { width: 390, height: 844 }]) {
    const page = await browser.newPage({ viewport });
    await open(page);
    await page.setInputFiles("#own-file", mnist);
    await page.click("#run");
    const name = page.locator("#own-result .result-table td.io-name").first();
    await expect(name).toHaveText("Plus214_Output_0");
    // No break inside "Plus214" or "Output": only after an underscore, if at all.
    const lines = await name.evaluate((td) => {
      const r = document.createRange();
      const tops = new Map();
      const walk = document.createTreeWalker(td, NodeFilter.SHOW_TEXT);
      for (let n = walk.nextNode(); n; n = walk.nextNode()) {
        for (let i = 0; i < n.length; i++) {
          r.setStart(n, i);
          r.setEnd(n, i + 1);
          const top = Math.round(r.getBoundingClientRect().top);
          tops.set(top, (tops.get(top) || "") + n.data[i]);
        }
      }
      return [...tops.values()];
    });
    for (const line of lines.slice(0, -1)) expect(line, `line "${line}" of ${JSON.stringify(lines)}`).toMatch(/_$/);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(viewport.width);
    await page.close();
  }
});

// ---------------------------------------------------------------- chat
// The page downloads SmolLM2 from Hugging Face. These tests serve the copy
// that demo/models/fetch.sh saved instead, so they need no network.

const hf = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/**";

// serveSmol answers the page's Hugging Face requests with a redirect to the
// test server's copy (Playwright cannot pass a 118 MB body through a route).
// With junk, the model is replaced by 1 KB of junk instead.
async function serveSmol(page, { junk = false } = {}) {
  await page.route(hf, (r) => {
    const name = r.request().url().endsWith("tokenizer.json") ? "tokenizer.json" : "model_q4f16.onnx";
    if (junk && name !== "tokenizer.json") {
      return r.fulfill({ status: 200, body: Buffer.alloc(1024, 7), headers: { "Access-Control-Allow-Origin": "*" } });
    }
    return r.fulfill({ status: 302, headers: { Location: `http://127.0.0.1:8123/smol/${name}`, "Access-Control-Allow-Origin": "*" } });
  });
}

async function loadChat(page) {
  await page.locator("#load-chat").scrollIntoViewIfNeeded();
  await page.click("#load-chat");
  await expect(page.locator("#chat-body")).toBeVisible({ timeout: 120000 });
}

async function send(page, text) {
  await page.fill("#chat-input", text);
  await page.click("#chat-send");
}

test("the privacy line says what is downloaded and what is never uploaded", async ({ page }) => {
  await open(page);
  await expect(page.locator(".privacy")).toHaveText(
    "Everything runs in this tab on one thread. The chat and speech models are downloaded from Hugging Face; your drawings, images, recordings, models and messages are never uploaded.",
  );
});

test("chat loads only when asked, and answers a question", async ({ page }) => {
  test.setTimeout(240000);
  let asked = 0;
  page.on("request", (r) => {
    if (r.url().includes("huggingface.co")) asked++;
  });
  await serveSmol(page);
  await open(page);
  await page.waitForLoadState("networkidle");
  expect(asked).toBe(0);
  await loadChat(page);
  await send(page, "What is the capital of France?");
  await expect(page.locator(".chat-you")).toHaveText("What is the capital of France?");
  await expect(page.locator(".chat-reply")).toContainText("Paris", { timeout: 120000 });
  await expect(page.locator("#chat-stats")).toContainText("tokens a second in this browser, on one thread", { timeout: 120000 });
  await expect(page.locator("#chat-send")).toBeEnabled();
});

test("Stop ends a reply, and the next message is answered", async ({ page }) => {
  test.setTimeout(240000);
  await serveSmol(page);
  await open(page);
  await loadChat(page);
  await send(page, "Write a long story about a dragon who learns to bake bread.");
  await expect(page.locator(".chat-reply")).not.toHaveText("", { timeout: 120000 });
  await page.click("#chat-stop");
  await expect(page.locator("#chat-stats")).toContainText("Stopped", { timeout: 10000 });
  await expect(page.locator("#chat-stop")).toBeHidden();
  await send(page, "What is the capital of France?");
  await expect(page.locator(".chat-reply")).toContainText("Paris", { timeout: 120000 });
});

test("a damaged chat download gives a message and offers Load again", async ({ page }) => {
  await serveSmol(page, { junk: true });
  await open(page);
  await page.locator("#load-chat").scrollIntoViewIfNeeded();
  await page.click("#load-chat");
  await expect(page.locator("#chat-message")).toHaveText("The chat model download is damaged. Load it again.", { timeout: 60000 });
  await expect(page.locator("#load-chat")).toBeEnabled();
  await expect(page.locator("#chat-body")).toBeHidden();
});

test("digits are answered while the chat model is replying", async ({ page }) => {
  test.setTimeout(240000);
  await serveSmol(page);
  await open(page);
  await loadChat(page);
  await send(page, "Write a long story about a dragon who learns to bake bread.");
  await expect(page.locator(".chat-reply")).not.toHaveText("", { timeout: 120000 });
  await page.click("#clear");
  await stroke(page, [[0.5, 0.2], [0.5, 0.8]]);
  await expect(answer(page)).toHaveText("1");
  await expect(page.locator("#chat-stop")).toBeVisible();
  await page.click("#chat-stop");
});

// ---------------------------------------------------------------- speech
// The page downloads Cohere Transcribe 2 Nano from Hugging Face. As with
// chat, these tests redirect those downloads to the test server's copy.

const speechWav = path.join(__dirname, "../session/testdata/speech.wav");

async function serveSpeech(page) {
  for (const glob of ["https://huggingface.co/rjwittams/**", "https://huggingface.co/CohereLabs/**"]) {
    await page.route(glob, (r) => {
      const name = r.request().url().split("/").pop();
      return r.fulfill({ status: 302, headers: { Location: `http://127.0.0.1:8123/transcribe/${name}`, "Access-Control-Allow-Origin": "*" } });
    });
  }
}

async function loadSpeech(page) {
  await page.locator("#load-speech").scrollIntoViewIfNeeded();
  await page.click("#load-speech");
  await expect(page.locator("#speech-body")).toBeVisible({ timeout: 180000 });
}

// wavBytes writes 16-bit PCM WAV from per-channel Float32 samples.
function wavBytes(channels, rate) {
  const n = channels[0].length, ch = channels.length;
  const b = Buffer.alloc(44 + n * ch * 2);
  b.write("RIFF", 0); b.writeUInt32LE(36 + n * ch * 2, 4); b.write("WAVE", 8);
  b.write("fmt ", 12); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(ch, 22);
  b.writeUInt32LE(rate, 24); b.writeUInt32LE(rate * ch * 2, 28); b.writeUInt16LE(ch * 2, 32); b.writeUInt16LE(16, 34);
  b.write("data", 36); b.writeUInt32LE(n * ch * 2, 40);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < ch; c++) b.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(channels[c][i] * 32767))), 44 + (i * ch + c) * 2);
  }
  return b;
}

// speechSamples reads speech.wav's 16 kHz samples.
function speechSamples() {
  const b = fs.readFileSync(speechWav);
  const data = b.indexOf("data") + 8;
  const out = new Float32Array((b.length - data) / 2);
  for (let i = 0; i < out.length; i++) out[i] = b.readInt16LE(data + 2 * i) / 32768;
  return out;
}

test("speech loads only when asked, and transcribes a file", async ({ page }) => {
  test.setTimeout(300000);
  let asked = 0;
  page.on("request", (r) => {
    if (r.url().includes("huggingface.co/rjwittams") || r.url().includes("huggingface.co/CohereLabs")) asked++;
  });
  await serveSpeech(page);
  await open(page);
  await page.waitForLoadState("networkidle");
  expect(asked).toBe(0);
  await loadSpeech(page);
  await expect(page.locator("#speech-go")).toBeDisabled();
  await page.setInputFiles("#speech-file", speechWav);
  await expect(page.locator("#speech-clip-label")).toHaveText("speech.wav, 5.9 s");
  await page.selectOption("#speech-language", "en");
  await page.click("#speech-go");
  await expect(page.locator("#speech-text")).toContainText("Quilter", { timeout: 120000 });
  await expect(page.locator("#speech-stats")).toContainText("5.9 s of audio in", { timeout: 120000 });
  await expect(page.locator("#speech-text")).toHaveText("Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel.");
  await expect(page.locator("#speech-go")).toBeEnabled();
});

test("a long stereo file at 44.1 kHz is cut to 30 seconds and transcribed", async ({ page }, info) => {
  test.setTimeout(300000);
  const rate = 44100, speech = speechSamples();
  const left = new Float32Array(35 * rate);
  for (let i = 0; i < left.length; i++) {
    const at = (i * 16000) / rate, j = Math.floor(at);
    if (j + 1 < speech.length) left[i] = speech[j] + (speech[j + 1] - speech[j]) * (at - j);
  }
  const file = info.outputPath("long-stereo.wav");
  fs.writeFileSync(file, wavBytes([left, left], rate));
  await serveSpeech(page);
  await open(page);
  await loadSpeech(page);
  await page.setInputFiles("#speech-file", file);
  await expect(page.locator("#speech-message")).toHaveText("Only the first 30 seconds are transcribed.");
  await expect(page.locator("#speech-clip-label")).toHaveText("long-stereo.wav, 30.0 s");
  await page.click("#speech-go");
  await expect(page.locator("#speech-text")).toContainText("apostle", { timeout: 180000 });
  await expect(page.locator("#speech-stats")).toContainText("30.0 s of audio in", { timeout: 180000 });
});

test("Stop ends a transcript, and the next one finishes", async ({ page }) => {
  test.setTimeout(300000);
  await serveSpeech(page);
  await open(page);
  await loadSpeech(page);
  await page.setInputFiles("#speech-file", speechWav);
  await page.click("#speech-go");
  await expect(page.locator("#speech-text")).not.toHaveText("", { timeout: 120000 });
  await page.click("#speech-stop");
  await expect(page.locator("#speech-stats")).toContainText("Stopped.", { timeout: 10000 });
  await expect(page.locator("#speech-stop")).toBeHidden();
  await page.click("#speech-go");
  await expect(page.locator("#speech-stats")).toContainText("5.9 s of audio in", { timeout: 120000 });
  await expect(page.locator("#speech-stats")).not.toContainText("Stopped");
  await expect(page.locator("#speech-text")).toContainText("gospel");
});

test("Stop pressed while the audio is being read says it will stop after that", async ({ page }) => {
  test.setTimeout(300000);
  await serveSpeech(page);
  await open(page);
  await loadSpeech(page);
  await page.setInputFiles("#speech-file", speechWav);
  await page.click("#speech-go");
  await page.waitForTimeout(1500); // the encoder is reading the clip
  await page.click("#speech-stop");
  await expect(page.locator("#speech-stats")).toHaveText("Stopping once the audio has been read…");
  await expect(page.locator("#speech-stats")).toContainText("Stopped.", { timeout: 120000 });
  await expect(page.locator("#speech-text")).toHaveText("");
});

test("without a microphone, Record says so and files still work", async ({ page }) => {
  test.setTimeout(300000);
  await serveSpeech(page);
  await open(page);
  await loadSpeech(page);
  await page.click("#speech-record");
  await expect(page.locator("#speech-message")).toHaveText("The microphone isn't available. Allow it in the browser, or choose an audio file instead.");
  await expect(page.locator("#speech-record")).toHaveText("Record");
  await page.setInputFiles("#speech-file", speechWav);
  await expect(page.locator("#speech-message")).toHaveText("");
  await expect(page.locator("#speech-go")).toBeEnabled();
});

test("recording from the microphone is transcribed @mic", async ({ page }) => {
  test.setTimeout(300000);
  await serveSpeech(page);
  await open(page);
  await loadSpeech(page);
  await page.click("#speech-record");
  await expect(page.locator("#speech-record")).toHaveText("Stop recording");
  await expect(page.locator("#speech-level")).toBeVisible();
  await page.waitForTimeout(4000);
  await page.click("#speech-record");
  await expect(page.locator("#speech-clip-label")).toHaveText(/^Recording, [3-6]\.\d s$/);
  await page.click("#speech-go");
  await expect(page.locator("#speech-stats")).toContainText("s of audio in", { timeout: 120000 });
  await expect(page.locator("#speech-text")).not.toHaveText("");
});
