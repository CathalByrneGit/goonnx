// A static server for the built demo (bin/site), served under /goonnx/ as
// on GitHub Pages. Usage: node serve.js [port] [site dir] [smol dir] [transcribe dir]
//
// With a smol dir, /smol/ serves the chat model files that
// demo/models/fetch.sh saved, and with a transcribe dir, /transcribe/ serves
// the speech model files. The tests redirect the page's Hugging Face
// downloads there, so, as after Hugging Face's own redirect to its CDN, the
// responses allow any origin.
"use strict";
const http = require("http");
const fs = require("fs");
const path = require("path");

const port = Number(process.argv[2] || 8123);
const root = path.resolve(process.argv[3] || path.join(__dirname, "../../bin/site"));
const smolDir = process.argv[4] ? path.resolve(process.argv[4]) : "";
const transcribeDir = process.argv[5] ? path.resolve(process.argv[5]) : "";
const types = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css",
  ".png": "image/png", ".jpg": "image/jpeg", ".onnx": "application/octet-stream",
  ".bin": "application/octet-stream", ".md": "text/markdown; charset=utf-8", ".svg": "image/svg+xml",
};

// serveModel streams one of the named files from dir.
function serveModel(dir, names, name, res) {
  const cors = { "Access-Control-Allow-Origin": "*" };
  if (!names.includes(name)) {
    res.writeHead(404, cors);
    return res.end("not found");
  }
  const file = path.join(dir, name);
  fs.stat(file, (err, st) => {
    if (err) {
      res.writeHead(404, cors);
      return res.end("not found");
    }
    res.writeHead(200, { ...cors, "Content-Type": "application/octet-stream", "Content-Length": st.size });
    fs.createReadStream(file).pipe(res);
  });
}

http.createServer((req, res) => {
  const url = new URL(req.url, "http://x");
  if (smolDir && url.pathname.startsWith("/smol/")) {
    return serveModel(smolDir, ["model_q4f16.onnx", "tokenizer.json"], url.pathname.slice("/smol/".length), res);
  }
  if (transcribeDir && url.pathname.startsWith("/transcribe/")) {
    const names = ["encoder.onnx", "encoder.onnx.data", "decoder.onnx", "decoder.onnx.data", "tokenizer.json"];
    return serveModel(transcribeDir, names, url.pathname.slice("/transcribe/".length), res);
  }
  if (!url.pathname.startsWith("/goonnx/")) {
    res.writeHead(302, { Location: "/goonnx/" });
    return res.end();
  }
  let rel = decodeURIComponent(url.pathname.slice("/goonnx/".length)) || "index.html";
  const file = path.join(root, rel);
  if (!file.startsWith(root + path.sep)) {
    res.writeHead(403);
    return res.end();
  }
  fs.readFile(file, (err, data) => {
    if (err) {
      res.writeHead(404);
      return res.end("not found");
    }
    res.writeHead(200, { "Content-Type": types[path.extname(file)] || "application/octet-stream", "Content-Length": data.length });
    res.end(data);
  });
}).listen(port, "127.0.0.1", () => console.log(`http://127.0.0.1:${port}/goonnx/`));
