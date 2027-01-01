// A static server for the built demo (bin/site), served under /goonnx/ as
// on GitHub Pages. Usage: node serve.js [port] [site dir]
"use strict";
const http = require("http");
const fs = require("fs");
const path = require("path");

const port = Number(process.argv[2] || 8123);
const root = path.resolve(process.argv[3] || path.join(__dirname, "../../bin/site"));
const types = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css",
  ".png": "image/png", ".jpg": "image/jpeg", ".onnx": "application/octet-stream",
  ".bin": "application/octet-stream", ".md": "text/markdown; charset=utf-8", ".svg": "image/svg+xml",
};

http.createServer((req, res) => {
  const url = new URL(req.url, "http://x");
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
