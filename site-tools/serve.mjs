// Local server that behaves like the real host: it applies site/_headers, serves
// /app from app.html, and answers unknown paths with 404.html.
//   node serve.mjs [port]      MODEL_DIR=<folder> also serves /__models/ for tests
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

const SITE = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "site");
const TYPES = { ".html": "text/html; charset=utf-8", ".mjs": "text/javascript", ".js": "text/javascript", ".css": "text/css",
  ".json": "application/json", ".wasm": "application/wasm", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
  ".txt": "text/plain", ".xml": "application/xml", ".woff2": "font/woff2", ".webmanifest": "application/manifest+json" };

export function parseHeaders(text) {
  const rules = [];
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim() || line.trim().startsWith("#")) continue;
    if (!/^\s/.test(line)) rules.push({ pattern: line.trim(), headers: [] });
    else { const i = line.indexOf(":"); rules.at(-1).headers.push([line.slice(0, i).trim(), line.slice(i + 1).trim()]); }
  }
  return rules;
}
const matches = (pattern, url) => pattern.endsWith("*") ? url.startsWith(pattern.slice(0, -1)) : pattern === url;

function locate(root, url) {
  const base = path.resolve(root), file = path.resolve(base, "." + url);
  if (file !== base && !file.startsWith(base + path.sep)) return null;
  for (const f of [file, `${file}.html`, path.join(file, "index.html")]) if (fs.existsSync(f) && fs.statSync(f).isFile()) return f;
  return null;
}

export function start({ port = 0, modelDir = process.env.MODEL_DIR } = {}) {
  const rules = parseHeaders(fs.readFileSync(path.join(SITE, "_headers"), "utf8"));
  const server = http.createServer((req, res) => {
    let url;
    try { url = decodeURIComponent(req.url.split("?")[0]); } catch { res.writeHead(400).end(); return; }
    for (const r of rules) if (matches(r.pattern, url)) for (const [k, v] of r.headers) res.setHeader(k, v);
    let file = url.startsWith("/__models/") ? modelDir && locate(modelDir, url.slice("/__models".length))
      : path.basename(url).startsWith("_") ? null : locate(SITE, url);
    if (!file) { res.statusCode = 404; file = locate(SITE, "/404.html"); if (!file) { res.end("not found"); return; } }
    res.setHeader("Content-Type", TYPES[path.extname(file)] ?? "application/octet-stream");
    res.setHeader("Content-Length", fs.statSync(file).size);
    fs.createReadStream(file).pipe(res);
  });
  return new Promise((ok, bad) => server.once("error", bad).listen(port, "127.0.0.1", () => ok({ server, port: server.address().port })));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const { port } = await start({ port: Number(process.argv[2] ?? 8200) });
  console.log(`http://localhost:${port}/`);
}
