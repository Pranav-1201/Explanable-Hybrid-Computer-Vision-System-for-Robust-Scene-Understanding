// All model work happens here, off the page's own thread, so typing and scrolling
// never wait for it. The image and text models are never loaded together: each
// needs a few hundred MB (D15).
import * as ort from "/vendor/ort.wasm.min.mjs";
import { Tokenizer } from "/vendor/tokenizers.min.mjs";
import { GENERAL_TEMPLATES, IMAGE_SIZE as S, LIMITS, MODEL_FILES, TEMPLATES } from "./core/config.mjs";
import { embedPhrase } from "./core/text.mjs";
import { dot, unit } from "./core/score.mjs";

const CACHE = "model-files-v1";
const THUMB = 480;
ort.env.wasm.wasmPaths = "/vendor/";
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) >> 1)) : 1;

const hex = (buf) => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");

let base;                                       // set by the page with its first message

async function load(kind) {
  const { path, bytes, sha256 } = MODEL_FILES[kind];
  const url = new URL(base + path, self.location.origin).href;
  // The hash is in the key, so a new model version never reads an old file.
  const key = `${url}?sha256=${sha256}`;
  const cache = await caches.open(CACHE).catch(() => null);
  const hit = await cache?.match(key);
  if (hit) return new Uint8Array(await hit.arrayBuffer());

  let response;
  try { response = await fetch(url); } catch { throw new Error("The model could not be downloaded. Check your connection and try again."); }
  if (!response.ok) throw new Error(`The model could not be downloaded (HTTP ${response.status}).`);
  const data = new Uint8Array(bytes);           // sized once, so the file is never held twice
  let at = 0;
  const reader = response.body.getReader();
  for (;;) {
    const { done, value } = await reader.read().catch(() => { throw new Error("The download was interrupted. Try again."); });
    if (done) break;
    if (at + value.length > bytes) throw new Error("The model file is larger than expected, so it was not used.");
    data.set(value, at);
    at += value.length;
    postMessage({ progress: { kind, loaded: at, total: bytes } });
  }
  if (at !== bytes || hex(await crypto.subtle.digest("SHA-256", data)) !== sha256)
    throw new Error("The model file did not pass its integrity check, so it was not used.");
  // A full disk only costs the visitor a repeat download later.
  try { await cache.put(key, new Response(data)); } catch { postMessage({ progress: { kind: "unsaved" } }); }
  return data;
}

let current = { kind: null, session: null };
async function use(kind) {
  if (current.kind === kind) return current.session;
  await current.session?.release();
  current = { kind: null, session: null };
  const session = await ort.InferenceSession.create(await load(kind), {
    executionProviders: ["wasm"], enableCpuMemArena: false, enableMemPattern: false });
  current = { kind, session };
  return session;
}

let tokenizer;
async function getTokenizer() {
  const json = async (kind) => JSON.parse(new TextDecoder().decode(await load(kind)));
  return (tokenizer ??= new Tokenizer(await json("tokenizer"), await json("tokenizerConfig")));
}

const canvas = new OffscreenCanvas(S, S);
const ctx = canvas.getContext("2d", { willReadFrequently: true });
function toTensor(bitmap) {
  ctx.imageSmoothingQuality = "high";
  ctx.fillRect(0, 0, S, S);                     // transparent pixels become black
  ctx.drawImage(bitmap, 0, 0, S, S);            // SigLIP squashes to a square, with no crop
  const px = ctx.getImageData(0, 0, S, S).data, n = S * S, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[c * n + i] = px[i * 4 + c] / 127.5 - 1;
  return new ort.Tensor("float32", out, [1, 3, S, S]);
}

async function thumbnail(bitmap) {
  const k = Math.min(1, THUMB / Math.max(bitmap.width, bitmap.height));
  const c = new OffscreenCanvas(Math.max(1, Math.round(bitmap.width * k)), Math.max(1, Math.round(bitmap.height * k)));
  c.getContext("2d").drawImage(bitmap, 0, 0, c.width, c.height);
  return c.convertToBlob({ type: "image/jpeg", quality: 0.82 });
}

async function decode(file) {
  if (file.size > LIMITS.fileBytes) throw new Error(`This file is over ${LIMITS.fileBytes / 1e6} MB.`);
  let bitmap;
  try { bitmap = await createImageBitmap(file); } catch {
    throw new Error(/\.(heic|heif)$/i.test(file.name ?? "") ? "This browser cannot open HEIC photos. Export it as JPEG first." : "This browser cannot open this file as a photo.");
  }
  if (bitmap.width * bitmap.height > LIMITS.pixels) { bitmap.close(); throw new Error(`This photo is over ${LIMITS.pixels / 1e6} megapixels.`); }
  return bitmap;
}

const ops = {
  async prepare() { await use("vision"); return { threads: ort.env.wasm.numThreads }; },
  async image({ file }) {
    const bitmap = await decode(file);
    try {
      const { width, height } = bitmap;
      const thumb = await thumbnail(bitmap), input = toTensor(bitmap);
      const { pooler_output } = await (await use("vision")).run({ pixel_values: input });
      return { vector: unit(pooler_output.data), thumb, width, height };
    } finally { bitmap.close(); }
  },
  /**
   * Which parts of the photo mattered for choosing `label` over `rival`? Cover one
   * tile at a time and measure how far the lead drops (ML8, DECISIONS D18).
   */
  async explain({ file, label, rival, grid }) {
    const bitmap = await decode(file);
    try {
      const session = await use("vision"), lead = async (input) => {
        const v = unit((await session.run({ pixel_values: input })).pooler_output.data);
        return dot(v, label) - dot(v, rival);
      };
      const whole = toTensor(bitmap), base = await lead(whole), drops = [], tile = S / grid;
      for (let row = 0; row < grid; row++) for (let col = 0; col < grid; col++) {
        const covered = Float32Array.from(whole.data);
        for (let c = 0; c < 3; c++) for (let y = Math.round(row * tile); y < Math.round((row + 1) * tile); y++)
          covered.fill(0, (c * S + y) * S + Math.round(col * tile), (c * S + y) * S + Math.round((col + 1) * tile));   // 0 is mid grey
        drops.push(base - await lead(new ort.Tensor("float32", covered, whole.dims)));
        postMessage({ progress: { kind: "explain", loaded: drops.length, total: grid * grid } });
      }
      return drops;
    } finally { bitmap.close(); }
  },
  async labels({ labels, interior }) {
    const tok = await getTokenizer(), session = await use("text"), out = [];
    for (const [i, l] of labels.entries()) {
      // A typed description is already a full phrase, so it is used as written.
      const templates = l.described ? ["{}"] : interior ? TEMPLATES : GENERAL_TEMPLATES;
      out.push(await embedPhrase(ort, session, tok, l.phrase, templates));
      postMessage({ progress: { kind: "labels", loaded: i + 1, total: labels.length } });
    }
    return out;
  },
};

// One job at a time: two at once would load both models.
let queue = Promise.resolve();
onmessage = ({ data: { id, op, args, base: from } }) => {
  if (from) { base = from; return; }
  queue = queue.then(async () => {
    try { postMessage({ id, result: await ops[op](args ?? {}) }); }
    catch (e) { postMessage({ id, error: e?.message || String(e) }); }
  });
};
