// Precompute label vectors for the built-in label sets, so a visitor who uses one
// never downloads the 111 MB text model.
//   MODEL_DIR=<folder with onnx/ and tokenizer files> node build_presets.mjs
import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-web";
import { Tokenizer } from "@huggingface/tokenizers";
import { GENERAL_TEMPLATES, MODEL_FILES, TEMPLATES } from "../site/js/core/config.mjs";
import { normalise } from "../site/js/core/labels.mjs";
import { embedPhrase } from "../site/js/core/text.mjs";

const DATA = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "site", "data");
const read = (kind) => {
  const { path: p, sha256 } = MODEL_FILES[kind], b = fs.readFileSync(path.join(process.env.MODEL_DIR, p));
  if (createHash("sha256").update(b).digest("hex") !== sha256) throw new Error(`${p} does not match its pinned hash`);
  return b;
};
const { sets } = JSON.parse(fs.readFileSync(path.join(DATA, "presets.source.json"), "utf8"));
ort.env.wasm.numThreads = 2;
const tokenizer = new Tokenizer(JSON.parse(read("tokenizer")), JSON.parse(read("tokenizerConfig")));
const session = await ort.InferenceSession.create(read("text"), { executionProviders: ["wasm"] });
const vectors = [];
for (const set of sets) for (const l of set.labels) {
  const phrase = normalise(l.description ?? l.phrase ?? l.name);
  vectors.push(await embedPhrase(ort, session, tokenizer, phrase, l.description ? ["{}"] : set.interior ? TEMPLATES : GENERAL_TEMPLATES));
}
const bin = Buffer.concat(vectors.map((v) => Buffer.from(v.buffer, v.byteOffset, v.byteLength)));
fs.writeFileSync(path.join(DATA, "presets.bin"), bin);
const out = { sha256: createHash("sha256").update(bin).digest("hex"), sets: sets.map((s) => ({ id: s.id, name: s.name, note: s.note, reviewAll: s.reviewAll, labels: s.labels.map((l) => l.name) })) };
fs.writeFileSync(path.join(DATA, "presets.json"), JSON.stringify(out, null, 1) + "\n");
console.log(`${vectors.length} label vectors in ${sets.length} sets, ${bin.length} bytes`);
process.exit(0);
