// Copy the pinned browser libraries into site/vendor/. Each file must match its
// hash, so a changed npm package cannot reach visitors unnoticed.
import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.join(HERE, "..", "site", "vendor");
const FILES = {
  "onnxruntime-web/dist/ort.wasm.min.mjs": "c21d9c326d453a4a61398270c804d5979e118540597cb0c07f7b3d64e6098234",
  "onnxruntime-web/dist/ort-wasm-simd-threaded.mjs": "30ed0b5cd1182ede931fea448afb567d4dc705ec957af09f108a2be5f770dac3",
  "onnxruntime-web/dist/ort-wasm-simd-threaded.wasm": "4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d",
  "@huggingface/tokenizers/dist/tokenizers.min.mjs": "258e46332101335ce8d95aed7745b19ac3b46d37f3e159a89cf894c2ea9b1d3a",
  "@fontsource/zilla-slab/files/zilla-slab-latin-600-normal.woff2": "fd78ed94061d91a141bf6be05559398e21a3d8aab8f7e21594d434573fcf3305",
  "@fontsource-variable/public-sans/files/public-sans-latin-wght-normal.woff2": "5ed4d31c988e73b258894244f209069ebe77dc7e564861954b21198b6de90d68",
};

const RENAME = { "zilla-slab-latin-600-normal.woff2": "zilla-slab-600.woff2", "public-sans-latin-wght-normal.woff2": "public-sans.woff2" };

fs.mkdirSync(OUT, { recursive: true });
for (const [file, want] of Object.entries(FILES)) {
  const bytes = fs.readFileSync(path.join(HERE, "node_modules", file));
  const got = createHash("sha256").update(bytes).digest("hex");
  if (got !== want) { console.error(`HASH MISMATCH ${file}\n  want ${want}\n  got  ${got}`); process.exit(1); }
  fs.writeFileSync(path.join(OUT, RENAME[path.basename(file)] ?? path.basename(file)), bytes);
}
console.log(`${Object.keys(FILES).length} files verified and copied to site/vendor`);
