// Download the pinned model files into MODEL_DIR for tests. Skips files that are already right.
import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import { MODEL_FILES, modelBase } from "../site/js/core/config.mjs";

const sha = (b) => createHash("sha256").update(b).digest("hex");
for (const { path: p, sha256 } of Object.values(MODEL_FILES)) {
  const out = path.join(process.env.MODEL_DIR, p);
  if (fs.existsSync(out) && sha(fs.readFileSync(out)) === sha256) { console.log(`have ${p}`); continue; }
  const r = await fetch(modelBase() + p);
  if (!r.ok) throw new Error(`${p}: HTTP ${r.status}`);
  const b = Buffer.from(await r.arrayBuffer());
  if (sha(b) !== sha256) throw new Error(`${p}: hash mismatch`);
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, b);
  console.log(`fetched ${p} (${b.length} bytes)`);
}
