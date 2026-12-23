// Local gate: the real page must label at least 61 of the 68 field photos that have
// one of the 67 room labels (D15). The photos are private, so CI cannot run this.
//   FIELD_ROOT=<photo root> MODEL_DIR=<folder> node field_gate.mjs
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { open } from "./browser.mjs";

const PASS = Number(process.env.PASS ?? 61);
const REPO = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const rooms = JSON.parse(fs.readFileSync(path.join(REPO, "site/data/presets.source.json"), "utf8")).sets[0].labels;
const nameOf = new Map(rooms.map((r) => [r.mit, r.name]));
const [head, ...rows] = fs.readFileSync(path.join(REPO, "evaluation/field_labels.csv"), "utf8").trim().split(/\r?\n/).map((l) => l.split(","));
const fileAt = head.findIndex((h) => /file/i.test(h)), classAt = head.findIndex((h) => /class|label/i.test(h));
const truth = new Map(rows.map((r) => [path.basename(r[fileAt]).toLowerCase(), nameOf.get(r[classAt])]).filter(([, v]) => v));
const files = fs.readdirSync(process.env.FIELD_ROOT, { recursive: true, withFileTypes: true })
  .filter((d) => d.isFile() && truth.has(d.name.toLowerCase())).map((d) => path.join(d.parentPath, d.name));
if (files.length !== 68) { console.error(`expected 68 labelled photos, found ${files.length}`); process.exit(2); }

const { page, url, close } = await open();
await page.goto(url("/app"));
await page.waitForFunction(() => document.documentElement.dataset.ready);
await page.locator("#files").setInputFiles(files);
await page.waitForFunction(() => document.querySelectorAll('.card:not([data-state="waiting"])').length === 68, null, { timeout: 280000 });
const got = await page.$$eval(".card", (c) => c.map((x) => [x.querySelector(".c-file").textContent, x.querySelector("select").value, x.dataset.state]));
await close();

const ok = ([f, l]) => truth.get(f.toLowerCase()) === l;
const right = got.filter(ok), sorted = got.filter((g) => g[2] === "sure");
console.log(`right: ${right.length} of ${got.length}   sorted without review: ${sorted.length}, right ${sorted.filter(ok).length}`);
for (const g of got.filter((x) => !ok(x))) console.log(`  miss (${g[2]}): ${g[0]} -> ${g[1]}`);
console.log(right.length >= PASS ? `PASS (gate ${PASS})` : `FAIL (gate ${PASS})`);
process.exitCode ||= right.length >= PASS ? 0 : 1;
