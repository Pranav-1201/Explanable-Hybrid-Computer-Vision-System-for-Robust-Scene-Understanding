import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { probabilities, topK, unit } from "../../site/js/core/score.mjs";
import { sample, wilson } from "../../site/js/core/stats.mjs";
import { NONE, normalise, parseLabels } from "../../site/js/core/labels.mjs";
import { Batch } from "../../site/js/core/batch.mjs";
import { crc32, planPaths, safeName, toCsv, zip } from "../../site/js/core/export.mjs";
import { modelBase } from "../../site/js/core/config.mjs";

const v = (...x) => unit(Float32Array.from(x));
const near = (a, b, e = 1e-6) => assert.ok(Math.abs(a - b) <= e, `${a} is not ${b}`);

test("probabilities sum to one, follow similarity, and survive a large scale", () => {
  const p = probabilities(v(1, 0), [v(1, 0), v(0, 1), v(1, 1)], 10);
  near(p.reduce((a, b) => a + b), 1);
  assert.ok(p[0] > p[2] && p[2] > p[1]);
  near(probabilities(v(1, 0), [v(1, 0), v(0, 1)], 1)[0], Math.E / (Math.E + 1));
  assert.ok(probabilities(v(1, 0), [v(1, 0), v(0, 1)], 5000).every(Number.isFinite));
});
test("vectors of different sizes and zero vectors are refused", () => {
  assert.throws(() => probabilities(v(1, 0), [v(1, 0, 0)], 1), /sizes differ/);
  assert.throws(() => unit([0, 0]), /zero/);
});
test("topK is ordered and breaks ties by position", () => {
  assert.deepEqual(topK([0.2, 0.4, 0.4], 2).map((x) => x.index), [1, 2]);
});
test("wilson matches known values", () => {
  const [lo, hi] = wilson(65, 68);                // same figures as the Phase 1 report
  near(lo, 0.878, 5e-4); near(hi, 0.985, 5e-4);
  assert.equal(wilson(0, 0), null);
  assert.equal(wilson(5, 5)[1], 1);
});
test("sample is uniform, without repeats, and never larger than the input", () => {
  const seen = new Array(5).fill(0);
  for (let i = 0; i < 20000; i++) sample([0, 1, 2, 3, 4], 2).forEach((x) => seen[x]++);
  seen.forEach((n) => assert.ok(Math.abs(n - 8000) < 400, String(seen)));
  assert.deepEqual(sample([3, 1, 2], 9).sort(), [1, 2, 3]);
});
test("labels: descriptions, duplicates, limits", () => {
  const r = parseLabels("Cats\n\n Receipts : A photo, of a PAPER receipt!\ncats");
  assert.deepEqual(r.labels[1], { name: "Receipts", phrase: "a photo of a paper receipt", described: true });
  assert.equal(r.labels.length, 2);
  assert.deepEqual(r.problems, ['"cats" is listed twice.']);
  assert.match(parseLabels("one").problems[0], /at least two/);
  assert.match(parseLabels(Array.from({ length: 101 }, (_, i) => `l${i}`).join("\n")).problems[0], /at most 100/);
  assert.match(parseLabels(": x\na\nb").problems[0], /no name/);
  assert.equal(normalise("Café—Bar"), "café bar");
});

const batch = () => {
  const b = new Batch({ scale: 10, threshold: 0.9 });
  b.setLabels([{ name: "A", vector: v(1, 0) }, { name: "B", vector: v(0, 1) }]);
  b.add("sure", {}); b.add("unsure", {}); b.add("less", {}); b.add("bad", {}); b.add("todo", {});
  b.setVector("sure", v(1, 0)); b.setVector("less", v(1, 0.9)); b.setVector("unsure", v(1, 0.8)); b.setError("bad", "broken");
  return b;
};
test("review queue holds unsure photos, least certain first", () => {
  const b = batch();
  assert.deepEqual(b.list({ filter: "review" }).map((p) => p.id), ["less", "unsure"]);
  const c = b.counts();
  assert.deepEqual([c.total, c.waiting, c.error, c.review, c.sorted], [5, 1, 1, 2, 1]);
});
test("a set that cannot be trusted sends every photo to review until someone looks", () => {
  const b = batch(), labels = b.labels;
  b.setLabels(labels, { reviewAll: true });
  assert.deepEqual(b.list({ filter: "review" }).map((p) => p.id), ["less", "unsure", "sure"]);
  assert.equal(b.exportPlan().find((x) => x.id === "sure").folder, "Needs a second look");
  b.accept(["sure"]);
  assert.equal(b.needsReview(b.photos.get("sure")), false);
  b.setLabels(labels);
  assert.deepEqual(b.list({ filter: "review" }).map((p) => p.id), ["less", "unsure"]);
});
test("a confident photo can be corrected, and a correction resolves review (X3, X4)", () => {
  const b = batch();
  b.correct("sure", "B");
  assert.equal(b.labelOf(b.photos.get("sure")), "B");
  b.correct("less", NONE);
  assert.deepEqual(b.list({ filter: "review" }).map((p) => p.id), ["unsure"]);
  assert.throws(() => b.correct("sure", "C"), /unknown label/);
});
test("undo restores one action at a time, a bulk accept as one action", () => {
  const b = batch();
  b.correct("less", "B");
  b.accept(["less", "unsure", "bad", "todo"]);
  assert.equal(b.photos.get("less").final, "B");   // accept keeps an earlier correction
  assert.equal(b.photos.get("todo").reviewed, false);
  assert.equal(b.counts().review, 0);
  assert.deepEqual(b.undo().sort(), ["less", "unsure"]);
  assert.equal(b.counts().review, 1);
  b.undo();
  assert.equal(b.counts().review, 2);
  assert.deepEqual(b.undo(), []);
});
test("changing labels re-ranks without new vectors and drops corrections that no longer exist", () => {
  const b = batch();
  b.correct("sure", "B"); b.correct("less", "A");
  b.setLabels([{ name: "A", vector: v(0, 1) }, { name: "C", vector: v(1, 0) }]);
  assert.equal(b.labelOf(b.photos.get("sure")), "C");
  assert.equal(b.photos.get("sure").reviewed, false);
  assert.equal(b.labelOf(b.photos.get("less")), "A");
  assert.deepEqual(b.undo(), []);
});
test("CSV quotes, and disarms spreadsheet formulas", () => {
  assert.equal(toCsv([["a,b", 'q"q', "=1+1", null, 0.5]]), '\ufeff"a,b","q""q",\'=1+1,,0.5\r\n');
});
test("names are safe on Windows and duplicates get a number", () => {
  assert.equal(safeName("../a:b?"), ".._a_b_");
  assert.equal(safeName("CON"), "_CON");
  assert.equal(safeName("..."), "_");
  assert.deepEqual(planPaths([{ folder: "A", name: "x.jpg" }, { folder: "a", name: "X.JPG" }, { folder: "A", name: "x.jpg" }, { folder: "B", name: "x.jpg" }]),
    ["A/x.jpg", "a/X (2).JPG", "A/x (3).jpg", "B/x.jpg"]);
});
test("a real ZIP tool lists and verifies the archive", async () => {
  assert.equal(crc32(new TextEncoder().encode("123456789")), 0xcbf43926);   // published check value
  const files = [{ path: "Cats/one.txt", blob: new Blob(["hello"]) }, { path: "Café/two.bin", blob: new Blob([new Uint8Array(70000).fill(7)]) }];
  const out = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "zip-")), "t.zip");
  fs.writeFileSync(out, Buffer.from(await (await zip(files)).arrayBuffer()));
  const py = 'import sys,zipfile,json;z=zipfile.ZipFile(sys.argv[1]);assert z.testzip() is None;print(json.dumps({i.filename:i.file_size for i in z.infolist()}))';
  const got = JSON.parse(execFileSync(process.env.PYTHON ?? "python3", ["-c", py, out], { encoding: "utf8" }));
  assert.deepEqual(got, { "Cats/one.txt": 5, "Café/two.bin": 70000 });
});
test("local model files are used only on localhost and only when asked", () => {
  const at = (hostname, search) => modelBase({ hostname, search });
  assert.equal(at("localhost", "?models=local"), "/__models/");
  assert.match(at("example.com", "?models=local"), /^https:\/\/huggingface\.co\//);
  assert.match(at("localhost", ""), /^https:\/\/huggingface\.co\//);
});
