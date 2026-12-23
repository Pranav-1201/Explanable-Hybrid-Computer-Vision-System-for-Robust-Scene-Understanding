import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { unit } from "../../site/js/core/score.mjs";
import { sample, summarise, wilson } from "../../site/js/core/stats.mjs";
import { NONE } from "../../site/js/core/labels.mjs";
import { Batch } from "../../site/js/core/batch.mjs";
import { dropCommonFolder, planPaths, powershellScript, shellScript } from "../../site/js/core/export.mjs";

const v = (...x) => unit(Float32Array.from(x));
const batch = () => {
  const b = new Batch({ scale: 10, threshold: 0.9 });
  b.setLabels([{ name: "A", vector: v(1, 0) }, { name: "B", vector: v(0, 1) }]);
  for (const id of ["one", "two", "three", "four", "bad", "todo"]) b.add(id, { name: `${id}.jpg`, path: `in/${id}.jpg` });
  b.setVector("one", v(1, 0)); b.setVector("two", v(1, 0.01)); b.setVector("three", v(1, 0.9)); b.setVector("four", v(0, 1));
  b.setError("bad", "broken"); b.correct("four", NONE);
  return b;
};

test("an export holds every photo once, whatever its state", () => {
  const plan = batch().exportPlan();
  assert.deepEqual(plan.map((p) => p.folder), ["A", "A", "Needs a second look", "None of these", "Could not be opened", "Not sorted yet"]);
  assert.equal(new Set(planPaths(plan)).size, 6);
  assert.equal(batch().exportPlan({ separateReview: false })[2].folder, "A");
  assert.deepEqual(batch().exportPlan({ rename: true }).map((p) => p.name).slice(0, 3), ["A 001.jpg", "A 002.jpg", "Needs a second look 001.jpg"]);
});
test("look-alikes are grouped, also through a chain", () => {
  const b = new Batch({ scale: 1, threshold: 0 });
  [["a", 0], ["b", 0.2], ["c", 0.4], ["d", 1.5]].forEach(([id, t]) => { b.add(id, {}); b.setVector(id, v(Math.cos(t), Math.sin(t))); });
  assert.deepEqual(b.lookalikes(0.97), [["a", "b", "c"]]);   // a and c alone are 0.92
  assert.deepEqual(b.lookalikes(0.999), []);
});
test("check summary counts per suggested label", () => {
  const s = summarise([{ label: "A", right: true }, { label: "A", right: false }, { label: "B", right: true }]);
  assert.deepEqual([s.all.right, s.all.n], [2, 3]);
  assert.deepEqual(s.byLabel.map((l) => [l.label, l.right, l.n]), [["A", 1, 2], ["B", 1, 1]]);
});
test("a 20-photo check covers the true accuracy of the field set about 95% of the time", () => {
  // 68 photos, 65 right: the measured field result. Seeded, so the figure is repeatable.
  let seed = 7; const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
  const all = Array.from({ length: 68 }, (_, i) => i >= 3), runs = 20000;
  let covered = 0;
  for (let i = 0; i < runs; i++) { const [lo, hi] = wilson(sample(all, 20, random).filter(Boolean).length, 20); if (lo <= 65 / 68 && 65 / 68 <= hi) covered++; }
  console.log(`# interval held the true figure in ${(100 * covered / runs).toFixed(1)}% of ${runs} draws`);
  assert.ok(covered / runs >= 0.94);
});

const NAMES = ["plain.txt", "it's.txt", "curly\u2019quote.txt", "$(touch pwned).txt", "a;b & c.txt", "-n.txt", "été [1].txt", "`x`.txt"];
function runMove(script, command, args) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "move-"));
  for (const n of NAMES) fs.writeFileSync(path.join(dir, n), n);
  fs.mkdirSync(path.join(dir, "It's \u2018A\u2019"));
  fs.writeFileSync(path.join(dir, "It's \u2018A\u2019", "plain.txt"), "old");
  const file = path.join(dir, `move.${script === powershellScript ? "ps1" : "sh"}`);
  fs.writeFileSync(file, script([...NAMES, "missing.txt"].map((n) => ({ from: n, to: `It's \u2018A\u2019/${n}` }))));
  const r = spawnSync(command, [...args, path.basename(file)], { cwd: dir, encoding: "utf8" });
  assert.equal(r.status, 0, r.stderr);
  assert.equal(r.stderr, "");
  for (const n of NAMES.slice(1)) assert.equal(fs.readFileSync(path.join(dir, "It's \u2018A\u2019", n), "utf8"), n);
  assert.equal(fs.readFileSync(path.join(dir, "It's \u2018A\u2019", "plain.txt"), "utf8"), "old", "an existing file was overwritten");
  assert.equal(fs.readFileSync(path.join(dir, "plain.txt"), "utf8"), "plain.txt");
  assert.match(r.stdout, /Already there/); assert.match(r.stdout, /Not found/);
  assert.ok(!fs.readdirSync(dir).includes("pwned"));
}
test("the shell script moves awkward names and never overwrites", () => runMove(shellScript, "sh", []));
test("the PowerShell script moves awkward names and never overwrites", { skip: process.platform !== "win32" && "Windows only" },
  () => runMove(powershellScript, "powershell.exe", ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]));
test("a chosen folder's own name is dropped from the move paths, but only when shared", () => {
  assert.deepEqual(dropCommonFolder(["Trip/a.jpg", "Trip/day 2/b.jpg"]), ["a.jpg", "day 2/b.jpg"]);
  assert.deepEqual(dropCommonFolder(["Trip/a.jpg", "b.jpg"]), ["Trip/a.jpg", "b.jpg"]);
  assert.deepEqual(dropCommonFolder(["a.jpg"]), ["a.jpg"]);
  assert.deepEqual(dropCommonFolder(["Trip/a.jpg", "Tripod/b.jpg"]), ["Trip/a.jpg", "Tripod/b.jpg"]);
  assert.deepEqual(dropCommonFolder([]), []);
});
test("one visit to the label list is one undo step", () => {
  const b = batch();
  b.correct("one", "B"); b.correct("one", "A", { merge: true }); b.correct("one", "B", { merge: true });
  b.undo();
  assert.deepEqual([b.photos.get("one").final, b.photos.get("one").reviewed], [null, false]);
  b.correct("two", "B"); b.correct("one", "B", { merge: true });   // another photo never merges
  b.undo();
  assert.equal(b.photos.get("two").final, "B");
});
