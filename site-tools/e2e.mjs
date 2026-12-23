// Drives the real page in Chrome under the real security headers.
//   MODEL_DIR=<folder> node e2e.mjs      (without MODEL_DIR the model is downloaded)
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { audit, open, photos } from "./browser.mjs";

const { page, context, errors, requests, url, close } = await open();
const $ = (s) => page.locator(s);
/** Click an export button, opening the export dialog when needed, and catch the file. */
const grab = async (button, dialog = true) => {
  if (dialog) await $("#export").click();
  const got = await Promise.all([page.waitForEvent("download"), $(button).click()]);
  if (dialog) await $("#e-close").click();
  return got;
};
const idle = () => page.waitForFunction(() => document.querySelector("#progress").hidden && document.documentElement.dataset.ready, null, { timeout: 300000 });
const text = async (s) => (await $(s).textContent()).trim();
let passed = 0;
async function step(name, run) {
  const t = Date.now();
  try { await run(); passed++; console.log(`PASS ${name} (${((Date.now() - t) / 1000).toFixed(1)} s)`); }
  catch (e) { console.log(`FAIL ${name}\n     ${String(e.message ?? e).split("\n").slice(0, 6).join("\n     ")}`); process.exitCode = 1;
    console.log("     page says:", await page.evaluate(() => [document.querySelector("#problem").textContent, document.querySelector("#progress-text").textContent, ...[...document.querySelectorAll(".card")].map((c) => c.dataset.state)]).catch(String), errors.slice(-4));
    throw e; }
}

try {
  const files = photos(5);
  const dir = path.dirname(files[0]), broken = path.join(dir, "broken.png"), note = path.join(dir, "note.txt");
  fs.writeFileSync(broken, "this is not a picture"); fs.writeFileSync(note, "hello");

  await step("page loads isolated, with every label set", async () => {
    await page.goto(url("/app")); await idle();
    assert.equal(await page.evaluate(() => crossOriginIsolated), true);
    assert.equal(await $("#set option").count(), 5);
  });
  await step("photos are sorted while the page stays responsive", async () => {
    await page.evaluate(() => { window.gap = 0; let last = performance.now(); (function f(t) { window.gap = Math.max(window.gap, t - last); last = t; requestAnimationFrame(f); })(last); });
    await $("#files").setInputFiles([...files.slice(0, 4), broken, note]);
    await $("#progress").waitFor({ state: "visible" }); await idle();
    assert.equal(await text("#n-all"), "5");
    assert.match(await text("#problem"), /1 file is not a photo/);
    assert.match(await text('.card[data-state="error"] .c-state'), /cannot open this file/);
    assert.equal(await $('.card[data-state="review"], .card[data-state="sure"]').count(), 4);
    const gap = await page.evaluate(() => window.gap);
    console.log(`     longest pause on the page: ${Math.round(gap)} ms`);
    assert.ok(gap < 1000, `the page froze for ${gap} ms`);
    assert.equal(requests.filter((u) => u.includes("text_model")).length, 0, "a built-in set must not download the text model");
  });
  await step("thumbnails are small copies, not the originals (X28)", async () => {
    assert.equal(await $(".card img").first().evaluate(async (i) => { await i.decode(); return i.naturalWidth; }), 480);
  });
  await step("a correction keeps focus, resolves review and can be undone (X3, X4, X5)", async () => {
    const select = $(".card").nth(1).locator("select");
    await select.focus(); await select.selectOption("Kitchen");
    assert.equal(await page.evaluate(() => document.activeElement.tagName), "SELECT");
    assert.equal(await $(".card").nth(1).getAttribute("data-state"), "checked");
    await $("#undo").click();
    assert.notEqual(await $(".card").nth(1).getAttribute("data-state"), "checked");
    await select.focus(); await select.selectOption("Kitchen");
  });
  await step("keyboard: next, accept, undo", async () => {
    await $(".card .open").first().focus();
    await page.keyboard.press("j"); await page.keyboard.press("j");
    assert.equal(await page.evaluate(() => [...document.querySelectorAll(".card")].indexOf(document.activeElement.closest(".card"))), 2);
    await page.keyboard.press("a");
    assert.equal(await $(".card").nth(2).getAttribute("data-state"), "checked");
    assert.equal(await page.evaluate(() => [...document.querySelectorAll(".card")].indexOf(document.activeElement.closest(".card"))), 3);
  });
  await step("keyboard only: correct three photos in a row, nothing else changes", async () => {
    const values = () => $(".card select").evaluateAll((s) => s.map((x) => x.value));
    const before = await values(), want = ["Garage", "Museum", "Casino"];
    await $(".card .open").first().focus();
    for (const w of want) {
      await page.keyboard.press("c");
      await page.keyboard.type(w.toLowerCase(), { delay: 30 });
      await page.keyboard.press("Enter");
      await page.waitForTimeout(1100);              // longer than the browser's type-ahead memory
      await page.keyboard.press("j");
    }
    assert.deepEqual(await values(), [...want, ...before.slice(3)]);
    for (let i = 0; i < 3; i++) await page.keyboard.press("u");
    assert.deepEqual(await values(), before);
    // The same in the detail view, where j must also move on and change nothing.
    await $(".card .open").first().click();
    await page.keyboard.press("c"); await page.keyboard.type("garage", { delay: 30 }); await page.keyboard.press("Enter");
    await page.waitForTimeout(1100); await page.keyboard.press("j");
    assert.equal(await text("#d-name"), "photo 2.png");
    await page.keyboard.press("Escape"); await page.keyboard.press("u");
    assert.deepEqual(await values(), before);
  });
  await step("accessibility and sizes with photos, custom labels and every dialog open", async () => {
    const found = [], look = async (name) => found.push(...(await audit(page)).map((x) => `${name} ${x}`));
    await look("results");
    await $("#edit").click(); await $("#custom-text").fill("one\none"); await $("#use-custom").click(); await look("custom labels");
    await $("#set").selectOption("rooms");
    await $(".card .open").first().click(); await look("detail"); await $("#d-close").click();
    await $("#export").click(); await look("export"); await $("#e-close").click();
    await $("#clear").click(); await look("confirm"); await page.getByRole("button", { name: "Keep the batch" }).click();
    await $("#check").click(); await $("#k-wrong").click(); await look("check"); await $("#k-close").click();
    assert.deepEqual(found, []);
  });
  await step("detail view: next, change label, close returns focus (X27)", async () => {
    await $(".card .open").first().click();
    await $("#d-next").click();
    assert.equal(await text("#d-name"), "photo 2.png");
    assert.equal(await $("#d-label").inputValue(), "Kitchen");
    await $("#d-label").selectOption("Library"); await page.keyboard.press("Escape");
    assert.equal(await $(".card").nth(1).locator("select").inputValue(), "Library");
    assert.equal(await page.evaluate(() => document.activeElement.className), "open");
  });
  await step("CSV lists every photo", async () => {
    const [d] = await grab("#csv");
    const lines = fs.readFileSync(await d.path(), "utf8").trim().split("\r\n");
    assert.equal(lines.length, 6); assert.match(lines[2], /^photo 2\.png,Library,.*checked/);
  });
  await step("ZIP: one folder per label, every photo once, counts match", async () => {
    await $("#export").click();
    assert.match(await text("#e-summary"), /^5 photos: /);
    const [d] = await grab("#zip", false);
    const py = "import sys,zipfile,json;z=zipfile.ZipFile(sys.argv[1]);assert z.testzip() is None;print(json.dumps([[i.filename,i.file_size] for i in z.infolist()]))";
    const got = JSON.parse(execFileSync(process.env.PYTHON ?? "python3", ["-c", py, await d.path()], { encoding: "utf8" }));
    assert.equal(got.length, 5);
    assert.deepEqual(got.map(([n]) => n.split("/")[1]).sort(), ["broken.png", "photo 1.png", "photo 2.png", "photo 3.png", "photo 4.png"]);
    for (const [n, size] of got) assert.equal(size, fs.statSync(path.join(dir, n.split("/")[1])).size);
    assert.ok(got.some(([n]) => n === "Library/photo 2.png") && got.some(([n]) => n === "Could not be opened/broken.png"));
    assert.match(await text("#e-status"), /^5 photos in the ZIP/);
    const [ps] = await grab("#ps1", false);
    assert.match(fs.readFileSync(await ps.path(), "utf8"), /Move-Photo 'photo 2\.png' 'Library\\photo 2\.png'/);
    await page.evaluate(() => { window.print = () => { window.printed = document.querySelectorAll("#print figure img").length; }; });
    await $("#sheet").click();
    await page.waitForFunction(() => window.printed === 4);
  });
  await step("copy into a folder: right files, right sizes, nothing overwritten", async () => {
    // The browser's private folder has the same interface as a real one and needs no picker.
    await page.evaluate(() => { window.showDirectoryPicker = () => navigator.storage.getDirectory(); });
    const list = () => page.evaluate(async () => {
      const out = [];
      for await (const [folder, d] of await navigator.storage.getDirectory()) for await (const [name, f] of d) out.push([`${folder}/${name}`, (await f.getFile()).size]);
      return out.sort();
    });
    await $("#export").click();
    assert.equal(await $("#e-folder").isVisible(), true);
    await $("#folder-out").click();
    await page.waitForFunction(() => /copied/.test(document.querySelector("#e-status").textContent));
    const first = await list();
    assert.equal(first.length, 5);
    for (const [f, size] of first) assert.equal(size, fs.statSync(path.join(dir, f.split("/")[1])).size);
    await $("#folder-out").click();
    await page.waitForFunction(() => /^0 photos copied\. 5 files were already there/.test(document.querySelector("#e-status").textContent));
    assert.deepEqual(await list(), first);
    await $("#e-close").click();
  });
  await step("check my labels: sample, wrong answer, estimate, kept after reload", async () => {
    await $("#check").click();
    await page.keyboard.press("y"); await page.keyboard.press("y");
    await page.keyboard.press("n"); await $("#k-true").selectOption("Garage"); await $("#k-save").click();
    await page.keyboard.press("y");
    assert.equal(await text("#k-headline"), "3 of 4 right");
    assert.match(await text("#k-meaning"), /That is the whole batch/);
    await $("#k-done").click();
    assert.equal(await $(".card select").evaluateAll((s) => s.filter((x) => x.value === "Garage").length), 1);
    await page.reload(); await idle();
    assert.match(await text("#estimate"), /^Checked 4 of 5: 3 of 4/);
    // Put photo 2 back for the next step.
    const two = $(".card").nth(1).locator("select"); await two.focus(); await two.selectOption("Library");
  });
  await step("show what mattered draws a map", async () => {
    await $(".card .open").first().click(); await $("#d-why").click();
    await page.waitForFunction(() => /mattered most|stood out/.test(document.querySelector("#d-why-text").textContent), null, { timeout: 60000 });
    const said = await text("#d-why-text");
    assert.equal(await $("#d-map").isVisible(), said.includes("mattered most"), said);
    await $("#d-close").click();
  });
  await step("look-alikes view opens and closes", async () => {
    await $('[data-filter="alike"]').click();
    const n = await $(".card").count();
    assert.equal(await $("#none").isVisible(), n === 0);
    await $('[data-filter="all"]').click();
    assert.equal(await $(".card").count(), 5);
  });
  await step("a reload keeps photos and corrections (X6)", async () => {
    await page.reload(); await idle();
    assert.equal(await text("#n-all"), "5");
    assert.equal(await $(".card").nth(1).locator("select").inputValue(), "Library");
    assert.equal(await $(".card").nth(1).getAttribute("data-state"), "checked");
  });
  await step("offline: the page opens and sorts a new photo", async () => {
    await page.evaluate(() => navigator.serviceWorker.ready);
    await context.setOffline(true);
    await page.reload(); await idle();
    await $("#files").setInputFiles(files[4]);
    await page.waitForFunction(() => document.querySelectorAll('.card[data-state="review"], .card[data-state="sure"], .card[data-state="checked"]').length === 5, null, { timeout: 25000 });
    await context.setOffline(false);
  });
  await step("documents: every unchecked photo needs a second look, kept after reload", async () => {
    await $("#set").selectOption("documents");
    const sure = () => $('.card[data-state="sure"]').count();
    assert.equal(await sure(), 0);
    assert.ok(await $('.card[data-state="review"]').count() > 0);
    await page.reload(); await idle();
    assert.equal(await $("#set").inputValue(), "documents");
    assert.equal(await sure(), 0);
  });
  await step("custom labels re-sort without running the photos again", async () => {
    await $("#set").selectOption("custom");
    await $("#custom-text").fill("only one"); await $("#use-custom").click();
    assert.match(await text("#custom-problems"), /at least two/);
    await $("#custom-text").fill("Noise\nPattern: a colourful abstract pattern\nBeach");
    const before = requests.length;
    await $("#use-custom").click();
    await page.waitForFunction(() => document.querySelector("#set-note").textContent.startsWith("3 labels"), null, { timeout: 300000 });
    assert.ok(requests.slice(before).some((u) => u.includes("text_model")));
    assert.ok(!requests.slice(before).some((u) => u.includes("vision_model")));
    const labels = await $(".card select:visible").evaluateAll((s) => s.map((x) => x.value));
    assert.ok(labels.length === 5 && labels.every((l) => ["Noise", "Pattern", "Beach"].includes(l)), String(labels));
    await page.reload(); await idle();
    assert.match(await text("#set-note"), /^3 labels/);
  });
  await step("start over asks first, then clears (X6)", async () => {
    await $("#clear").click(); await page.getByRole("button", { name: "Keep the batch" }).click();
    assert.equal(await text("#n-all"), "6");
    await $("#clear").click(); await page.getByRole("button", { name: "Clear everything" }).click();
    await $("#work").waitFor({ state: "hidden" });
    await page.reload(); await idle();
    assert.equal(await $("#work").isHidden(), true);
  });
  await step("no console errors and no outside requests", async () => {
    const outside = requests.filter((u) => !/^(http:\/\/localhost:|blob:)/.test(u) && !/^https:\/\/(huggingface\.co|[\w.-]+\.hf\.co)\//.test(u));
    assert.deepEqual(outside, []);
    assert.deepEqual(errors, []);
  });
} catch { /* already printed */ } finally {
  await close();
  const expected = 20;   // a step that never ran must fail the run too
  console.log(`${passed} of ${expected} steps passed`);
  if (passed !== expected) process.exitCode ||= 1;
}
