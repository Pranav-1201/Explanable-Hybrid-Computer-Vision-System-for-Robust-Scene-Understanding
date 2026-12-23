// Roadmap Phase 3 acceptance: type three labels, add 200 photos, correct some by
// keyboard without losing place, reload, and find everything intact.
import assert from "node:assert/strict";
import { open, photos } from "./browser.mjs";

const N = 200;
const { page, errors, url, close } = await open();
const states = () => page.$$eval(".card", (c) => c.map((x) => `${x.dataset.id}|${x.querySelector("select").value}|${x.dataset.state}`));
const place = () => page.evaluate(() => [[...document.querySelectorAll(".card")].indexOf(document.activeElement.closest(".card")), Math.round(scrollY)]);
try {
  await page.goto(url("/app"));
  await page.waitForFunction(() => document.documentElement.dataset.ready);
  await page.locator("#set").selectOption("custom");
  await page.locator("#custom-text").fill("Stripes\nGrid: a grid of coloured squares\nLandscape");
  await page.locator("#use-custom").click();
  await page.waitForFunction(() => document.querySelector("#set-note").textContent.startsWith("3 labels"), null, { timeout: 120000 });

  const t = Date.now();
  await page.locator("#files").setInputFiles(photos(N, 320, 240));
  await page.waitForFunction((n) => { const c = document.querySelectorAll(".card"); return c.length === n && ![...c].some((x) => x.dataset.state === "waiting"); }, N, { timeout: 280000 });
  const seconds = (Date.now() - t) / 1000;
  console.log(`${N} photos in ${seconds.toFixed(0)} s, ${(seconds / N).toFixed(2)} s each`);
  assert.equal((await states()).filter((s) => s.endsWith("|error")).length, 0);

  // Walk to photo 120 by keyboard, change its label, and check nothing moved.
  await page.locator(".card .open").first().focus();
  for (let i = 0; i < 120; i++) await page.keyboard.press("j");
  await page.waitForTimeout(300);
  const before = await place();
  assert.equal(before[0], 120);
  await page.keyboard.press("c");
  const select = page.locator(".card").nth(120).locator("select");
  const old = await select.inputValue(), next = old === "Landscape" ? "Stripes" : "Landscape";
  await page.keyboard.type(next.toLowerCase(), { delay: 30 });
  await page.keyboard.press("Enter");
  await page.waitForTimeout(300);
  assert.deepEqual(await place(), before);
  assert.equal(await select.inputValue(), next);

  const saved = await states();
  await page.waitForTimeout(500);
  await page.reload();
  await page.waitForFunction((n) => document.documentElement.dataset.ready && document.querySelectorAll(".card").length === n, N);
  assert.deepEqual(await states(), saved);
  assert.deepEqual(errors, []);
  console.log("PASS");
} catch (e) { console.log(`FAIL ${e.message}`); process.exitCode ||= 1; } finally { await close(); }
