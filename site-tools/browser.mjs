// Shared helpers for the browser tests: a gentle Chrome, and generated test photos
// (the private field photos must never be needed to run these tests).
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import { createRequire } from "node:module";
import { chromium } from "playwright-core";
import { crc32 } from "../site/js/core/export.mjs";
import { start } from "./serve.mjs";

const FLOOR_GB = 0.4;

export async function open({ viewport = { width: 1200, height: 900 } } = {}) {
  os.setPriority(os.constants.priority.PRIORITY_LOW);
  const live = process.env.SITE_URL?.replace(/\/$/, "");      // set it to test a deployed site
  const { server, port } = live ? {} : await start();
  // CI installs Playwright's own Chromium; locally the installed Chrome is used.
  const browser = await chromium.launch({ channel: process.env.CI ? undefined : "chrome", args: ["--disable-gpu"] });
  const context = await browser.newContext({ viewport, acceptDownloads: true });
  const page = await context.newPage();
  const errors = [], requests = [];
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  page.on("pageerror", (e) => errors.push(String(e)));
  context.on("request", (r) => requests.push(r.url()));
  const guard = setInterval(() => { if (os.freemem() / 2 ** 30 < FLOOR_GB) { console.error("STOPPED: low RAM"); browser.close(); process.exitCode = 3; } }, 1000);
  const base = live ?? `http://localhost:${port}`;
  const url = (p) => base + p + (process.env.MODEL_DIR && !live ? "?models=local" : "");
  const close = async () => { clearInterval(guard); await browser.close(); server?.close(); };
  return { page, context, errors, requests, url, close };
}

function png(w, h, colour) {
  const raw = Buffer.alloc((w * 3 + 1) * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) colour(x, y).forEach((v, c) => { raw[y * (w * 3 + 1) + 1 + x * 3 + c] = v; });
  const chunk = (type, data) => {
    const body = Buffer.concat([Buffer.from(type), data]), len = Buffer.alloc(4), crc = Buffer.alloc(4);
    len.writeUInt32BE(data.length); crc.writeUInt32BE(crc32(body));
    return Buffer.concat([len, body, crc]);
  };
  const head = Buffer.alloc(13);
  head.writeUInt32BE(w, 0); head.writeUInt32BE(h, 4); head.set([8, 2, 0, 0, 0], 8);
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", head), chunk("IDAT", zlib.deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}

/** n different pictures, written to a new temporary folder. */
export function photos(n, w = 640, h = 480) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "photos-"));
  return Array.from({ length: n }, (_, i) => {
    const f = path.join(dir, `photo ${i + 1}.png`);
    fs.writeFileSync(f, png(w, h, (x, y) => [(x * (i + 1)) & 255, (y * (i + 3)) & 255, (((x >> 5) ^ (y >> 5)) * 40 * (i + 1)) & 255]));
    return f;
  });
}

const axe = fs.readFileSync(createRequire(import.meta.url).resolve("axe-core/axe.min.js"), "utf8");
/** Problems with the page as it is now: too wide, controls under 44 px, axe findings in light and dark. */
export async function audit(page, widths = [375, 1200]) {
  const found = [], size = page.viewportSize();
  for (const width of widths) {
    await page.setViewportSize({ width, height: 900 });
    const r = await page.evaluate(() => ({
      over: document.documentElement.scrollWidth - innerWidth,
      // Links inside a sentence are exempt (WCAG 2.5.8); everything else is 44 px.
      small: [...document.querySelectorAll("button, select, input:not([type=checkbox]), textarea, .button, nav a, .brand, .tick")].filter((e) => { const b = e.getBoundingClientRect(); return b.height && b.height < 43.5; }).map((e) => `${e.id || e.textContent.trim().slice(0, 20)} ${e.getBoundingClientRect().height}`),
    }));
    if (r.over > 0) found.push(`at ${width}: ${r.over} px too wide`);
    if (r.small.length) found.push(`at ${width}: under 44 px: ${r.small}`);
  }
  await page.setViewportSize(size);
  await page.evaluate(axe);
  for (const colorScheme of ["light", "dark"]) {
    await page.emulateMedia({ colorScheme });
    found.push(...(await page.evaluate(() => axe.run().then((r) => r.violations.map((x) => `${x.impact}: ${x.id} (${x.nodes.slice(0, 3).map((n) => n.target)})`)))).map((x) => `${colorScheme}: ${x}`));
  }
  await page.emulateMedia({ colorScheme: null });
  return found;
}
