// Accessibility, layout and page weight for every page, at four widths and in both
// colour schemes. Needs no model.
import fs from "node:fs";
import { createRequire } from "node:module";
import { open } from "./browser.mjs";

const axe = fs.readFileSync(createRequire(import.meta.url).resolve("axe-core/axe.min.js"), "utf8");
const PAGES = ["/", "/app", "/how-it-works", "/evaluation", "/about", "/privacy", "/terms", "/404", "/notes/hybrid", "/notes/calibration", "/notes/zero-shot"];
const BUDGET_KB = 600;            // everything a reading page loads; the app adds its libraries
const { page, url, close } = await open();
let bad = 0;
const fail = (m) => { bad++; console.log(`FAIL ${m}`); };
try {
  for (const p of PAGES) {
    await page.emulateMedia({ colorScheme: "light" });
    const status = (await page.goto(url(p), { waitUntil: "load" })).status();
    if (status !== 200) fail(`${p} answered ${status}`);
    if (p === "/app") await page.waitForFunction(() => document.documentElement.dataset.ready);
    const kb = await page.evaluate(() => performance.getEntriesByType("resource").concat(performance.getEntriesByType("navigation")).reduce((n, r) => n + r.decodedBodySize, 0) / 1024);
    if (kb > (p === "/app" ? 1000 : BUDGET_KB)) fail(`${p} weighs ${Math.round(kb)} KB`);
    for (const width of [320, 375, 768, 1440]) {
      await page.setViewportSize({ width, height: 900 });
      const r = await page.evaluate(() => ({
        over: document.documentElement.scrollWidth - innerWidth,
        // Links inside a sentence are exempt (WCAG 2.5.8); everything else is 44 px.
        small: [...document.querySelectorAll("button, select, input:not([type=checkbox]), textarea, .button, nav a, .brand, .tick")].filter((e) => { const b = e.getBoundingClientRect(); return b.height && b.height < 43.5; }).map((e) => `${e.textContent.trim().slice(0, 20)} ${e.getBoundingClientRect().height}`),
      }));
      if (r.over > 0) fail(`${p} at ${width}: ${r.over} px too wide`);
      if (r.small.length) fail(`${p} at ${width}: under 44 px: ${r.small}`);
    }
    for (const colorScheme of ["light", "dark"]) {
      await page.emulateMedia({ colorScheme });
      await page.evaluate(axe);
      const v = await page.evaluate(() => axe.run().then((r) => r.violations.map((x) => `${x.impact}: ${x.id} (${x.nodes[0].target})`)));
      for (const x of v) fail(`${p} ${colorScheme}: ${x}`);
    }
    console.log(`checked ${p} (${Math.round(kb)} KB)`);
  }
} finally { await close(); }
console.log(bad ? `${bad} problems` : `PASS ${PAGES.length} pages`);
process.exitCode ||= bad ? 1 : 0;
