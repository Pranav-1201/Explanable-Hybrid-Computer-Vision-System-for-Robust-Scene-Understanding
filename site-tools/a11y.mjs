// Accessibility, layout and page weight for every page, at four widths and in both
// colour schemes. Needs no model.
import { audit, open } from "./browser.mjs";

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
    for (const x of await audit(page, [320, 375, 768, 1440])) fail(`${p} ${x}`);
    console.log(`checked ${p} (${Math.round(kb)} KB)`);
  }
} finally { await close(); }
console.log(bad ? `${bad} problems` : `PASS ${PAGES.length} pages`);
process.exitCode ||= bad ? 1 : 0;
