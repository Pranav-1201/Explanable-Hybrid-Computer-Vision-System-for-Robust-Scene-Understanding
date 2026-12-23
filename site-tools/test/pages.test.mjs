import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import os from "node:os";
import { stamp } from "../stamp.mjs";

const SITE = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "site");
const pages = fs.readdirSync(SITE, { recursive: true }).map(String).filter((f) => f.endsWith(".html") && !f.startsWith("vendor"));
const html = Object.fromEntries(pages.map((p) => [p.replaceAll("\\", "/"), fs.readFileSync(path.join(SITE, p), "utf8")]));
const one = (s, re) => [...s.matchAll(re)].map((m) => m[1]);

test("the eight planned pages and the notes exist", () => {
  for (const p of ["index", "app", "how-it-works", "evaluation", "about", "privacy", "terms", "404", "notes/hybrid", "notes/calibration", "notes/zero-shot"]) assert.ok(html[`${p}.html`], p);
});
test("every page has one h1, its own title and its own description", () => {
  const titles = new Set(), texts = new Set();
  for (const [p, s] of Object.entries(html)) {
    assert.equal(one(s, /<(h1)[ >]/g).length, 1, p);
    const [t] = one(s, /<title>(.+?)<\/title>/g); assert.ok(t.length <= 65 && !titles.has(t), `${p}: ${t}`); titles.add(t);
    if (p === "404.html") continue;
    const [d] = one(s, /name="description" content="(.+?)"/g); assert.ok(d.length <= 170 && !texts.has(d), `${p}: ${d.length}`); texts.add(d);
  }
});
test("every page shares one header and one footer", () => {
  const part = (s, re) => s.match(re)?.[0].replace(' aria-current="page"', "").replace(/\s+/g, " ");
  const full = Object.entries(html).filter(([p]) => p !== "404.html");
  for (const re of [/<header[\s\S]+?<\/header>/, /<footer[\s\S]+?<\/footer>/]) assert.equal(new Set(full.map(([, s]) => part(s, re))).size, 1);
});
test("links, styles, scripts and pictures inside the site exist", () => {
  for (const [p, s] of Object.entries(html)) for (const u of one(s, /(?:href|src)="(\/[^"]*)"/g)) {
    const f = path.join(SITE, u.split("#")[0]);
    assert.ok([f, `${f}.html`, path.join(f, "index.html")].some((x) => fs.existsSync(x) && fs.statSync(x).isFile()), `${p} -> ${u}`);
  }
});
test("nothing inline that the security policy would block, and no em dashes", () => {
  for (const [p, s] of Object.entries(html)) assert.doesNotMatch(s, /<style|<script(?![^>]*\ssrc=)|\sstyle="|\son\w+="|\u2014/, p);
});
test("the offline list names files that exist", () => {
  const sw = fs.readFileSync(path.join(SITE, "sw.js"), "utf8");
  for (const u of one(sw.split("];")[0], /"(\/[^"]+)"/g)) assert.ok([u, `${u}.html`].some((x) => fs.existsSync(path.join(SITE, x))), u);
});
test("the deploy copy has addresses, a sitemap, and no file over the 25 MiB host limit", () => {
  const out = fs.mkdtempSync(path.join(os.tmpdir(), "deploy-")), urls = stamp("https://example.pages.dev/", out);
  assert.equal(urls.length, pages.length - 1);
  assert.ok(urls.includes("https://example.pages.dev/") && urls.includes("https://example.pages.dev/notes/hybrid"));
  assert.match(fs.readFileSync(path.join(out, "about.html"), "utf8"), /rel="canonical" href="https:\/\/example\.pages\.dev\/about"/);
  assert.match(fs.readFileSync(path.join(out, "robots.txt"), "utf8"), /Sitemap: https:\/\/example/);
  for (const f of fs.readdirSync(out, { recursive: true })) assert.ok(fs.statSync(path.join(out, String(f))).size < 25 * 2 ** 20, String(f));
  assert.throws(() => stamp("http://example.com", path.join(out, "x")), /https/);
  assert.throws(() => stamp("https://example.com", out), /not empty/);
});
