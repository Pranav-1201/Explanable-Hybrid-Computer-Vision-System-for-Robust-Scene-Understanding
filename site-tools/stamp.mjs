// Copy site/ to a folder ready to upload, adding what depends on the public address:
// canonical links, sharing tags, sitemap.xml and robots.txt.
//   SITE_URL=https://example.pages.dev node stamp.mjs <out folder>      PREVIEW=1 blocks search engines
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const SITE = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "site");
export function stamp(siteUrl, out, preview = false) {
  const base = new URL(siteUrl).origin;
  if (!base.startsWith("https://")) throw new Error("SITE_URL must start with https://");
  if (!fs.existsSync(path.join(SITE, "vendor", "ort.wasm.min.mjs"))) throw new Error("site/vendor is missing. Run: npm run vendor");
  if (fs.existsSync(out) && fs.readdirSync(out).length) throw new Error(`${out} is not empty`);
  fs.cpSync(SITE, out, { recursive: true });
  const urls = [];
  for (const f of fs.readdirSync(out, { recursive: true }).map((x) => String(x).replaceAll("\\", "/")).filter((x) => x.endsWith(".html") && x !== "404.html")) {
    const file = path.join(out, f), html = fs.readFileSync(file, "utf8");
    const url = `${base}/${f === "index.html" ? "" : f.replace(/\.html$/, "")}`;
    const title = html.match(/<title>(.+?)<\/title>/)[1], text = html.match(/name="description" content="(.+?)"/)[1];
    urls.push(url);
    fs.writeFileSync(file, html.replace("</head>", `<link rel="canonical" href="${url}">
<meta property="og:type" content="website">
<meta property="og:title" content="${title}">
<meta property="og:description" content="${text}">
<meta property="og:url" content="${url}">
<meta property="og:image" content="${base}/img/app.jpg">
<meta name="twitter:card" content="summary_large_image">
</head>`));
  }
  fs.writeFileSync(path.join(out, "sitemap.xml"), `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls.sort().map((u) => `<url><loc>${u}</loc></url>`).join("\n")}\n</urlset>\n`);
  fs.writeFileSync(path.join(out, "robots.txt"), preview ? "User-agent: *\nDisallow: /\n" : `User-agent: *\nAllow: /\n\nSitemap: ${base}/sitemap.xml\n`);
  return urls;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const urls = stamp(process.env.SITE_URL, process.argv[2], process.env.PREVIEW === "1");
  console.log(`${urls.length} pages ready in ${process.argv[2]}`);
}
