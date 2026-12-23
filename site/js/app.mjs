import { DIM } from "./core/config.mjs";
import { SCALE, THRESHOLD } from "./core/calibration.mjs";
import { Batch } from "./core/batch.mjs";
import { NONE, parseLabels } from "./core/labels.mjs";
import { toCsv } from "./core/export.mjs";
import { Engine } from "./engine.mjs";
import { store } from "./store.mjs";

const $ = (id) => document.getElementById(id);
const batch = new Batch({ scale: SCALE, threshold: THRESHOLD });
const files = new Map();      // id -> File, for photos added in this visit
const thumbs = new Map();     // id -> object URL
const cards = new Map();      // id -> <li>
const view = { filter: "all", label: null, shown: [], open: null };
let labelSet = { id: "rooms", text: "" }, presets, running = false, paused = false, saveWorks = true;

const pct = (p) => (p < 0.01 ? "under 1%" : `${Math.floor(p * 100)}%`);   // never rounds 99.6% up to 100%
const labelName = (l) => (l === NONE ? "None of these" : l);
const plural = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
function say(text) { $("live").textContent = ""; setTimeout(() => { $("live").textContent = text; }, 50); }
function problem(text) { $("problem").textContent = text ?? ""; $("problem").hidden = !text; }
addEventListener("error", (e) => problem(`Something went wrong: ${e.message}`));
addEventListener("unhandledrejection", (e) => problem(`Something went wrong: ${e.reason?.message ?? e.reason}`));

const engine = new Engine(({ kind, loaded, total }) => {
  if (kind === "unsaved") return problem("This browser could not save the model, so it will be downloaded again next time.");
  const what = { vision: "Downloading the image model", text: "Downloading the text model", labels: "Preparing labels" }[kind];
  if (what) showProgress(kind === "labels" ? `${what}: ${loaded} of ${total}` : `${what}: ${Math.round(loaded / 1e6)} of ${Math.round(total / 1e6)} MB`, loaded / total);
});
function showProgress(text, value) {
  $("progress").hidden = false;
  $("progress-text").textContent = text;
  value === undefined ? $("bar").removeAttribute("value") : ($("bar").value = value);
}

// ---- storage ----
async function save(ids, newFiles) {
  if (!saveWorks) return;
  try { await store.save(ids.map((id) => batch.photos.get(id)).filter(Boolean), newFiles); }
  catch {
    saveWorks = false;
    problem("This browser has no room to save the batch, so a reload will lose it. Sorting still works.");
  }
}

// ---- labels ----
async function loadPresets() {
  const [json, bin] = await Promise.all([fetch("/data/presets.json"), fetch("/data/presets.bin")]);
  if (!json.ok || !bin.ok) throw new Error("the built-in labels could not be loaded");
  const meta = await json.json(), all = new Float32Array(await bin.arrayBuffer());
  let at = 0;
  presets = meta.sets.map((s) => ({ ...s, labels: s.labels.map((name) => ({ name, vector: all.slice(at, (at += DIM)) })) }));
  $("set").replaceChildren(...presets.map((s) => new Option(s.name, s.id)), new Option("My own labels", "custom"));
}
function applyLabels(labels, set) {
  labelSet = set;
  batch.setLabels(labels);
  view.label = null;
  $("set").value = set.id;
  $("custom").hidden = set.id !== "custom";
  $("edit").hidden = set.id === "custom";
  const p = presets.find((x) => x.id === set.id);
  $("set-note").textContent = p ? p.note : `${plural(labels.length, "label")} in use. Accuracy on your own labels is unknown until you check some photos.`;
  store.setMeta("labels", { set, labels: p ? null : labels }).catch(() => {});
  save([...batch.photos.keys()]);
  renderAll();
}
$("set").onchange = () => {
  const p = presets.find((x) => x.id === $("set").value);
  if (p) { applyLabels(p.labels, { id: p.id, text: labelSet.text }); say(`Now using ${p.name}.`); }
  else { $("custom").hidden = false; $("edit").hidden = true; $("custom-text").value ||= labelSet.text; $("custom-text").focus(); }
};
$("edit").onclick = () => {
  $("custom-text").value = batch.labels.map((l) => l.name).join("\n");
  $("custom").hidden = false; $("set").value = "custom"; $("edit").hidden = true; $("custom-text").focus();
};
$("custom").onsubmit = async (e) => {
  e.preventDefault();
  const text = $("custom-text").value, { labels, problems } = parseLabels(text);
  $("custom-problems").replaceChildren(...problems.map((p) => Object.assign(document.createElement("li"), { textContent: p })));
  if (problems.length) return;
  $("use-custom").disabled = true;
  problem();
  showProgress("Preparing labels");
  try {
    const vectors = await engine.call("labels", { labels, interior: false });
    applyLabels(labels.map((l, i) => ({ name: l.name, vector: vectors[i] })), { id: "custom", text });
    say(`${plural(labels.length, "label")} ready.`);
  } catch (err) { problem(err.message); }
  $("use-custom").disabled = false;
  if (!running) $("progress").hidden = true;
};

// ---- adding photos ----
async function add(list) {
  problem();
  const fresh = new Map();
  let repeats = 0, others = 0;
  for (const f of list) {
    if (!f.type.startsWith("image/") && !/\.(heic|heif|avif)$/i.test(f.name)) { others++; continue; }
    const path = f.webkitRelativePath || f.name, id = `${path}|${f.size}|${f.lastModified}`;
    if (batch.add(id, { name: f.name, path, size: f.size, added: Date.now() + fresh.size / 1e4 })) { files.set(id, f); fresh.set(id, f); } else repeats++;
  }
  const notes = [repeats && `${plural(repeats, "photo was", "photos were")} already in the batch`, others && `${plural(others, "file is", "files are")} not a photo`].filter(Boolean);
  if (notes.length) problem(`Skipped: ${notes.join("; ")}.`);
  if (!fresh.size) return;
  renderAll();
  say(`${plural(fresh.size, "photo")} added.`);
  save([...fresh.keys()], fresh);
  process();
}
const pick = (input) => { input.onchange = () => { add([...input.files]); input.value = ""; }; return () => input.click(); };
$("pick").onclick = pick($("files"));
$("pick-folder").onclick = pick($("folder"));
let dragDepth = 0;
const drag = (on) => $("drop").classList.toggle("over", on);
addEventListener("dragenter", (e) => { e.preventDefault(); drag(++dragDepth > 0); });
addEventListener("dragleave", () => drag(--dragDepth > 0));
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => { e.preventDefault(); drag(Boolean((dragDepth = 0))); add([...e.dataTransfer.files]); });

// ---- running the model ----
async function process() {
  if (running || paused) return;
  running = true;
  const started = performance.now();
  let finished = 0;
  try {
    showProgress("Loading the model");
    await engine.call("prepare");
    for (;;) {
      const next = [...batch.photos.values()].find((p) => p.status === "waiting");
      if (!next || paused) break;
      const left = batch.counts().waiting, total = finished + left, each = (performance.now() - started) / finished / 1000;
      const eta = finished >= 5 ? `, about ${left * each < 90 ? `${Math.ceil(left * each)} seconds` : `${Math.ceil((left * each) / 60)} minutes`} left` : "";
      showProgress(`Sorting ${finished + 1} of ${total}${eta}`, finished / total);
      const file = files.get(next.id) ?? await store.file(next.id).catch(() => null);
      try {
        if (!file) throw new Error("This file is no longer saved here. Add it again.");
        const r = await engine.call("image", { file });
        if (!batch.photos.has(next.id)) break;    // the batch was cleared meanwhile
        Object.assign(next, { thumb: r.thumb, width: r.width, height: r.height });
        batch.setVector(next.id, r.vector);
      } catch (e) {
        if (!batch.photos.has(next.id)) break;
        if (/stopped unexpectedly|download|integrity/.test(e.message)) throw e;   // not this photo's fault
        batch.setError(next.id, e.message);
      }
      finished++;
      save([next.id]);
      renderCard(next.id);
      renderCounts();
    }
    if (finished && !paused) { const c = batch.counts(); say(`Done. ${c.sorted} sorted, ${plural(c.review, "photo needs", "photos need")} a second look.`); }
  } catch (e) {
    if (batch.photos.size) { problem(e.message); paused = true; }
  } finally {
    running = false;
    const waiting = batch.counts().waiting;
    $("progress").hidden = !waiting;
    if (waiting) showProgress(`Paused. ${plural(waiting, "photo")} left.`, 0);
    $("pause").textContent = paused ? "Continue" : "Pause";
    if (waiting && !paused) process();            // photos added while finishing
  }
}
$("pause").onclick = () => { paused = !paused; $("pause").textContent = paused ? "Continue" : "Pause"; if (!paused) { problem(); process(); } };

// ---- drawing ----
function thumbUrl(p) {
  if (!thumbs.has(p.id) && p.thumb) thumbs.set(p.id, URL.createObjectURL(p.thumb));
  return thumbs.get(p.id) ?? "";
}
function fillOptions(select, p) {
  const now = batch.labelOf(p);
  const top = p.top.map((t) => t.name), rest = batch.labels.map((l) => l.name).filter((n) => !top.includes(n)).sort((a, b) => a.localeCompare(b));
  select.replaceChildren(...[...top, ...rest, NONE].map((n) => new Option(labelName(n), n, false, n === now)));
}
function newCard(p) {
  const li = document.createElement("li");
  li.className = "card";
  li.dataset.id = p.id;
  li.innerHTML = `<button type="button" class="open"><img alt="" loading="lazy" decoding="async"></button>
    <div class="c-body"><p class="c-state"></p><select class="c-label"></select><p class="c-file"></p></div>`;
  li.querySelector(".c-file").textContent = p.name;
  const select = li.querySelector("select");
  select.setAttribute("aria-label", `Label for ${p.name}`);
  // Filled when first used: hundreds of cards times 67 options is slow to build.
  select.onfocus = select.onpointerdown = () => { if (select.options.length < 2) fillOptions(select, p); };
  select.onchange = () => change(p.id, select.value);
  li.querySelector(".open").onclick = () => openDetail(p.id);
  cards.set(p.id, li);
  return li;
}
/** Update one card in place, so focus and scroll position never move (audit X5). */
function renderCard(id) {
  const p = batch.photos.get(id), li = cards.get(id);
  if (!li) return;
  const review = batch.needsReview(p), label = batch.labelOf(p);
  const state = p.status === "waiting" ? "waiting" : p.status === "error" ? "error" : review ? "review" : p.reviewed ? "checked" : "sure";
  li.dataset.state = state;
  li.querySelector(".c-state").textContent = { waiting: "Waiting", error: p.error, review: `Second look, ${pct(batch.confidenceOf(p))}`, checked: "Checked by you", sure: `Sorted, ${pct(batch.confidenceOf(p))}` }[state];
  const img = li.querySelector("img"), url = thumbUrl(p);
  if (url && img.getAttribute("src") !== url) img.src = url;
  const select = li.querySelector("select");
  select.hidden = p.status !== "done";
  if (p.status === "done") {
    if (document.activeElement === select) { if (select.value !== label) fillOptions(select, p); }
    else select.replaceChildren(new Option(labelName(label), label, true, true));
  }
  li.querySelector(".open").setAttribute("aria-label", `Open ${p.name}${label ? `, ${labelName(label)}` : ""}${review ? ", needs a second look" : ""}`);
}
function renderList() {
  view.shown = batch.list(view).map((p) => p.id);
  $("grid").replaceChildren(...view.shown.map((id) => cards.get(id) ?? newCard(batch.photos.get(id))));
  view.shown.forEach(renderCard);
  $("none").hidden = view.shown.length > 0;
}
function renderCounts() {
  const c = batch.counts();
  $("work").hidden = c.total === 0;
  $("first-run").hidden = c.total > 0;
  $("n-all").textContent = c.total;
  $("n-review").textContent = c.review;
  $("undo").disabled = !batch.history.length;
  const options = [new Option("Every label", "")];
  for (const [l, n] of [...c.byLabel].sort((a, b) => b[1] - a[1])) options.push(new Option(`${labelName(l)} (${n})`, l, false, l === view.label));
  if (view.label !== null && !c.byLabel.has(view.label)) options.push(new Option(`${labelName(view.label)} (0)`, view.label, false, true));
  if (document.activeElement !== $("by-label")) $("by-label").replaceChildren(...options);
}
function renderAll() { renderList(); renderCounts(); }

for (const b of document.querySelectorAll("[data-filter]")) b.onclick = () => {
  view.filter = b.dataset.filter;
  for (const x of document.querySelectorAll("[data-filter]")) x.setAttribute("aria-pressed", String(x === b));
  renderAll();
  say(`Showing ${plural(view.shown.length, "photo")}.`);
};
$("by-label").onchange = () => { view.label = $("by-label").value || null; $("by-label").blur(); renderAll(); say(`Showing ${plural(view.shown.length, "photo")}.`); };

// ---- corrections ----
function changed(ids) { ids.forEach(renderCard); renderCounts(); save(ids); if (view.open) drawDetail(); }
function change(id, label) { batch.correct(id, label); changed([id]); say(`${batch.photos.get(id).name}: ${labelName(label)}.`); }
function accept(ids) {
  const open = ids.filter((id) => { const p = batch.photos.get(id); return p.status === "done" && !p.reviewed; });
  if (!open.length) return;
  batch.accept(open);
  changed(open);
  say(`${plural(open.length, "photo")} accepted.`);
}
function undo() { const ids = batch.undo(); if (ids.length) { changed(ids); say(`Undone for ${plural(ids.length, "photo")}.`); } }
$("accept").onclick = () => accept(view.shown);
$("undo").onclick = undo;

// ---- detail ----
function openDetail(id) { view.open = id; drawDetail(); if (!$("detail").open) $("detail").showModal(); }
async function drawDetail() {
  const id = view.open, p = batch.photos.get(id), at = view.shown.indexOf(id);
  $("d-name").textContent = p.name;
  $("d-top").replaceChildren(...p.top.map((t) => {
    const li = document.createElement("li"), m = document.createElement("meter");
    m.value = t.p;
    li.append(`${t.name} ${pct(t.p)}`, m);
    return li;
  }));
  $("d-label").disabled = $("d-accept").disabled = p.status !== "done";
  if (p.status === "done") fillOptions($("d-label"), p); else $("d-label").replaceChildren();
  $("d-accept").textContent = p.reviewed ? "Checked" : "Accept";
  $("d-prev").disabled = at <= 0;
  $("d-next").disabled = at < 0 || at >= view.shown.length - 1;
  if ($("d-img").dataset.id === id) return;
  $("d-img").dataset.id = id;
  $("d-img").alt = p.name;
  $("d-img").src = thumbUrl(p);
  const file = files.get(id) ?? await store.file(id).catch(() => null);
  if (!file || view.open !== id) return;
  URL.revokeObjectURL($("d-img").dataset.full ?? "");
  $("d-img").src = $("d-img").dataset.full = URL.createObjectURL(file);
}
const step = (by) => { const id = view.shown[view.shown.indexOf(view.open) + by]; if (id) openDetail(id); };
$("d-prev").onclick = () => step(-1);
$("d-next").onclick = () => step(1);
$("d-accept").onclick = () => { accept([view.open]); step(1); };
$("d-label").onchange = () => change(view.open, $("d-label").value);
$("d-close").onclick = () => $("detail").close();
$("detail").onclose = () => { cards.get(view.open)?.querySelector(".open").focus(); view.open = null; };

// ---- keyboard ----
addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest?.("input, textarea, select") || $("confirm").open) return;
  const inDetail = $("detail").open, here = document.activeElement?.closest?.(".card")?.dataset.id, at = view.shown.indexOf(here);
  const go = (by) => {
    if (inDetail) return step(by);
    const li = cards.get(view.shown[at < 0 ? 0 : Math.max(0, Math.min(view.shown.length - 1, at + by))]);
    li?.querySelector(".open").focus();
    li?.scrollIntoView({ block: "nearest" });
  };
  const id = inDetail ? view.open : here;
  const act = { j: () => go(1), k: () => go(-1), u: undo, a: () => { if (id) { accept([id]); go(1); } },
    c: () => id && (inDetail ? $("d-label") : cards.get(id).querySelector("select")).focus() }[e.key];
  if (act && view.shown.length) { e.preventDefault(); act(); }
});

// ---- export and reset ----
export function download(blob, name) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}
$("csv").onclick = () => {
  const rows = [["file", "label", "confidence", "state", "suggested_label"]];
  for (const p of batch.photos.values()) rows.push([p.path, p.status === "done" ? labelName(batch.labelOf(p)) : "", p.status === "done" ? batch.confidenceOf(p).toFixed(4) : "",
    p.status !== "done" ? (p.error ?? "waiting") : p.reviewed ? "checked" : batch.needsReview(p) ? "needs a second look" : "sorted", p.top[0]?.name ?? ""]);
  download(new Blob([toCsv(rows)], { type: "text/csv;charset=utf-8" }), "photo-labels.csv");
};
$("clear").onclick = () => $("confirm").showModal();
$("confirm").onclose = async () => {
  if ($("confirm").returnValue !== "yes") return;
  $("confirm").returnValue = "";
  engine.stop();
  batch.photos.clear(); batch.history = []; files.clear(); cards.clear();
  for (const u of thumbs.values()) URL.revokeObjectURL(u);
  thumbs.clear();
  Object.assign(view, { filter: "all", label: null });
  for (const x of document.querySelectorAll("[data-filter]")) x.setAttribute("aria-pressed", String(x.dataset.filter === "all"));
  paused = false; saveWorks = true;
  await store.clear();
  await store.setMeta("labels", { set: labelSet, labels: presets.some((p) => p.id === labelSet.id) ? null : batch.labels });
  problem(); renderAll();
  $("progress").hidden = true;
  $("pick").focus();
  say("Batch cleared.");
};

// ---- start ----
if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});
await loadPresets();
const saved = await store.getMeta("labels").catch(() => null);
const start = presets.find((p) => p.id === saved?.set.id);
const old = (await store.photos().catch(() => [])).sort((a, b) => a.added - b.added);
for (const p of old) batch.photos.set(p.id, p);
if (saved?.labels) $("custom-text").value = saved.set.text;
applyLabels(saved?.labels ?? (start ?? presets[0]).labels, saved?.set ?? { id: presets[0].id, text: "" });
if (old.length) say(`${plural(old.length, "photo")} restored.`);
if (batch.counts().waiting) process();
document.documentElement.dataset.ready = "yes";
