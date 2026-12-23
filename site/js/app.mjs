import { DIM } from "./core/config.mjs";
import { SCALE, THRESHOLD } from "./core/calibration.mjs";
import { Batch } from "./core/batch.mjs";
import { NONE, parseLabels } from "./core/labels.mjs";
import { dropCommonFolder, planPaths, powershellScript, shellScript, toCsv, zip } from "./core/export.mjs";
import { sample, summarise } from "./core/stats.mjs";
import { Engine } from "./engine.mjs";
import { store } from "./store.mjs";

const $ = (id) => document.getElementById(id);
const batch = new Batch({ scale: SCALE, threshold: THRESHOLD });
const files = new Map();      // id -> File, for photos added in this visit
const thumbs = new Map();     // id -> object URL
const cards = new Map();      // id -> <li>
const view = { filter: "all", label: null, shown: [], open: null };
let labelSet = { id: "rooms", text: "" }, presets, running = false, paused = false, saveWorks = true;

const ALIKE = 0.95;           // near-duplicate similarity, measured in DECISIONS D18
const GRID = 6;               // tiles per side in "Show what mattered"
const CHECK_SIZE = 20;
let check = null;             // { ids, answers: { id: true | false } }
let groupOf = new Map();      // id -> look-alike group number, while that view is open

const pct = (p) => (p < 0.01 ? "under 1%" : `${Math.floor(p * 100)}%`);   // never rounds 99.6% up to 100%
const labelName = (l) => (l === NONE ? "None of these" : l);
const plural = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
function say(text) { $("live").textContent = ""; setTimeout(() => { $("live").textContent = text; }, 50); }
function problem(text) { $("problem").textContent = text ?? ""; $("problem").hidden = !text; }
addEventListener("error", (e) => problem(`Something went wrong: ${e.message}`));
addEventListener("unhandledrejection", (e) => problem(`Something went wrong: ${e.reason?.message ?? e.reason}`));

const engine = new Engine(({ kind, loaded, total }) => {
  if (kind === "explain") { $("d-why-text").textContent = `Testing part ${loaded} of ${total}`; return; }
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
  const p = presets.find((x) => x.id === set.id);
  batch.setLabels(labels, { reviewAll: p?.reviewAll });
  view.label = null;
  setCheck(null);
  $("set").value = set.id;
  $("custom").hidden = set.id !== "custom";
  $("edit").hidden = set.id === "custom";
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
  setCheck(null);                                // the estimate covered the old batch
  renderAll();
  say(`${plural(fresh.size, "photo")} added.`);
  save([...fresh.keys()], fresh);
  process();
}
const pick = (input) => { input.onchange = () => { add([...input.files]); input.value = ""; }; return () => input.click(); };
$("pick").onclick = pick($("files"));
$("pick-folder").onclick = pick($("folder"));
const SAMPLES = ["reading-corner", "library", "staircase", "greenhouse", "old-bathroom", "kitchen-tools"];
$("samples").onclick = async () => {
  try {
    add(await Promise.all(SAMPLES.map(async (n) => {
      const r = await fetch(`/samples/${n}.jpg`);
      if (!r.ok) throw new Error();
      return new File([await r.blob()], `${n}.jpg`, { type: "image/jpeg", lastModified: 0 });
    })));
  } catch { problem("The sample photos could not be loaded. Check your connection."); }
};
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
/**
 * A closed list changes with every letter typed in it, so the page's own keys cannot
 * work while it has focus. Enter or Escape leaves the list; one visit is one undo step.
 */
function bindSelect(select, id, after) {
  let changedHere = false;
  select.addEventListener("blur", () => { changedHere = false; });
  select.addEventListener("change", () => { change(id(), select.value, changedHere); changedHere = true; });
  select.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" && e.key !== "Escape") return;
    e.preventDefault();
    e.stopPropagation();
    after().focus();
  });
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
  bindSelect(select, () => p.id, () => li.querySelector(".open"));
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
  li.querySelector(".c-state").textContent = (groupOf.has(id) ? `Group ${groupOf.get(id)}. ` : "") + { waiting: "Waiting", error: p.error, review: `Second look, ${pct(batch.confidenceOf(p))}`, checked: "Checked by you", sure: `Sorted, ${pct(batch.confidenceOf(p))}` }[state];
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
  groupOf = new Map();
  if (view.filter === "alike") {
    const inLabel = new Set(batch.list({ label: view.label }).map((p) => p.id));
    batch.lookalikes(ALIKE).forEach((g, i) => g.forEach((id) => groupOf.set(id, i + 1)));
    view.shown = [...groupOf.keys()].filter((id) => inLabel.has(id));
  } else view.shown = batch.list(view).map((p) => p.id);
  $("grid").replaceChildren(...view.shown.map((id) => cards.get(id) ?? newCard(batch.photos.get(id))));
  view.shown.forEach(renderCard);
  $("none").hidden = view.shown.length > 0;
}
function renderCounts() {
  const c = batch.counts();
  $("work").hidden = c.total === 0;
  $("first-run").hidden = $("samples").hidden = c.total > 0;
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
function change(id, label, merge) { batch.correct(id, label, { merge }); changed([id]); say(`${batch.photos.get(id).name}: ${labelName(label)}.`); }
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
  $("d-why").disabled = p.status !== "done" || running || batch.labels.length < 2;
  if ($("d-img").dataset.id === id) return;
  $("d-map").hidden = true; $("d-img").hidden = false; $("d-why-text").textContent = "";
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
bindSelect($("d-label"), () => view.open, () => ($("d-next").disabled ? $("d-close") : $("d-next")));
$("d-close").onclick = () => $("detail").close();
$("detail").onclose = () => { cards.get(view.open)?.querySelector(".open").focus(); view.open = null; };

// ---- keyboard ----
addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest?.("input, textarea, select") || $("confirm").open || $("checker").open || $("exporter").open) return;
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
function download(blob, name) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}
$("csv").onclick = () => {
  const alike = new Map();
  batch.lookalikes(ALIKE).forEach((g, i) => g.forEach((id) => alike.set(id, i + 1)));
  const rows = [["file", "label", "confidence", "state", "suggested_label", "look_alike_group"]];
  for (const p of batch.photos.values()) rows.push([p.path, p.status === "done" ? labelName(batch.labelOf(p)) : "", p.status === "done" ? batch.confidenceOf(p).toFixed(4) : "",
    p.status !== "done" ? (p.error ?? "waiting") : p.reviewed ? "checked" : batch.needsReview(p) ? "needs a second look" : "sorted", p.top[0]?.name ?? "", alike.get(p.id) ?? ""]);
  download(new Blob([toCsv(rows)], { type: "text/csv;charset=utf-8" }), "photo-labels.csv");
};
$("export").onclick = () => {
  const c = batch.counts();
  $("e-summary").textContent = `${plural(c.total, "photo")}: ${c.sorted} sorted, ${c.review} to look at again${c.error ? `, ${c.error} that could not be opened` : ""}${c.waiting ? `, ${c.waiting} still waiting` : ""}.`;
  $("e-folder").hidden = !("showDirectoryPicker" in window);
  $("e-status").textContent = "";
  $("exporter").showModal();
};
$("e-close").onclick = () => $("exporter").close();
/** [{ id, from, path }]: every photo in the batch, once, with a unique target path. */
function plan() {
  const items = batch.exportPlan({ rename: $("e-rename").checked, separateReview: $("e-review").checked });
  const paths = planPaths(items);
  return items.map((it, i) => ({ id: it.id, from: it.path, path: paths[i] }));
}
async function original(id) {
  const f = files.get(id) ?? await store.file(id);
  if (!f) throw new Error(`${batch.photos.get(id).name} is no longer saved here. Add it again, then export.`);
  return f;
}
async function exporting(button, work) {
  button.disabled = true;
  try { $("e-status").textContent = await work((n, total) => { $("e-status").textContent = `${n} of ${total}`; }); }
  catch (e) { $("e-status").textContent = e.name === "AbortError" ? "" : `The export stopped: ${e.message}`; }
  button.disabled = false;
}
$("zip").onclick = () => exporting($("zip"), async (progress) => {
  const entries = [];
  for (const { id, path } of plan()) entries.push({ path, blob: await original(id) });
  download(await zip(entries, progress), "sorted-photos.zip");
  return `${plural(entries.length, "photo")} in the ZIP.`;
});
$("folder-out").onclick = () => exporting($("folder-out"), async (progress) => {
  const root = await showDirectoryPicker({ mode: "readwrite" }), todo = plan();
  let written = 0, kept = 0;
  for (const { id, path } of todo) {
    const [folder, name] = path.split("/"), dir = await root.getDirectoryHandle(folder, { create: true });
    // Never replace a file that was there before.
    const exists = await dir.getFileHandle(name).then(() => true, (e) => { if (e.name === "NotFoundError") return false; throw e; });
    if (exists) { kept++; continue; }
    const blob = await original(id);              // read first: a failed read must not leave an empty file
    const out = await (await dir.getFileHandle(name, { create: true })).createWritable();
    await out.write(blob);
    await out.close();
    progress(++written, todo.length);
  }
  return `${plural(written, "photo")} copied.${kept ? ` ${plural(kept, "file was", "files were")} already there and left alone.` : ""}`;
});
const moves = () => { const p = plan(), from = dropCommonFolder(p.map((x) => x.from)); return p.map((x, i) => ({ from: from[i], to: x.path })); };
$("ps1").onclick = () => download(new Blob([powershellScript(moves())]), "move-photos.ps1");
$("sh").onclick = () => download(new Blob([shellScript(moves())]), "move-photos.sh");
$("sheet").onclick = async () => {
  const by = new Map();
  for (const p of batch.photos.values()) if (p.status === "done") { const l = labelName(batch.labelOf(p)); by.set(l, [...(by.get(l) ?? []), p]); }
  const make = (tag, props, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
  $("print").replaceChildren(make("h1", { textContent: "Contact sheet" }), ...[...by].sort((a, b) => a[0].localeCompare(b[0])).map(([l, ps]) =>
    make("section", {}, make("h2", { textContent: `${l} (${ps.length})` }), ...ps.map((p) => make("figure", {}, make("img", { src: thumbUrl(p), alt: "" }), make("figcaption", { textContent: p.name }))))));
  await Promise.all([...$("print").querySelectorAll("img")].map((i) => i.decode().catch(() => {})));
  $("exporter").close();
  print();
};

// ---- check my labels ----
// A random sample of the whole batch, judged by the user, gives an honest estimate of
// how often the suggested labels are right. Photos already corrected stay in the draw:
// leaving them out would bias the estimate.
function setCheck(next) {
  check = next;
  store.setMeta("check", check).catch(() => {});
  const s = check && checkSummary();
  $("estimate").hidden = !s?.all.n;
  if (s?.all.n) $("estimate").textContent = `Checked ${s.all.n} of ${batch.counts().total}: ${describe(s.all)}`;
}
const checkSummary = () => summarise(Object.entries(check.answers).map(([id, right]) => ({ label: batch.photos.get(id).top[0].name, right })));
const checkable = () => [...batch.photos.values()].filter((p) => p.status === "done").map((p) => p.id);
const range = ([lo, hi]) => `${Math.floor(lo * 100)}% to ${Math.ceil(hi * 100)}%`;
function describe({ right, n, interval }) {
  return n === checkable().length ? `${right} of ${n} suggested labels were right. That is the whole batch.`
    : `${right} of ${n} suggested labels were right, so between ${range(interval)} of the batch is likely right.`;
}
function drawMore() {
  const left = checkable().filter((id) => !check.ids.includes(id));
  setCheck({ ...check, ids: [...check.ids, ...sample(left, CHECK_SIZE)] });
}
async function drawCheck() {
  const id = check.ids.find((x) => !(x in check.answers));
  $("k-ask").hidden = !id;
  $("k-result").hidden = Boolean(id);
  $("k-fix").hidden = true;
  if (id) {
    const p = batch.photos.get(id);
    $("k-count").textContent = `Photo ${Object.keys(check.answers).length + 1} of ${check.ids.length}, picked at random`;
    $("k-label").textContent = p.top[0].name;
    $("k-img").src = thumbUrl(p);
    return;
  }
  const s = checkSummary();
  $("k-headline").textContent = `${s.all.right} of ${s.all.n} right`;
  $("k-meaning").textContent = `${describe(s.all)}${s.all.n === checkable().length ? "" : " The range is a 95% interval. Check more photos to narrow it."}`;
  $("k-rows").replaceChildren(...s.byLabel.map((l) => {
    const tr = document.createElement("tr");
    for (const t of [l.label, `${l.right} of ${l.n}`, range(l.interval)]) tr.append(Object.assign(document.createElement("td"), { textContent: t }));
    return tr;
  }));
  $("k-more").hidden = s.all.n === checkable().length;
  $("k-headline").focus();
}
$("check").onclick = () => {
  if (running) return problem("Wait until every photo is sorted, then check the labels.");
  if (!checkable().length) return;
  problem();
  if (!check) { check = { ids: [], answers: {} }; drawMore(); }
  $("checker").showModal();
  drawCheck();
};
const checking = () => check?.ids.find((x) => !(x in check.answers));
function answer(right, label) {
  const id = checking(), p = batch.photos.get(id);
  // The answer is also a review of that photo.
  batch.correct(id, right ? p.top[0].name : label);
  changed([id]);
  setCheck({ ...check, answers: { ...check.answers, [id]: right } });
  drawCheck();
}
$("k-right").onclick = () => answer(true);
$("k-wrong").onclick = () => {
  fillOptions($("k-true"), batch.photos.get(checking()));
  $("k-true").querySelector("option").remove();   // the suggestion was just called wrong
  $("k-true").selectedIndex = 0;
  $("k-fix").hidden = false;
  $("k-true").focus();
};
$("k-save").onclick = () => answer(false, $("k-true").value);
$("k-more").onclick = () => { drawMore(); drawCheck(); };
$("k-close").onclick = $("k-done").onclick = () => $("checker").close();
$("checker").addEventListener("keydown", (e) => {
  if ($("k-ask").hidden || !$("k-fix").hidden || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "y") $("k-right").click(); else if (e.key === "n") $("k-wrong").click(); else return;
  e.preventDefault();
});

// ---- what mattered ----
$("d-why").onclick = async () => {
  const id = view.open, p = batch.photos.get(id), named = (n) => batch.labels.find((l) => l.name === n);
  const label = named(batch.labelOf(p)) ?? named(p.top[0].name), rival = named(p.top.find((t) => t.name !== label.name).name);
  $("d-why").disabled = true;
  try {
    const file = await original(id);
    const drops = await engine.call("explain", { file, label: label.vector, rival: rival.vector, grid: GRID });
    if (view.open !== id) return;
    const most = Math.max(...drops), bitmap = await createImageBitmap(file, { resizeWidth: 900 });
    if (most <= 0) { $("d-why-text").textContent = "No single part stood out. The label comes from the photo as a whole."; return; }
    const map = $("d-map"), c = map.getContext("2d"), veil = new OffscreenCanvas(GRID, GRID), v = veil.getContext("2d");
    map.width = bitmap.width; map.height = bitmap.height;
    drops.forEach((d, i) => { v.fillStyle = `rgb(0 0 0 / ${0.8 * (1 - Math.max(0, d) / most)})`; v.fillRect(i % GRID, Math.floor(i / GRID), 1, 1); });
    c.drawImage(bitmap, 0, 0);
    c.imageSmoothingQuality = "high";
    c.drawImage(veil, 0, 0, map.width, map.height);
    map.setAttribute("aria-label", `${p.name}, with the parts that mattered most left bright`);
    map.hidden = false; $("d-img").hidden = true;
    $("d-why-text").textContent = `Bright parts mattered most for choosing ${label.name} over ${rival.name}. This is a rough guide and can be wrong.`;
  } catch (e) { $("d-why-text").textContent = e.message; }
  finally { $("d-why").disabled = false; }
};

$("clear").onclick = () => $("confirm").showModal();
$("confirm").onclose = async () => {
  if ($("confirm").returnValue !== "yes") return;
  $("confirm").returnValue = "";
  engine.stop();
  batch.photos.clear(); batch.history = []; files.clear(); cards.clear();
  for (const u of thumbs.values()) URL.revokeObjectURL(u);
  thumbs.clear();
  check = null; $("estimate").hidden = true; $("print").replaceChildren();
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
const savedCheck = await store.getMeta("check").catch(() => null);
const old = (await store.photos().catch(() => [])).sort((a, b) => a.added - b.added);
for (const p of old) batch.photos.set(p.id, p);
if (saved?.labels) $("custom-text").value = saved.set.text;
applyLabels(saved?.labels ?? (start ?? presets[0]).labels, saved?.set ?? { id: presets[0].id, text: "" });
if (savedCheck && savedCheck.ids.every((id) => batch.photos.has(id))) setCheck(savedCheck);
if (old.length) say(`${plural(old.length, "photo")} restored.`);
if (batch.counts().waiting) process();
document.documentElement.dataset.ready = "yes";
if (location.hash === "#samples" && !batch.photos.size) $("samples").click();
