// The state of one batch of photos. No DOM and no storage, so every rule about
// corrections, undo and review order can be tested directly.
import { dot, probabilities, topK } from "./score.mjs";
import { NONE } from "./labels.mjs";

export class Batch {
  constructor({ scale, threshold }) {
    this.scale = scale;
    this.threshold = threshold;
    this.labels = [];      // [{ name, vector }]
    this.reviewAll = false;
    this.photos = new Map();
    this.history = [];
  }

  /**
   * Swap the label set. Image vectors are kept, so nothing is re-run. `reviewAll` is for a
   * set whose confidence was measured and cannot be trusted: no photo counts as sorted
   * until a person has looked at it.
   */
  setLabels(labels, { reviewAll = false } = {}) {
    this.labels = labels;
    this.reviewAll = reviewAll;
    this.history = [];
    for (const p of this.photos.values()) {
      // A correction survives only if its label still exists.
      if (p.final && p.final !== NONE && !labels.some((l) => l.name === p.final)) { p.final = null; p.reviewed = false; }
      this.#rank(p);
    }
  }

  add(id, info) {
    if (this.photos.has(id)) return false;
    this.photos.set(id, { id, status: "waiting", final: null, reviewed: false, vector: null, top: [], error: null, ...info });
    return true;
  }

  setVector(id, vector) {
    const p = this.#get(id);
    p.vector = vector;
    p.status = "done";
    p.error = null;
    this.#rank(p);
  }

  setError(id, message) {
    const p = this.#get(id);
    p.status = "error";
    p.error = message;
  }

  /**
   * Set the label by hand. Any photo can be corrected, sure or not. `merge` folds this
   * into the last change to the same photo, so typing "lib" is one undo step, not three.
   */
  correct(id, label, { merge = false } = {}) {
    if (label !== NONE && !this.labels.some((l) => l.name === label)) throw new Error(`unknown label: ${label}`);
    const last = this.history.at(-1);
    this.#change([id], (p) => { p.final = label; p.reviewed = true; });
    if (merge && last?.length === 1 && last[0].id === id) this.history.pop();
  }

  /** Accept the suggested label as it is. */
  accept(ids) {
    this.#change(ids.filter((id) => this.#get(id).status === "done"), (p) => { p.final ??= p.top[0].name; p.reviewed = true; });
  }

  undo() {
    const last = this.history.pop();
    if (!last) return [];
    for (const { id, final, reviewed } of last) Object.assign(this.#get(id), { final, reviewed });
    return last.map((x) => x.id);
  }

  labelOf(p) { return p.status === "done" ? (p.final ?? p.top[0]?.name ?? null) : null; }
  confidenceOf(p) { return p.top[0]?.p ?? 0; }
  needsReview(p) { return p.status === "done" && !p.reviewed && (this.reviewAll || this.confidenceOf(p) < this.threshold); }

  list({ filter = "all", label = null } = {}) {
    let out = [...this.photos.values()];
    if (label !== null) out = out.filter((p) => this.labelOf(p) === label);
    if (filter === "review") {
      // Least certain first: that is where a reviewer's time matters most.
      out = out.filter((p) => this.needsReview(p)).sort((a, b) => this.confidenceOf(a) - this.confidenceOf(b));
    }
    return out;
  }

  /**
   * Groups of photos that look almost the same, as arrays of ids, biggest first.
   * Compares every pair, so callers run it on request and not on every change.
   */
  lookalikes(threshold) {
    const all = [...this.photos.values()].filter((p) => p.vector), parent = all.map((_, i) => i);
    const root = (i) => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i; };
    for (let i = 0; i < all.length; i++) for (let j = i + 1; j < all.length; j++)
      if (root(i) !== root(j) && dot(all[i].vector, all[j].vector) >= threshold) parent[root(j)] = root(i);
    const groups = new Map();
    all.forEach((p, i) => { const r = root(i); groups.set(r, [...(groups.get(r) ?? []), p.id]); });
    return [...groups.values()].filter((g) => g.length > 1).sort((a, b) => b.length - a.length);
  }

  /** One entry per photo, whatever its state, so an export never loses a file. */
  exportPlan({ rename = false, separateReview = true } = {}) {
    const next = new Map();
    return [...this.photos.values()].map((p) => {
      const label = this.labelOf(p);
      const folder = p.status === "waiting" ? "Not sorted yet" : p.status === "error" ? "Could not be opened"
        : separateReview && this.needsReview(p) ? "Needs a second look" : label === NONE ? "None of these" : label;
      if (!rename || p.status !== "done") return { id: p.id, path: p.path, folder, name: p.name };
      const n = (next.get(folder) ?? 0) + 1, dot = p.name.lastIndexOf(".");
      next.set(folder, n);
      return { id: p.id, path: p.path, folder, name: `${folder} ${String(n).padStart(3, "0")}${dot > 0 ? p.name.slice(dot) : ""}` };
    });
  }

  counts() {
    const c = { total: 0, waiting: 0, error: 0, review: 0, sorted: 0, byLabel: new Map() };
    for (const p of this.photos.values()) {
      c.total++;
      if (p.status === "waiting") c.waiting++;
      else if (p.status === "error") c.error++;
      else {
        if (this.needsReview(p)) c.review++; else c.sorted++;
        const l = this.labelOf(p);
        c.byLabel.set(l, (c.byLabel.get(l) ?? 0) + 1);
      }
    }
    return c;
  }

  #rank(p) {
    if (!p.vector || !this.labels.length) { p.top = []; return; }
    const probs = probabilities(p.vector, this.labels.map((l) => l.vector), this.scale);
    p.top = topK(probs, 5).map(({ index, p: prob }) => ({ name: this.labels[index].name, p: prob }));
  }

  #change(ids, apply) {
    if (!ids.length) return;
    this.history.push(ids.map((id) => { const { final, reviewed } = this.#get(id); return { id, final, reviewed }; }));
    ids.forEach((id) => apply(this.#get(id)));
  }

  #get(id) {
    const p = this.photos.get(id);
    if (!p) throw new Error(`no such photo: ${id}`);
    return p;
  }
}
