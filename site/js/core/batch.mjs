// The state of one batch of photos. No DOM and no storage, so every rule about
// corrections, undo and review order can be tested directly.
import { probabilities, topK } from "./score.mjs";
import { NONE } from "./labels.mjs";

export class Batch {
  constructor({ scale, threshold }) {
    this.scale = scale;
    this.threshold = threshold;
    this.labels = [];      // [{ name, vector }]
    this.photos = new Map();
    this.history = [];
  }

  /** Swap the label set. Image vectors are kept, so nothing is re-run. */
  setLabels(labels) {
    this.labels = labels;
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

  /** Set the label by hand. Any photo can be corrected, sure or not. */
  correct(id, label) {
    if (label !== NONE && !this.labels.some((l) => l.name === label)) throw new Error(`unknown label: ${label}`);
    this.#change([id], (p) => { p.final = label; p.reviewed = true; });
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
  needsReview(p) { return p.status === "done" && !p.reviewed && this.confidenceOf(p) < this.threshold; }

  list({ filter = "all", label = null } = {}) {
    let out = [...this.photos.values()];
    if (label !== null) out = out.filter((p) => this.labelOf(p) === label);
    if (filter === "review") {
      // Least certain first: that is where a reviewer's time matters most.
      out = out.filter((p) => this.needsReview(p)).sort((a, b) => this.confidenceOf(a) - this.confidenceOf(b));
    }
    return out;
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
