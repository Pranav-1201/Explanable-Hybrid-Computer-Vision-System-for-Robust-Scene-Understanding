// The page's side of the worker: calls return promises, downloads report progress.
import { modelBase } from "./core/config.mjs";

export class Engine {
  #worker = null; #pending = new Map(); #next = 1;
  constructor(onProgress = () => {}) { this.onProgress = onProgress; }

  call(op, args) {
    const worker = (this.#worker ??= this.#start());
    return new Promise((resolve, reject) => {
      const id = this.#next++;
      this.#pending.set(id, { resolve, reject });
      worker.postMessage({ id, op, args });
    });
  }

  /** Stop at once, for example when a batch is cleared. The next call starts fresh. */
  stop(reason = "Stopped.") {
    this.#worker?.terminate();
    this.#worker = null;
    for (const { reject } of this.#pending.values()) reject(new Error(reason));
    this.#pending.clear();
  }

  #start() {
    const w = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
    w.postMessage({ base: modelBase(location) });
    w.onmessage = ({ data }) => {
      if (data.progress) return this.onProgress(data.progress);
      const p = this.#pending.get(data.id);
      this.#pending.delete(data.id);
      data.error === undefined ? p?.resolve(data.result) : p?.reject(new Error(data.error));
    };
    // Running out of memory ends the worker, so every waiting call must be told.
    w.onerror = (e) => { e.preventDefault(); this.stop("The model stopped unexpectedly. Your device may be low on memory."); };
    return w;
  }
}
