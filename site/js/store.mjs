// On-device storage (IndexedDB), so a reload loses nothing. Nothing here is sent anywhere.
const DB = "photo-sorter", VERSION = 1;
let opened;
const done = (r) => new Promise((ok, bad) => { r.onsuccess = () => ok(r.result); r.onerror = () => bad(r.error); });

function open() {
  return (opened ??= new Promise((ok, bad) => {
    const r = indexedDB.open(DB, VERSION);
    r.onupgradeneeded = () => { r.result.createObjectStore("photos", { keyPath: "id" }); r.result.createObjectStore("files"); r.result.createObjectStore("meta"); };
    r.onsuccess = () => ok(r.result);
    r.onerror = () => { opened = null; bad(r.error); };
  }));
}
async function tx(stores, mode, work) {
  const t = (await open()).transaction(stores, mode);
  const finished = new Promise((ok, bad) => { t.oncomplete = ok; t.onabort = t.onerror = () => bad(t.error); });
  finished.catch(() => {});                     // reported through the await below
  const result = await work(t);
  await finished;
  return result;
}

export const store = {
  /** `file` is stored once and separately, so saving a correction stays small. */
  save: (records, files = new Map()) => tx(["photos", "files"], "readwrite", (t) => {
    for (const r of records) t.objectStore("photos").put(r);
    for (const [id, f] of files) t.objectStore("files").put(f, id);
  }),
  photos: () => tx(["photos"], "readonly", (t) => done(t.objectStore("photos").getAll())),
  file: (id) => tx(["files"], "readonly", (t) => done(t.objectStore("files").get(id))),
  setMeta: (key, value) => tx(["meta"], "readwrite", (t) => { t.objectStore("meta").put(value, key); }),
  getMeta: (key) => tx(["meta"], "readonly", (t) => done(t.objectStore("meta").get(key))),
  clear: () => tx(["photos", "files", "meta"], "readwrite", (t) => { for (const s of ["photos", "files", "meta"]) t.objectStore(s).clear(); }),
};
