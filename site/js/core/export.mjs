// CSV and ZIP writers. The ZIP stores files without compression: photos are
// already compressed, and storing keeps memory low.

const cell = (v) => {
  let s = v == null ? "" : String(v);
  // A spreadsheet runs a cell that starts with one of these as a formula.
  if (/^[=+\-@\t\r]/.test(s)) s = "'" + s;
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

export const toCsv = (rows) => "\ufeff" + rows.map((r) => r.map(cell).join(",")).join("\r\n") + "\r\n";

/** A name that is safe as a folder or file on Windows, macOS and Linux. */
export function safeName(s) {
  const t = s.normalize("NFC").replace(/[<>:"/\\|?*\u0000-\u001f]/g, "_").replace(/[. ]+$/, "").trim().slice(0, 100);
  return !t || /^(con|prn|aux|nul|com\d|lpt\d)(\.|$)/i.test(t) ? `_${t}` : t;
}

/** Give every photo a unique "folder/file" path. Names are compared without case. */
export function planPaths(items) {
  const used = new Set();
  return items.map(({ folder, name }) => {
    const dir = safeName(folder), file = safeName(name);
    const dotAt = file.lastIndexOf("."), stem = dotAt > 0 ? file.slice(0, dotAt) : file, ext = dotAt > 0 ? file.slice(dotAt) : "";
    let path = `${dir}/${file}`;
    for (let i = 2; used.has(path.toLowerCase()); i++) path = `${dir}/${stem} (${i})${ext}`;
    used.add(path.toLowerCase());
    return path;
  });
}

/**
 * A chosen folder puts its own name in front of every path. The move scripts run
 * inside that folder, so a first part shared by every path is dropped.
 */
export function dropCommonFolder(paths) {
  const top = paths[0]?.split("/")[0] + "/";
  return paths.length && paths.every((p) => p.startsWith(top)) ? paths.map((p) => p.slice(top.length)) : paths;
}

/**
 * Scripts that move the original files into the planned folders. They never
 * overwrite: a name that is already taken is reported and left alone.
 * `moves` is [{ from, to }], relative to the folder the script is run in.
 */
export function powershellScript(moves) {
  // PowerShell also ends a quoted string at the curly single quotes.
  const q = (s) => "'" + s.replaceAll("/", "\\").replace(/['\u2018\u2019\u201a\u201b]/g, "$&$&") + "'";
  const lines = moves.map(({ from, to }) => `Move-Photo ${q(from)} ${q(to)}`);
  // The byte order mark makes Windows PowerShell 5.1 read the names as UTF-8.
  return "\ufeff" + [`function Move-Photo($From, $To) {
  if (-not (Test-Path -LiteralPath $From)) { Write-Host "Not found: $From"; return }
  if (Test-Path -LiteralPath $To) { Write-Host "Already there, left alone: $To"; return }
  [void][IO.Directory]::CreateDirectory([IO.Path]::Combine($PWD.ProviderPath, [IO.Path]::GetDirectoryName($To)))
  Move-Item -LiteralPath $From -Destination $To
}`, ...lines].join("\r\n") + "\r\n";
}

export function shellScript(moves) {
  const q = (s) => "'" + s.replaceAll("'", "'\\''") + "'";
  return [`#!/bin/sh
move_photo() {
  if [ ! -e "$1" ]; then echo "Not found: $1"; return; fi
  if [ -e "$2" ]; then echo "Already there, left alone: $2"; return; fi
  mkdir -p -- "$(dirname -- "$2")" && mv -- "$1" "$2"
}`, ...moves.map(({ from, to }) => `move_photo ${q("./" + from)} ${q("./" + to)}`)].join("\n") + "\n";
}

const CRC = Uint32Array.from({ length: 256 }, (_, n) => {
  for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
  return n >>> 0;
});
export function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC[(c ^ bytes[i]) & 255] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/** Build a ZIP Blob from [{ path, blob }], reading one file at a time. */
export async function zip(entries, onProgress = () => {}) {
  if (entries.length > 65535) throw new Error("Too many files for one ZIP.");
  const parts = [], central = [], enc = new TextEncoder();
  let offset = 0;
  const header = (sig, size, fields) => {
    const b = new Uint8Array(size), v = new DataView(b.buffer);
    v.setUint32(0, sig, true);
    for (const [at, width, value] of fields) width === 2 ? v.setUint16(at, value, true) : v.setUint32(at, value, true);
    return b;
  };
  for (const [i, { path, blob }] of entries.entries()) {
    const name = enc.encode(path), crc = crc32(new Uint8Array(await blob.arrayBuffer()));
    if (offset + blob.size > 0xffffffff - 1e6) throw new Error("This batch is over 4 GB. Export one label at a time.");
    // 0x0800 marks the name as UTF-8. 0x0021 is 1 January 1980, the ZIP epoch.
    const local = header(0x04034b50, 30, [[4, 2, 20], [6, 2, 0x0800], [12, 2, 0x0021], [14, 4, crc], [18, 4, blob.size], [22, 4, blob.size], [26, 2, name.length]]);
    parts.push(local, name, blob);
    central.push(header(0x02014b50, 46, [[4, 2, 20], [6, 2, 20], [8, 2, 0x0800], [14, 2, 0x0021], [16, 4, crc], [20, 4, blob.size], [24, 4, blob.size], [28, 2, name.length], [42, 4, offset]]), name);
    offset += 30 + name.length + blob.size;
    onProgress(i + 1, entries.length);
  }
  const size = central.reduce((n, b) => n + b.length, 0);
  const end = header(0x06054b50, 22, [[8, 2, entries.length], [10, 2, entries.length], [12, 4, size], [16, 4, offset]]);
  return new Blob([...parts, ...central, end], { type: "application/zip" });
}
