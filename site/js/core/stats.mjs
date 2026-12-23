// Small-sample statistics for "Check my labels".

/** 95% Wilson interval for k right out of n. Null when nothing was checked. */
export function wilson(k, n, z = 1.96) {
  if (n === 0) return null;
  const p = k / n, d = 1 + (z * z) / n;
  const centre = (p + (z * z) / (2 * n)) / d;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Math.max(0, centre - half), Math.min(1, centre + half)];
}

/** Summarise checked photos: overall, and per suggested label. `answers` is [{ label, right }]. */
export function summarise(answers) {
  const tally = (list) => { const right = list.filter((a) => a.right).length; return { right, n: list.length, interval: wilson(right, list.length) }; };
  const by = new Map();
  for (const a of answers) by.set(a.label, [...(by.get(a.label) ?? []), a]);
  return { all: tally(answers), byLabel: [...by].map(([label, list]) => ({ label, ...tally(list) })).sort((a, b) => b.n - a.n || a.label.localeCompare(b.label)) };
}

/** A uniform random sample of `size` items. `random` is injectable for tests. */
export function sample(items, size, random = Math.random) {
  const a = [...items];
  const n = Math.min(size, a.length);
  for (let i = 0; i < n; i++) {
    const j = i + Math.floor(random() * (a.length - i));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a.slice(0, n);
}
