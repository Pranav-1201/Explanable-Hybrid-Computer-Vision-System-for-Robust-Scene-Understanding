// Small-sample statistics for "Check my labels".

/** 95% Wilson interval for k right out of n. Null when nothing was checked. */
export function wilson(k, n, z = 1.96) {
  if (n === 0) return null;
  const p = k / n, d = 1 + (z * z) / n;
  const centre = (p + (z * z) / (2 * n)) / d;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Math.max(0, centre - half), Math.min(1, centre + half)];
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
