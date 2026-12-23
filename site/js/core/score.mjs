// Turn an image vector and label vectors into probabilities and a review decision.

export function unit(v) {
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n);
  if (!(n > 0)) throw new Error("zero or invalid vector");
  return Float32Array.from(v, (x) => x / n);
}

export function dot(a, b) {
  if (a.length !== b.length) throw new Error(`vector sizes differ: ${a.length} and ${b.length}`);
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** Softmax over cosine similarities. `scale` is the inverse temperature. */
export function probabilities(image, labels, scale) {
  const z = labels.map((l) => dot(image, l) * scale);
  const top = Math.max(...z);                    // subtract the maximum so exp cannot overflow
  const e = z.map((x) => Math.exp(x - top));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / sum);
}

/** Indices of the k best labels, best first. */
export function topK(probs, k = 5) {
  return probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, k)
    .map(([p, i]) => ({ index: i, p }));
}
