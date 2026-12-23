import { LIMITS } from "./config.mjs";

/** Final label id for "none of these". It can never collide with a typed label. */
export const NONE = "\u0000none";

/**
 * Parse the custom label box: one label per line, with an optional description
 * after a colon ("Receipts: a photo of a paper shop receipt").
 * Returns { labels: [{ name, phrase, described }], problems: [string] }.
 */
export function parseLabels(text) {
  const labels = [], problems = [], seen = new Set();
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim().replace(/\s+/g, " ");
    if (!line) continue;
    const cut = line.indexOf(":");
    const name = (cut < 0 ? line : line.slice(0, cut)).trim();
    const description = cut < 0 ? "" : line.slice(cut + 1).trim();
    if (!name) { problems.push(`"${line}" has no name before the colon.`); continue; }
    if (name.length > LIMITS.labelChars) { problems.push(`"${name.slice(0, 20)}..." is longer than ${LIMITS.labelChars} characters.`); continue; }
    const key = name.toLowerCase();
    if (seen.has(key)) { problems.push(`"${name}" is listed twice.`); continue; }
    seen.add(key);
    labels.push({ name, phrase: normalise(description || name), described: Boolean(description) });
  }
  if (labels.length > LIMITS.labels) problems.push(`Use at most ${LIMITS.labels} labels. You have ${labels.length}.`);
  if (labels.length < 2) problems.push("Add at least two labels.");
  return { labels, problems };
}

/** SigLIP was trained on lower-case text without punctuation. */
export function normalise(s) {
  return s.toLowerCase().replace(/[^\p{L}\p{N}'\s]/gu, " ").replace(/\s+/g, " ").trim();
}
