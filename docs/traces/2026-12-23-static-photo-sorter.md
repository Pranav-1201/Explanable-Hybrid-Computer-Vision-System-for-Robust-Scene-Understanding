# feature: static photo sorter (roadmap phases 2 to 7)
- Status: open      - Opened: 2026-12-23      - Model/session: Claude Opus 5.6, 1d1271a8

## Found / scoped
Phase 1 showed SigLIP can label the field photos in Chrome (D15). Phases 2 to 6 turn that into a product; phase 7 deploys it.

## Tried
- Worker reads the model address from its own URL -> worked online, failed offline ("could not be downloaded"). A service worker answer drops the query string.
- A swallowed cache error hid the reason at first -> the page now says when the model could not be saved.
- Accessibility check without a status check -> passed 9 pages that did not exist, because the 404 page is itself clean. It now requires status 200.
- ResNet second opinion -> 35 wrong labels to 13 on 1,340 test photos, not shipped (D19).
- "Show what mattered" -> 9 of 12 joined-photo maps favour the correct half (D18).

## Worked
Commits `5e755a5` (phases 2, 3), `d6f0644` (4, 5), `df531e1` (6, 7 preparation), `5b5eaa3` (CI2).

## Verified (2026-12-23, laptop, Chrome, GPU off)
- `npm test`: 27 passed. `e2e.mjs`: 16 of 16. `a11y.mjs`: PASS 11 pages. `pytest`: 133 passed. `ruff check .`: clean.
- `batch200.mjs`: 200 photos in 37 s, correction by keyboard, all intact after reload.
- `field_gate.mjs`: 65 of 68, once with local model files and once with the model downloaded from Hugging Face.

## Left open
- No phone, Firefox or Safari has run it. The three CI jobs have not seen these branches.
- ML5 in the page, ML7 (300 labelled photos), and everything in docs/LAUNCH.md.
- Early `pytest` runs had 26 import errors: Windows Application Control blocked `pillow_heif`. The next run passed with no change on our side.
