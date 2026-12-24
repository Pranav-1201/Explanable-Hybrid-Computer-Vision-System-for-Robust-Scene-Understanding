# Decisions

Why, not just what. One entry per decision that changed the code, newest last.
Every entry names its evidence (a commit or a measurement).

Entries D1 to D6 were reconstructed on 2026-09-29 from commit messages and notes.
Do not renumber; add the next `D<n>` at the bottom. Last used id: **D28**.

---

### D1 - Serving weights come from a GitHub release, verified by sha256 (B2)
- **Decision:** `models/serving_manifest.json` pins URL, size and sha256 of the EMA-only checkpoint (release `model-v1`). `ensure_weights` downloads to a temp file and renames only after verification. The old fallback to `phase2_best.pth` / ResNet-18 was removed.
- **Why:** a fresh clone or container has no weights. A silent fallback to a different model would serve wrong answers with no error.
- **Rejected:** committing the 99 MB file (repo bloat); Hugging Face Hub (needs an account: deferred to Phase F).
- **Evidence:** `66c0a29`. The release itself had never been published until 2026-09-24 (it was a 404).
- **By:** not recorded (session 6137fae3, 2026-09-24).

### D2 - CPU torch pinned as `+cpu` builds via `--extra-index-url` (B5)
- **Decision:** `pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu torchvision==0.20.1+cpu`.
- **Why:** `--index-url` made pip resolve every dependency from the PyTorch index and broke on `typing-extensions`; the fix then left a dependency-confusion gap, closed by the `+cpu` local version, which only the CPU index can satisfy.
- **Evidence:** `c5111bf`, `5182340`; `docker-smoke` green.
- **By:** not recorded (session 6137fae3).

### D3 - Uploads: 10 MB per file, batches of 8, decode fully during validation (B3)
- **Decision:** the request cap is per chunk (8 x 10 MB + headroom), the frontend sends sequential chunks, and `load_validated_image` calls `img.load()` so a truncated photo becomes a per-file 400.
- **Why:** the old whole-request 10 MB cap made the promised 50-photo batch 413. Pillow's `verify()` misses truncated JPEG/HEIF data, so one bad file 500'd a whole batch.
- **Evidence:** `8a505ca`, `480a22d`; a test pins frontend `CHUNK_SIZE` to `FILES_PER_REQUEST`.
- **By:** not recorded.

### D4 - The CSP allows inline script/style and `blob:` images, nothing external
- **Decision:** `default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' blob:`.
- **Why:** the first CSP (`default-src 'self'`) silently blanked the whole frontend: the page is deliberately one file with inline script and style, and thumbnails are `blob:` URLs, which `'self'` does not cover. **No unit test could see this**; it took a real browser run.
- **Consequence:** a frontend change is not verified until it has been loaded in a browser (TEST_CHECKLIST).
- **Evidence:** `dff2c9b`.
- **By:** not recorded.

### D5 - Folder picker instead of recursive drag-and-drop traversal (F4)
- **Decision:** an `<input webkitdirectory>` picker; no directory traversal of dropped folders.
- **Why:** dropped-directory traversal behaves differently across browsers; the picker is consistent.
- **Evidence:** `dff2c9b`.
- **By:** not recorded.

### D6 - All model execution behind one lock
- **Decision:** `INFERENCE_LOCK` serialises TTA forwards and Grad-CAM.
- **Why:** Grad-CAM registers hooks on the shared model; concurrent forwards would interleave them. Upload parsing still runs concurrently.
- **Evidence:** `e41d8bf` (6 concurrent `/predict` calls returned identical predictions).
- **By:** not recorded.

### D7 - Margin and entropy review rules exist but ship OFF (M2)
- **Decision:** `serving/routing.py` supports `low_margin` and `high_entropy`; they activate only when `REVIEW_MARGIN_MIN` / `REVIEW_ENTROPY_MAX` are set.
- **Why:** measured, they do not clear the bar. On the 1,340-image test set, with the threshold taken from the validation split only, the margin rule at its p2 threshold moved tag precision 0.898 -> 0.914 and home recall 0.799 -> 0.784: about one photo of precision bought per photo of recall lost, inside the noise (95% CI half-width about 3 points on 420 tagged photos). Misclassification AUROC on test: confidence 0.857, margin 0.859, entropy 0.852, max-logit 0.838, energy 0.818, Mahalanobis 0.683: no cheap score beats the existing confidence. The roadmap's two target cases (`cloister -> bathroom` 0.91, `nursery -> greenhouse` 0.99) have margins 0.88 and 0.99, so no margin or entropy threshold can flag them.
- **Rejected:** shipping the rules on by default (a wash), and tuning thresholds on the field set (only 3 wrong tags there; that would be fitting noise).
- **Consequence:** the roadmap's acceptance line "the two confidently-wrong cases route to review" is **not met** by M2. See `reports/review_routing.md`.
- **Evidence:** `evaluation/collect_probs.py` outputs; `tests/test_routing.py` (8 planted-bug mutants, all killed).
- **By:** Claude Sonnet 5.5 (`claude-sonnet-5-5`), session 59024edd, 2026-09-29.

### D8 - Field ground truth is drafted from filenames; photos stay outside the repo (M5)
- **Decision:** `evaluation/field_labels.csv` maps each of the 72 photos to a class, or `ood` for four photos matching no class (`aquarium`, `autopsy-room`, `igloo`, `ship`). The photos are not committed; `--field-root` points at them.
- **Why:** the folder has no label file, but names mirror the class names (all 72 matched, checked by script). Photos stay out per Pranav's instruction.
- **Known weakness:** labels come from the owner's file names, not from independent annotation. Two names are judgement calls (`Artroom` -> `artstudio`, `salon` -> `hairsalon`), and `subway2` is labelled `subway` though the model says `inside_subway`, a genuinely ambiguous pair. Only 26 of the 72 photos are home classes, so this set can guard against regressions but cannot support an accuracy claim such as ">= 90% on home classes".
- **By:** Claude Sonnet 5.5 (`claude-sonnet-5-5`), session 59024edd, 2026-09-29.

### D9 - The home-class list lives in `serving/scope.py`
- **Decision:** moved out of `app.py`; `app.HOME_CLASS_LABELS` is unchanged for callers.
- **Why:** the scoped retrain, the field evaluation and the API must agree on what "home" means, and only the API could import it without loading Flask and a model.
- **By:** Claude Sonnet 5.5 (`claude-sonnet-5-5`), session 59024edd, 2026-09-29.

### D10 - The scoped 24 + other model (M3) is NOT shipped
- **Decision:** `training/train_scoped.py` and `models/scoped_best.pth` (local, git-ignored) stay as an experiment; the served model remains the 67-class `phase2_ema.pth`. No release, manifest or serving change.
- **What was built:** the served backbone and trunk with a fresh 512 -> 25 last layer (24 home classes + `other`), 15 epochs, same seed-42 validation split, temperature 0.674 and threshold 0.641 fitted on that split only. Best 25-way validation accuracy 90.86% (single crop).
- **Measured** (`reports/scoped_compare.md`, identical metric definitions for both models):

  | | Tag precision | Home recall | Wrong tags |
  |---|---|---|---|
  | MIT test n=1,340: served / scoped | 0.898 / 0.913 | 0.799 / 0.708 | 43 of 420 / 32 of 366 |
  | Field n=72: served / scoped | 0.875 / 0.900 | 0.808 / 0.692 | 3 of 24 / 2 of 20 |

  Precision gain about 1.5 points, inside the noise (test 95% CIs 0.865 to 0.923 vs 0.879 to 0.937); recall loss about 9 points, which is not noise (43 fewer right tags, 377 -> 334, on 472 home photos).
- **The roadmap's two target cases are not fixed:** `cloister -> bathroom` is still auto-tagged at 0.92 and `nursery -> greenhouse` at 0.97. `bar.jpg` and `lobby2.jpg`, true home rooms, are sent to `other`. It does turn `igloo -> wine cellar` (0.85 served) into a review (0.61 < 0.64), a single photo.
- **Why it does not help:** not investigated. The evidence is only that the retrained head, on the same backbone, keeps both confident errors while losing recall.
- **Rejected:** shipping it for the precision gain (a recall loss this size means a real user reviews far more photos for a difference we cannot distinguish from chance).
- **Would change this:** more labelled home-class data, or a stronger backbone (M7), tested on a bigger field set. Roadmap acceptance ">= 90% home-class top-1 on the field set" is also unmeasurable here: the served model scores 0.846 on 26 home photos (95% interval roughly 0.66 to 0.94).
- **By:** Claude Sonnet 5.5 (`claude-sonnet-5-5`), session 59024edd, 2026-09-29.

### D11 - `/predict_batch` runs one batched forward pass per request (M10)
- **Decision:** validate every file first, then stack the TTA views of all valid images into one forward pass (`inference/tta.py: tta_predict_batch`, `single_predict_batch`); results go back into their upload slots. `/predict` keeps the per-image path because it also runs Grad-CAM. Each pass is bounded to 8 images (56 tensors), matching the frontend's chunk size, so a request cannot allocate unbounded activations.
- **Why:** the per-image loop ran 3 small forward passes per photo. Measured on the real model (RTX 4060, 16 field photos, TTA on): 3.89 s -> 1.56 s, **2.49x faster**, identical predicted class on all 16, largest probability difference 0.00045 (float16 autocast noise). CPU-only containers should gain less; that was not measured.
- **Guard:** `tests/test_tta_batch.py` proves batched == per-image on a small BatchNorm network (tolerance 1e-5), plus order, chunking and empty-input cases; endpoint tests check one model call, upload order preserved with an invalid file in the middle, an all-invalid batch never running the model, and TTA on/off selecting the right function. Existing contract tests now fake the batch function instead of the per-image one; what they assert is unchanged.
- **Consequence:** any future change to `tta_predict` (views, weights of the views) must be mirrored in `tta_predict_batch`; the equivalence test fails if they drift.
- **By:** Claude Sonnet 5.5 (`claude-sonnet-5-5`), session 59024edd, 2026-09-29.

### D12 - Roadmap items deliberately not built (non-deployment)
- **Done:** F6 (keyboard: `j`/`k` between photos, `c` to the correction dropdown, verified with real key presses in a browser) and F7 (a tooltip on the confidence figure stating the live calibrated threshold).
- **B10 API keys - not built.** Enforcing a key on `/predict*` would break the bundled same-origin UI, because a browser page cannot hold a secret. Making it useful needs a UI login or a separate keyed API surface: a product decision, not a coding one.
- **M9 ONNX + INT8 - not built.** It adds `onnxruntime` to the serving image (CONSTRAINTS "ask first") and its benefit is CPU latency, which was not measured on the target host.
- **B9 async job API - not built.** The frontend already sends chunks of 8 and paints incremental progress (F1); a job queue adds state without a measured need. P2 in the roadmap.
- **M4 (listing-photo fine-tune), M7 (stronger backbone), M8 (CLIP zero-shot):** need data or models this repo does not have; D10 shows retraining a head on the current backbone does not move the errors that matter. M6 (conformal review guarantees) is unscoped.
- **By:** Claude Sonnet 5.5 (`claude-sonnet-5-5`), session 59024edd, 2026-09-29.

### D13 - Browser test with dev-only Playwright; Grad-CAM shown through a blob (roadmap CI1, FE10)
- **Decision:** add `scripts/browser_test.py` (Python Playwright, pinned in `requirements-browser.txt`, used only by a new step in `docker-smoke.yml`; not in the serve image or `requirements-test.txt`). Keep the CSP as it is and make the page decode the Grad-CAM base64 into a `Blob` URL instead of allowing `data:` images.
- **Why:** audit X1: the CSP blocked the Grad-CAM `data:` image while the button read "Grad-CAM shown"; no test opened a browser. Measured locally: original page 4 of 8 checks failed (including `naturalWidth` 0), fixed page 0 failed (`naturalWidth` 224).
- **Guard:** the test polls from Python because `wait_for_function` needs `eval`, which the CSP forbids; never run it with CSP bypassed, that would hide the bug it guards.
- **Consequence:** CI now installs Chromium in the smoke job (slower run). Playwright is a dev dependency only, so CONSTRAINTS "ask first" on runtime dependencies is not triggered. The test runs against the real container with real weights.
- **By:** Claude Sonnet 5.5 (`claude-sonnet-5-5`), session 62c83a86, 2026-11-18.

### D14 - Python 3.10 to 3.12 for the image and CI
- **Decision:** `Dockerfile` base `python:3.12-slim`; `ci.yml` and `docker-smoke.yml` use Python 3.12. Not 3.15, which Dependabot proposed (#7).
- **Why:** Dependabot's pillow 13.0.0 (#2) failed the smoke build with "Requires-Python >=3.11"; the image ran 3.10. 3.12 is a stable release that torch 2.5.1 supports and pillow 13 accepts.
- **Guard:** the local `venv` is still 3.10.11, so local pytest does not exercise 3.12; CI is the 3.12 evidence.
- **By:** Claude Sonnet 5.5 (`claude-sonnet-5-5`), session bade2381, 2026-11-18.

### D15 - SigLIP base (int8) is the in-browser zero-shot model, pending a phone test
- **Decision:** build the browser product on `google/siglip-base-patch16-224`, quantised ONNX, onnxruntime-web on WASM. Conditional: no phone has run it yet. Nothing in this repo ships it so far.
- **Why:** roadmap Phase 1 gate, at least 61 of 68 labelled field photos in a real browser. Chrome 160: **65 of 68**, same 72 answers on a second run, 70 of 72 equal to Python. The served ResNet-50 got 54 in the November audit.
- **Rejected:** LAION CLIP B/32: 64 of 68 at FP32 but 56 at int8 (dev set of 536 MIT train images: 83.8% to 74.6%; SigLIP 83.8% to 82.1%). OpenAI CLIP B/32 was a control only (63 of 68, equal to the audit), because its model card puts deployed use out of scope.
- **Guard:** prompts and models were compared on the dev set, never on the field photos (CONSTRAINTS #5). Score quantised files one image at a time: dynamic quantisation takes its scales from the whole batch.
- **Cost:** 213 MB of model files plus the 14.8 MB CPU-only runtime, 0.3 to 0.5 s per photo and 0.4 to 0.9 s per label (2 threads, no GPU, loaded laptop), peak Chrome memory 943 MB (870 to 884 MB with only the image model loaded, so skipping the text model barely lowers it). Use `ort.wasm.min.mjs`: the full build (29.5 MB) gave the same answers and peaked at 1,225 MB. `disable_prepacking` did not help. Preset label vectors can be precomputed, so a preset-only first visit downloads about 114 MB instead of 228 MB, runtime included.
- **Would change this:** a phone that crashes or is too slow, or poor accuracy on labels other than the 67 room types, which was not measured.
- **By:** Claude Opus 5.6 (`claude-opus-5-6`), session 1d1271a8, 2026-12-23.

### D16 - The product is a static site in `site/`; the Flask app stays as the self-host track
- **Decision:** `site/` holds plain HTML, CSS and ES modules with no build step. This lifts CONSTRAINTS #12 for that folder only. Inference runs in one Web Worker, one job at a time, and the image and text models are never loaded together. The CSP allows scripts from the site only, and downloads only from `huggingface.co` and `*.hf.co`.
- **Why:** Pranav chose the split in the November roadmap (FE1). A server that holds the model needs more memory than free hosts give (roadmap section 12), and photos never leave the device this way.
- **Supply chain:** two pinned npm packages (`onnxruntime-web` 1.31.1, `@huggingface/tokenizers` 0.2.0) are copied to `site/vendor/` by `site-tools/vendor.mjs`, which refuses a file whose hash changed. Model files are pinned by revision and SHA-256 and checked after download, before use or caching. `site/vendor/` is not committed, so a deploy must run `npm run vendor`.
- **Guard:** `site-tools/e2e.mjs` runs the page under the real `_headers`, including offline after the first visit. The worker gets the model address from the page, not from its own URL: a service worker answer drops the query string, and the first version failed offline for that reason.
- **Would change this:** a phone that cannot run the model (the Phase 1 phone test is still open).
- **By:** Claude Opus 5.6 (`claude-opus-5-6`), session 1d1271a8, 2026-12-23.

### D17 - Confidence scale 111 and review threshold 0.82 for the browser model (ML4)
- **Decision:** softmax over cosine similarity times 111; a photo under 0.82 goes to review. Written by `evaluation/calibrate_zero_shot.py` to `site/js/core/calibration.mjs`. Test-time augmentation is not used in the browser (ML6).
- **Why:** fitted on 536 MIT training images: the scale by lowest log loss, the threshold as the lowest that keeps 95% precision from there upwards. Reported once on the 1,340 test images: calibration error 0.021, 902 sorted without review at 96.1% precision (95% interval 94.7 to 97.2). Field photos: 62 of 68 sorted, 59 right.
- **Limit:** fitted on the 67 room labels. For any other label set the percentage is only a guide, and the page says so.
- **Not fixed:** cloister, nursery2 and subway2 are still sorted with high confidence and wrong.
- **By:** Claude Opus 5.6 (`claude-opus-5-6`), session 1d1271a8, 2026-12-23.

### D18 - "Show what mattered" covers tiles; look-alikes use similarity 0.95 (ML8, PR9)
- **Decision (ML8):** cover one of 36 tiles at a time and measure how far the chosen label's lead over the runner-up falls. The roadmap named a patch similarity map; SigLIP pools patches through an attention head, so patch similarity would not show what the answer used. Takes about 9 s on a laptop, on request only.
- **Evidence:** six pairs of different rooms joined side by side, asked about each side: 9 of 12 maps favoured the correct half. Useful, not reliable, so the page calls it a rough guide.
- **Decision (PR9):** two photos are look-alikes at cosine similarity 0.95. On 143,380 pairs of different dev images none reached it (highest 0.943). Copies of 34 images: 5th percentile 0.943 for a 10% crop, 0.965 for +25% brightness, 0.952 for an 8% shift; a half-size, low-quality copy has median 0.918, so many of those are missed.
- **By:** Claude Opus 5.6 (`claude-opus-5-6`), session 1d1271a8, 2026-12-23.

### D19 - The trained ResNet-50 is not shipped as a second opinion yet (ML5)
- **Decision:** the Rooms set uses SigLIP confidence alone. The agreement rule is measured, not built into the page.
- **Why:** `evaluation/rooms_agreement.py`, 1,340 MIT test images, one crop, nothing tuned there. All rooms: confident alone 902 sorted, 35 wrong (96.1%); confident and both agree 813 sorted, 13 wrong (98.4%). Home rooms: confident alone 343 sorted, 14 wrong; both agree 379 sorted, 14 wrong (96.3%, the roadmap's 0.96 target).
- **Cost:** a second model download for every visitor who wants it, hosted on an account that does not exist yet (CONSTRAINTS #3), and unchecked licences for the Places365 weights and MIT Indoor 67 (ML10).
- **Would change this:** a hosting account, cleared licences, and Pranav preferring precision. It would then be an optional download.
- **By:** Claude Opus 5.6 (`claude-opus-5-6`), session 1d1271a8, 2026-12-23.

### D20 - Site pages are plain repeated HTML; the public address is added at deploy time
- **Decision:** each page carries its own copy of the header and footer, and `test/pages.test.mjs` fails if they differ. `stamp.mjs` writes canonical links, sharing tags, sitemap and robots into a copy, so `site/` holds no guessed address. The name "Second Look" is the roadmap's recommendation; Pranav has not confirmed it.
- **Deploy:** manual workflow only. Cloudflare secrets live in GitHub environments (`production` limited to `main`), and the upload tool is installed from a lockfile, because it runs with a deploy token. The workflow has never run.
- **Rejected:** a page generator (a build step, against D16); MIT Indoor images as samples (licence not checked), so six CC0 photos from Wikimedia Commons are used.
- **By:** Claude Opus 5.6 (`claude-opus-5-6`), session 1d1271a8, 2026-12-23.

### D21 - Self-host server: one error shape, same origin, declared proxies, one routing rule (BK1, BK3, BK4, BK5, DC4)
- **Decision:** every error is JSON, and a 429 says how long to wait. No CORS headers unless `CORS_ORIGINS` names a site. `X-Forwarded-For` counts only when `TRUSTED_PROXIES` says how many proxies are in front. `/predict` and `/predict_batch` share `classify()`.
- **Breaking:** `/predict` no longer returns `classes`, `out_of_scope` or `original_prediction`, and `prediction` is never replaced by "Unknown / Out of Scope". The bundled page reads only `gradcam` from it. Other sites that called the API from a browser must now be listed.
- **Guard:** waitress strips forwarded headers by default, so the proxy test runs a real waitress server. CORS stops other sites reading answers; it does not stop them sending requests.
- **DC4:** `models/hybrid_svm.pkl` (31.9 MB, a retired model) is no longer tracked. It stays in the git history; removing it there means a force-push and is Pranav's call. `training/train_hybrid_svm.py` recreates it.
- **Not done:** BK6 (torch upgrade, "ask first"), BK7 (split `app.py`) and DC5 (move the research folders): the last two move code without changing what anyone gets. Test-time augmentation is still on by default in this server (ML6 is met in the browser app only), because changing it moves the recorded field baseline.
- **By:** Claude Opus 5.6 (`claude-opus-5-6`), session 1d1271a8, 2026-12-23.

### D22 - Working notes live outside the public repo (DC1)
- **Decision:** the handover, the session instructions, two audit documents and the old plans are kept privately. The repo keeps what a reader needs: architecture, API, flow, decisions, constraints, tests, rollback, launch, research and traces. Entries from here on no longer name a model or session.
- **Why:** they describe how the work was organised, not how the software works, and they go stale in public.
- **Limit:** older commits still show them. Rewriting published history needs a force-push and is a separate choice.

### D23 - torch 2.13.0 and torchvision 0.28.0 (BK6)
- **Decision:** the container, CI and the full dependency list move together from 2.5.1 / 0.20.1. torchaudio is dropped because nothing imports it. The GPU build is `+cu126`; `sympy` moves to 1.14.0 because the new torch requires it.
- **Why:** 2.5.1 has published advisories fixed as late as 2.13.0. The served model file was already read with `weights_only=True` and a checked hash.
- **Guard:** `tests/test_reference_predictions.py` compares all 67 probabilities on the six sample photos with values recorded under 2.5.1. Dependabot #5 changed only one of the pins, so its green checks tested the old version.
- **Not run:** `field_eval.py --check` on the new version. Windows Application Control blocks the new torch files on the development laptop, and it was not bypassed. The laptop's own environment stays on 2.5.1.

### D24 - The server is a model class plus an application factory (BK7)
- **Decision:** `serving/predictor.py` owns the model, its lock and the answer; `serving/web.py` has `create_app(predictor)` with three blueprints. `app.py` only joins them, so `serve.py` and `python app.py` work as before.
- **Why:** one 560-line file mixed model loading, settings and routes through module globals, so nothing could be tested without the real model. The API does not change.
- **Changed on the way:** every setting is read at startup, so a malformed one stops the server. The lock is taken once for the prediction and once for Grad-CAM instead of once for both.

### D25 - Research code sits under `research/` (DC5)
- **Decision:** `training`, `preprocessing`, `classical_features`, `experiments`, `explainability` and `demo` moved into one folder with a README. Imports are `research.<folder>`; scripts still run from the repository root.
- **Kept in place:** `models/`, `data/`, `calibration/`, `inference/`, `utils/` (the server imports them) and `evaluation/` (the active checks). Older decisions and traces keep the old paths.

### D26 - The self-host server uses one view per photo by default (ML6)
- **Decision:** test-time augmentation is off unless a request sends `tta=1`. The field check now measures one view, which is what is served.
- **Why:** averaging gained 9 of 1,340 test photos (83.21% to 83.88%), inside the noise. On the 72 field photos one view gave 22 right and 3 wrong tags against 21 and 3, in 5 s instead of 20 s. The confidence scale and threshold were fitted on single views.
- **Guard:** `reports/field_eval_baseline.json` is unchanged, and one view passes it.

### D27 - Every photo in the Documents set goes to review (ML7)
- **Evidence:** 281 photos from Wikimedia Commons (`evaluation/commons_photos.csv`), labelled by an AI assistant looking at each one before any prediction. Measured in Python with the browser's model files, not in Chrome. Products 120 of 131 right, 1 wrong of 109 over the cut-off. Rooms 57 of 68, 1 wrong of 41. Documents 52 of 82, **12 wrong of 48**. With the 68 field photos that makes 349 labelled photos.
- **Decision:** `reviewAll` on the Documents set. The 82% cut-off was fitted on rooms and does not mean the same thing there.
- **Rejected:** new wording for the document labels. Chosen on half of the photos, it cut confident mistakes on the other half from 4 to 0, but accuracy stayed at 25 of 39. The rule written beforehand asked for both. Worth another try with fresh photos, especially recent invoices and forms.
- **Limit:** many of these documents are old scans, and no person has checked the labels yet.

### D28 - No second opinion for Rooms (closes ML5, replaces D19)
- **Decision:** the Rooms set stays on SigLIP confidence alone, which already gives the precision asked for: 96.1% of sorted MIT test photos right, for 67.3% sorted. Precision over recall was the roadmap's recommendation.
- **Tried:** a logistic regression on the SigLIP image vectors (`evaluation/rooms_probe.py`), about 100 KB, no second model download. On the MIT test set 1,081 sorted with 29 wrong, against 902 and 35. Elsewhere it was worse: 61 of 68 field photos right against 64, and 3 confident mistakes on the Commons rooms against 1. MIT training and test photos share a source, and it learned the source.
- **Also:** MIT Indoor images are for research only, so nothing trained on them goes in the public page.
- **Name:** "Second Look" is kept as the working name. A quick web search found no photo tool with it; trademark registers were not searched.
