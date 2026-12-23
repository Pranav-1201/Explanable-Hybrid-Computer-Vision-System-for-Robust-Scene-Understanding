# Handover

Read this first, then trust none of it until you have run `git fetch`, `git status`
and the test suite (see [docs/TEST_CHECKLIST.md](docs/TEST_CHECKLIST.md)). It records
where things stood at the end of the last session, not what is true now.

**Last updated:** 2026-12-23, session 1d1271a8, Claude Opus 5.6 (`claude-opus-5-6`). Older sections below keep their own dates.

## Roadmap Phases 2 to 7, the browser app (2026-12-23)

- **State:** `site/` is a working photo sorter, not deployed. Decisions D16 to D20, trace `docs/traces/2026-12-23-static-photo-sorter.md`.
- **Stacked branches, merge in this order:** `phase-1/browser-model-spike` (#19), `phase-2/static-site` (#20), `phase-4-5/trust-and-output` (#21), `phase-6-7/site-and-deploy` (#22), `phase-8/self-host` (check `git branch -r`; no pull request at the time of writing).

| Phase | State |
|---|---|
| 2 Structure, 3 Product core | acceptance met on the laptop |
| 4 Trust layer | "Check my labels", explanation view and evaluation page done. **Not met:** agreement review in the Rooms set (measured, D19) and ML7, 300 labelled photos |
| 5 Output | done: ZIP, folder copy, move scripts, CSV, contact sheet, look-alikes |
| 6 Design and site | done except DC1 (what to do with AI-session documents in the public repo): Pranav decides |
| 7 Deploy | prepared only. `docs/LAUNCH.md` lists the steps and owners |
| 8 Self-host track | BK1, BK3, BK4, BK5 and DC4 done (D21), branch `phase-8/self-host`. BK6 (torch) needs a yes; BK7 and DC5 not done |

- **Needs Pranav:** the phone test, the product name, DC1, precision or recall for Rooms, Cloudflare and Hugging Face accounts, more labelled photos.
- **Watch for:** `site/vendor/` is not committed; run `npm run vendor` in `site-tools/`. `presets.bin`, `calibration.mjs` and `config.mjs` belong to one model and change together.

## Roadmap Phase 1, browser spike (2026-12-23)

- **Result: conditional go with SigLIP base int8 (D15).** Real Chrome labelled 65 of 68 field photos; the gate is 61. LAION CLIP failed after quantisation (56).
- The spike is in `D:\EHCV-spike` (outside the repo; `PROTOCOL.md` has the rules and run log). Report: `Roadmap 2026-11\Phase_1_Go_No-Go_2026-12-23.docx` next to the field photos. Trace: `docs/traces/2026-12-23-browser-model-spike.md`.
- **Left in Phase 1:** the phone run (steps in the report, needs Pranav). Pranav asked for the later phases to go ahead before it.
- Branch `phase-1/browser-model-spike` has documentation edits only; pushed as PR #19.
- PR #13 (Python 3.12, D14) merged 2026-11-18; `ci` and `docker-smoke` green on `main` at `3551751`.
- Dependabot: 9 open. #15 (Python 3.13) fails because `torchvision==0.20.1+cpu` has no 3.13 build. #2, #9, #11 are red only because their last runs (2026-11-18) used Python 3.10 and the new versions need 3.11 or later; `main` is on 3.12 now, so they need a rebase and a fresh run. #6, #8, #10, #14 are green. #5 (torch) is green but needs `evaluation/field_eval.py --check` first.
- **Watch for:** low RAM. Alienware Command Center processes swung by about 5 GB every 25 s, and `claude-flow hooks statusline` processes had piled up to about 100 (Pranav turned the status bar off). The NVIDIA driver reset at 09:51. Run one heavy job at a time, with the GPU off, until Pranav says the screen is stable.

## After the merge (2026-11-18, later session "EHCV 2")

- PR #1 merged into `main`. Branch protection applied to `main`: required checks `lint-and-test` and `smoke`, no required reviews, admins not enforced.
- Dependabot PRs #4 (certifi) and #3 (filelock) merged, CI green on both. Not re-run locally: `pytest` was not run this session.
- Left open on purpose: #2 pillow 13.0.0 fails because the serve image's Python is older than 3.11 (pip: "Requires-Python >=3.11"); #7 python 3.10-slim to 3.15-slim is a large base-image jump; #5 torch 2.5.1 to 2.13.0 needs `evaluation/field_eval.py --check` before merging; #6 and #8 are GitHub Actions version bumps, untriaged.
- Still open: `.env.example` is blocked by a permission deny rule; Phase F needs the Hugging Face account.

## Roadmap 2026-11, Phase 0 (merged; PR #1)

The plan is `Roadmap 2026-11\CV_DL_Elite_Roadmap_2026-11-15.docx` next to the field photos (kept outside the repo). Phase 0 rows:

| Row | State |
|---|---|
| CI1 browser test | `scripts/browser_test.py` + `requirements-browser.txt` + a step in `docker-smoke.yml`. Locally: original page 4 of 8 checks failed, fixed page 0 failed. CI on PR #1 (2026-11-18): `ci` and `docker-smoke` both green; the browser step printed 8 PASS, 0 failed, `naturalWidth=224`. |
| FE10 | Grad-CAM now shown via a blob URL (CSP unchanged), `main.wrap` padding, format hint names HEIC/AVIF |
| BK2 | `/predict` returns a generic message plus `error_id` instead of exception text; test `test_predict_does_not_leak_exception_text` |
| DC3 | `docs/API.md` updated (home_labels, /metrics, 429, env vars, removed `original_image`). `.env.example` was NOT written: a permission deny rule blocks that filename |
| CI3 | Dependabot done 2026-11-18 with Pranav's approval: alerts and security updates enabled (API: alerts 204, `dependabot_security_updates` enabled) and `.github/dependabot.yml` added (pip, actions, docker, weekly). **Branch protection not applied**: Pranav chose to wait until PR #1 is merged; then require `ci` and `docker-smoke` |

Evidence this session: `pytest tests/ -q` 133 passed (132 before, plus the BK2 test); ruff clean on the files touched. Decision D13, trace `docs/traces/2026-11-18-gradcam-csp-browser-test.md`. Committed on branch `phase-0/browser-test-and-fixes` and pushed; PR #1 open against `main`, not merged.
Watch for: the test has never been run in CI on the commit before the fix (red run seen only locally); `tests/` still has no X2/X9 test outside the browser script.
**Branch:** `main`. Phase B work (M2, M5/T3, M3, docs) was pushed and CI-green at `12c9d98`; M10, F6/F7 and D11/D12 followed.
Check `git log origin/main..HEAD` to see whether the latest commits were pushed.
**Tests at last run:** `132 passed`, 132 collected (`pytest tests/ -q`); CI lint command clean.

## Roadmap status (`FAANG_AUDIT_ROADMAP.md`)

| Phase | State |
|---|---|
| A Deployability | done, CI green. Field acceptance re-run 2026-09-29: 72 files, 0 invalid, 0 format rejects, 4 AVIF decoded |
| C Backend hardening | done (B6, B7, B8, T2) |
| D Product UX | done (F1, F2, F4, F5) |
| E CI / regression | T1, T4 done. T3 is a local gate: `evaluation/field_eval.py --check` (CI cannot see the private photos) |
| B Accuracy and trust | M5 done, M2 built and OFF, M3 measured and not shipped. **Acceptance not met**: cloister and nursery still auto-tagged; the 26-photo home subset cannot judge ">= 90%" |
| Everything else non-deployment | M10 batched inference (2.49x, D11), F6 keyboard flow and F7 confidence tooltip done. B10, M9, B9, M4, M6, M7, M8 deliberately not built, with reasons in D12 |
| F Deployment | not started; needs Pranav's Hugging Face account (CONSTRAINTS #3) |

## What Phase B produced

- `serving/scope.py`, `serving/routing.py`: shared home-class list and the review decision (D7, D9). Margin/entropy rules exist, off unless `REVIEW_MARGIN_MIN` / `REVIEW_ENTROPY_MAX` are set. Frontend shows "close call" / "uncertain".
- `evaluation/field_labels.csv` + `field_metrics.py`, `field_eval.py`, `collect_probs.py`: field evaluation with 95% intervals and a `--check` gate. Baseline `reports/field_eval_baseline.json`: 24 auto-tagged, 21 right, 3 wrong, 2 non-home photos tagged (D8).
- `training/train_scoped.py`, `evaluation/scoped_compare.py`, `reports/scoped_compare.md`: the scoped 24 + other model. Test tag precision 0.898 -> 0.913, home recall 0.799 -> 0.708; field 0.875 -> 0.900 and 0.808 -> 0.692. Not shipped (D10). `models/scoped_best.pth` exists locally only (git-ignored).
- `reports/review_routing.md`: why margin/entropy and five other scores do not help.
- Guide documents: `CLAUDE.md`, `docs/` ARCHITECTURE, FLOW, DECISIONS (D1 to D10), CONSTRAINTS, TEST_CHECKLIST, ROLLBACK, `traces/`.

- `inference/tta.py` `tta_predict_batch` / `single_predict_batch` + `tests/test_tta_batch.py`; `/predict_batch` does one forward pass per request (D11).
- `frontend/index.html`: `j`/`k`/`c` keyboard flow and the confidence tooltip, checked with real key presses in a browser.

## Where the field photos are

`D:\Projects and Research papers\CV + DL Project - Explainable Hybrid Computer Vision System for Robust Scene Understanding\`
(`Testing dataset\` 62 files, `testing\` 10). They are not in the repo and must not be committed.
The old `E:\` drive is gone; nothing depends on it any more.

## Next steps, in order

1. If the local commits are not on `origin/main`: push, then `gh run list --limit 4` and confirm `ci` and `docker-smoke` are green.
2. Decide with Pranav whether precision or recall matters more for the product. That decides whether M3 is ever revisited (D10).
3. The remaining accuracy levers need new evidence, not more thresholds: more labelled home-room photos (a bigger field set), a stronger backbone (M7), or scraped listing data (M4). All are in the roadmap's deferred list.
4. Phase F only after asking Pranav for the Hugging Face account and confirming what may be published.

## Do not

Re-verify Phase A, commit the photos, publish a release, or loosen a test. See [docs/CONSTRAINTS.md](docs/CONSTRAINTS.md).

## Environment gotchas (Windows)

- Use `venv\Scripts\python.exe`; bare `python`/`python3` lacks dependencies or hangs.
- Set `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8` before scripts that print non-ASCII.
- `/tmp` in Git Bash is not `/tmp` in PowerShell; use the session scratchpad.
- Memory: the machine had 0.5 to 6 GB free of 24 GB while other sessions ran. One heavy process at a time; training slowed 4x under pressure. A dev `serve.py` on port 5000 may still be running from this session (about 1 GB); stop it if memory is tight.
- Stray zero-byte files named after the token after a `->` or a printed word appear in the repo root (`str`, `thr`, `wine` this session); delete after checking the size is 0.
- Commit message files need a blank line after the subject, or git treats the whole first paragraph as the subject.
