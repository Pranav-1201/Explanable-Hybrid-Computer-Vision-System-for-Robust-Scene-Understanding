# feature: in-browser model feasibility spike (roadmap Phase 1)
- Status: open      - Opened: 2026-12-23      - Model/session: claude-opus-5-6, 1d1271a8

## Found / scoped
Acceptance: a throwaway page labels at least 61 of the 68 labelled field photos in
the browser, with time per photo and download size recorded on one laptop and one
phone. The spike lives in `D:\EHCV-spike`, outside this repo.

## Tried
- Recovering the November prompts: not found in temp folders, transcripts or this repo. New prompts written; the OpenAI control scored 63 of 68, equal to the audit.
- LAION CLIP B/32 int8: 56 of 68, fails (FP32: 64).
- SigLIP base int8: 64 of 68 in Python.
- `tokenizers` 1.0.0: its summary says "not for release yet" and the API differs. Pinned to 0.23.3.
- `onnx` and `pillow-heif`: blocked by Windows Application Control. `onnx` was still blocked on a rerun. Neither was needed in the end.
- First browser runs: stopped by the test's own RAM limit. Text and image models now load in separate pages, and the text step is cached.

## Worked
SigLIP base int8 on onnxruntime-web WASM (D15).

## Verified
- `node parity.mjs field wasm quantized`: `65/68; undecodable 0`, `GATE PASSED (>= 61 of 68)`, exit 0.
- The same script with the bar raised to 66: `GATE FAILED`, exit 1; 72 of 72 predictions equal to the first run.

## Left open
- Phone run: needs Pranav's device. Steps are in the go/no-go report.
- WebGPU: not run. The NVIDIA driver reset (TDR) at 09:51 that day, so the GPU stayed off.
- The Xenova ONNX repo states no licence (the Google source is Apache-2.0). Convert our own files or confirm the terms before launch.
