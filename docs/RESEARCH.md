# The research behind the project

Moved from the README on 2026-12-23. These results belong to the ResNet-50 room
classifier that the self-host app serves, not to the browser app in `site/`.

The aim was an explainable hybrid: a network joined with handcrafted features
(HOG, texture, edges, corners). The hybrid lost; the numbers are below.

## Model status & honest results (MIT Indoor 67 test set, n = 1,340)

The **served** model is CNN-only — a **ResNet-50 (Places365) fine-tune**, the honest best performer:

| Arm | What it is | Test top-1 | Status |
|---|---|---|---|
| **CNN (served)** | ResNet-50 Places365, EMA weights, temperature-calibrated, one view | **83.21%** (83.88% averaging seven views, top-5 97.84%) | **Served** |
| Fusion (Architecture B) | HybridFusion: CNN 2048 + HOG-PCA 512, jointly fine-tuned | 82.01% | Disabled research finding |
| HOG-SVM | HOG spatial pyramid → LinearSVC | 10.75% | Retired |

**Honest negative result (kept as-is).** The true feature-fusion hybrid (Architecture B) was trained for real — two-stage: frozen-backbone Stage A → joint fine-tune Stage B — and **does not beat CNN-only**. It won on validation (84.14% vs 83.02%) but that did **not** generalize: on the held-out test set it is **−1.2%** (82.01% vs 83.21%), with Stage B overfitting (train ≈ 98.8%). Adding handcrafted HOG features to a strong Places365 CNN did not earn its complexity, so the fusion arm is **disabled from the serving path** but retained as a documented research artifact — `models/hybrid_fusion.py` (with `ablate_hog()`), `research/training/train_fusion.py`, `models/fusion_best.pth` — for the formal ablation study (B-10). The classical HOG-SVM arm scored 10.75% (≈ 7× chance for 67 classes) and was **retired** entirely; its invalid softmax-over-`decision_function` confidence was removed rather than patched.

Confidence is temperature-scaled (T = 0.5142; ECE 33.37% → 5.57%) with a calibrated out-of-scope rejection threshold.

### Ablation (B-10)

Full table in [`reports/ablation_table.md`](../reports/ablation_table.md), regenerate with `python evaluation/ablation_study.py`. Test set, n = 1,340, inference only — nothing was retrained.

| Configuration | Test top-1 | Test top-5 |
|---|---|---|
| ResNet-50 Places365, raw weights | 77.91% | 94.33% |
| **ResNet-50 Places365, EMA — served** | 83.21% | 97.76% |
| ResNet-50 Places365, EMA + TTA (opt-in, `tta=1`) | **83.88%** | **97.84%** |
| Fusion (CNN + HOG), full | 82.01% | 96.49% |
| Fusion, HOG branch zeroed | 80.45% | 96.49% |
| ResNet-18 ImageNet (context only) | 70.82% | 91.57% |

Three things this actually shows:

1. **EMA is the single biggest win: +5.30 pts** (77.91 → 83.21) — and this is the component that was silently broken until the EMA decay bug was found and fixed.
2. **HOG is not worthless; the fusion architecture is.** Zeroing the HOG branch costs the fusion head **1.56 pts** (82.01 → 80.45), so the head genuinely uses HOG. Yet full fusion still lands **1.2 pts below plain CNN-only**. HOG adds real signal — the fusion wrapper just costs more than that signal is worth. Both halves of that are reported, not only the flattering one.
3. **TTA gains 0.67 points** (83.21 → 83.88), 9 of 1,340 photos and inside the noise, for about four times the CPU time. It was the served default until 2026-12-24 and is now opt-in (DECISIONS D26).

Two caveats that change how the table reads: the HOG row is a **test-time** ablation on a head that *was trained with* HOG, not a retrained no-HOG control. The ResNet-18 row is **context, not a controlled ablation** — it differs in architecture *and* recipe, so it does not isolate Places365-vs-ImageNet pretraining.

### Field evaluation and review routing (Phase B)

72 real photos (26 of them home-class) labelled in [`evaluation/field_labels.csv`](../evaluation/field_labels.csv); the photos themselves are not in the repo. Run `python evaluation/field_eval.py --field-root <folder>` (writes `reports/field_eval.md`; `--check` compares with the recorded baseline).

| Served model, field set | Value | Counted over |
|---|---|---|
| Tag precision | 0.875 (95% CI 0.69 to 0.96) | 24 auto-tagged photos |
| Home tag recall | 0.808 (95% CI 0.62 to 0.91) | 26 home photos |
| Home-class top-1 | 0.846 | 26 home photos |

Two attempts to remove confidently-wrong tags both **failed to clear the bar**, and are kept as documented negative results:

- **Margin / entropy routing (M2)** is implemented but off by default: about one point of precision for one point of recall, inside the noise, and it cannot flag the two known confident errors ([`reports/review_routing.md`](../reports/review_routing.md)).
- **A scoped 24 + "other" retrain (M3)** raised test tag precision 0.898 to 0.913 but cut home recall 0.799 to 0.708, and still tags both target errors ([`reports/scoped_compare.md`](../reports/scoped_compare.md)). Not shipped (see [`docs/DECISIONS.md`](DECISIONS.md) D10).

The 26-photo home subset is too small to support a "90% home-class accuracy" claim in either direction. Project documentation for contributors: [`docs/`](./).

### The browser model on other label sets (ML5, ML7)
SigLIP was measured in Python on 281 Wikimedia Commons photos: products 120 of 131 right, rooms 57 of 68, documents 52 of 82. An AI assistant made the labels and no person has checked them, so these are first estimates. Documents were confidently wrong 12 times in 48, so all of them go to review (D27). A classifier trained on MIT Indoor image vectors beat SigLIP's own confidence on the MIT test set and lost to it on photos from elsewhere, so it is not used (D28). Figures: `reports/label_sets.json`, `reports/rooms_probe.json`.

## Data

MIT Indoor Scene Recognition (67 classes). The images and extracted features are
not in the repository. `run_all.bat` runs the full pipeline on Windows once the
dataset is in `data/MIT_Indoor/`.
