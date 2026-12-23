# Research code

Training and experiments from before the photo sorter. Nothing here runs in the
website, and the self-host server does not import it. What came out of it, including
the parts that did not work, is in [docs/RESEARCH.md](../docs/RESEARCH.md).

Run everything from the repository root with the project's environment, for example
`run.bat python research\training\train_phase2.py`. The MIT Indoor 67 images are not included.

| Folder | What it does |
|---|---|
| `training/` | One script per model. `train_phase2.py` made the served CNN, `train_fusion.py` the CNN and HOG fusion that lost to it, `train_scoped.py` the home-only model that was not adopted |
| `preprocessing/` | HOG and CNN features written to disk for the experiments |
| `classical_features/` | Edges, corners, texture and HOG |
| `experiments/` | The first ablation script. `evaluation/ablation_study.py` replaced it |
| `explainability/` | Grad-CAM on dataset images |
| `demo/` | The first command line demo, for a checkpoint that is not included |

The model definitions these scripts use are in `models/`, and measurements are in `evaluation/`.
