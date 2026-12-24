# Second Look

[![site](https://github.com/Pranav-1201/Explanable-Hybrid-Computer-Vision-System-for-Robust-Scene-Understanding/actions/workflows/site.yml/badge.svg)](https://github.com/Pranav-1201/Explanable-Hybrid-Computer-Vision-System-for-Robust-Scene-Understanding/actions/workflows/site.yml)
[![ci](https://github.com/Pranav-1201/Explanable-Hybrid-Computer-Vision-System-for-Robust-Scene-Understanding/actions/workflows/ci.yml/badge.svg)](https://github.com/Pranav-1201/Explanable-Hybrid-Computer-Vision-System-for-Robust-Scene-Understanding/actions/workflows/ci.yml)
[![docker-smoke](https://github.com/Pranav-1201/Explanable-Hybrid-Computer-Vision-System-for-Robust-Scene-Understanding/actions/workflows/docker-smoke.yml/badge.svg)](https://github.com/Pranav-1201/Explanable-Hybrid-Computer-Vision-System-for-Robust-Scene-Understanding/actions/workflows/docker-smoke.yml)

Sort a pile of photos into your own labels, in your browser, and see how far to trust the result.

![The sorting page with six sample photos. Two of them are marked for a second look.](site/img/app.jpg)

- **Your labels.** Type them, or start from a ready set: rooms, products, documents, keep or discard.
- **Your device.** The model (SigLIP, 8-bit) runs in the page. Photos are not uploaded. It works offline after the first visit.
- **Honest about mistakes.** Unsure photos are set aside. "Check my labels" shows 20 random photos and estimates how many labels in the batch are right, with a range.
- **Finished work, not only a list.** ZIP of sorted folders, direct folder copy, move scripts, CSV, contact sheet.

It is not deployed yet. [docs/LAUNCH.md](docs/LAUNCH.md) lists what is left.

## Results

| Photos | Right | 95% range | Sorted without review | Of those, right |
|---|---|---|---|---|
| 68 real photos of rooms, in Chrome | 65 | 87.8% to 98.5% | 62 | 59 |
| 131 product photos from Wikimedia Commons, in Python | 120 | 85.6% to 95.2% | 109 | 108 |
| 82 documents from Wikimedia Commons, in Python | 52 | 52.6% to 73.0% | none, all go to review | |
| 1,340 MIT Indoor test photos, in Python | 1,129 | 82.2% to 86.1% | 902 | 867 |

The documents set is weak, so the page asks you to check every document. The Commons photos were labelled by an AI assistant and no person has checked them yet. Labels you type yourself are unmeasured, and no phone has been tested. The model may have seen MIT photos in training.

## Run it

Needs Node 24. Nothing is built: `site/` is plain HTML, CSS and JavaScript.

```bash
cd site-tools
npm ci --ignore-scripts
npm run vendor      # copies the pinned libraries into site/vendor and checks their hashes
npm run serve       # http://localhost:8200
```

The first photo downloads the model from Hugging Face (99 MB). Tests are listed in [docs/TEST_CHECKLIST.md](docs/TEST_CHECKLIST.md).

## The study it grew from

The project began as a hybrid of a neural network and handcrafted image features. On 1,340 test photos the hybrid scored 82.0% and the plain network 83.2%, so the hybrid was dropped and the result kept. [docs/RESEARCH.md](docs/RESEARCH.md) has the full tables.

## Self-host the room classifier

The server needs **neither the dataset nor hand-placed weights**. On first start
it downloads the EMA-only checkpoint from release
[`model-v1`](https://github.com/Pranav-1201/Explanable-Hybrid-Computer-Vision-System-for-Robust-Scene-Understanding/releases/tag/model-v1) and verifies its sha256 against
`models/serving_manifest.json`; class names come from `models/classes.json`.

**Docker (CPU):**

```bash
docker build -t cvdl .
docker run -p 7860:7860 -v cvdl-models:/models cvdl
# open http://localhost:7860
```

**Local venv:**

```bash
pip install -r requirements.txt
python serve.py            # waitress on http://localhost:5000
```

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_PATH` | `models/phase2_ema.pth` (`/models/phase2_ema.pth` in Docker) | where the weights live / are downloaded to |
| `MODEL_URL` | release `model-v1` asset | alternative download source (checksum still enforced) |
| `STRICT_STARTUP` | off (`1` in Docker) | exit on missing/unverifiable artifacts instead of serving 503s |
| `CORS_ORIGINS` | none (same origin only) | comma-separated sites that may read the API; `*` allows all |
| `TRUSTED_PROXIES` | `0` | number of reverse proxies in front of the app |
| `HOST` / `PORT` / `THREADS` | `0.0.0.0` / `5000` (`7860` in Docker) / `4` | waitress binding |

Accepted uploads: JPEG, PNG, WEBP, BMP, AVIF, HEIC — up to 10 MB each, 50 per batch.
The container is built, unit-tested and smoke-tested on every push by
`.github/workflows/docker-smoke.yml`.

## Find your way around

| Folder | What it holds |
|---|---|
| `site/`, `site-tools/` | the browser app, and its tests and tools |
| `app.py`, `serving/`, `inference/`, `frontend/` | the self-host server |
| `evaluation/`, `reports/` | measurements and their results |
| `research/`, `calibration/`, `models/`, `data/` | training and experiments, confidence calibration, model definitions, dataset loading |
| `docs/` | architecture, decisions, constraints, checklists |

## Licence

Code: [MIT](LICENSE), by Pranav Upadhyay. Models, typefaces and sample photos have their own licences, listed on the site's About page.
