# Launch checklist

Nothing here has been done yet unless the evidence column says so. Owner "Pranav"
means the step needs his account or his decision.

| # | Step | Owner | Evidence |
|---|---|---|---|
| 1 | Phone test: 68 photos, no crash, 3 s or less per photo | Pranav | open |
| 2 | Confirm the licence of the ONNX model files. Looked up 2026-12-23: Google's original is Apache 2.0; the `Xenova/siglip-base-patch16-224` conversion names it as its base but states no licence of its own. Safest: convert Google's files ourselves and host them, then repeat the field gate. `onnx-community/siglip2-base-patch16-224-ONNX` is marked Apache 2.0, but it is a different model and would need the whole Phase 1 test | Pranav, session | open |
| 3 | Confirm the product name. A quick web search on 2026-12-24 found no photo tool called "Second Look"; trademark registers were not searched | Pranav | open |
| 4 | Create two Cloudflare Pages projects (live and preview, direct upload) and an API token limited to Pages | Pranav | open |
| 5 | Create the GitHub environments `production` (main only) and `preview`, both with a required reviewer, and put the secrets and variables there, as `.github/workflows/deploy.yml` describes | Pranav | open |
| 6 | Run `deploy` on a branch and open the preview | session | open |
| 7 | `curl -sI <url>` shows the CSP, HSTS, COOP and COEP headers | session | open |
| 8 | `SITE_URL=<url> FIELD_ROOT=<photos> node site-tools/field_gate.mjs` gives the same 65 of 68, with the model from Hugging Face | session | open |
| 9 | Run `deploy` on `main` | Pranav says yes | open |
| 10 | Uptime check on `/` and `/app`, alerts to Pranav | Pranav | open |
| 11 | Rollback drill: Cloudflare Pages, Deployments, previous build, Rollback. Write both build ids here | Pranav, session | open |
| 12 | Submit `sitemap.xml` in Search Console | Pranav | open |
| 13 | If page counts are switched on, change the Privacy page first: it says there is no tracking | session | open |

## Accepted risks

- Three field photos get confident wrong labels (D17). The site says so.
- Accuracy is measured for rooms, products and documents, the last two only on Commons photos labelled by an AI assistant and not yet checked by a person (D27). "Keep or discard" and typed labels are not measured. The site says so.
- MIT Indoor 67 images are "for research purposes only" (web.mit.edu/torralba/www/indoor.html). The website ships nothing trained on them; its confidence scale and cut-off, two numbers, were fitted on 536 of them. The self-host model in release `model-v1` **was** trained on them, so it is for research and demonstration, not for sale. Its Places365 starting weights are CC BY and need credit.
- The model files are on a third party's Hugging Face repo. They are pinned by revision and hash, so a change breaks new visits rather than altering results. Moving them to our own repo removes the dependency.
- HEIC photos do not open in most browsers.
