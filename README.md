# Invoice agent

Reads photos of Indian GST invoices, checks them with plain code, and gives them to a person to approve.
Test results are in [RESULTS.md](RESULTS.md).

**Works on one computer:** login, upload, reading, checks, review screen, history and CSV export.
**Trained:** on Kaggle with synthetic invoices ([train/kaggle.ipynb](train/kaggle.ipynb)). On 50 real invoices from unseen suppliers, 56% are read fully right, against 44% before training. On the 64 building invoices nothing changed (48% both), so over all 114 it is 52% against 46%, which could be luck (p = 0.15). The labels were made by Claude and still need a person's check.
**Written but not run:** hosting on a server ([DEPLOY.md](DEPLOY.md)).
**Automatic approval** is off. See [RESULTS.md](RESULTS.md) before you turn it on with `AUTO_APPROVE=1`.

## Run it

You need Docker Desktop and LM Studio with `unsloth/Qwen3.5-4B-GGUF` (Q4_K_M, 3.4 GB).

```powershell
lms load qwen3.5-4b --gpu max -c 8192 --parallel 1 --identifier qwen3.5-4b -y
lms server start --port 1234
docker compose up -d --build
docker compose exec app python -m invoice.users YOUR_NAME
```

The last command asks for a password. Open http://127.0.0.1:8000 and log in. If the model is off, invoices wait in the queue and nothing is lost.

## Label the photos

```powershell
.venv\Scripts\python -m uvicorn invoice.label:app --port 8100
```

Open http://127.0.0.1:8100. Your labels are saved in `data/labels/labels.json` after every photo, so you can stop at any time.

## Measure a model

```powershell
.venv\Scripts\python -m invoice.reader data/labels/claude.json data/readings/qwen3.5-4b.json
.venv\Scripts\python -m invoice.score data/labels/claude.json data/readings/qwen3.5-4b.json test
```

These files are in `data/`, which is not in git, because they hold real GST numbers.
`test` scores only suppliers that were never used while building. `dev` scores the others.
`claude.json` was labelled by Claude, twice and separately. For labels you made yourself, use `labels.json`.

## Train

1. Decision model: `.venv\Scripts\python scripts\train_decision.py` writes `models/decision.json`.
2. Reader: follow the steps at the top of `train/kaggle.ipynb`. It needs a free Kaggle account with GPU access.

## Load test

```powershell
.venv\Scripts\python loadtest\run.py 1000
```

It uses its own containers and a fake model, kills a worker, restarts the database, and counts what was lost.

## Set up from nothing

```powershell
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python scripts\prepare_photos.py
docker compose up -d db
.venv\Scripts\python -m pytest -q
```

`prepare_photos.py` expects the Kaggle zip at `data/raw/grocery.zip`.

## Files

| File | What it does |
|---|---|
| `invoice/fields.py` | The fields and their standard form |
| `invoice/checks.py` | GSTIN check digit, tax maths, date and missing-value checks |
| `invoice/reader.py` | Sends the photo to the vision model |
| `invoice/turn.py` | Turns photos upright |
| `invoice/decision.py` | Chance that an invoice was read correctly, and whether it may pass without a person |
| `invoice/users.py` | Accounts and login |
| `invoice/worker.py` | Takes jobs from the Postgres queue |
| `invoice/app.py`, `app.html` | Upload, review and export |
| `invoice/label.py`, `label.html` | Labelling page |
| `invoice/score.py` | Compares readings with labels |

## Data

Photos: [Indian Grocery Tax Invoice Image Dataset](https://www.kaggle.com/datasets/surajitsadhukhan/indian-grocery-tax-invoice-image-dataset)
by Surajit Sadhukhan, CC BY 4.0. Attack invoices: [Divya52/indian-gst-invoices](https://huggingface.co/datasets/Divya52/indian-gst-invoices), CC BY 4.0.
`data/` is not in git. GST numbers and names in the tests are made up.

Model: `models/page_direction.onnx` is PaddlePaddle's text image orientation model, as converted in
[RapidOrientation](https://github.com/RapidAI/RapidOrientation) 0.0.4, unchanged, Apache 2.0 ([licence](models/LICENSE-page_direction.txt)).
