# PhishGuard AI

FastAPI and scikit-learn email security backend with the existing enterprise frontend served on the same origin. The service intentionally returns `503` for email prediction and model metrics until the genuine dataset has been downloaded and all three models have been trained. It never substitutes fabricated predictions or scores.

## PowerShell setup and run

From the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts\download_dataset.py
python -m backend.train
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. API documentation is available at `http://127.0.0.1:8000/docs`. Run automated tests in a second terminal with:

```powershell
python -m pytest -q
```

If PowerShell blocks activation, run commands directly with `\.venv\Scripts\python.exe -m pip install -r requirements.txt`, and replace each later `python` invocation with `\.venv\Scripts\python.exe`.

## Dataset and model

Training downloads `Phishing_Email.csv` from the public [Hugging Face phishing email dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset). The dataset host lists the file as 52 MB, with about 18.7k labeled rows, and lists an LGPL-3.0 license. The download script checks the published SHA-256 digest before saving it to `data/Phishing_Email.csv`.

The data fields are `Email Text` and `Email Type`. Training drops empty and duplicate records, then creates a stratified 75/25 train/test split (random state 42). TF-IDF is fit on the training portion only. Logistic Regression, Multinomial Naive Bayes, and Linear SVM are fit and evaluated on the same held-out portion. The Logistic Regression probability drives the live UI prediction; all reported performance values come from this actual split. Training details and the dataset checksum are persisted with the Joblib artifact.

The corpus is historical and its `Phishing Email` class includes unsolicited/spam-like messages; it is not a verified modern enterprise phishing benchmark. Its model output is a triage signal, not proof that a message is malicious or safe. Retrain and validate on organization-approved, current, representative labeled email before production use.

## API implemented for the existing frontend

| Method | Route | Behavior |
| --- | --- | --- |
| GET | `/api/health` | API, database, model and dataset status |
| GET | `/api/metrics?range=7d\|30d\|90d` | Real SQLite analysis totals, daily activity, severity and recent records |
| POST | `/api/analyze` | JSON email or multipart `.eml`; 10 MB upload and 200k-character message limits |
| GET | `/api/threats` | Search/filter analysis records with model evidence and investigation status |
| GET | `/api/investigations` | Persisted cases with automated evidence and analyst state |
| POST | `/api/investigations` | Create an investigation for an existing analysis |
| PATCH | `/api/investigations/{id}` | Persist status, analyst, notes and analyst-confirmed state |
| GET | `/api/indicators` | URL/domain indicators extracted during analysis |
| GET | `/api/history` | Persisted analysis history (message body is not retained) |
| POST | `/api/assistant` | Source-grounded CISA/FTC snippets or local investigation lookup by ID |
| GET | `/api/model/performance` | Held-out accuracy, precision, recall, F1, ROC-AUC, confusion matrix and model comparison |
| GET | `/api/model/explainability` | Actual Logistic Regression coefficient weights; explicitly not SHAP values |
| GET | `/api/url-analysis?url=...` | URL structure checks; never resolves or visits the URL |
| GET | `/api/reports` | Summary report metadata from SQLite |
| GET | `/api/reports/{id}/pdf` | PDF report generated from persisted analyses |

Prediction evidence includes contributing TF-IDF terms, phrase-pattern matches, and URL structure indicators. The service stores a body hash and analysis metadata, not the email body. Investigations created from predictions default to analyst-unconfirmed. URL analysis is structural only; it does not check reputation, DNS, certificates, or remote content.

SQLite and Joblib artifacts default to `data/`. Override paths with `PHISHGUARD_DB`, `PHISHGUARD_DATASET`, and `PHISHGUARD_MODEL` environment variables. Do not load Joblib artifacts from untrusted sources.

## Deploy to Render

The repository includes `render.yaml` for a single-instance Render web service. It builds the Python dependencies, downloads the dataset with a SHA-256 check, trains all three models into `data/phishguard_models.joblib`, then starts Uvicorn on Render's `$PORT`. The model artifact is part of that build and is loaded during FastAPI startup. A new build trains a fresh artifact; no model file needs to be committed or uploaded manually.

SQLite is stored at `/var/data/phishguard.sqlite3` on a 1 GB persistent disk mounted at `/var/data`. Persistent disks require a paid Render web service plan and support one running instance; keep the service at one instance when using this SQLite setup. The disk retains analysis records across deploys and restarts. The dataset and trained model remain in the deploy image and are recreated by each build.

### Render steps

1. Push this project to a Git provider and create a new Render Blueprint from that repository.
2. Keep the service name `phishguard-ai` or edit it in `render.yaml`. Apply the Blueprint; Render installs `requirements.txt`, downloads and verifies the dataset, trains the model, creates the persistent disk, and starts the web service.
3. Wait for the build and deploy to finish. Open `https://<your-render-service>.onrender.com/api/health`; confirm `model_status` is `Ready` and `database` is `Connected`.
4. Open `https://<your-render-service>.onrender.com` to use the UI. The frontend calls same-origin `/api` routes, so no frontend API URL setting is needed.
5. For a quick integration check, open `/api/metrics?range=7d`, then analyze a message in the UI and confirm it appears in Analysis History. `/api/health` is also configured as Render's deploy health check.

The only required runtime environment setting is `PHISHGUARD_DB=/var/data/phishguard.sqlite3`; the Blueprint sets it. `PYTHON_VERSION=3.11.11` is also set there. No secrets or API keys are required. If you set `PHISHGUARD_MODEL` or `PHISHGUARD_DATASET`, point them at files available in the deploy image; the defaults already match the model build step. Do not set either to a temporary path. If building without the Blueprint, use:

```text
Build command: python -m pip install -r requirements.txt && python scripts/download_dataset.py && python -m backend.train
Start command: python -m uvicorn backend.main:app --host 0.0.0.0 --port $PORT
Health check path: /api/health
Disk mount path: /var/data
Environment: PHISHGUARD_DB=/var/data/phishguard.sqlite3
```

Render builds need outbound access to Hugging Face to download the pinned dataset. Training happens during build and can take several minutes. The current service has no user authentication or access control; add an approved authentication layer before using it for sensitive or shared production workloads. Keep CORS and other access settings restricted to the intended deployment.

## Development tests

Install the test-only dependencies and run the suite with:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

