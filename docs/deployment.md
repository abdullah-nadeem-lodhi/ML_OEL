# Deployment and Operations

## Supported architecture

The frontend is static HTML/CSS/JavaScript served by the same FastAPI application under
`/app/`. This same-origin arrangement avoids a separate frontend host and does not require
cross-origin credentials. The backend entry point is `api.main:app`; the CLI entry point is
`run.py`.

## Local execution

```powershell
python -m pip install -r requirements.txt
python run.py run --dataset all --no-viz --save models/ml_pipeline.joblib
python run.py api --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/app/` and verify `/health` returns `status: ok`.
`PROJECT_ROOT` is resolved from the API module location, not from a developer-specific
absolute path. The default CORS configuration is permissive for development but disables
credentialed wildcard requests; production should restrict origins if the frontend is hosted
separately.

## Docker

Build and run:

```powershell
docker build -t ml-predictive-analytics .
docker run --rm -p 8000:8000 -v ml-oel-data:/app/data -v ml-oel-models:/app/models ml-predictive-analytics
```

The image includes the API, frontend, source, model artifacts, reports, and dependency
manifest. Persist `/app/data` and `/app/models` for custom uploads, preprocessing state, and
new models; use persistent report storage as well if generated reports must survive
replacements of the container.

## Configuration and readiness

- The service binds to `0.0.0.0:8000` in the container.
- `MODELS_DIR/ml_pipeline.joblib` is loaded when present. If absent, the service trains the
  predefined pipelines and saves the artifact; if a present artifact cannot be loaded,
  startup fails visibly rather than silently retraining.
- The combined Wine Quality CSV is bundled and copied into the container. If it is removed,
  the UCI fallback requires public network access. Breast Cancer and Iris come from scikit-learn.
- No Vercel/Railway-specific serverless configuration is included: the application is a
  stateful FastAPI service with on-disk uploads and model artifacts.

## Deployment status

The Docker configuration and local startup path were inspected; the application was started
locally and its health endpoint and browser-served UI were verified. No cloud credentials,
deployment account, or live environment was present in the workspace, so a live deployment
and URL are **not claimed**. The remaining manual deployment action is to build/publish the
container to the chosen host, attach persistent volumes, and verify its public health and
frontend URLs.
