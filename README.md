# SOV-FEDAML

SOV-FEDAML is a research application for federated anti-money-laundering experiments. It includes a FastAPI dashboard, PostgreSQL persistence, Clerk authentication, a synthetic non-IID benchmark, and a FeGAN-style graph experiment using the public Elliptic Bitcoin transaction dataset.

This repository is a research system. The models and datasets must not be used as the sole basis for real AML/CFT decisions. The Elliptic dataset is licensed CC BY-NC-ND 4.0; review that license before commercial use or redistribution.

## What is included

- `app/`: FastAPI application, dashboard templates, Clerk authentication, PostgreSQL models, simulation APIs, and inference APIs.
- `dataset.py`, `models.py`, `federated.py`, `evaluate.py`, `main.py`: synthetic AML benchmark with non-IID bank partitions, FedAvg/robust aggregation, DP options, and evaluation plots.
- `elliptic_dataset.py`: leakage-aware loader for the Elliptic dataset. It uses safe features `f1–f22` and `f95–f130` and excludes future-leaking feature groups.
- `elliptic_fegan.py`: FeGAN-style graph attention model adapted for transaction-level classification.
- `run_elliptic_federated_experiment.py`: quick local, single-process diagnostic.
- `run_elliptic_flower.py`: legacy Flower process runner with non-IID shards and client-level DP.
- `secure_flower/`: current Flower `ServerApp`/`ClientApp` migration using SecAgg+ and client-level DP.
- `docker-compose.yml`: local FastAPI plus PostgreSQL stack.
- `render.yaml`: Render deployment blueprint.

## Architecture and data isolation

The application uses one PostgreSQL database with logical bank isolation. Each simulation and transaction audit record has both:

- `owner_id`: keeps a user’s records private.
- `bank_id`: prevents records from crossing bank boundaries.

In production, `bank_id` comes from the Clerk organization claim `org_id`, or from `public_metadata.bank_id`. A production user without a bank assignment is rejected. A separate PostgreSQL database per bank is possible later, but one managed database with tenant boundaries is easier to back up, migrate, monitor, and deploy.

## Local launch with Docker

1. Install Docker Desktop.
2. From the repository root, start PostgreSQL and the app:

```powershell
docker compose up --build
```

3. Open [http://localhost:8000](http://localhost:8000).
4. Check the API and PostgreSQL connection at [http://localhost:8000/api/v1/health](http://localhost:8000/api/v1/health).

The compose file creates the `sov_fedaml_db` PostgreSQL database and runs schema initialization on app startup. To stop the containers:

```powershell
docker compose down
```

To stop them and remove the local database volume, use this only when you intentionally want to delete local database data:

```powershell
docker compose down -v
```

## Local launch without Docker

Use Python 3.12 or later for the API. PostgreSQL must be running and reachable.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Set `DATABASE_URL` in `.env` to an async SQLAlchemy URL:

```text
DATABASE_URL=postgresql+asyncpg://sov_user:YOUR_PASSWORD@localhost:5432/sov_fedaml_db
SYNC_DATABASE_URL=postgresql+psycopg2://sov_user:YOUR_PASSWORD@localhost:5432/sov_fedaml_db
```

For local development, the app can run without Clerk when `APP_ENV=development`. Production rejects missing or invalid Clerk configuration.

## Clerk sign-in setup

Create or select the Clerk instance used by the app, then enable email sign-up, email/password sign-in, required email verification, and Clerk organizations if users need to belong to a bank.

For each bank, create a Clerk organization. The organization ID becomes `bank_id` through the `org_id` token claim. If organizations are not enabled, set `bank_id` in the user’s Clerk public metadata instead.

Set these variables locally or in Render:

```text
CLERK_PUBLISHABLE_KEY=pk_live_or_pk_test_...
CLERK_FRONTEND_API_URL=https://YOUR-CLERK-FRONTEND-API
CLERK_ISSUER=https://YOUR-CLERK-FRONTEND-API
CLERK_JWKS_URL=https://YOUR-CLERK-FRONTEND-API/.well-known/jwks.json
```

## Synthetic federated benchmark

```powershell
pip install -r requirements.txt
python main.py --seeds 42 101 2024 777 999 --rounds 20 --alpha 0.5 --dp_mode client_dp
```

Other modes:

```powershell
python main.py --seeds 42 101 2024 --rounds 15 --alpha 0.5 --dp_mode opacus --noise_multiplier 0.5 --max_grad_norm 1.0
python main.py --seeds 42 --rounds 20 --alpha 0.5 --dp_mode none
```

The benchmark writes `experiment_results.png` and `results.json`. It uses synthetic transaction features, Dirichlet non-IID partitions, temporal train/validation/test separation, DP accounting, isolated baselines, and PR-AUC/ROC-AUC/F1/FNR/Brier metrics.

## Elliptic and FeGAN experiments

Download the Elliptic dataset from [Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) and extract its three CSV files into `data/elliptic/elliptic_bitcoin_dataset/`. The dataset is ignored by Git.

The loader uses labeled licit/illicit transactions, time steps 1–34 for training, 35–39 for validation, and 40–49 for testing. It excludes known future-leaking columns `f23–f94` and `f131–f166`.

### Quick diagnostic

```powershell
python run_elliptic_federated_experiment.py
```

This runs a local in-process simulation and is useful for debugging the model. It is not true multi-process federation.

### Flower clients with non-IID shards and client DP

```powershell
pip install -r requirements-fegan.txt
python run_elliptic_flower.py --clients 5 --rounds 5 --epochs 2 --dirichlet-alpha 0.3 --server-address 127.0.0.1:50052
```

The runner creates separate local client files under `data/elliptic/elliptic_bitcoin_dataset/flower_silos/client_*/`. It partitions by class and time bucket, so clients have different label rates, sizes, and time distributions. Client updates are clipped and noised before they are sent. Results are written to `data/elliptic/elliptic_bitcoin_dataset/outputs/`.

### Flower SecAgg+ migration

The current secure app is configured in `pyproject.toml`:

- `secure_flower/server_app.py`: Flower `ServerApp` and `SecAggPlusWorkflow`.
- `secure_flower/client_app.py`: Flower `ClientApp` and `secaggplus_mod`.
- Client-level clipping and Gaussian noise before secure masking.

Use Python 3.12 because Ray’s Windows wheel is not available for the system Python 3.14 environment:

```powershell
py -3.12 -m venv .venv-secagg
.\.venv-secagg\Scripts\Activate.ps1
pip install --upgrade pip
pip install "flwr[simulation]>=1.47.0" ray torch numpy scikit-learn
flwr federation simulation-config --num-supernodes 3
```

For the Python 3.12 deployment engine, start:

Terminal 1:

```powershell
.\.venv-secagg\Scripts\flower-superlink.exe --insecure --host 127.0.0.1 --port 9093
```

Terminals 2–4, using partition IDs 0, 1, and 2:

```powershell
.\.venv-secagg\Scripts\flower-supernode.exe --insecure --superlink 127.0.0.1:9093 --node-config "partition-id=0 num-partitions=3"
```

Terminal 5:

```powershell
.\.venv-secagg\Scripts\flwr.exe run . 127.0.0.1:9093 --stream
```

SecAgg+ protects individual client updates from the aggregation server, which receives the aggregate after the protocol completes. This local run still uses partitions of one public dataset; it does not represent independent banks until separate institutions run the clients and keep their data at their own sites.

## Render deployment

The `render.yaml` blueprint defines the web service and PostgreSQL connection:

1. Open **Blueprints** in Render and connect `mbkusharki/sov-FedAML`.
2. Choose the deployment branch or merged default branch.
3. Apply the blueprint.
4. Set production Clerk and CORS values.
5. Open the generated `https://YOUR-SERVICE.onrender.com` URL.

Required production values include:

```text
APP_ENV=production
DEBUG=false
CORS_ORIGINS=["https://YOUR-SERVICE.onrender.com"]
ALLOWED_HOSTS=["YOUR-SERVICE.onrender.com"]
DATABASE_URL=<Render internal PostgreSQL URL>
CLERK_PUBLISHABLE_KEY=<production Clerk publishable key>
CLERK_FRONTEND_API_URL=<Clerk frontend API URL>
CLERK_ISSUER=<same Clerk issuer URL>
CLERK_JWKS_URL=<Clerk frontend API URL>/.well-known/jwks.json
```

Render provides the service port through `PORT`. PostgreSQL traffic should use Render’s internal database URL. The free web service can sleep and free database/storage limits are unsuitable for a reliable production system; use paid resources and persistent storage for a public service.

## Troubleshooting

- `localhost:8000` refuses the connection: start the API with Docker Compose or Uvicorn.
- PostgreSQL is waiting or unavailable: check `docker compose ps`, then `docker compose logs db`.
- Clerk authentication fails: verify the issuer, JWKS URL, allowed origins, and that the token’s organization claim contains a bank.
- A production user receives “not assigned to a bank organization”: add the user to a Clerk organization or set `public_metadata.bank_id`.
- Flower reports that Ray is unavailable: use Python 3.12 and the deployment-engine commands above.
- Render shows a loading page: open the service logs and confirm the web process binds to Render’s `PORT`; free instances may take over a minute to wake.

## Public deployment and research limits

The dashboard is a research demo. Do not expose raw bank data, model artifacts, or transaction identifiers without an approved security and privacy review. Secure aggregation and differential privacy reduce exposure but do not replace TLS, access control, audit logging, threat modeling, key management, or institution-level agreements.

