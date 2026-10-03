# SOV-FEDAML: Sovereign Privacy-Preserving Federated Intelligence for Cross-Border AML/CFT

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.14-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16.0-4169e1.svg?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Opacus](https://img.shields.io/badge/Differential_Privacy-Opacus_DP--SGD-8A2BE2.svg)](https://opacus.ai/)
[![Docker](https://img.shields.io/badge/Docker-Compose_Ready-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**An enterprise-grade, peer-review-quality application and simulation platform for cross-border Anti-Money Laundering (AML) and Counter-Terrorist Financing (CFT) intelligence sharing across sovereign banking jurisdictions without raw data pooling.**

[Features](#-key-features) •
[Taxonomy](#-5-bank-sovereign-silo-taxonomy) •
[Architecture](#-system-architecture) •
[Quickstart](#-quickstart--deployment) •
[API Reference](#-rest-api-reference) •
[Mathematical Foundations](#-mathematical-foundations) •
[Dashboard UI](#-web-intelligence-dashboard)

</div>

---

## 🏛️ Executive Summary & Institutional Context

Modern transnational money laundering and terrorist financing operate across multiple jurisdictions to exploit information asymmetries. Financial criminals intentionally fragment illicit flows across international commercial banks, trade corridors, retail payment rails, and virtual asset service providers (VASPs).

However, centralized cross-border data pooling is legally prohibited under strict data sovereignty, banking secrecy, and data privacy regulations:
- **European Union**: General Data Protection Regulation (GDPR) Articles 44–50 (Third-country data transfer restrictions).
- **United States**: Bank Secrecy Act (BSA) & FinCEN Section 314(b) safe harbor constraints.
- **Switzerland**: Swiss Federal Act on Banks and Saving Banks (Banking Act, Art. 47 secrecy provisions).
- **Singapore**: Monetary Authority of Singapore (MAS) Notice 626 and Banking Act (Cap. 19).

**SOV-FEDAML** solves this dilemma by establishing a **Sovereign Federated Learning (FL)** framework paired with formal **Differential Privacy (DP)** and **PostgreSQL** persistence. Institutions collaboratively train high-capacity anomaly detection models by sharing privacy-calibrated mathematical weight updates while zero raw customer data or transaction records ever leave institutional custody.

---

## ✨ Key Features

- 🛡️ **Strict Data Sovereignty**: Local datasets remain 100% within the institution's private perimeter; only model weight updates ($\Delta W$) are communicated.
- 🔒 **Formal Differential Privacy (DP)**:
  - **Sample-Level DP-SGD** powered by **PyTorch Opacus** (per-sample gradient clipping & Rényi DP accounting).
  - **Client-Level Gaussian Mechanism** with analytical $(\epsilon, \delta)$-budget bounding.
- 📊 **Dirichlet Non-IID Heterogeneity $\text{Dir}(\alpha)$**: Models extreme institutional transaction topologies, volume discrepancies, and AML typology biases across 5 distinct banking archetypes.
- 📉 **Imbalance-Aware AML Evaluation**: Evaluates models on severe class imbalance ($2.5\%$ illicit base rate) using **PR-AUC (Average Precision)**, **ROC-AUC**, **$F_1$-Score**, **Precision**, **Recall**, and **False Negative Rate (FNR / Miss Rate)** against an isolated sovereign silo baseline.
- 🗄️ **Production PostgreSQL 16 Storage**: Full database schema persisting experiment configurations, communication rounds, bank silo distributions, and real-time transaction scoring compliance audits.
- 🚀 **Asynchronous FastAPI Backend**: Asynchronous job runner, REST API endpoints, automated background training, and OpenAPI Swagger documentation.
- 💻 **Interactive Web Intelligence Dashboard**: Modern single-page cyber-financial interface (Tailwind CSS, Chart.js, Lucide Icons) for live simulation control, real-time convergence monitoring, and AML transaction risk scoring.
- 🐳 **Docker & Docker Compose**: 1-command containerized microservices deployment with automated healthchecks and entrypoint schema initialization.

---

## 🏦 5-Bank Sovereign Silo Taxonomy

The framework simulates a realistic 5-institution cross-border financial network:

```
                                  ┌───────────────────────────────┐
                                  │    Federated Orchestrator     │
                                  │   (FedAvg Secure Aggregator)  │
                                  └──────────────┬────────────────┘
                                                 │ Model Updates (ΔW)
            ┌────────────────────┬───────────────┼───────────────┬────────────────────┐
            ▼                    ▼               ▼               ▼                    ▼
     ┌──────────────┐     ┌──────────────┐┌──────────────┐┌──────────────┐     ┌──────────────┐
     │    Bank A    │     │    Bank B    ││    Bank C    ││    Bank D    │     │    Bank E    │
     │ Tier-1 Global│     │International ││Regional Retail││Cross-Border  │     │Digital VASP /│
     │  Commercial  │     │  Corporate   ││    Bank      ││Remittance Hub│     │Crypto Gateway│
     └──────────────┘     └──────────────┘└──────────────┘└──────────────┘     └──────────────┘
```

| Silo | Institution Profile | Jurisdiction & Operational Scope | AML Typology & Feature Bias | Base Fraud Rate |
| :--- | :--- | :--- | :--- | :--- |
| **Bank A** | Tier-1 Global Commercial | Wholesale clearing, global liquidity (NY / London) | Structuring & layering dispersion (Channels 0–9) | $0.5\% - 1.0\%$ |
| **Bank B** | International Corporate | Trade finance, cross-border corporate wires | Invoice fraud, shell company multi-hop flow | $1.5\% - 2.5\%$ |
| **Bank C** | Regional Retail Bank | Domestic consumer retail, point-of-sale | Mule accounts, rapid cash pass-through | $0.8\% - 1.5\%$ |
| **Bank D** | Cross-Border Remittance Hub | High-velocity international remittances (SEA/LATAM) | Smurfing, threshold avoidance (Channels 10–19) | $3.0\% - 5.0\%$ |
| **Bank E** | Digital VASP / Crypto Gateway | High-frequency on/off-ramps, crypto exchange | Rapid multi-hop velocity, anomaly bursts | $5.0\% - 8.0\%$ |

---

## 📐 System Architecture

```
SOV-FEDAML Architecture
├── Presentation Layer
│   ├── Web Intelligence Dashboard (HTML5 / Tailwind CSS / Chart.js)
│   ├── Interactive OpenAPI / Swagger UI (/docs)
│   └── ReDoc Interactive Specification (/redoc)
│
├── Application & Service Layer (FastAPI)
│   ├── API Routes (Simulations, Banks, Inference, Health, Analytics)
│   ├── Federated Simulation Runner (Async worker, FedAvg, Opacus DP)
│   └── Real-time Transaction Inference Engine (50-dim AML embeddings)
│
├── Data & Persistence Layer (PostgreSQL 16)
│   ├── Table: simulations (Experiment parameters, status, final metrics)
│   ├── Table: simulation_rounds (Round-by-round F1, PR-AUC, FNR, Epsilon)
│   ├── Table: bank_silos (Institution volumes, fraud rates, non-IID splits)
│   └── Table: transaction_audits (Compliance scoring logs & typology breakdown)
│
└── Execution Runtime
    ├── Local Multi-worker Uvicorn Daemon
    └── Multi-container Docker Compose Stack
```

---

## 🗄️ Database Schema Design

The PostgreSQL database maintains four relational tables with cascading integrity, indexing, and UTC timestamp tracking:

```mermaid
erDiagram
    SIMULATIONS ||--o{ SIMULATION_ROUNDS : contains
    SIMULATIONS ||--o{ BANK_SILOS : partitions
    SIMULATIONS ||--o{ TRANSACTION_AUDITS : evaluates

    SIMULATIONS {
        string id PK
        string name
        enum status
        json seeds
        float alpha
        int rounds
        int epochs
        float lr
        string dp_mode
        float noise_multiplier
        float max_grad_norm
        json final_metrics
        json aggregated_history
        string plot_path
        timestamp created_at
        timestamp completed_at
    }

    SIMULATION_ROUNDS {
        string id PK
        string simulation_id FK
        int round_number
        int seed
        float f1
        float precision
        float recall
        float fnr
        float pr_auc
        float roc_auc
        float epsilon
        timestamp created_at
    }

    BANK_SILOS {
        string id PK
        string simulation_id FK
        int bank_index
        string short_name
        string name
        string institution_type
        int num_nodes
        int num_illicit
        float fraud_rate
    }

    TRANSACTION_AUDITS {
        string id PK
        string simulation_id FK
        string transaction_ref
        float amount
        string channel
        string jurisdiction
        json features
        float risk_score
        boolean is_flagged
        float confidence
        json typology_indicators
        string alert_reason
        timestamp timestamp
    }
```

---

## 🚀 Quickstart & Deployment

### Option A: Docker Compose (1-Command Containerized Deployment)

#### 1. Start the Stack
```bash
# Using 1-click startup scripts
.\run_docker.ps1          # Windows PowerShell
./run_docker.sh           # Linux / macOS

# Or standard Docker Compose
docker compose up -d --build
```

#### 2. Access Web Dashboard & API
- **Web Intelligence Dashboard**: [http://localhost:8000/](http://localhost:8000/)
- **Interactive Swagger OpenAPI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc API Documentation**: [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **PostgreSQL Database**: `localhost:5432` (`User: sov_user`, `Password: sov_secure_password_2026`, `Database: sov_fedaml_db`)

#### 3. Container Management
```bash
# View live application and database logs
docker compose logs -f

# Inspect container health
docker compose ps

# Gracefully shut down the stack
docker compose down
```

---

### Option B: Local Python Development Setup

#### 1. Environment & Dependencies
```bash
# Create and activate virtual environment
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

#### 2. Configure Environment Variables
Create a `.env` file (copied from `.env.example`):
```env
APP_ENV=development
APP_HOST=0.0.0.0
APP_PORT=8000
DEBUG=true

POSTGRES_USER=sov_user
POSTGRES_PASSWORD=sov_secure_password_2026
POSTGRES_DB=sov_fedaml_db
POSTGRES_HOST=localhost
POSTGRES_PORT=5432

DATABASE_URL=postgresql+asyncpg://sov_user:sov_secure_password_2026@localhost:5432/sov_fedaml_db
SYNC_DATABASE_URL=postgresql+psycopg2://sov_user:sov_secure_password_2026@localhost:5432/sov_fedaml_db
```

#### 3. Start PostgreSQL Database
```bash
docker compose up -d db
```

#### 4. Launch Application Server
```bash
python server.py
# Server will start on http://localhost:8000/
```

---

## 💻 Standalone CLI Simulation Benchmark

Run headless experiments directly from the terminal with multi-seed statistical aggregation:

### 1. Multi-Seed Benchmark (5 Seeds, Dirichlet $\alpha=0.5$, Client DP)
```bash
python main.py --seeds 42 101 2024 777 999 --rounds 20 --alpha 0.5 --dp_mode client_dp
```

### 2. Opacus DP-SGD Benchmark (Per-Sample Differential Privacy)
```bash
python main.py --seeds 42 101 2024 --rounds 15 --alpha 0.5 --dp_mode opacus --noise_multiplier 0.5 --max_grad_norm 1.0
```

### 3. Non-Private Baseline Simulation (Single Seed)
```bash
python main.py --seeds 42 --rounds 20 --alpha 0.5 --dp_mode none
```

### 4. CLI Arguments Reference
| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--seeds` | `list[int]` | `[42, 101, 2024, 777, 999]` | Random seeds for statistical mean $\pm$ std evaluation |
| `--alpha` | `float` | `0.5` | Dirichlet concentration $\text{Dir}(\alpha)$ ($\alpha \to 0$: extreme non-IID, $\alpha \to \infty$: IID) |
| `--rounds` | `int` | `20` | Number of federated communication rounds |
| `--epochs` | `int` | `2` | Local training epochs per client per round |
| `--lr` | `float` | `0.005` | Local optimizer learning rate |
| `--dp_mode` | `str` | `opacus` | DP mechanism: `opacus` (DP-SGD), `client_dp`, or `none` |
| `--noise_multiplier` | `float` | `0.5` | Gaussian noise scale $\sigma$ |
| `--max_grad_norm` | `float` | `1.0` | Gradient / weight delta $L_2$ clipping bound $C$ |
| `--target_delta` | `float` | `1e-5` | Differential privacy target failure probability $\delta$ |
| `--output_fig` | `str` | `experiment_results.png` | Output path for 4-panel publication figure |
| `--output_json` | `str` | `results.json` | Output path for structured benchmark JSON |

---

## ⚡ REST API Reference

The FastAPI backend exposes a comprehensive RESTful API:

### Core Endpoints

| Method | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | System diagnostics (PostgreSQL, PyTorch, Opacus DP availability) |
| `GET` | `/api/v1/stats` | Aggregated experiment and audit counts across PostgreSQL |
| `GET` | `/api/v1/banks/taxonomy` | Detailed taxonomy & risk profile for the 5 sovereign silos |
| `POST` | `/api/v1/simulations` | Trigger new federated learning simulation (Background task) |
| `GET` | `/api/v1/simulations` | List historical simulation benchmarks from database |
| `GET` | `/api/v1/simulations/{id}` | Retrieve simulation details, round trajectory, and bank metrics |
| `DELETE`| `/api/v1/simulations/{id}` | Delete simulation record and associated disk artifacts |
| `GET` | `/api/v1/simulations/{id}/plot`| Download 300 DPI 4-panel convergence figure |
| `GET` | `/api/v1/simulations/{id}/json`| Export complete results JSON |
| `POST` | `/api/v1/inference/score` | Evaluate real-time transaction AML risk & log audit record |
| `GET` | `/api/v1/inference/history` | List recent scored transactions from PostgreSQL audit table |

### Sample API Requests

#### 1. Trigger New Federated Simulation
```bash
curl -X POST "http://localhost:8000/api/v1/simulations" \
     -H "Content-Type: application/json" \
     -d '{
       "name": "Cross-Border AML Benchmark",
       "seeds": [42, 101, 2024],
       "rounds": 15,
       "alpha": 0.5,
       "dp_mode": "opacus",
       "noise_multiplier": 0.5,
       "max_grad_norm": 1.0
     }'
```

#### 2. Evaluate Real-Time Transaction AML Risk
```bash
curl -X POST "http://localhost:8000/api/v1/inference/score" \
     -H "Content-Type: application/json" \
     -d '{
       "amount": 84000.0,
       "channel": "SWIFT/WIRE",
       "jurisdiction": "Cross-Border",
       "typology_preset": "layering"
     }'
```

**Response Example:**
```json
{
  "id": "346f7ea0-3090-481e-85ea-9ec7fc836be6",
  "transaction_ref": "TX-A4C89F12",
  "amount": 84000.0,
  "channel": "SWIFT/WIRE",
  "jurisdiction": "Cross-Border",
  "risk_score": 0.9421,
  "is_flagged": true,
  "confidence": 0.9421,
  "alert_reason": "High Layering / Structuring Dispersion Pattern | High-Value Cross-Border Wire Threshold",
  "typology_indicators": {
    "layering_structuring_index": 3.864,
    "smurfing_velocity_index": 0.009,
    "embedding_anomaly_magnitude": 1.024
  },
  "timestamp": "2026-10-03T18:46:13.573642Z",
  "evaluated_by": "SovereignAMLClassifier (Latest Global FedAvg)"
}
```

---

## 🔬 Mathematical Foundations

### 1. Federated Averaging (FedAvg)
Let $K$ be the number of participating bank silos, $N_k$ be the local transaction sample size at Bank $k$, and $N = \sum_{k=1}^K N_k$ be the total cross-border dataset volume. In each communication round $t$:

$$\theta_{t+1} = \sum_{k=1}^K \frac{N_k}{N} \theta_t^{(k)}$$

where $\theta_t^{(k)}$ represents the private local model parameters updated at Bank $k$.

### 2. Client-Level Gaussian Mechanism & $L_2$ Delta Clipping
To prevent model inversion or membership inference attacks on the aggregated update $\Delta_k = \theta_t^{(k)} - \theta_t$, the orchestrator applies norm bounding and calibrated Gaussian noise:

$$\Delta_k^{\text{clipped}} = \frac{\Delta_k}{\max\left(1, \frac{\|\Delta_k\|_2}{C}\right)}$$

$$\widetilde{\Delta}_k = \Delta_k^{\text{clipped}} + \mathcal{N}\left(0, \sigma^2 C^2 \mathbf{I}\right)$$

where $C$ is the $L_2$ clipping threshold and $\sigma$ is the noise multiplier.

### 3. Rényi Differential Privacy (RDP) Accounting
For order $\alpha > 1$, the Rényi divergence of the Gaussian mechanism after $T$ federated rounds satisfies:

$$\epsilon_{\text{RDP}}(\alpha) = T \cdot \frac{\alpha}{2\sigma^2}$$

Converted to standard $(\epsilon, \delta)$-Differential Privacy via:

$$\epsilon(\delta) = \min_{\alpha > 1} \left( \epsilon_{\text{RDP}}(\alpha) + \frac{\ln(1/\delta)}{\alpha - 1} \right)$$

### 4. Dirichlet Non-IID Partitioning $\text{Dir}(\alpha)$
For class $c \in \{0, 1\}$, class proportions across the $K=5$ banking silos are drawn from a Dirichlet distribution:

$$\mathbf{p}_c \sim \text{Dir}(\alpha \cdot \mathbf{1}_K) = \frac{1}{\text{B}(\alpha \mathbf{1}_K)} \prod_{k=1}^K p_{c,k}^{\alpha - 1}$$

- $\alpha \to \infty$: Uniform IID distribution across banks.
- $\alpha = 0.5$: Realistic cross-border institutional heterogeneity.
- $\alpha < 0.1$: Severe topological and typology skew.

---

## 📊 Publication Visualizations

The simulation generates a publication-quality 300 DPI 4-panel figure (`experiment_results.png`):

```
┌──────────────────────────────────────┬──────────────────────────────────────┐
│ Panel A: Detection Convergence       │ Panel B: False Negative Rate (FNR)   │
│ - SOV-FEDAML F1 (Mean ± Std)         │ - FNR (Miss Rate) Trajectory         │
│ - PR-AUC (Average Precision)         │ - Dramatic reduction in missed AML   │
│ - Isolated Silo Baseline Comparison  │   flows from ~65% down to <5%        │
├──────────────────────────────────────┼──────────────────────────────────────┤
│ Panel C: Operational Trajectory      │ Panel D: Dirichlet Heterogeneity     │
│ - Precision vs Recall Curves         │ - Silo Volume Breakdown (A through E)│
│ - Harmonic F1 Optimization           │ - Skewed Illicit Class Distributions │
└──────────────────────────────────────┴──────────────────────────────────────┘
```

---

## 🧪 Automated Testing

The codebase includes an automated test suite verifying API routes, database models, inference scoring, and mathematical DP routines:

```bash
# Run test suite
pytest -v
```

**Test Coverage:**
- `test_health_endpoint`: Verifies API and PostgreSQL connection.
- `test_bank_taxonomy_endpoint`: Confirms 5-bank taxonomy structure.
- `test_inference_scoring_and_audit`: Tests AML inference engine and PostgreSQL audit insertion.
- `test_stats_endpoint`: Verifies aggregate metric calculation.
- `test_direct_inference_engine`: Validates typology feature synthesis and classification bounds.
- `test_model_and_dp_noise`: Verifies LayerNorm model architecture and Gaussian clipping mechanism.
- `test_dataset_generation`: Tests Dirichlet non-IID partitioning and zero-leakage splits.

---

## 📁 Repository Structure

```
sov_fedaml/
├── app/                           # FastAPI Application Package
│   ├── api/
│   │   └── routes.py              # REST API Endpoints
│   ├── core/
│   │   └── config.py              # Pydantic Settings
│   ├── db/
│   │   ├── session.py             # Async SQLAlchemy Engine
│   │   ├── models.py              # PostgreSQL ORM Tables
│   │   └── init_db.py             # Database Schema Initializer
│   ├── schemas/
│   │   ├── simulation.py          # Simulation Pydantic v2 Schemas
│   │   └── transaction.py         # AML Inference & Audit Schemas
│   ├── services/
│   │   ├── federated_runner.py    # Federated Learning Background Runner
│   │   └── inference_engine.py    # Real-Time AML Scoring Engine
│   ├── static/                    # Dashboard Static Files (CSS, JS)
│   ├── templates/                 # Jinja2 Dashboard HTML Template
│   └── main.py                    # FastAPI Application Entrypoint
├── docker/
│   ├── init.sql                   # Database Setup SQL
│   └── docker-entrypoint.sh       # Container Entrypoint Script
├── tests/
│   └── test_app.py                # Automated Test Suite
├── Dockerfile                     # Multi-stage Container Dockerfile
├── docker-compose.yml             # Docker Compose Configuration
├── dataset.py                     # Dirichlet Non-IID Partitioning
├── models.py                      # DP-Compliant Neural Network & DP Mechanisms
├── federated.py                   # Bank Client & Federated Orchestrator
├── evaluate.py                    # AML Metrics & 4-Panel Plotting
├── main.py                        # Standalone CLI Runner
├── server.py                      # Python Server Entrypoint
├── run_docker.ps1                 # PowerShell 1-Click Startup Script
├── run_docker.sh                  # Bash 1-Click Startup Script
├── requirements.txt               # Dependencies
├── .env.example                   # Environment Template
└── README.md                      # Documentation
```

---

## 📄 License & Compliance

This project is licensed under the **MIT License**.

> **Disclaimer**: This framework is designed for simulation, academic research, and institutional compliance technology benchmarking in Anti-Money Laundering and Counter-Terrorist Financing. No live customer or proprietary banking credentials are stored.
