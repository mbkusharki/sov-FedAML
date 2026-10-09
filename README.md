# SOV-FEDAML: Federated Learning Benchmark for Non-IID Cross-Institutional AML/CFT Simulation

An open-source research benchmark and simulation scaffold for investigating **Federated Learning (FL)** and **Differential Privacy (DP)** under extreme class imbalance and Non-IID institutional data heterogeneity in financial crime detection.

---

## 📌 Scope & Academic Disclaimer

> [!IMPORTANT]
> **Research Simulation vs. Enterprise Platform**:
> This repository provides an **in-memory algorithmic simulation scaffold** (Python / PyTorch) to evaluate federated convergence, Dirichlet partitioning, and differential privacy accounting. It is **not** a production-deployed cross-border banking system. Raw models and orchestrators execute within a single runtime environment; real-world cross-border enterprise deployments require network communication, hardware-enforced TEEs, or Secure Multi-Party Computation (SMPC) / Secure Aggregation (SecAgg) protocols to protect model weight updates from inference attacks.

---

## 🔬 Core Components & Mathematical Design

1. **Structured AML Feature Simulation & Topology**:
   - Generates 50-dimensional financial transaction features spanning:
     - **Graph Topology & Flow (Dims 0–9)**: In/out degree, fan-in/fan-out ratios, circular flow scores.
     - **Velocity & Temporal Dynamics (Dims 10–19)**: Burst coefficients, transaction frequency, inter-arrival variance.
     - **Structuring & Amounts (Dims 20–29)**: Log-amounts, threshold proximity score ($\approx \$9,900$), Benford divergence.
     - **Corridor & Entity Risk (Dims 30–39)**: Cross-border ratios, high-risk corridor flags, shell company indicators.
     - **Behavioral Profiles (Dims 40–49)**: Account age, baseline deviation, mule network scores.
   - Non-linear illicit signals inject coordinated smurfing, layering, and mule pass-through patterns ($\pi_1 \approx 2.5\%$).

2. **Standard Non-IID Dirichlet Partitioning ($\text{Dir}(\alpha)$)**:
   - Partitions local training data across $K=5$ banking silos by sampling class proportions $\mathbf{p}_c \sim \text{Dir}(\alpha \cdot \mathbf{1}_K)$ for each class $c \in \{0, 1\}$.
   - Avoids artificial zero-out distortion, capturing natural institutional skew (Tier-1 wholesale vs. regional retail vs. remittance hubs vs. digital VASPs).

3. **Leakage-Free 3-Way Stratified Protocol**:
   - $\mathcal{D}_{\text{train}}$ ($60\%$), $\mathcal{D}_{\text{val}}$ ($20\%$), and $\mathcal{D}_{\text{test}}$ ($20\%$) are partitioned *before* federated distribution.
   - **Validation Set**: Used strictly for calibrating optimal operational decision thresholds $\tau^*$.
   - **Test Set**: Evaluated out-of-sample without threshold snooping.

4. **Formal Composed Differential Privacy Accounting**:
   - **Sample-Level DP-SGD (Opacus)**: Per-sample gradient clipping $C$ and calibrated noise $\sigma$ with Rényi Differential Privacy (RDP) accounting.
   - **Client-Level Gaussian Mechanism**: Update delta clipping $||\Delta \mathbf{W}_k||_2 \le C$ with composed RDP budget tracking across communication rounds $R$.
   - Transparent $(\epsilon, \delta)$-DP reporting without silent non-private fallbacks.

5. **Fair, Unconfounded Baseline Comparisons**:
   - Isolated institutional baselines train locally with identical learning rates, batch sizes, loss functions, and matched local optimization budgets.

---

## 📁 Repository Structure

- [`dataset.py`](file:///c:/Users/kusha/projects/sov_fedaml/dataset.py): Dirichlet partitioning $\text{Dir}(\alpha)$, structured AML topology generation, 3-way train/val/test splits.
- [`models.py`](file:///c:/Users/kusha/projects/sov_fedaml/models.py): DP-compliant `SovereignAMLClassifier` (LayerNorm, zero batch leakage), delta clipping, and Subsampled Gaussian RDP accountant.
- [`federated.py`](file:///c:/Users/kusha/projects/sov_fedaml/federated.py): `BankClient` with composed RDP tracking and `FederatedOrchestrator` (FedAvg / Trimmed Mean / Median).
- [`evaluate.py`](file:///c:/Users/kusha/projects/sov_fedaml/evaluate.py): Imbalance-aware metrics (PR-AUC, ROC-AUC, F1, FNR, Brier score), validation threshold tuning, 4-panel plotting.
- [`main.py`](file:///c:/Users/kusha/projects/sov_fedaml/main.py): CLI interface and multi-seed statistical benchmark runner.
- [`requirements.txt`](file:///c:/Users/kusha/projects/sov_fedaml/requirements.txt): Pinned dependencies (`torch`, `opacus`, `scikit-learn`, `matplotlib`, `numpy`, `scipy`).

---

## 🚀 Quickstart & Usage

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Multi-Seed Benchmark (Default: 5 seeds, $\alpha=0.5$, Client DP)
```bash
python main.py --seeds 42 101 2024 777 999 --rounds 20 --alpha 0.5 --dp_mode client_dp
```

### 3. Opacus DP-SGD Benchmark (Sample-Level Differential Privacy)
```bash
python main.py --seeds 42 101 2024 --rounds 15 --alpha 0.5 --dp_mode opacus --noise_multiplier 0.5 --max_grad_norm 1.0
```

### 4. Non-Private Baseline Simulation
```bash
python main.py --seeds 42 --rounds 20 --alpha 0.5 --dp_mode none
```

---

## 📊 Evaluation Outputs

The benchmark automatically generates:
1. **`experiment_results.png`**: Publication-quality 4-panel figure with shaded standard deviation error bands:
   - **Panel A**: Cross-Bank Detection Convergence (ROC-AUC / PR-AUC / F1 vs. Isolated Baselines).
   - **Panel B**: False Negative Rate (FNR / Miss Rate) Reduction.
   - **Panel C**: Precision vs. Recall Operational Trajectory.
   - **Panel D**: Dirichlet Non-IID Silo Heterogeneity across Bank Silos A–E.
2. **`results.json`**: Full round-by-round trajectory, isolated silo baselines, per-seed metrics, and aggregated mean $\pm$ std summary.
