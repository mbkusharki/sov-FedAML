import numpy as np


def dirichlet_partition(labels, num_banks=5, alpha=0.5, min_size=10, rng=None):
    """
    Standard Dirichlet distribution partitioning (Dir(alpha)) for Non-IID federated splits.
    
    Draws class proportion vectors p_k ~ Dir(alpha * 1_K) for each class k in {0, 1}
    without artificial heuristic zero-out distortion.
    
    Args:
        labels: 1D numpy array of sample labels (0 = licit, 1 = illicit)
        num_banks: Number of participating financial silos (default: 5)
        alpha: Dirichlet concentration parameter.
               - alpha -> inf: uniform IID distribution
               - alpha = 0.5: realistic cross-border Non-IID institutional skew
               - alpha < 0.1: severe statistical heterogeneity
        min_size: Minimum number of samples required per bank silo
        rng: np.random.RandomState instance
        
    Returns:
        bank_indices: dict mapping bank_id -> list of sample indices
    """
    if rng is None:
        rng = np.random.RandomState(42)

    num_classes = len(np.unique(labels))
    total_samples = len(labels)
    bank_indices = {i: [] for i in range(num_banks)}

    # Ensure valid split with retries if a silo ends up with fewer than min_size
    for _ in range(50):
        bank_indices = {i: [] for i in range(num_banks)}
        for k in range(num_classes):
            idx_k = np.where(labels == k)[0]
            rng.shuffle(idx_k)
            
            # Standard Dirichlet draw across the K silos
            proportions = rng.dirichlet(np.repeat(alpha, num_banks))
            
            # Compute split boundaries
            cuts = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            splits = np.split(idx_k, cuts)
            for i, split in enumerate(splits):
                bank_indices[i].extend(split.tolist())
                
        # Validate that every bank has at least min_size total samples
        if all(len(bank_indices[i]) >= min_size for i in range(num_banks)):
            break

    return bank_indices


def generate_synthetic_aml_features(num_nodes=5000, illicit_ratio=0.025, rng=None):
    """
    Generates realistic structured AML/CFT transaction embedding features (50 dimensions)
    modeling actual financial crime typologies rather than naive linearly shifted Gaussians.
    
    Feature Layout:
      - 00-09: Graph Topology & Flow (in/out degree, fan-in/fan-out, circular flow score)
      - 10-19: Velocity & Temporal Dynamics (burst velocity, inter-arrival variance, night flow)
      - 20-29: Amount & Structuring Patterns (log-amount, threshold proximity ~$9900, Benford divergence)
      - 30-39: Cross-Border & Corridor Risk (cross-border ratio, high-risk corridor, shell index)
      - 40-49: Behavioral & Entity History (account age, KYC tier, baseline velocity jump)
    """
    if rng is None:
        rng = np.random.RandomState(42)

    features = np.zeros((num_nodes, 50), dtype=np.float32)
    labels = np.zeros(num_nodes, dtype=np.int64)

    # Base background financial transaction distributions
    # 0-9: Graph topology (power-law / log-normal degree distributions)
    features[:, 0:5] = rng.lognormal(mean=1.0, sigma=0.8, size=(num_nodes, 5))
    features[:, 5:10] = rng.normal(loc=0.0, scale=1.0, size=(num_nodes, 5))

    # 10-19: Velocity & time dynamics (exponential / gamma intervals)
    features[:, 10:15] = rng.gamma(shape=2.0, scale=1.5, size=(num_nodes, 5))
    features[:, 15:20] = rng.normal(loc=0.0, scale=1.0, size=(num_nodes, 5))

    # 20-29: Transaction amounts & structuring indicators
    features[:, 20:25] = rng.lognormal(mean=4.5, sigma=1.2, size=(num_nodes, 5))  # Log amounts
    features[:, 25:30] = rng.uniform(0.0, 1.0, size=(num_nodes, 5))  # Structuring proximity

    # 30-39: Cross-border & counterparty risk
    features[:, 30:35] = rng.beta(a=0.5, b=5.0, size=(num_nodes, 5))  # Cross-border risk scores
    features[:, 35:40] = rng.normal(loc=0.0, scale=1.0, size=(num_nodes, 5))

    # 40-49: Entity profiles & behavioral deviations
    features[:, 40:45] = rng.normal(loc=0.0, scale=1.0, size=(num_nodes, 5))
    features[:, 45:50] = rng.exponential(scale=1.0, size=(num_nodes, 5))

    # Inject structured illicit AML/CFT signals with complex non-linear interactions
    num_illicit = int(num_nodes * illicit_ratio)
    illicit_indices = rng.choice(num_nodes, size=num_illicit, replace=False)
    labels[illicit_indices] = 1

    # Typology A: Smurfing & Fan-in dispersion (high in-degree, low amounts just below $10,000 threshold)
    features[illicit_indices, 0:3] *= rng.uniform(2.5, 4.5, size=(num_illicit, 3))  # Fan-in surge
    features[illicit_indices, 25:28] = rng.uniform(0.85, 0.99, size=(num_illicit, 3))  # High threshold proximity

    # Typology B: Rapid Layering & Pass-through velocity (short dwell time, high cross-border corridor risk)
    features[illicit_indices, 10:13] *= rng.uniform(3.0, 5.5, size=(num_illicit, 3))  # High burst velocity
    features[illicit_indices, 30:33] = rng.beta(a=4.0, b=1.0, size=(num_illicit, 3))  # Elevated corridor risk

    # Typology C: Mule network behavior (new account, sudden non-linear activity deviation)
    features[illicit_indices, 45:48] += np.sin(features[illicit_indices, 0:3]) * 2.0 + rng.uniform(1.5, 3.0, size=(num_illicit, 3))

    # Standardize features (zero mean, unit variance) based on empirical population
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True) + 1e-6
    features = (features - mean) / std

    return features.astype(np.float32), labels


def generate_5bank_dataset(
    num_nodes=5000,
    num_banks=5,
    seed=42,
    val_frac=0.2,
    test_frac=0.2,
    alpha=0.5,
    illicit_ratio=0.025
):
    """
    Generates a 5-bank cross-border AML federated simulation with:
      - 3-Way Stratified Split: Train (60%) / Validation (20%) / Test (20%)
      - Real Dirichlet Non-IID Partitioning on Train set: Dir(alpha)
      - Strict Leakage Isolation: Val & Test sets are carved out prior to federation.
      
    Returns:
        silo_data (dict): Bank training silos
        X_val, y_val: Global validation set (used strictly for threshold calibration)
        X_test, y_test: Global test set (used strictly for final evaluation)
    """
    rng = np.random.RandomState(seed)

    # 1. Generate structured financial crime dataset
    features, labels = generate_synthetic_aml_features(
        num_nodes=num_nodes,
        illicit_ratio=illicit_ratio,
        rng=rng
    )

    bank_names = [
        "Bank A (Tier-1 Global Commercial)",
        "Bank B (International Corporate)",
        "Bank C (Regional Retail Bank)",
        "Bank D (Cross-Border Remittance Hub)",
        "Bank E (Digital VASP / Crypto Gateway)",
    ]

    # 2. 3-Way Stratified Split (Train 60%, Validation 20%, Test 20%)
    train_idx_all, val_idx_all, test_idx_all = [], [], []
    for k in (0, 1):
        idx_k = np.where(labels == k)[0]
        rng.shuffle(idx_k)
        n_val = max(1, int(len(idx_k) * val_frac))
        n_test = max(1, int(len(idx_k) * test_frac))
        
        val_idx_all.extend(idx_k[:n_val])
        test_idx_all.extend(idx_k[n_val:n_val + n_test])
        train_idx_all.extend(idx_k[n_val + n_test:])

    train_idx = np.array(train_idx_all)
    val_idx = np.array(val_idx_all)
    test_idx = np.array(test_idx_all)

    X_train_full, y_train_full = features[train_idx], labels[train_idx]
    X_val, y_val = features[val_idx], labels[val_idx]
    X_test, y_test = features[test_idx], labels[test_idx]

    # 3. Standard Dirichlet Partitioning on the local training pool
    dirichlet_splits = dirichlet_partition(
        y_train_full,
        num_banks=num_banks,
        alpha=alpha,
        min_size=10,
        rng=rng
    )

    silo_data = {}
    for i in range(num_banks):
        local_sample_idx = np.array(dirichlet_splits[i])
        rng.shuffle(local_sample_idx)
        
        X_bank = X_train_full[local_sample_idx]
        y_bank = y_train_full[local_sample_idx]
        
        # Jurisdictional shift (corridor reporting variation)
        jurisdiction_noise = rng.normal(0, 0.04 * (i + 1), size=X_bank.shape).astype(np.float32)
        X_bank = X_bank + jurisdiction_noise

        num_illicit_local = int(y_bank.sum())
        num_nodes_local = len(y_bank)
        fraud_rate_local = float(y_bank.mean()) if num_nodes_local > 0 else 0.0

        silo_data[i] = {
            "name": bank_names[i] if i < len(bank_names) else f"Bank {chr(65 + i)}",
            "short_name": f"Bank {chr(65 + i)}",
            "X": X_bank,
            "y": y_bank,
            "num_nodes": num_nodes_local,
            "num_illicit": num_illicit_local,
            "fraud_rate": fraud_rate_local,
        }

    return silo_data, X_val, y_val, X_test, y_test
