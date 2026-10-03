import numpy as np


def dirichlet_partition(labels, num_banks=5, alpha=0.5, rng=None):
    """
    Performs real Dirichlet distribution partitioning (Dir(alpha)) for Non-IID federated splits.
    
    Args:
        labels: 1D numpy array of sample labels (0 = licit, 1 = illicit)
        num_banks: number of participating financial silos (default: 5)
        alpha: Dirichlet concentration parameter.
               - alpha -> inf: uniform IID distribution
               - alpha ~ 0.5: realistic cross-border Non-IID institutional skew
               - alpha < 0.1: extreme statistical heterogeneity
        rng: np.random.RandomState instance
        
    Returns:
        bank_indices: dict mapping bank_id -> list of sample indices
    """
    if rng is None:
        rng = np.random.RandomState(42)

    num_classes = len(np.unique(labels))
    bank_indices = {i: [] for i in range(num_banks)}

    for k in range(num_classes):
        idx_k = np.where(labels == k)[0]
        rng.shuffle(idx_k)
        
        # Sample class proportions from Dirichlet distribution
        proportions = rng.dirichlet(np.repeat(alpha, num_banks))
        
        # Ensure every bank receives at least a minimal allocation if possible
        proportions = np.array([p * (len(idx_j) < len(labels) / num_banks) for p, idx_j in zip(proportions, bank_indices.values())])
        if proportions.sum() == 0:
            proportions = rng.dirichlet(np.repeat(alpha, num_banks))
        proportions = proportions / proportions.sum()
        
        # Compute split points
        cuts = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
        splits = np.split(idx_k, cuts)
        for i, split in enumerate(splits):
            bank_indices[i].extend(split.tolist())

    return bank_indices


def generate_5bank_dataset(
    num_nodes=5000,
    num_banks=5,
    seed=42,
    test_frac=0.2,
    alpha=0.5,
    illicit_ratio=0.025,
    feature_dim=50
):
    """
    Simulates a 5-bank sovereign cross-border financial transaction network
    with real Dirichlet Non-IID heterogeneity and institution-specific profiles:
      - Bank A: Tier-1 Global Commercial (high volume, wholesale/clearing flow)
      - Bank B: International Corporate Bank (corporate wire, trade finance)
      - Bank C: Regional Retail Bank (domestic consumer payments)
      - Bank D: Cross-Border Remittance Hub (high cross-border velocity, elevated risk)
      - Bank E: Digital VASP / Crypto Gateway (high anomaly rate, emerging typologies)

    A stratified global hold-out test set is carved out BEFORE partitioning,
    ensuring zero data leakage into any bank's local training partition.

    Returns:
        silo_data (dict): Per-bank partitioned training sets and metadata
        X_test (np.ndarray): Stratified hold-out feature matrix
        y_test (np.ndarray): Stratified hold-out label array
    """
    rng = np.random.RandomState(seed)

    # 1. Generate base financial transaction embedding features (50-dim)
    features = rng.randn(num_nodes, feature_dim).astype(np.float32)

    # 2. Inject illicit AML/CFT topology and structuring signal
    num_illicit = int(num_nodes * illicit_ratio)
    labels = np.zeros(num_nodes, dtype=np.int64)
    illicit_indices = rng.choice(num_nodes, size=num_illicit, replace=False)
    labels[illicit_indices] = 1

    # Typology 1: Layering / Structuring feature shift (channels 0-9)
    features[illicit_indices, :10] += rng.uniform(1.8, 3.8, size=(num_illicit, 10))
    # Typology 2: Rapid velocity / Smurfing dispersion shift (channels 10-19)
    features[illicit_indices, 10:20] += rng.uniform(2.0, 4.2, size=(num_illicit, 10))

    bank_names = [
        "Bank A (Tier-1 Global Commercial)",
        "Bank B (International Corporate)",
        "Bank C (Regional Retail Bank)",
        "Bank D (Cross-Border Remittance Hub)",
        "Bank E (Digital VASP / Crypto Gateway)",
    ]

    # 3. Stratified global hold-out test set (carved out before partitioning)
    train_idx_all, test_idx_all = [], []
    for k in (0, 1):
        idx_k = np.where(labels == k)[0]
        rng.shuffle(idx_k)
        n_test = max(1, int(len(idx_k) * test_frac))
        test_idx_all.extend(idx_k[:n_test])
        train_idx_all.extend(idx_k[n_test:])

    test_idx = np.array(test_idx_all)
    train_idx = np.array(train_idx_all)

    X_train_full = features[train_idx]
    y_train_full = labels[train_idx]
    X_test, y_test = features[test_idx], labels[test_idx]

    # 4. Dirichlet non-IID partitioning across the 5 sovereign silos
    dirichlet_splits = dirichlet_partition(
        y_train_full,
        num_banks=num_banks,
        alpha=alpha,
        rng=rng
    )

    silo_data = {}
    for i in range(num_banks):
        local_sample_idx = np.array(dirichlet_splits[i])
        rng.shuffle(local_sample_idx)
        
        # Extract features and labels for this bank silo
        X_bank = X_train_full[local_sample_idx]
        y_bank = y_train_full[local_sample_idx]
        
        # Inject subtle jurisdictional feature shift (cross-border regulatory variance)
        jurisdiction_noise = rng.normal(0, 0.05 * (i + 1), size=X_bank.shape).astype(np.float32)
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

    return silo_data, X_test, y_test
