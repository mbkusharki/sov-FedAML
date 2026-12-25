"""Run Elliptic FeGAN as separate Flower server/client processes.

This uses a public-dataset partition to demonstrate non-IID federated rounds.
The launcher starts local processes; it is not a multi-organization deployment.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from elliptic_dataset import SAFE_FEATURES, load_elliptic_data, temporal_split_masks
from elliptic_fegan import EllipticFeGAN


def privacy_epsilon(noise_multiplier: float, rounds: int, delta: float) -> float:
    """Conservative Gaussian RDP composition for client-level releases."""
    if noise_multiplier <= 0:
        return float("inf")
    orders = [1.1 + step * 0.1 for step in range(0, 90)] + list(range(10, 65))
    return float(min(
        rounds * order / (2.0 * noise_multiplier**2) + np.log(1.0 / delta) / (order - 1.0)
        for order in orders
    ))


def build_graph(data, context_indices, target_indices, scaled_features):
    context_indices = np.asarray(context_indices, dtype=np.int64)
    target_indices = np.asarray(target_indices, dtype=np.int64)
    remap = np.full(len(data.labels), -1, dtype=np.int64)
    remap[context_indices] = np.arange(len(context_indices))
    source = remap[data.edge_index[0]]
    destination = remap[data.edge_index[1]]
    keep = (source >= 0) & (destination >= 0)
    edges = np.stack((source[keep], destination[keep])) if keep.any() else np.empty((2, 0), dtype=np.int64)
    return (
        torch.tensor(scaled_features[context_indices], dtype=torch.float32),
        torch.tensor(data.labels[context_indices], dtype=torch.long),
        torch.tensor(edges, dtype=torch.long),
        torch.tensor(remap[target_indices], dtype=torch.long),
    )


def write_non_iid_silos(data_dir: Path, data, client_count: int, alpha: float, seed: int):
    """Dirichlet partition class-by-time buckets into distinct silo files."""
    rng = np.random.default_rng(seed)
    train_mask, _, _ = temporal_split_masks(data.time_steps)
    train_indices = np.flatnonzero(train_mask)
    mean = data.features[train_indices].mean(axis=0)
    scale = data.features[train_indices].std(axis=0)
    scale[scale < 1e-6] = 1.0
    normalized = np.clip((data.features - mean) / scale, -10.0, 10.0).astype(np.float32)

    assigned = [[] for _ in range(client_count)]
    # Separate allocations within each class and 4-step time bucket create
    # label skew, unequal local sizes, and measurable time-distribution shifts.
    bucket_ids = (data.time_steps - 1) // 4
    for label in (0, 1):
        for bucket in np.unique(bucket_ids[train_indices]):
            group = train_indices[(data.labels[train_indices] == label) & (bucket_ids[train_indices] == bucket)]
            if not len(group):
                continue
            rng.shuffle(group)
            proportions = rng.dirichlet(np.full(client_count, alpha))
            counts = rng.multinomial(len(group), proportions)
            cursor = 0
            for client_id, count in enumerate(counts):
                assigned[client_id].extend(group[cursor:cursor + count].tolist())
                cursor += count

    root = data_dir / "flower_silos"
    root.mkdir(parents=True, exist_ok=True)
    summary = []
    for client_id, global_indices in enumerate(assigned):
        indices = np.asarray(sorted(global_indices), dtype=np.int64)
        remap = np.full(len(data.labels), -1, dtype=np.int64)
        remap[indices] = np.arange(len(indices))
        source, destination = remap[data.edge_index[0]], remap[data.edge_index[1]]
        keep = (source >= 0) & (destination >= 0)
        edges = np.stack((source[keep], destination[keep])) if keep.any() else np.empty((2, 0), dtype=np.int64)
        client_dir = root / f"client_{client_id + 1:02d}"
        client_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            client_dir / "train.npz",
            x=normalized[indices],
            y=data.labels[indices].astype(np.int64),
            edge_index=edges.astype(np.int64),
        )
        positives = int(np.sum(data.labels[indices] == 1))
        summary.append({
            "client_id": client_id,
            "file": str((client_dir / "train.npz").relative_to(data_dir)),
            "train_nodes": int(len(indices)),
            "licit_nodes": int(np.sum(data.labels[indices] == 0)),
            "illicit_nodes": positives,
            "illicit_rate": float(positives / len(indices)) if len(indices) else 0.0,
            "mean_time_step": float(data.time_steps[indices].mean()) if len(indices) else 0.0,
            "local_edges": int(edges.shape[1]),
        })
    return root, summary


def state_to_arrays(model):
    return [value.detach().cpu().numpy() for value in model.state_dict().values()]


def apply_arrays(model, arrays):
    state = model.state_dict()
    model.load_state_dict({key: torch.as_tensor(value, dtype=state[key].dtype) for key, value in zip(state, arrays)})


class EllipticFlowerClient:
    """A single silo client; only model weights and a sample count are returned."""

    def __init__(self, silo_file: Path, client_id: int, epochs: int, lr: float, class_weight_power: float,
                 clip_norm: float, noise_multiplier: float):
        self.client_id = client_id
        self.epochs = epochs
        self.lr = lr
        self.class_weight_power = class_weight_power
        self.clip_norm = clip_norm
        self.noise_multiplier = noise_multiplier
        with np.load(silo_file) as local:
            self.x = torch.tensor(local["x"], dtype=torch.float32)
            self.y = torch.tensor(local["y"], dtype=torch.long)
            self.edge_index = torch.tensor(local["edge_index"], dtype=torch.long)
        self.model = EllipticFeGAN(input_dim=self.x.shape[1])

    def get_parameters(self, config):
        return state_to_arrays(self.model)

    def fit(self, parameters, config):
        apply_arrays(self.model, parameters)
        reference = {key: value.detach().clone() for key, value in self.model.state_dict().items()}
        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        counts = torch.bincount(self.y, minlength=2).float().clamp_min(1)
        weights = (len(self.y) / (2 * counts)).pow(self.class_weight_power)
        weights = weights / weights.mean()
        criterion = torch.nn.CrossEntropyLoss(weight=weights)
        for _ in range(self.epochs):
            optimizer.zero_grad(set_to_none=True)
            logits = self.model(self.x, self.edge_index)
            loss = criterion(logits, self.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()

        # Client-level DP: clip the complete model delta and add Gaussian noise
        # before it leaves this client process.
        with torch.no_grad():
            state = self.model.state_dict()
            deltas = {key: state[key] - reference[key] for key in state}
            delta_norm = torch.sqrt(sum(torch.sum(delta.float() ** 2) for delta in deltas.values()))
            scale = min(1.0, self.clip_norm / max(float(delta_norm), self.clip_norm))
            private_state = {}
            for key, value in state.items():
                delta = deltas[key] * scale
                if self.noise_multiplier > 0:
                    delta = delta + torch.randn_like(delta) * (self.noise_multiplier * self.clip_norm)
                private_state[key] = reference[key] + delta
            self.model.load_state_dict(private_state)
        # Equal client weighting avoids sending client dataset size to server.
        return state_to_arrays(self.model), 1, {"client_id": self.client_id}


def run_client(args):
    import flwr as fl

    silo_file = Path(args.data_dir) / "flower_silos" / f"client_{args.client_id + 1:02d}" / "train.npz"
    implementation = EllipticFlowerClient(
        silo_file,
        args.client_id,
        args.epochs,
        args.lr,
        args.class_weight_power,
        args.clip_norm,
        args.noise_multiplier,
    )

    class FlowerAdapter(fl.client.NumPyClient):
        def get_parameters(self, config):
            return implementation.get_parameters(config)

        def fit(self, parameters, config):
            return implementation.fit(parameters, config)

    fl.client.start_client(server_address=args.server_address, client=FlowerAdapter().to_client())


def run_server(args):
    import flwr as fl
    from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

    data = load_elliptic_data(args.data_dir)
    _, validation_mask, test_mask = temporal_split_masks(data.time_steps)
    train_mask, _, _ = temporal_split_masks(data.time_steps)
    train_indices = np.flatnonzero(train_mask)
    mean = data.features[train_indices].mean(axis=0)
    scale = data.features[train_indices].std(axis=0)
    scale[scale < 1e-6] = 1.0
    normalized = np.clip((data.features - mean) / scale, -10.0, 10.0)
    validation_graph = build_graph(data, np.flatnonzero(data.time_steps <= 39), np.flatnonzero(validation_mask), normalized)
    test_graph = build_graph(data, np.flatnonzero(data.time_steps <= 49), np.flatnonzero(test_mask), normalized)

    initial_model = EllipticFeGAN(input_dim=data.features.shape[1])
    best = {"pr_auc": -1.0, "arrays": state_to_arrays(initial_model), "round": 0}

    def aggregate_fit_metrics(results):
        return {"clients_contributed": len(results)}

    def evaluate_fn(server_round, parameters, config):
        model = EllipticFeGAN(input_dim=data.features.shape[1])
        # Flower 1.4x passes Parameters here; newer 1.x releases pass ndarrays.
        arrays = parameters if isinstance(parameters, (list, tuple)) else parameters_to_ndarrays(parameters)
        apply_arrays(model, arrays)
        model.eval()
        x, y, edge_index, target_indices = validation_graph
        with torch.no_grad():
            probs = torch.softmax(model(x, edge_index)[target_indices], dim=1)[:, 1].numpy()
        labels = y[target_indices].numpy()
        pr_auc = float(average_precision_score(labels, probs))
        if pr_auc > best["pr_auc"]:
            best.update(pr_auc=pr_auc, arrays=[np.array(value, copy=True) for value in arrays], round=server_round)
        return float(1.0 - pr_auc), {"pr_auc": pr_auc}

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=args.clients,
        min_available_clients=args.clients,
        min_evaluate_clients=0,
        initial_parameters=ndarrays_to_parameters(state_to_arrays(initial_model)),
        evaluate_fn=evaluate_fn,
        fit_metrics_aggregation_fn=aggregate_fit_metrics,
    )
    fl.server.start_server(
        server_address=args.server_address,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
    )

    best_model = EllipticFeGAN(input_dim=data.features.shape[1])
    apply_arrays(best_model, best["arrays"])
    x, y, edge_index, target_indices = test_graph
    best_model.eval()
    with torch.no_grad():
        probs = torch.softmax(best_model(x, edge_index)[target_indices], dim=1)[:, 1].numpy()
    labels = y[target_indices].numpy()
    threshold = max(
        np.linspace(0.02, 0.98, 97),
        key=lambda value: f1_score(labels, probs >= value, zero_division=0),
    )
    metrics = {
        "pr_auc": float(average_precision_score(labels, probs)),
        "recall": float(recall_score(labels, probs >= threshold, zero_division=0)),
        "precision": float(precision_score(labels, probs >= threshold, zero_division=0)),
        "f1": float(f1_score(labels, probs >= threshold, zero_division=0)),
        "threshold_from_validation": float(threshold),
    }
    output_dir = Path(args.data_dir) / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_model.state_dict(), output_dir / "elliptic_fegan_flower_model.pt")
    report = {
        "dataset": "Elliptic Bitcoin transaction graph",
        "framework": "Flower FedAvg with separate local client processes",
        "federated_status": "local_process_simulation_from_one_public_dataset",
        "client_count": args.clients,
        "rounds": args.rounds,
        "local_epochs": args.epochs,
        "dirichlet_alpha": args.dirichlet_alpha,
        "aggregation": "equal-client-weighted FedAvg; client sample counts are not sent",
        "client_level_differential_privacy": {
            "enabled": args.noise_multiplier > 0,
            "mechanism": "client update L2 clipping plus local Gaussian noise",
            "clip_norm": args.clip_norm,
            "noise_multiplier": args.noise_multiplier,
            "delta": args.dp_delta,
            "epsilon_upper_bound": privacy_epsilon(args.noise_multiplier, args.rounds, args.dp_delta),
            "accounting": "Gaussian RDP, all clients participate in every round, no subsampling amplification",
        },
        "secure_aggregation": False,
        "best_validation_pr_auc": best["pr_auc"],
        "best_round": best["round"],
        "final_test_metrics": metrics,
        "safe_feature_indices": list(SAFE_FEATURES),
        "excluded_future_leaking_features": ["f23-f94", "f131-f166"],
        "client_partitions": args.partition_summary,
    }
    with (output_dir / "elliptic_fegan_flower_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"Flower best round={best['round']} validation_pr_auc={best['pr_auc']:.4f}")
    print(f"Flower test metrics={json.dumps(metrics)}")


def wait_for_server(address: str, server_process, timeout_seconds: int = 90):
    host, port_text = address.rsplit(":", 1)
    host = "127.0.0.1" if host in ("0.0.0.0", "[::]") else host
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if server_process.poll() is not None:
            raise RuntimeError(f"Flower server exited early with code {server_process.returncode}")
        try:
            with socket.create_connection((host, int(port_text)), timeout=1):
                return
        except OSError:
            time.sleep(0.25)
    raise TimeoutError(f"Flower server did not open {address}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("launch", "server", "client"), default="launch")
    parser.add_argument("--data-dir", default="data/elliptic/elliptic_bitcoin_dataset")
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--client-id", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--noise-multiplier", type=float, default=1.0)
    parser.add_argument("--dp-delta", type=float, default=1e-5)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--server-address", default="127.0.0.1:8080")
    parser.add_argument("--partition-summary", default="[]")
    args = parser.parse_args()
    if (args.clients < 2 or args.rounds < 1 or args.epochs < 1 or args.dirichlet_alpha <= 0
            or args.clip_norm <= 0 or args.noise_multiplier < 0 or not 0 < args.dp_delta < 1):
        parser.error("clients must be >=2; rounds, epochs, alpha and clip norm must be positive; noise multiplier cannot be negative")

    if args.role == "client":
        run_client(args)
        return
    if args.role == "server":
        args.partition_summary = json.loads(args.partition_summary)
        run_server(args)
        return

    try:
        import flwr  # noqa: F401
    except ImportError as exc:
        parser.error("Flower is missing. Install it with: pip install -r requirements-fegan.txt")
    data_dir = Path(args.data_dir)
    data = load_elliptic_data(data_dir)
    silo_root, partition_summary = write_non_iid_silos(data_dir, data, args.clients, args.dirichlet_alpha, args.seed)
    print(f"Prepared {args.clients} non-IID local silos under {silo_root}")
    for item in partition_summary:
        print(f"client={item['client_id']} rows={item['train_nodes']} illicit_rate={item['illicit_rate']:.4f} mean_time={item['mean_time_step']:.2f} edges={item['local_edges']}")

    common = [
        "--data-dir", str(data_dir), "--clients", str(args.clients), "--rounds", str(args.rounds),
        "--epochs", str(args.epochs), "--lr", str(args.lr), "--class-weight-power", str(args.class_weight_power),
        "--clip-norm", str(args.clip_norm), "--noise-multiplier", str(args.noise_multiplier), "--dp-delta", str(args.dp_delta),
        "--dirichlet-alpha", str(args.dirichlet_alpha), "--seed", str(args.seed), "--server-address", args.server_address,
    ]
    server = subprocess.Popen([sys.executable, __file__, "--role", "server", *common,
                               "--partition-summary", json.dumps(partition_summary)])
    clients = []
    try:
        wait_for_server(args.server_address, server)
        for client_id in range(args.clients):
            clients.append(subprocess.Popen([sys.executable, __file__, "--role", "client", *common,
                                             "--client-id", str(client_id)]))
        client_codes = [process.wait() for process in clients]
        server_code = server.wait()
        if server_code or any(client_codes):
            raise RuntimeError(f"Flower processes failed: server={server_code}, clients={client_codes}")
    finally:
        for process in clients:
            if process.poll() is None:
                process.terminate()
        if server.poll() is None:
            server.terminate()


if __name__ == "__main__":
    main()
