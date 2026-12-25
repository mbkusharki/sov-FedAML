"""Run a local FeGAN-style node-classification FL simulation on Elliptic.

Clients are deterministic partitions of one local public dataset. This script
does not connect to Render and does not represent independent institutions.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from elliptic_dataset import SAFE_FEATURES, load_elliptic_data, temporal_split_masks
from elliptic_fegan import EllipticFeGAN


def graph_context(data, context_indices, target_indices, scaled_features):
    """Build a temporal context graph and map supervised target nodes into it."""
    context_indices = np.asarray(context_indices, dtype=np.int64)
    target_indices = np.asarray(target_indices, dtype=np.int64)
    remap = np.full(len(data.labels), -1, dtype=np.int64)
    remap[context_indices] = np.arange(len(context_indices))
    if data.edge_index.shape[1]:
        local_source = remap[data.edge_index[0]]
        local_target = remap[data.edge_index[1]]
        keep = (local_source >= 0) & (local_target >= 0)
        edges = np.stack((local_source[keep], local_target[keep]))
    else:
        edges = np.empty((2, 0), dtype=np.int64)
    return (
        torch.as_tensor(scaled_features[context_indices], dtype=torch.float32),
        torch.as_tensor(data.labels[context_indices], dtype=torch.long),
        torch.as_tensor(edges, dtype=torch.long),
        torch.as_tensor(remap[target_indices], dtype=torch.long),
    )


def train_client(initial_state, graph, epochs, learning_rate, class_weight_power):
    x, y, edge_index, target_indices = graph
    target_labels = y[target_indices]
    model = EllipticFeGAN(input_dim=x.shape[1])
    model.load_state_dict(copy.deepcopy(initial_state))
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    class_counts = torch.bincount(target_labels, minlength=2).float().clamp_min(1)
    inverse_frequency = len(target_labels) / (2 * class_counts)
    class_weights = inverse_frequency.pow(class_weight_power).to(x.device)
    class_weights = class_weights / class_weights.mean()
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, edge_index)
        loss = criterion(logits[target_indices], target_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    return copy.deepcopy(model.state_dict()), len(target_labels)


def evaluate_graph(model, graph, threshold=0.5):
    x, y, edge_index, target_indices = graph
    model.eval()
    with torch.no_grad():
        probabilities = torch.softmax(model(x, edge_index)[target_indices], dim=1)[:, 1].cpu().numpy()
    labels = y[target_indices].cpu().numpy()
    predictions = probabilities >= threshold
    return {
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "threshold": float(threshold),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/elliptic/elliptic_bitcoin_dataset")
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.clients < 2 or args.rounds < 1 or args.epochs < 1:
        parser.error("clients must be >=2; rounds and epochs must be >=1")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = load_elliptic_data(args.data_dir)
    train_mask, validation_mask, test_mask = temporal_split_masks(data.time_steps)
    train_indices = np.flatnonzero(train_mask)
    # Fit normalization using training-period features only.
    train_mean = data.features[train_indices].mean(axis=0)
    train_scale = data.features[train_indices].std(axis=0)
    train_scale[train_scale < 1e-6] = 1.0
    scaled_features = np.clip((data.features - train_mean) / train_scale, -10.0, 10.0)
    train_graph = graph_context(data, train_indices, train_indices, scaled_features)
    client_graphs = []
    context_to_global = {int(global_index): local_index for local_index, global_index in enumerate(train_indices)}
    for client_index in range(args.clients):
        # Modulo partition is a reproducible placeholder, not a bank boundary.
        client_indices = train_indices[data.transaction_ids[train_indices] % args.clients == client_index]
        local_targets = np.asarray([context_to_global[int(index)] for index in client_indices], dtype=np.int64)
        client_graphs.append((*train_graph[:3], torch.as_tensor(local_targets, dtype=torch.long)))

    validation_context = np.flatnonzero(data.time_steps <= 39)
    validation_targets = np.flatnonzero(validation_mask)
    validation_graph = graph_context(data, validation_context, validation_targets, scaled_features)
    test_context = np.flatnonzero(data.time_steps <= 49)
    test_targets = np.flatnonzero(test_mask)
    test_graph = graph_context(data, test_context, test_targets, scaled_features)
    global_model = EllipticFeGAN(input_dim=data.features.shape[1])
    global_weights = copy.deepcopy(global_model.state_dict())
    metrics_by_round = []
    best_validation_pr_auc = -1.0
    best_weights = copy.deepcopy(global_weights)

    for round_number in range(1, args.rounds + 1):
        client_updates = [
            train_client(
                global_weights,
                graph,
                args.epochs,
                learning_rate=0.001,
                class_weight_power=args.class_weight_power,
            )
            for graph in client_graphs
            if len(graph[1])
        ]
        total_samples = sum(sample_count for _, sample_count in client_updates)
        averaged = {}
        for key in global_weights:
            averaged[key] = sum(
                state[key].float() * (sample_count / total_samples)
                for state, sample_count in client_updates
            )
        global_weights = averaged
        global_model.load_state_dict(global_weights)
        validation_metrics = evaluate_graph(global_model, validation_graph)
        metrics_by_round.append({"round": round_number, "validation": validation_metrics})
        if validation_metrics["pr_auc"] > best_validation_pr_auc:
            best_validation_pr_auc = validation_metrics["pr_auc"]
            best_weights = copy.deepcopy(global_weights)
        print(
            f"round={round_number} train_rows={int(train_mask.sum())} "
            f"validation_pr_auc={validation_metrics['pr_auc']:.4f} "
            f"validation_recall={validation_metrics['recall']:.4f} "
            f"validation_precision={validation_metrics['precision']:.4f}"
        )

    # Choose an operating threshold on validation only, then inspect test once.
    global_model.load_state_dict(best_weights)
    validation_probabilities = torch.softmax(
        global_model(validation_graph[0], validation_graph[2])[validation_graph[3]], dim=1
    )[:, 1].detach().cpu().numpy()
    validation_labels = validation_graph[1][validation_graph[3]].cpu().numpy()
    candidate_thresholds = np.linspace(0.02, 0.98, 97)
    threshold = max(
        candidate_thresholds,
        key=lambda candidate: f1_score(validation_labels, validation_probabilities >= candidate, zero_division=0),
    )
    test_metrics = evaluate_graph(global_model, test_graph, threshold=float(threshold))
    print(
        f"best_validation_pr_auc={best_validation_pr_auc:.4f} "
        f"validation_selected_threshold={threshold:.2f} test_pr_auc={test_metrics['pr_auc']:.4f} "
        f"test_recall={test_metrics['recall']:.4f} test_precision={test_metrics['precision']:.4f}"
    )

    output_dir = Path(args.data_dir).parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_weights, output_dir / "elliptic_fegan_model.pt")
    report = {
        "dataset": "Elliptic Bitcoin transaction graph",
        "model": "FeGAN-style node-level graph attention classifier",
        "local_research_only": True,
        "federated_status": "simulated_clients_from_one_public_dataset",
        "client_partition": "transaction ID modulo client count",
        "client_count": args.clients,
        "local_epochs": args.epochs,
        "class_weight_power": args.class_weight_power,
        "temporal_split": {"train": "1-34", "validation": "35-39", "test": "40-49"},
        "safe_feature_indices": list(SAFE_FEATURES),
        "excluded_future_leaking_features": ["f23-f94", "f131-f166"],
        "graph_scope": "all labeled transaction nodes within each temporal context; loss is limited to client-owned training nodes",
        "feature_scaling": "standardized from training time steps only, clipped to [-10, 10]",
        "selected_validation_pr_auc": best_validation_pr_auc,
        "validation_selected_threshold": float(threshold),
        "final_test_metrics": test_metrics,
        "metrics_by_round": metrics_by_round,
    }
    with (output_dir / "elliptic_fegan_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"Local research outputs saved under {output_dir}")


if __name__ == "__main__":
    main()
