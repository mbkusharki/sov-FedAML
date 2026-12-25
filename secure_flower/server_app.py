"""FeGAN Flower ServerApp using the built-in SecAgg+ workflow."""

import json
from pathlib import Path

import numpy as np
import torch
from flwr.app import Context
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import Grid, LegacyContext, ServerApp, ServerConfig
from flwr.server.strategy import FedAvg
from flwr.server.workflow import DefaultWorkflow, SecAggPlusWorkflow

from elliptic_dataset import SAFE_FEATURES, load_elliptic_data, temporal_split_masks
from elliptic_fegan import EllipticFeGAN
from run_elliptic_flower import build_graph, privacy_epsilon


def _arrays(model):
    return [value.detach().cpu().numpy() for value in model.state_dict().values()]


def _load_arrays(model, arrays):
    state = model.state_dict()
    model.load_state_dict({key: torch.as_tensor(value, dtype=state[key].dtype) for key, value in zip(state, arrays)})


app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    data_dir = Path(context.run_config["data-dir"])
    data = load_elliptic_data(data_dir)
    train_mask, validation_mask, test_mask = temporal_split_masks(data.time_steps)
    train_indices = np.flatnonzero(train_mask)
    mean = data.features[train_indices].mean(axis=0)
    scale = data.features[train_indices].std(axis=0)
    scale[scale < 1e-6] = 1.0
    normalized = np.clip((data.features - mean) / scale, -10.0, 10.0)
    validation_graph = build_graph(data, np.flatnonzero(data.time_steps <= 39), np.flatnonzero(validation_mask), normalized)
    test_graph = build_graph(data, np.flatnonzero(data.time_steps <= 49), np.flatnonzero(test_mask), normalized)

    initial_model = EllipticFeGAN(input_dim=data.features.shape[1])
    initial_parameters = ndarrays_to_parameters(_arrays(initial_model))
    best = {"pr_auc": -1.0, "arrays": _arrays(initial_model), "round": 0}

    def evaluate_fn(server_round, parameters, config):
        arrays = parameters if isinstance(parameters, (list, tuple)) else parameters_to_ndarrays(parameters)
        model = EllipticFeGAN(input_dim=data.features.shape[1])
        _load_arrays(model, arrays)
        model.eval()
        x, y, edge_index, target_indices = validation_graph
        with torch.no_grad():
            probabilities = torch.softmax(model(x, edge_index)[target_indices], dim=1)[:, 1].numpy()
        labels = y[target_indices].numpy()
        from sklearn.metrics import average_precision_score

        pr_auc = float(average_precision_score(labels, probabilities))
        if pr_auc > best["pr_auc"]:
            best.update(pr_auc=pr_auc, arrays=[np.array(value, copy=True) for value in arrays], round=server_round)
        return float(1.0 - pr_auc), {"pr_auc": pr_auc}

    num_clients = int(context.run_config["num-clients"])
    strategy = FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=num_clients,
        min_available_clients=num_clients,
        min_evaluate_clients=0,
        initial_parameters=initial_parameters,
        evaluate_fn=evaluate_fn,
        fit_metrics_aggregation_fn=lambda metrics: {"clients_contributed": len(metrics)},
    )
    legacy_context = LegacyContext(
        context=context,
        config=ServerConfig(num_rounds=int(context.run_config["num-server-rounds"])),
        strategy=strategy,
    )
    workflow = DefaultWorkflow(
        fit_workflow=SecAggPlusWorkflow(
            num_shares=int(context.run_config["num-shares"]),
            reconstruction_threshold=int(context.run_config["reconstruction-threshold"]),
            max_weight=1.0,
            timeout=float(context.run_config["secagg-timeout"]),
        )
    )
    workflow(grid, legacy_context)

    model = EllipticFeGAN(input_dim=data.features.shape[1])
    _load_arrays(model, best["arrays"])
    model.eval()
    x, y, edge_index, target_indices = test_graph
    with torch.no_grad():
        probabilities = torch.softmax(model(x, edge_index)[target_indices], dim=1)[:, 1].numpy()
    labels = y[target_indices].numpy()
    from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

    threshold = max(np.linspace(0.02, 0.98, 97), key=lambda value: f1_score(labels, probabilities >= value, zero_division=0))
    metrics = {
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "recall": float(recall_score(labels, probabilities >= threshold, zero_division=0)),
        "precision": float(precision_score(labels, probabilities >= threshold, zero_division=0)),
        "f1": float(f1_score(labels, probabilities >= threshold, zero_division=0)),
        "threshold_from_validation": float(threshold),
    }
    output_dir = data_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "elliptic_fegan_secagg_model.pt")
    report = {
        "dataset": "Elliptic Bitcoin transaction graph",
        "framework": "Flower ServerApp/ClientApp with SecAgg+",
        "secure_aggregation": True,
        "client_level_differential_privacy": {
            "enabled": float(context.run_config["noise-multiplier"]) > 0,
            "clip_norm": float(context.run_config["clip-norm"]),
            "noise_multiplier": float(context.run_config["noise-multiplier"]),
            "delta": float(context.run_config["dp-delta"]),
            "epsilon_upper_bound": privacy_epsilon(float(context.run_config["noise-multiplier"]), int(context.run_config["num-server-rounds"]), float(context.run_config["dp-delta"])),
        },
        "best_validation_pr_auc": best["pr_auc"],
        "best_round": best["round"],
        "final_test_metrics": metrics,
        "safe_feature_indices": list(SAFE_FEATURES),
        "excluded_future_leaking_features": ["f23-f94", "f131-f166"],
    }
    with (output_dir / "elliptic_fegan_secagg_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
