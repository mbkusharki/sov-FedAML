import argparse
import json
import numpy as np
import torch

from dataset import generate_5bank_dataset
from evaluate import evaluate_model_performance, plot_publication_results
from federated import BankClient, FederatedOrchestrator


def run_single_seed(
    seed=42,
    num_nodes=5000,
    num_banks=5,
    alpha=0.5,
    rounds=20,
    epochs=2,
    lr=0.005,
    dp_mode="client_dp",
    noise_multiplier=0.005,
    max_grad_norm=1.0,
    target_delta=1e-5,
    aggregation="fedavg",
    verbose=True
):
    """
    Executes a single SOV-FEDAML federated training simulation run for a given seed.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    silo_data, X_val, y_val, X_test, y_test = generate_5bank_dataset(
        num_nodes=num_nodes,
        num_banks=num_banks,
        seed=seed,
        alpha=alpha
    )

    clients = [
        BankClient(
            client_id=i,
            name=silo_data[i]["name"],
            X=silo_data[i]["X"],
            y=silo_data[i]["y"],
            class_weighting=True
        )
        for i in range(num_banks)
    ]
    orchestrator = FederatedOrchestrator(clients, aggregation=aggregation)

    # 1. Baseline: Isolated Sovereign Silos (unconfounded: matching total local training steps)
    iso_results = []
    for c in clients:
        c.train_local(
            global_weights=None,
            epochs=epochs * rounds,
            lr=lr,
            dp_mode="none"
        )
        res_iso = evaluate_model_performance(
            c.model,
            X_test=X_test,
            y_test=y_test,
            X_val=X_val,
            y_val=y_val
        )
        iso_results.append(res_iso)

    metric_keys = ["f1", "precision", "recall", "fnr", "pr_auc", "roc_auc", "brier_score"]
    history = {k: [] for k in metric_keys}
    history["epsilons"] = []
    for k in metric_keys:
        history[f"baseline_{k}"] = float(np.mean([r[k] for r in iso_results]))

    avg_iso_f1 = history["baseline_f1"]
    avg_iso_fnr = history["baseline_fnr"]
    avg_iso_pr_auc = history["baseline_pr_auc"]
    avg_iso_roc_auc = history["baseline_roc_auc"]

    # 2. Reset client models to common global initialisation for fair comparison
    global_weights = orchestrator.global_model.state_dict()

    if verbose:
        print(f"\n--- Running Seed {seed} | DP Mode: {dp_mode} | Dirichlet alpha: {alpha} ---")
        print(
            f"Isolated Baseline Avg: ROC-AUC={avg_iso_roc_auc:.4f} | PR-AUC={avg_iso_pr_auc:.4f} "
            f"| F1={avg_iso_f1:.4f} | FNR={avg_iso_fnr:.4f}"
        )

    for r in range(1, rounds + 1):
        updates = []
        round_eps_list = []
        for c in clients:
            w_loc, n_loc, eps = c.train_local(
                global_weights=global_weights,
                epochs=epochs,
                lr=lr,
                dp_mode=dp_mode,
                noise_multiplier=noise_multiplier,
                max_grad_norm=max_grad_norm,
                target_delta=target_delta,
                current_round=r
            )
            updates.append((w_loc, n_loc, eps))
            if eps < float("inf"):
                round_eps_list.append(eps)

        global_weights = orchestrator.aggregate_weights(updates)
        res = evaluate_model_performance(
            orchestrator.global_model,
            X_test=X_test,
            y_test=y_test,
            X_val=X_val,
            y_val=y_val
        )

        for k in metric_keys:
            history[k].append(res[k])

        max_eps = float(np.max(round_eps_list)) if round_eps_list else (float("inf") if dp_mode == "none" else 0.0)
        history["epsilons"].append(max_eps)

        if verbose:
            eps_str = f" | eps={max_eps:.2f}" if max_eps < float("inf") else " | eps=inf"
            print(
                f"Round {r:02d}/{rounds:02d} | ROC-AUC: {res['roc_auc']:.3f} | PR-AUC: {res['pr_auc']:.3f} "
                f"| F1: {res['f1']:.3f} | P: {res['precision']:.3f} | R: {res['recall']:.3f} | FNR: {res['fnr']:.3f}{eps_str}"
            )

    summaries = [
        {
            "short_name": silo_data[i]["short_name"],
            "name": silo_data[i]["name"],
            "num_nodes": silo_data[i]["num_nodes"],
            "num_illicit": silo_data[i]["num_illicit"],
            "fraud_rate": silo_data[i]["fraud_rate"],
        }
        for i in range(num_banks)
    ]

    return {
        "history": history,
        "isolated": iso_results,
        "banks": summaries,
        "final_metrics": {k: history[k][-1] for k in metric_keys},
    }


def run_multiseed_simulation(
    seeds=(42, 101, 2024, 777, 999),
    num_nodes=5000,
    num_banks=5,
    alpha=0.5,
    rounds=20,
    epochs=2,
    lr=0.005,
    dp_mode="client_dp",
    noise_multiplier=0.005,
    max_grad_norm=1.0,
    target_delta=1e-5,
    aggregation="fedavg",
    output_fig="experiment_results.png",
    output_json="results.json"
):
    """
    Executes a multi-seed benchmark across multiple independent random splits
    and computes statistical mean +/- standard deviation and error bands.
    """
    print(f"================================================================================")
    print(f" SOV-FEDAML MULTI-SEED BENCHMARK ({len(seeds)} Seeds: {list(seeds)})")
    print(f" Dirichlet Non-IID alpha: {alpha} | DP Mode: {dp_mode} | Rounds: {rounds}")
    print(f"================================================================================")

    all_runs = []
    for seed in seeds:
        run_res = run_single_seed(
            seed=seed,
            num_nodes=num_nodes,
            num_banks=num_banks,
            alpha=alpha,
            rounds=rounds,
            epochs=epochs,
            lr=lr,
            dp_mode=dp_mode,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            target_delta=target_delta,
            aggregation=aggregation,
            verbose=True
        )
        all_runs.append(run_res)

    metric_keys = ["f1", "precision", "recall", "fnr", "pr_auc", "roc_auc", "brier_score"]
    aggregated_history = {}

    for k in metric_keys:
        matrix = np.array([run["history"][k] for run in all_runs])
        aggregated_history[f"{k}_mean"] = matrix.mean(axis=0).tolist()
        aggregated_history[f"{k}_std"] = matrix.std(axis=0).tolist()

    for k in metric_keys:
        base_vals = [run["history"][f"baseline_{k}"] for run in all_runs]
        aggregated_history[f"baseline_{k}_mean"] = float(np.mean(base_vals))
        aggregated_history[f"baseline_{k}_std"] = float(np.std(base_vals))

    aggregated_history["rounds"] = list(range(1, rounds + 1))
    representative_banks = all_runs[0]["banks"]

    title_suffix = f"Multi-Seed (N={len(seeds)}), Dir(alpha={alpha}), DP={dp_mode}"
    plot_publication_results(
        aggregated_history,
        representative_banks,
        save_path=output_fig,
        title_suffix=title_suffix
    )

    print(f"\n================================================================================")
    print(f" FINAL CONVERGENCE SUMMARY (Mean +/- Std over {len(seeds)} Seeds):")
    print(f"================================================================================")
    for k in metric_keys:
        m = aggregated_history[f"{k}_mean"][-1]
        s = aggregated_history[f"{k}_std"][-1]
        bm = aggregated_history[f"baseline_{k}_mean"]
        bs = aggregated_history[f"baseline_{k}_std"]
        print(f"  {k.upper():<12}: SOV-FEDAML = {m:.4f} +/- {s:.4f} | Isolated Baseline = {bm:.4f} +/- {bs:.4f}")
    print(f"================================================================================")

    output_payload = {
        "benchmark_config": {
            "seeds": list(seeds),
            "num_nodes": num_nodes,
            "num_banks": num_banks,
            "alpha": alpha,
            "rounds": rounds,
            "epochs": epochs,
            "lr": lr,
            "dp_mode": dp_mode,
            "noise_multiplier": noise_multiplier,
            "max_grad_norm": max_grad_norm,
            "aggregation": aggregation,
        },
        "aggregated_history": aggregated_history,
        "runs": all_runs,
    }

    with open(output_json, "w") as f:
        json.dump(output_payload, f, indent=2)

    print(f"Results saved to {output_json} and figure saved to {output_fig}\n")
    return output_payload


def main():
    parser = argparse.ArgumentParser(description="SOV-FEDAML: Sovereign Federated AML Simulation")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 2024, 777, 999],
                        help="Random seeds for multi-seed statistical evaluation (default: 42 101 2024 777 999)")
    parser.add_argument("--num_nodes", type=int, default=5000, help="Total transaction nodes")
    parser.add_argument("--num_banks", type=int, default=5, help="Number of sovereign banking silos")
    parser.add_argument("--alpha", type=float, default=0.5, help="Dirichlet concentration parameter Dir(alpha)")
    parser.add_argument("--rounds", type=int, default=20, help="Number of federated rounds")
    parser.add_argument("--epochs", type=int, default=2, help="Local epochs per round")
    parser.add_argument("--lr", type=float, default=0.005, help="Local learning rate")
    parser.add_argument("--dp_mode", type=str, default="client_dp", choices=["opacus", "client_dp", "none"],
                        help="Differential privacy mode: 'client_dp', 'opacus', or 'none'")
    parser.add_argument("--noise_multiplier", type=float, default=0.005, help="DP noise multiplier sigma")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="DP clipping norm C")
    parser.add_argument("--target_delta", type=float, default=1e-5, help="DP target delta")
    parser.add_argument("--aggregation", type=str, default="fedavg", choices=["fedavg", "trimmed_mean", "median"],
                        help="Federated aggregation rule")
    parser.add_argument("--output_fig", type=str, default="experiment_results.png", help="Output figure path")
    parser.add_argument("--output_json", type=str, default="results.json", help="Output JSON path")
    
    args = parser.parse_args()

    if len(args.seeds) == 1:
        res = run_single_seed(
            seed=args.seeds[0],
            num_nodes=args.num_nodes,
            num_banks=args.num_banks,
            alpha=args.alpha,
            rounds=args.rounds,
            epochs=args.epochs,
            lr=args.lr,
            dp_mode=args.dp_mode,
            noise_multiplier=args.noise_multiplier,
            max_grad_norm=args.max_grad_norm,
            target_delta=args.target_delta,
            aggregation=args.aggregation,
            verbose=True
        )
        plot_publication_results(res["history"], res["banks"], save_path=args.output_fig)
        with open(args.output_json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Results saved to {args.output_json} and figure saved to {args.output_fig}")
    else:
        run_multiseed_simulation(
            seeds=args.seeds,
            num_nodes=args.num_nodes,
            num_banks=args.num_banks,
            alpha=args.alpha,
            rounds=args.rounds,
            epochs=args.epochs,
            lr=args.lr,
            dp_mode=args.dp_mode,
            noise_multiplier=args.noise_multiplier,
            max_grad_norm=args.max_grad_norm,
            target_delta=args.target_delta,
            aggregation=args.aggregation,
            output_fig=args.output_fig,
            output_json=args.output_json
        )


if __name__ == "__main__":
    main()
