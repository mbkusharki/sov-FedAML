import os
import copy
import asyncio
import json
import logging
from datetime import datetime
import numpy as np
import torch
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import settings
from app.db.session import AsyncSessionLocal
from app.db.models import Simulation, SimulationRound, BankSilo, SimulationStatus
from dataset import generate_5bank_dataset
from evaluate import evaluate_model_performance, plot_publication_results
from federated import BankClient, FederatedOrchestrator
from models import SovereignAMLClassifier

logger = logging.getLogger(__name__)


def run_simulation_task_threaded(simulation_id: str):
    """Run CPU-heavy simulation work off the web server's event loop."""
    async def run_in_worker_loop():
        worker_engine = create_async_engine(settings.get_database_url(), poolclass=NullPool)
        worker_sessions = async_sessionmaker(worker_engine, expire_on_commit=False, autoflush=False)
        try:
            await run_simulation_task(simulation_id, session_factory=worker_sessions)
        finally:
            await worker_engine.dispose()

    asyncio.run(run_in_worker_loop())


async def run_simulation_task(simulation_id: str, session_factory=None):
    """
    Background worker that runs the federated simulation and stores round-by-round
    progress and final artifacts directly in PostgreSQL and the filesystem.
    """
    session_factory = session_factory or AsyncSessionLocal
    logger.info(f"Starting simulation task {simulation_id}...")
    
    # 1. Fetch simulation configuration from DB
    async with session_factory() as session:
        sim = await session.get(Simulation, simulation_id)
        if not sim:
            logger.error(f"Simulation {simulation_id} not found in database.")
            return
        
        sim.status = SimulationStatus.RUNNING
        await session.commit()

        # Extract config
        seeds = sim.seeds if isinstance(sim.seeds, list) else [42]
        num_nodes = sim.num_nodes
        num_banks = sim.num_banks
        alpha = sim.alpha
        rounds = sim.rounds
        epochs = sim.epochs
        lr = sim.lr
        dp_mode = sim.dp_mode
        noise_multiplier = sim.noise_multiplier
        max_grad_norm = sim.max_grad_norm
        target_delta = sim.target_delta

    try:
        os.makedirs(settings.ARTIFACTS_DIR, exist_ok=True)
        all_runs = []
        last_global_model = None

        for seed_idx, seed in enumerate(seeds):
            torch.manual_seed(seed)
            np.random.seed(seed)

            # Generate partitioned dataset
            silo_data, X_val, y_val, X_test, y_test = generate_5bank_dataset(
                num_nodes=num_nodes,
                num_banks=num_banks,
                seed=seed,
                alpha=alpha
            )

            # Save bank silos to DB (from first seed)
            if seed_idx == 0:
                async with session_factory() as session:
                    for i in range(num_banks):
                        b_silo = BankSilo(
                            simulation_id=simulation_id,
                            bank_index=i,
                            short_name=silo_data[i]["short_name"],
                            name=silo_data[i]["name"],
                            institution_type=silo_data[i]["name"].split("(")[-1].replace(")", "") if "(" in silo_data[i]["name"] else "Commercial",
                            num_nodes=silo_data[i]["num_nodes"],
                            num_illicit=silo_data[i]["num_illicit"],
                            fraud_rate=silo_data[i]["fraud_rate"]
                        )
                        session.add(b_silo)
                    await session.commit()

            # Initialize Bank Clients and Orchestrator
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
            orchestrator = FederatedOrchestrator(clients)

            # Isolated baseline
            iso_results = []
            for c in clients:
                c.train_local(
                    global_weights=None,
                    epochs=epochs * rounds,
                    lr=lr,
                    dp_mode="none"
                )
                res_iso = evaluate_model_performance(
                    c.model, X_test, y_test, X_val=X_val, y_val=y_val
                )
                iso_results.append(res_iso)

            metric_keys = ["f1", "precision", "recall", "fnr", "pr_auc", "roc_auc"]
            history = {k: [] for k in metric_keys}
            history["epsilons"] = []
            for k in metric_keys:
                history[f"baseline_{k}"] = float(np.mean([r[k] for r in iso_results]))

            global_weights = orchestrator.global_model.state_dict()

            # Federated rounds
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
                    if eps > 0:
                        round_eps_list.append(eps)

                global_weights = orchestrator.aggregate_weights(updates)
                res = evaluate_model_performance(
                    orchestrator.global_model,
                    X_test,
                    y_test,
                    X_val=X_val,
                    y_val=y_val,
                )

                for k in ("f1", "precision", "recall", "fnr", "pr_auc", "roc_auc"):
                    history[k].append(res[k])

                max_eps = float(np.max(round_eps_list)) if round_eps_list else 0.0
                history["epsilons"].append(max_eps)

                # Persist round metric to DB
                async with session_factory() as session:
                    round_entry = SimulationRound(
                        simulation_id=simulation_id,
                        round_number=r,
                        seed=seed,
                        f1=res["f1"],
                        precision=res["precision"],
                        recall=res["recall"],
                        fnr=res["fnr"],
                        pr_auc=res["pr_auc"],
                        roc_auc=res["roc_auc"],
                        epsilon=max_eps
                    )
                    session.add(round_entry)
                    await session.commit()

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

            all_runs.append({
                "history": history,
                "isolated": iso_results,
                "banks": summaries,
                "final_metrics": {k: history[k][-1] for k in ("f1", "precision", "recall", "fnr", "pr_auc", "roc_auc")},
            })
            last_global_model = orchestrator.global_model

        # Aggregate metrics
        metric_keys = ["f1", "precision", "recall", "fnr", "pr_auc", "roc_auc"]
        aggregated_history = {}
        for k in metric_keys:
            matrix = np.array([run["history"][k] for run in all_runs])
            aggregated_history[f"{k}_mean"] = matrix.mean(axis=0).tolist()
            aggregated_history[f"{k}_std"] = matrix.std(axis=0).tolist()
            base_vals = [run["history"][f"baseline_{k}"] for run in all_runs]
            aggregated_history[f"baseline_{k}_mean"] = float(np.mean(base_vals))
            aggregated_history[f"baseline_{k}_std"] = float(np.std(base_vals))

        aggregated_history["rounds"] = list(range(1, rounds + 1))

        # Save artifacts: Plot, JSON, Model weights
        plot_filename = f"{simulation_id}_experiment_results.png"
        plot_path = os.path.join(settings.ARTIFACTS_DIR, plot_filename)
        title_suffix = f"Simulation ({len(seeds)} Seeds), Dir(α={alpha}), DP={dp_mode}"
        
        plot_data = aggregated_history if len(seeds) > 1 else all_runs[0]["history"]
        plot_publication_results(
            plot_data,
            all_runs[0]["banks"],
            save_path=plot_path,
            title_suffix=title_suffix
        )

        json_filename = f"{simulation_id}_results.json"
        json_path = os.path.join(settings.ARTIFACTS_DIR, json_filename)
        output_payload = {
            "simulation_id": simulation_id,
            "seeds": seeds,
            "alpha": alpha,
            "rounds": rounds,
            "dp_mode": dp_mode,
            "aggregated_history": aggregated_history,
            "runs": all_runs
        }
        with open(json_path, "w") as f:
            json.dump(output_payload, f, indent=2)

        model_filename = f"{simulation_id}_model.pt"
        model_path = os.path.join(settings.ARTIFACTS_DIR, model_filename)
        if last_global_model is not None:
            torch.save(last_global_model.state_dict(), model_path)

        # Final metrics summary
        final_summary = {
            k: {
                "sov_fedaml": float(aggregated_history[f"{k}_mean"][-1]),
                "sov_fedaml_std": float(aggregated_history[f"{k}_std"][-1]),
                "isolated_baseline": float(aggregated_history[f"baseline_{k}_mean"]),
                "isolated_baseline_std": float(aggregated_history[f"baseline_{k}_std"]),
            }
            for k in metric_keys
        }

        # Update DB status to COMPLETED
        async with session_factory() as session:
            sim = await session.get(Simulation, simulation_id)
            if sim:
                sim.status = SimulationStatus.COMPLETED
                sim.final_metrics = final_summary
                sim.aggregated_history = aggregated_history
                sim.plot_path = f"/api/v1/simulations/{simulation_id}/plot"
                sim.json_path = f"/api/v1/simulations/{simulation_id}/json"
                sim.model_weights_path = model_path
                sim.completed_at = datetime.utcnow()
                await session.commit()

        logger.info(f"Simulation task {simulation_id} successfully completed!")

    except Exception as e:
        logger.exception(f"Error during simulation execution {simulation_id}: {e}")
        async with session_factory() as session:
            sim = await session.get(Simulation, simulation_id)
            if sim:
                sim.status = SimulationStatus.FAILED
                sim.error_message = str(e)
                await session.commit()
