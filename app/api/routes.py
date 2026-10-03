import os
import uuid
import logging
from datetime import datetime, timezone
from typing import List, Optional
import torch

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, status
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, desc
from sqlalchemy.orm import selectinload

from app.core.config import settings
from app.db.session import get_db
from app.db.models import Simulation, SimulationRound, BankSilo, TransactionAudit, SimulationStatus
from app.schemas.simulation import (
    SimulationCreateRequest,
    SimulationResponse,
    SimulationDetailResponse,
    BankSiloResponse,
)
from app.schemas.transaction import (
    TransactionScoreRequest,
    TransactionScoreResponse,
    HealthCheckResponse,
)
from app.services.federated_runner import run_simulation_task
from app.services.inference_engine import score_transaction

try:
    import opacus
    HAS_OPACUS = True
except ImportError:
    HAS_OPACUS = False

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["SOV-FEDAML"])


# ==============================================================================
# Health & Diagnostics
# ==============================================================================
@router.get("/health", response_model=HealthCheckResponse)
async def health_check(db: AsyncSession = Depends(get_db)):
    """
    Diagnostic healthcheck verifying API, PostgreSQL database, PyTorch, and Opacus.
    """
    db_connected = False
    try:
        await db.execute(select(func.now()))
        db_connected = True
    except Exception as e:
        logger.error(f"Database healthcheck failed: {e}")
        db_connected = False

    return HealthCheckResponse(
        status="HEALTHY" if db_connected else "DEGRADED",
        timestamp=datetime.now(timezone.utc),
        app_version="1.0.0",
        database_connected=db_connected,
        torch_version=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        opacus_available=HAS_OPACUS,
    )


# ==============================================================================
# System Overview & Aggregate Statistics
# ==============================================================================
@router.get("/stats")
async def get_system_stats(db: AsyncSession = Depends(get_db)):
    """
    Returns aggregated system benchmark statistics stored across PostgreSQL.
    """
    total_simulations = (await db.execute(select(func.count(Simulation.id)))).scalar() or 0
    completed_simulations = (
        await db.execute(select(func.count(Simulation.id)).where(Simulation.status == SimulationStatus.COMPLETED))
    ).scalar() or 0
    total_audits = (await db.execute(select(func.count(TransactionAudit.id)))).scalar() or 0
    flagged_audits = (
        await db.execute(select(func.count(TransactionAudit.id)).where(TransactionAudit.is_flagged == True))
    ).scalar() or 0

    return {
        "total_simulations": total_simulations,
        "completed_simulations": completed_simulations,
        "total_transactions_scored": total_audits,
        "flagged_illicit_alerts": flagged_audits,
        "alert_rate": round(flagged_audits / total_audits, 4) if total_audits > 0 else 0.0,
    }


# ==============================================================================
# Sovereign Silo Taxonomy
# ==============================================================================
@router.get("/banks/taxonomy")
async def get_bank_taxonomy():
    """
    Returns the formal 5-bank cross-border sovereign silo taxonomy and risk profiles.
    """
    return [
        {
            "silo": "Bank A",
            "name": "Tier-1 Global Commercial Bank",
            "jurisdiction": "Global Clearing Hub (NY / London)",
            "operational_profile": "High volume wholesale clearing, interbank liquidity",
            "aml_typology": "Layering & structuring dispersion",
            "baseline_fraud_rate": "0.5% - 1.0%",
            "feature_bias": "Channel 0-9 Structuring Dispersion"
        },
        {
            "silo": "Bank B",
            "name": "International Corporate & Trade Bank",
            "jurisdiction": "Trade Finance Center (Frankfurt / Tokyo)",
            "operational_profile": "Cross-border corporate wires, letters of credit",
            "aml_typology": "Trade-based money laundering, shell companies",
            "baseline_fraud_rate": "1.5% - 2.5%",
            "feature_bias": "Channel 0-19 Layering & Multi-hop"
        },
        {
            "silo": "Bank C",
            "name": "Regional Retail Banking Group",
            "jurisdiction": "Domestic Consumer Market",
            "operational_profile": "Point-of-sale, consumer savings, debit/credit cards",
            "aml_typology": "Mule accounts, smurfing, cash pass-through",
            "baseline_fraud_rate": "0.8% - 1.5%",
            "feature_bias": "Channel 10-19 Rapid Velocity Smurfing"
        },
        {
            "silo": "Bank D",
            "name": "Cross-Border Remittance Hub",
            "jurisdiction": "Emerging Market Remittance Corridor (Dubai / Singapore)",
            "operational_profile": "High-velocity peer-to-peer international money transfers",
            "aml_typology": "Smurfing, structuring, threshold avoidance",
            "baseline_fraud_rate": "3.0% - 5.0%",
            "feature_bias": "Channel 10-19 Velocity & Smurfing"
        },
        {
            "silo": "Bank E",
            "name": "Digital VASP / Crypto Gateway",
            "jurisdiction": "Decentralized / Virtual Asset Perimeter",
            "operational_profile": "High-frequency fiat on/off-ramps, crypto asset exchange",
            "aml_typology": "Rapid multi-hop tumbling, anomaly bursts, darknet flow",
            "baseline_fraud_rate": "5.0% - 8.0%",
            "feature_bias": "Channel 0-19 Multi-typology High Burst"
        }
    ]


# ==============================================================================
# Federated Learning Simulation Management
# ==============================================================================
@router.post("/simulations", response_model=SimulationResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_simulation(
    request: SimulationCreateRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db)
):
    """
    Initiates a new SOV-FEDAML federated training simulation run or multi-seed benchmark.
    """
    sim = Simulation(
        id=str(uuid.uuid4()),
        name=request.name,
        status=SimulationStatus.PENDING,
        seeds=request.seeds,
        alpha=request.alpha,
        rounds=request.rounds,
        epochs=request.epochs,
        lr=request.lr,
        dp_mode=request.dp_mode,
        noise_multiplier=request.noise_multiplier,
        max_grad_norm=request.max_grad_norm,
        target_delta=request.target_delta,
        num_nodes=request.num_nodes,
        num_banks=request.num_banks,
        created_at=datetime.now(timezone.utc),
    )
    db.add(sim)
    await db.commit()
    await db.refresh(sim)

    # Schedule background execution
    background_tasks.add_task(run_simulation_task, sim.id)

    return sim


@router.get("/simulations", response_model=List[SimulationResponse])
async def list_simulations(
    skip: int = 0,
    limit: int = 20,
    db: AsyncSession = Depends(get_db)
):
    """
    Lists historical federated AML simulations.
    """
    stmt = select(Simulation).order_by(desc(Simulation.created_at)).offset(skip).limit(limit)
    result = await db.execute(stmt)
    simulations = result.scalars().all()
    return simulations


@router.get("/simulations/{simulation_id}", response_model=SimulationDetailResponse)
async def get_simulation(simulation_id: str, db: AsyncSession = Depends(get_db)):
    """
    Retrieves full details, rounds convergence metrics, and bank silo statistics for a simulation.
    """
    stmt = (
        select(Simulation)
        .where(Simulation.id == simulation_id)
        .options(
            selectinload(Simulation.rounds_data),
            selectinload(Simulation.bank_silos),
        )
    )
    result = await db.execute(stmt)
    sim = result.scalar_one_or_none()
    if not sim:
        raise HTTPException(status_code=404, detail="Simulation not found")
    return sim


@router.delete("/simulations/{simulation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_simulation(simulation_id: str, db: AsyncSession = Depends(get_db)):
    """
    Deletes a simulation record and its related database entries.
    """
    sim = await db.get(Simulation, simulation_id)
    if not sim:
        raise HTTPException(status_code=404, detail="Simulation not found")

    # Clean up local artifact files if present
    for ext in ["_experiment_results.png", "_results.json", "_model.pt"]:
        path = os.path.join(settings.ARTIFACTS_DIR, f"{simulation_id}{ext}")
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass

    await db.delete(sim)
    await db.commit()
    return None


@router.get("/simulations/{simulation_id}/plot")
async def get_simulation_plot(simulation_id: str, db: AsyncSession = Depends(get_db)):
    """
    Returns the generated 4-panel 300 DPI publication figure.
    """
    plot_path = os.path.join(settings.ARTIFACTS_DIR, f"{simulation_id}_experiment_results.png")
    if not os.path.exists(plot_path):
        # Fallback to default workspace figure if exists
        fallback = os.path.join(settings.ARTIFACTS_DIR, "experiment_results.png")
        if os.path.exists(fallback):
            plot_path = fallback
        elif os.path.exists("experiment_results.png"):
            plot_path = "experiment_results.png"
        else:
            raise HTTPException(status_code=404, detail="Visualization plot not yet generated or found")

    return FileResponse(plot_path, media_type="image/png", filename=f"sov_fedaml_{simulation_id}.png")


@router.get("/simulations/{simulation_id}/json")
async def get_simulation_json(simulation_id: str, db: AsyncSession = Depends(get_db)):
    """
    Returns the structured evaluation JSON containing round histories and statistical bands.
    """
    json_path = os.path.join(settings.ARTIFACTS_DIR, f"{simulation_id}_results.json")
    if not os.path.exists(json_path):
        fallback = "results.json"
        if os.path.exists(fallback):
            json_path = fallback
        else:
            raise HTTPException(status_code=404, detail="Results JSON not found")

    return FileResponse(json_path, media_type="application/json", filename=f"sov_fedaml_{simulation_id}.json")


# ==============================================================================
# Real-Time Transaction Scoring & AML Inference
# ==============================================================================
@router.post("/inference/score", response_model=TransactionScoreResponse)
async def evaluate_transaction(
    request: TransactionScoreRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Evaluates real-time AML risk for a cross-border financial transaction and stores
    the compliance audit trail in PostgreSQL.
    """
    tx_ref = request.transaction_ref or f"TX-{uuid.uuid4().hex[:8].upper()}"

    # Perform ML risk classification
    eval_result = score_transaction(
        features=request.features,
        typology_preset=request.typology_preset,
        amount=request.amount,
        channel=request.channel,
        jurisdiction=request.jurisdiction,
        simulation_id=request.simulation_id
    )

    # Persist transaction audit record
    audit_record = TransactionAudit(
        id=str(uuid.uuid4()),
        simulation_id=request.simulation_id,
        transaction_ref=tx_ref,
        amount=request.amount,
        channel=request.channel,
        jurisdiction=request.jurisdiction,
        features=eval_result["features"],
        risk_score=eval_result["risk_score"],
        is_flagged=eval_result["is_flagged"],
        confidence=eval_result["confidence"],
        typology_indicators=eval_result["typology_indicators"],
        alert_reason=eval_result["alert_reason"],
        timestamp=datetime.now(timezone.utc)
    )
    db.add(audit_record)
    await db.commit()
    await db.refresh(audit_record)

    return TransactionScoreResponse(
        id=audit_record.id,
        transaction_ref=tx_ref,
        amount=request.amount,
        channel=request.channel,
        jurisdiction=request.jurisdiction,
        risk_score=eval_result["risk_score"],
        is_flagged=eval_result["is_flagged"],
        confidence=eval_result["confidence"],
        alert_reason=eval_result["alert_reason"],
        typology_indicators=eval_result["typology_indicators"],
        timestamp=audit_record.timestamp,
        evaluated_by=eval_result["evaluated_by"]
    )


@router.get("/inference/history", response_model=List[TransactionScoreResponse])
async def list_transaction_history(
    limit: int = 50,
    db: AsyncSession = Depends(get_db)
):
    """
    Returns recent AML risk evaluation audit logs from PostgreSQL.
    """
    stmt = select(TransactionAudit).order_by(desc(TransactionAudit.timestamp)).limit(limit)
    result = await db.execute(stmt)
    audits = result.scalars().all()

    return [
        TransactionScoreResponse(
            id=a.id,
            transaction_ref=a.transaction_ref,
            amount=a.amount,
            channel=a.channel,
            jurisdiction=a.jurisdiction,
            risk_score=a.risk_score,
            is_flagged=a.is_flagged,
            confidence=a.confidence,
            alert_reason=a.alert_reason or "N/A",
            typology_indicators=a.typology_indicators or {},
            timestamp=a.timestamp,
            evaluated_by="SovereignAMLClassifier"
        )
        for a in audits
    ]
