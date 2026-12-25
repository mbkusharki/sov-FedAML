import asyncio
import socket
import uuid
import pytest
import httpx
import numpy as np
import torch

from app.main import app
from app.db.session import engine, AsyncSessionLocal
from app.db.init_db import init_db
from app.db.models import Simulation, SimulationStatus
from app.services.inference_engine import get_or_load_classifier, score_transaction, synthesize_preset_features
from app.core.config import settings
from dataset import generate_5bank_dataset
from models import SovereignAMLClassifier, clip_and_add_dp_noise


def test_api_suite(monkeypatch, tmp_path):
    """
    Runs all asynchronous API endpoints in a unified event loop lifecycle.
    """
    try:
        with socket.create_connection(
            (settings.POSTGRES_HOST, settings.POSTGRES_PORT), timeout=1
        ):
            pass
    except OSError as exc:
        pytest.skip(f"PostgreSQL integration test requires a reachable database: {exc}")

    async def _run_suite():
        await init_db()
        monkeypatch.setattr(settings, "ARTIFACTS_DIR", str(tmp_path))
        model_id = str(uuid.uuid4())
        torch.save(
            SovereignAMLClassifier(input_dim=50).state_dict(),
            tmp_path / f"{model_id}_model.pt",
        )

        foreign_simulation_id = str(uuid.uuid4())
        async with AsyncSessionLocal() as session:
            session.add(Simulation(
                id=foreign_simulation_id,
                owner_id="another-user",
                name="Private test simulation",
                status=SimulationStatus.COMPLETED,
            ))
            await session.commit()

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
            # 1. Health check
            resp = await ac.get("/api/v1/health")
            assert resp.status_code == 200
            health_data = resp.json()
            assert health_data["status"] in ("HEALTHY", "DEGRADED")
            assert health_data["database_connected"] is True

            # 2. Bank Taxonomy
            resp = await ac.get("/api/v1/banks/taxonomy")
            assert resp.status_code == 200
            banks = resp.json()
            assert len(banks) == 5
            assert banks[0]["silo"] == "Bank A"
            assert banks[4]["silo"] == "Bank E"

            # 3. Stats Endpoint
            resp = await ac.get("/api/v1/stats")
            assert resp.status_code == 200
            stats = resp.json()
            assert "total_simulations" in stats
            assert "total_transactions_scored" in stats

            # 4. AML Risk Scoring & DB Audit Log
            resp = await ac.post("/api/v1/inference/score", json={
                "amount": 75000,
                "channel": "SWIFT/WIRE",
                "typology_preset": "layering"
            })
            assert resp.status_code == 200
            tx_data = resp.json()
            assert "risk_score" in tx_data
            assert "is_flagged" in tx_data
            assert 0.0 <= tx_data["risk_score"] <= 1.0
            assert "typology_indicators" in tx_data

            # 5. List Simulations from DB
            resp = await ac.get("/api/v1/simulations")
            assert resp.status_code == 200
            assert isinstance(resp.json(), list)
            assert all(item["id"] != foreign_simulation_id for item in resp.json())
            private_resp = await ac.get(f"/api/v1/simulations/{foreign_simulation_id}")
            assert private_resp.status_code == 404

            async with AsyncSessionLocal() as session:
                foreign = await session.get(Simulation, foreign_simulation_id)
                if foreign is not None:
                    await session.delete(foreign)
                    await session.commit()

            # 6. List Transaction Audits from DB
            resp = await ac.get("/api/v1/inference/history")
            assert resp.status_code == 200
            assert isinstance(resp.json(), list)
            assert len(resp.json()) >= 1

        await engine.dispose()

    asyncio.run(_run_suite())


def test_direct_inference_engine(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "ARTIFACTS_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="No trained model is available"):
        get_or_load_classifier()

    simulation_id = str(uuid.uuid4())
    model = SovereignAMLClassifier(input_dim=50)
    torch.save(model.state_dict(), tmp_path / f"{simulation_id}_model.pt")

    res_layering = score_transaction(
        typology_preset="layering", amount=90000, simulation_id=simulation_id
    )
    assert 0.0 <= res_layering["risk_score"] <= 1.0
    assert "typology_indicators" in res_layering
    assert res_layering["typology_indicators"]["layering_structuring_index"] > 0

    res_retail = score_transaction(
        typology_preset="licit_retail", amount=120, simulation_id=simulation_id
    )
    assert 0.0 <= res_retail["risk_score"] <= 1.0


def test_model_and_dp_noise():
    model = SovereignAMLClassifier(input_dim=50)
    w = model.state_dict()
    w_noisy, norm = clip_and_add_dp_noise(w, max_clip_norm=1.0, noise_multiplier=0.1)
    assert norm > 0.0
    assert len(w_noisy) == len(w)


def test_dataset_generation():
    silo_data, X_val, y_val, X_test, y_test = generate_5bank_dataset(
        num_nodes=500, num_banks=5, seed=42
    )
    assert len(silo_data) == 5
    assert len(X_val) > 0
    assert len(y_val) > 0
    assert len(X_test) > 0
    assert len(y_test) > 0
    for i in range(5):
        assert "X" in silo_data[i]
        assert "y" in silo_data[i]
