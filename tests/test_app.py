import asyncio
import pytest
import httpx
import numpy as np

from app.main import app
from app.db.session import engine
from app.services.inference_engine import score_transaction, synthesize_preset_features
from dataset import generate_5bank_dataset
from models import SovereignAMLClassifier, clip_and_add_dp_noise


def test_api_suite():
    """
    Runs all asynchronous API endpoints in a unified event loop lifecycle.
    """
    async def _run_suite():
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

            # 6. List Transaction Audits from DB
            resp = await ac.get("/api/v1/inference/history")
            assert resp.status_code == 200
            assert isinstance(resp.json(), list)
            assert len(resp.json()) >= 1

        await engine.dispose()

    asyncio.run(_run_suite())


def test_direct_inference_engine():
    res_layering = score_transaction(typology_preset="layering", amount=90000)
    assert 0.0 <= res_layering["risk_score"] <= 1.0
    assert "typology_indicators" in res_layering
    assert res_layering["typology_indicators"]["layering_structuring_index"] > 0

    res_retail = score_transaction(typology_preset="licit_retail", amount=120)
    assert 0.0 <= res_retail["risk_score"] <= 1.0


def test_model_and_dp_noise():
    model = SovereignAMLClassifier(input_dim=50)
    w = model.state_dict()
    w_noisy, norm = clip_and_add_dp_noise(w, max_clip_norm=1.0, noise_multiplier=0.1)
    assert norm > 0.0
    assert len(w_noisy) == len(w)


def test_dataset_generation():
    silo_data, X_test, y_test = generate_5bank_dataset(num_nodes=500, num_banks=5, seed=42)
    assert len(silo_data) == 5
    assert len(X_test) > 0
    assert len(y_test) > 0
    for i in range(5):
        assert "X" in silo_data[i]
        assert "y" in silo_data[i]
