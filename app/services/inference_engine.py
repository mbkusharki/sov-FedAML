import os
import glob
import logging
import uuid
from typing import Optional, List, Dict, Any
import numpy as np
import torch

from app.core.config import settings
from models import SovereignAMLClassifier

logger = logging.getLogger(__name__)

# Cache for loaded model weights
_MODEL_CACHE: Dict[str, SovereignAMLClassifier] = {}


def get_or_load_classifier(model_id: Optional[str] = None) -> SovereignAMLClassifier:
    """
    Retrieves a cached model or loads saved weights from the artifacts directory.
    If no trained model exists yet, returns a freshly initialized default SovereignAMLClassifier.
    """
    global _MODEL_CACHE
    cache_key = model_id or "latest"

    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    model = SovereignAMLClassifier(input_dim=50)

    # Attempt to load model weights
    model_path = None
    if model_id:
        target_path = os.path.join(settings.ARTIFACTS_DIR, f"{model_id}_model.pt")
        if os.path.exists(target_path):
            model_path = target_path
    else:
        # Find latest model in artifacts dir
        pt_files = glob.glob(os.path.join(settings.ARTIFACTS_DIR, "*_model.pt"))
        if pt_files:
            pt_files.sort(key=os.path.getmtime, reverse=True)
            model_path = pt_files[0]

    if model_path and os.path.exists(model_path):
        try:
            logger.info(f"Loading Sovereign AML model weights from {model_path}...")
            state_dict = torch.load(model_path, map_location=torch.device("cpu"))
            model.load_state_dict(state_dict)
            logger.info("Model weights loaded successfully.")
        except Exception as e:
            logger.warning(f"Could not load weights from {model_path}: {e}. Using initialized model.")

    model.eval()
    _MODEL_CACHE[cache_key] = model
    return model


def synthesize_preset_features(typology_preset: str) -> np.ndarray:
    """
    Generates representative 50-dimensional transaction embedding vectors
    for testing specific AML typologies and licit baselines.
    """
    rng = np.random.RandomState()
    features = rng.randn(50).astype(np.float32)

    if typology_preset == "layering":
        # Elevated structuring / layering channels (0-9)
        features[:10] += rng.uniform(3.0, 5.0, size=10)
    elif typology_preset == "smurfing":
        # Elevated smurfing / rapid velocity dispersion channels (10-19)
        features[10:20] += rng.uniform(3.2, 5.2, size=10)
    elif typology_preset == "crypto_velocity":
        # Elevated crypto high-frequency & layering (0-19)
        features[:10] += rng.uniform(2.5, 4.5, size=10)
        features[10:20] += rng.uniform(2.8, 4.8, size=10)
    elif typology_preset == "licit_wholesale":
        # Clean wholesale distribution
        features[:20] -= np.abs(rng.normal(0.2, 0.3, size=20))
    elif typology_preset == "licit_retail":
        # Clean retail transaction
        features[:20] -= np.abs(rng.normal(0.5, 0.4, size=20))

    return features


def score_transaction(
    features: Optional[List[float]] = None,
    typology_preset: Optional[str] = None,
    amount: float = 25000.0,
    channel: str = "SWIFT/WIRE",
    jurisdiction: str = "Cross-Border",
    simulation_id: Optional[str] = None,
    decision_threshold: float = 0.50
) -> Dict[str, Any]:
    """
    Evaluates AML risk probability for a transaction using the Sovereign AML Classifier.
    """
    if features is not None and len(features) == 50:
        feat_vec = np.array(features, dtype=np.float32)
    elif typology_preset:
        feat_vec = synthesize_preset_features(typology_preset)
    else:
        # Default synthesis
        feat_vec = np.random.randn(50).astype(np.float32)

    model = get_or_load_classifier(simulation_id)

    with torch.no_grad():
        x_tensor = torch.tensor(feat_vec, dtype=torch.float32).unsqueeze(0)
        logits, embeddings = model(x_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
        risk_score = float(probs[1])

    is_flagged = bool(risk_score >= decision_threshold)
    confidence = float(max(probs[0], probs[1]))

    # Analyze typology indicators from embedding feature channels
    layering_signal = float(np.mean(feat_vec[:10]))
    velocity_signal = float(np.mean(feat_vec[10:20]))
    general_anomaly = float(np.linalg.norm(feat_vec[20:]) / np.sqrt(30))

    typology_indicators = {
        "layering_structuring_index": round(float(layering_signal), 3),
        "smurfing_velocity_index": round(float(velocity_signal), 3),
        "embedding_anomaly_magnitude": round(float(general_anomaly), 3),
    }

    alert_reason = "Normal Activity - No suspicious AML/CFT patterns identified."
    if is_flagged:
        reasons = []
        if layering_signal > 1.5:
            reasons.append("High Layering / Structuring Dispersion Pattern")
        if velocity_signal > 1.5:
            reasons.append("High Velocity / Smurfing Anomaly")
        if amount > 50000:
            reasons.append("High-Value Cross-Border Wire Threshold")
        if not reasons:
            reasons.append("Deep Sovereign Latent Representation Anomaly")
        alert_reason = " | ".join(reasons)

    evaluated_by = f"SovereignAMLClassifier ({simulation_id if simulation_id else 'Latest Global FedAvg'})"

    return {
        "risk_score": round(risk_score, 4),
        "is_flagged": is_flagged,
        "confidence": round(confidence, 4),
        "alert_reason": alert_reason,
        "typology_indicators": typology_indicators,
        "features": feat_vec.tolist(),
        "evaluated_by": evaluated_by
    }
