from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, ConfigDict, FiniteFloat, field_validator


class TransactionScoreRequest(BaseModel):
    transaction_ref: Optional[str] = Field(default=None, max_length=100, description="Transaction Reference ID")
    amount: float = Field(default=25000.0, ge=0.0, description="Transaction amount in USD")
    channel: str = Field(default="SWIFT/WIRE", max_length=50, description="Transaction payment channel (e.g., SWIFT, Crypto, POS)")
    jurisdiction: str = Field(default="Cross-Border", max_length=50, description="Origin/Destination Jurisdiction")
    features: Optional[List[FiniteFloat]] = Field(
        default=None,
        description="50-dimensional transaction feature vector (or leave empty to auto-synthesize from AML typology)"
    )
    typology_preset: Optional[str] = Field(
        default=None,
        description="Preset typology test: 'layering', 'smurfing', 'crypto_velocity', 'licit_retail', 'licit_wholesale'"
    )
    simulation_id: Optional[str] = Field(
        default=None,
        description="Optional simulation model ID to use for inference (uses latest trained model if omitted)"
    )

    @field_validator("features")
    @classmethod
    def validate_feature_vector(cls, value):
        if value is not None and len(value) != 50:
            raise ValueError("features must contain exactly 50 values")
        return value

    @field_validator("typology_preset")
    @classmethod
    def validate_typology_preset(cls, value):
        allowed = {"layering", "smurfing", "crypto_velocity", "licit_retail", "licit_wholesale"}
        if value is not None and value not in allowed:
            raise ValueError(f"typology_preset must be one of: {', '.join(sorted(allowed))}")
        return value


class TransactionScoreResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    transaction_ref: str
    amount: float
    channel: str
    jurisdiction: str
    risk_score: float = Field(description="AML Risk Probability between 0.0 and 1.0")
    is_flagged: bool = Field(description="True if risk exceeds decision threshold")
    confidence: float
    alert_reason: str
    typology_indicators: Dict[str, Any]
    timestamp: datetime
    evaluated_by: str


class HealthCheckResponse(BaseModel):
    status: str
    timestamp: datetime
    app_version: str
    database_connected: bool
    torch_version: str
    cuda_available: bool
    opacus_available: bool
