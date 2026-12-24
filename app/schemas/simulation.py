from datetime import datetime
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field, ConfigDict


class SimulationCreateRequest(BaseModel):
    name: str = Field(default="SOV-FEDAML Experiment", max_length=255, description="Experiment Name")
    seeds: List[int] = Field(default=[42], max_length=3, description="Up to 3 random seeds per simulation")
    alpha: float = Field(default=0.5, ge=0.01, le=100.0, description="Dirichlet non-IID concentration parameter")
    rounds: int = Field(default=20, ge=1, le=50, description="Number of federated communication rounds")
    epochs: int = Field(default=2, ge=1, le=5, description="Local training epochs per client per round")
    lr: float = Field(default=0.005, gt=0.0, le=1.0, description="Local learning rate")
    dp_mode: Literal["opacus", "client_dp", "none"] = Field(default="opacus", description="DP mechanism")
    noise_multiplier: float = Field(default=0.5, ge=0.0, le=10.0, description="Gaussian noise scale sigma")
    max_grad_norm: float = Field(default=1.0, gt=0.0, le=50.0, description="Gradient L2 clipping norm C")
    target_delta: float = Field(default=1e-5, gt=0.0, le=0.1, description="DP target delta")
    num_nodes: int = Field(default=5000, ge=100, le=20000, description="Total synthetic transaction nodes")
    num_banks: int = Field(default=5, ge=2, le=20, description="Number of sovereign bank silos")


class BankSiloResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    bank_index: int
    short_name: str
    name: str
    institution_type: Optional[str] = None
    num_nodes: int
    num_illicit: int
    fraud_rate: float


class RoundMetricResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    round_number: int
    seed: Optional[int] = None
    f1: float
    precision: float
    recall: float
    fnr: float
    pr_auc: float
    roc_auc: float
    epsilon: float


class SimulationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    status: str
    seeds: List[int]
    alpha: float
    rounds: int
    epochs: int
    lr: float
    dp_mode: str
    noise_multiplier: float
    max_grad_norm: float
    num_nodes: int
    num_banks: int
    final_metrics: Optional[Dict[str, Any]] = None
    isolated_baseline: Optional[Dict[str, Any]] = None
    plot_path: Optional[str] = None
    created_at: datetime
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None


class SimulationDetailResponse(SimulationResponse):
    bank_silos: List[BankSiloResponse] = []
    rounds_data: List[RoundMetricResponse] = []
    aggregated_history: Optional[Dict[str, Any]] = None
