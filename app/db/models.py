import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    String,
    Integer,
    Float,
    Boolean,
    DateTime,
    Text,
    JSON,
    ForeignKey,
    Enum as SQLEnum,
)
from sqlalchemy.orm import relationship
import enum

from app.db.session import Base


class SimulationStatus(str, enum.Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


def utc_now():
    return datetime.now(timezone.utc)


class Simulation(Base):
    __tablename__ = "simulations"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    owner_id = Column(String(255), nullable=True, index=True)
    bank_id = Column(String(255), nullable=False, default="local-bank", index=True)
    name = Column(String(255), nullable=False)
    status = Column(SQLEnum(SimulationStatus), default=SimulationStatus.PENDING, index=True)
    
    # Configuration
    seeds = Column(JSON, nullable=False, default=[42])
    alpha = Column(Float, nullable=False, default=0.5)
    rounds = Column(Integer, nullable=False, default=20)
    epochs = Column(Integer, nullable=False, default=2)
    lr = Column(Float, nullable=False, default=0.005)
    dp_mode = Column(String(50), nullable=False, default="opacus")
    noise_multiplier = Column(Float, nullable=False, default=0.5)
    max_grad_norm = Column(Float, nullable=False, default=1.0)
    target_delta = Column(Float, nullable=False, default=1e-5)
    num_nodes = Column(Integer, nullable=False, default=5000)
    num_banks = Column(Integer, nullable=False, default=5)

    # Aggregated or Final Results
    final_metrics = Column(JSON, nullable=True)
    isolated_baseline = Column(JSON, nullable=True)
    aggregated_history = Column(JSON, nullable=True)
    
    # Output file paths
    plot_path = Column(String(512), nullable=True)
    json_path = Column(String(512), nullable=True)
    model_weights_path = Column(String(512), nullable=True)
    error_message = Column(Text, nullable=True)

    # Timestamps
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    # Relationships
    rounds_data = relationship("SimulationRound", back_populates="simulation", cascade="all, delete-orphan", order_by="SimulationRound.round_number")
    bank_silos = relationship("BankSilo", back_populates="simulation", cascade="all, delete-orphan")
    transactions = relationship("TransactionAudit", back_populates="simulation")


class SimulationRound(Base):
    __tablename__ = "simulation_rounds"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    simulation_id = Column(String(36), ForeignKey("simulations.id", ondelete="CASCADE"), nullable=False, index=True)
    round_number = Column(Integer, nullable=False, index=True)
    seed = Column(Integer, nullable=True)

    # Metric scores
    f1 = Column(Float, nullable=False)
    precision = Column(Float, nullable=False)
    recall = Column(Float, nullable=False)
    fnr = Column(Float, nullable=False)
    pr_auc = Column(Float, nullable=False)
    roc_auc = Column(Float, nullable=False)
    epsilon = Column(Float, default=0.0)

    created_at = Column(DateTime(timezone=True), default=utc_now)

    # Relationship
    simulation = relationship("Simulation", back_populates="rounds_data")


class BankSilo(Base):
    __tablename__ = "bank_silos"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    simulation_id = Column(String(36), ForeignKey("simulations.id", ondelete="CASCADE"), nullable=False, index=True)
    bank_index = Column(Integer, nullable=False)
    short_name = Column(String(50), nullable=False)
    name = Column(String(255), nullable=False)
    institution_type = Column(String(255), nullable=True)
    num_nodes = Column(Integer, nullable=False)
    num_illicit = Column(Integer, nullable=False)
    fraud_rate = Column(Float, nullable=False)

    # Relationship
    simulation = relationship("Simulation", back_populates="bank_silos")


class TransactionAudit(Base):
    __tablename__ = "transaction_audits"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    owner_id = Column(String(255), nullable=True, index=True)
    bank_id = Column(String(255), nullable=False, default="local-bank", index=True)
    simulation_id = Column(String(36), ForeignKey("simulations.id", ondelete="SET NULL"), nullable=True, index=True)
    transaction_ref = Column(String(100), nullable=False, index=True)
    amount = Column(Float, nullable=False)
    channel = Column(String(50), nullable=False, default="SWIFT/WIRE")
    jurisdiction = Column(String(50), nullable=False, default="Cross-Border")
    
    # 50-dimensional feature vector or feature summary
    features = Column(JSON, nullable=False)
    
    # Prediction results
    risk_score = Column(Float, nullable=False)
    is_flagged = Column(Boolean, nullable=False)
    confidence = Column(Float, nullable=False)
    typology_indicators = Column(JSON, nullable=True)
    alert_reason = Column(String(255), nullable=True)

    timestamp = Column(DateTime(timezone=True), default=utc_now, index=True)

    # Relationship
    simulation = relationship("Simulation", back_populates="transactions")
