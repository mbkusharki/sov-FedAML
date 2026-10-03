import logging
from app.db.session import engine, Base
# Import models so Base.metadata knows about all tables
from app.db.models import Simulation, SimulationRound, BankSilo, TransactionAudit

logger = logging.getLogger(__name__)


async def init_db():
    """
    Creates all tables in PostgreSQL if they do not exist.
    """
    try:
        async with engine.begin() as conn:
            logger.info("Verifying PostgreSQL database tables...")
            await conn.run_sync(Base.metadata.create_all)
            logger.info("Database tables verified / created successfully.")
    except Exception as e:
        logger.error(f"Error during database initialization: {e}")
        raise e
