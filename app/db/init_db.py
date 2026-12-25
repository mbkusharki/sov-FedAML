import logging
from sqlalchemy import inspect, text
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
            # create_all does not add columns to tables in an existing database.
            for table_name in ("simulations", "transaction_audits"):
                columns = await conn.run_sync(
                    lambda sync_conn, table=table_name: {
                        item["name"] for item in inspect(sync_conn).get_columns(table)
                    }
                )
                if "owner_id" not in columns:
                    await conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN owner_id VARCHAR(255)"))
                    await conn.execute(text(f"CREATE INDEX ix_{table_name}_owner_id ON {table_name} (owner_id)"))
            logger.info("Database tables verified / created successfully.")
    except Exception as e:
        logger.error(f"Error during database initialization: {e}")
        raise e
