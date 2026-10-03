-- ==============================================================================
-- SOV-FEDAML: PostgreSQL Database Initialization Script
-- ==============================================================================

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Ensure timezone is UTC
SET timezone = 'UTC';

-- Log initialization
DO $$
BEGIN
    RAISE NOTICE 'SOV-FEDAML Database Initialized successfully at %', NOW();
END $$;
