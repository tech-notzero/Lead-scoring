-- ============================================================================
-- Lead Scoring Project - SQLite schema
--
-- Stores the closed-lead dataset used for training and KPI analytics.
-- The generator (src/generate_data.py) writes data/leads.csv; the loader
-- (src/database.py) executes this schema and bulk-loads the CSV.
-- ============================================================================

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS leads;

CREATE TABLE leads (
    lead_id                TEXT    PRIMARY KEY,   -- e.g. LD-000001
    created_date           DATE    NOT NULL,      -- ISO date the lead entered CRM
    lead_source            TEXT    NOT NULL,      -- acquisition channel
    industry               TEXT    NOT NULL,
    company_size           TEXT    NOT NULL,      -- employee band
    job_seniority          TEXT    NOT NULL,      -- contact seniority
    region                 TEXT    NOT NULL,
    monthly_website_visits INTEGER NOT NULL CHECK (monthly_website_visits >= 0),
    emails_opened          INTEGER NOT NULL CHECK (emails_opened >= 0),
    pages_viewed           INTEGER NOT NULL CHECK (pages_viewed >= 0),
    time_on_site_minutes   REAL    NOT NULL CHECK (time_on_site_minutes >= 0),
    downloaded_whitepaper  INTEGER NOT NULL CHECK (downloaded_whitepaper IN (0, 1)),
    attended_webinar       INTEGER NOT NULL CHECK (attended_webinar IN (0, 1)),
    had_discovery_call     INTEGER NOT NULL CHECK (had_discovery_call IN (0, 1)),
    requested_demo         INTEGER NOT NULL CHECK (requested_demo IN (0, 1)),
    email_verified         INTEGER NOT NULL CHECK (email_verified IN (0, 1)),
    mql_qualified          INTEGER NOT NULL CHECK (mql_qualified IN (0, 1)),   -- marketing qualified
    sql_qualified          INTEGER NOT NULL CHECK (sql_qualified IN (0, 1)),   -- sales accepted
    sales_cycle_days       INTEGER NOT NULL CHECK (sales_cycle_days >= 0),    -- creation -> final outcome
    marketing_cost_usd     REAL    NOT NULL CHECK (marketing_cost_usd >= 0),  -- spend attributed to lead
    converted              INTEGER NOT NULL CHECK (converted IN (0, 1))       -- target: deal won
);

-- Analytical access patterns: filter by channel, outcome, date, funnel stage.
CREATE INDEX idx_leads_source    ON leads (lead_source);
CREATE INDEX idx_leads_converted ON leads (converted);
CREATE INDEX idx_leads_date      ON leads (created_date);
CREATE INDEX idx_leads_funnel    ON leads (mql_qualified, sql_qualified);
