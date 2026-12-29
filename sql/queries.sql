-- ============================================================================
-- Lead Scoring Project - Named analytical queries
--
-- Each section starts with a "-- name: <id>" marker and holds one statement.
-- src/database.py parses this file and exposes each section as
-- database.run_query("<id>") -> pandas.DataFrame, so this file is the single
-- source of truth for the business KPIs (conversion rate, CAC, sales-cycle
-- duration, qualified leads).
-- ============================================================================

-- name: kpi_overview
-- Headline KPIs for the executive overview page.
SELECT
    COUNT(*)                                                            AS total_leads,
    SUM(converted)                                                      AS leads_won,
    ROUND(100.0 * SUM(converted) / COUNT(*), 2)                        AS conversion_rate_pct,
    SUM(mql_qualified)                                                  AS mql_leads,
    SUM(sql_qualified)                                                  AS sql_leads,
    ROUND(100.0 * SUM(sql_qualified) / NULLIF(SUM(mql_qualified), 0), 2)
                                                                        AS mql_to_sql_pct,
    ROUND(SUM(marketing_cost_usd) / NULLIF(SUM(converted), 0), 2)       AS blended_cac_usd,
    ROUND(AVG(CASE WHEN converted = 1 THEN sales_cycle_days END), 1)    AS avg_sales_cycle_won_days,
    ROUND(AVG(marketing_cost_usd), 2)                                   AS avg_cost_per_lead_usd,
    ROUND(SUM(marketing_cost_usd), 0)                                   AS total_spend_usd
FROM leads;

-- name: conversion_by_source
-- Channel scorecard: volume, conversion rate, cost per lead, CAC, cycle.
SELECT
    lead_source,
    COUNT(*)                                                            AS leads,
    SUM(converted)                                                      AS won,
    ROUND(100.0 * SUM(converted) / COUNT(*), 2)                          AS conversion_rate_pct,
    ROUND(AVG(marketing_cost_usd), 2)                                   AS cost_per_lead_usd,
    ROUND(SUM(marketing_cost_usd) / NULLIF(SUM(converted), 0), 2)       AS cac_usd,
    ROUND(AVG(CASE WHEN converted = 1 THEN sales_cycle_days END), 1)    AS avg_cycle_won_days
FROM leads
GROUP BY lead_source
ORDER BY conversion_rate_pct DESC;

-- name: monthly_trend
-- Monthly lead volume, conversion rate and marketing spend.
SELECT
    strftime('%Y-%m', created_date)                                     AS month,
    COUNT(*)                                                            AS leads,
    SUM(converted)                                                      AS won,
    ROUND(100.0 * SUM(converted) / COUNT(*), 2)                          AS conversion_rate_pct,
    ROUND(SUM(marketing_cost_usd), 0)                                   AS marketing_spend_usd
FROM leads
GROUP BY month
ORDER BY month;

-- name: conversion_by_industry
SELECT
    industry,
    COUNT(*)                                   AS leads,
    SUM(converted)                             AS won,
    ROUND(100.0 * SUM(converted) / COUNT(*), 2) AS conversion_rate_pct
FROM leads
GROUP BY industry
ORDER BY conversion_rate_pct DESC;

-- name: conversion_by_seniority
SELECT
    job_seniority,
    COUNT(*)                                   AS leads,
    SUM(converted)                             AS won,
    ROUND(100.0 * SUM(converted) / COUNT(*), 2) AS conversion_rate_pct
FROM leads
GROUP BY job_seniority
ORDER BY conversion_rate_pct DESC;

-- name: conversion_by_size
SELECT
    company_size,
    COUNT(*)                                   AS leads,
    SUM(converted)                             AS won,
    ROUND(100.0 * SUM(converted) / COUNT(*), 2) AS conversion_rate_pct
FROM leads
GROUP BY company_size
ORDER BY conversion_rate_pct DESC;

-- name: conversion_by_region
SELECT
    region,
    COUNT(*)                                   AS leads,
    SUM(converted)                             AS won,
    ROUND(100.0 * SUM(converted) / COUNT(*), 2) AS conversion_rate_pct
FROM leads
GROUP BY region
ORDER BY conversion_rate_pct DESC;

-- name: engagement_by_outcome
-- Average behaviour of won vs lost leads (engagement signal check).
SELECT
    converted,
    COUNT(*)                                AS leads,
    ROUND(AVG(monthly_website_visits), 2)    AS avg_visits,
    ROUND(AVG(emails_opened), 2)             AS avg_emails_opened,
    ROUND(AVG(pages_viewed), 2)              AS avg_pages_viewed,
    ROUND(AVG(time_on_site_minutes), 2)      AS avg_time_on_site,
    ROUND(100.0 * AVG(downloaded_whitepaper), 1) AS pct_whitepaper,
    ROUND(100.0 * AVG(attended_webinar), 1)      AS pct_webinar,
    ROUND(100.0 * AVG(had_discovery_call), 1)    AS pct_discovery_call,
    ROUND(100.0 * AVG(requested_demo), 1)        AS pct_demo,
    ROUND(AVG(sales_cycle_days), 1)          AS avg_cycle_days
FROM leads
GROUP BY converted;

-- name: funnel_by_source
-- Funnel decomposition per channel: leads -> MQL -> SQL -> won.
SELECT
    lead_source,
    COUNT(*)                                   AS leads,
    SUM(mql_qualified)                         AS mql_leads,
    SUM(sql_qualified)                         AS sql_leads,
    SUM(converted)                             AS won,
    ROUND(100.0 * SUM(mql_qualified) / COUNT(*), 1)                     AS mql_rate_pct,
    ROUND(100.0 * SUM(sql_qualified) / NULLIF(SUM(mql_qualified), 0), 1) AS mql_to_sql_pct,
    ROUND(100.0 * SUM(converted) / NULLIF(SUM(sql_qualified), 0), 1)     AS sql_to_won_pct
FROM leads
GROUP BY lead_source
ORDER BY won DESC;
