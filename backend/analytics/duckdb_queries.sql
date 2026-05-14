-- duckdb_queries.sql
-- Example queries for DuckDB analytics

SELECT 
    date_trunc('day', date) AS day,
    AVG(sentiment) AS average_sentiment
FROM journals
GROUP BY day
ORDER BY day;
