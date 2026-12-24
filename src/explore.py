"""First look at the data. Every question is answered with one SQL query."""
import duckdb

con = duckdb.connect()
con.execute("CREATE VIEW ads AS SELECT * FROM 'data/sample.parquet'")


def show(title, sql):
    print(f"\n=== {title} ===")
    print(con.execute(sql).df().to_string(index=False))


show("1. Exact duplicate rows", """
    SELECT (SELECT count(*) FROM ads)
         - (SELECT count(*) FROM (SELECT DISTINCT * FROM ads)) AS duplicate_rows
""")

show("2. Conversion rate: clicked ads and not clicked ads", """
    SELECT click, count(*) AS impressions, sum(conversion) AS rows_with_conversion,
           round(100.0 * avg(conversion), 2) AS conversion_pct
    FROM ads GROUP BY click ORDER BY click
""")

show("3. Is one sale counted on many rows?", """
    SELECT count(*) AS rows_with_conversion,
           count(DISTINCT conversion_id) AS different_sales,
           round(1.0 * count(*) / count(DISTINCT conversion_id), 2) AS rows_per_sale
    FROM ads WHERE conversion = 1
""")

show("4. Clicks and conversion rate by day", """
    SELECT day, count(*) AS clicks, round(100.0 * avg(conversion), 2) AS conversion_pct
    FROM ads WHERE click = 1 GROUP BY day ORDER BY day
""")

show("5. Days between a click and its sale", """
    SELECT round(quantile_cont(delay, 0.50), 2) AS half_within_days,
           round(quantile_cont(delay, 0.90), 2) AS ninety_pct_within_days,
           round(max(delay), 2) AS longest
    FROM (SELECT (conversion_timestamp - timestamp) / 86400.0 AS delay
          FROM ads WHERE click = 1 AND conversion = 1)
""")

show("6. Leakage check: how often is each column filled in? (clicked ads, %)", """
    SELECT conversion,
           round(100.0 * avg((conversion_timestamp <> -1)::INT), 1) AS conv_timestamp,
           round(100.0 * avg((conversion_id <> -1)::INT), 1) AS conv_id,
           round(100.0 * avg((attribution = 1)::INT), 1) AS attribution,
           round(100.0 * avg((click_pos <> -1)::INT), 1) AS click_pos,
           round(100.0 * avg((click_nb <> -1)::INT), 1) AS click_nb,
           round(100.0 * avg((cpo > 0)::INT), 1) AS cpo,
           round(100.0 * avg((time_since_last_click <> -1)::INT), 1) AS since_last_click
    FROM ads WHERE click = 1 GROUP BY conversion ORDER BY conversion
""")