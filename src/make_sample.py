"""Keep about 10% of USERS (not rows), so each user's history stays complete."""
from pathlib import Path

import duckdb

RAW = Path("data/criteo_attribution_dataset.tsv.gz")
OUT = Path("data/sample.parquet")

if not RAW.exists():
    raise SystemExit(f"File not found: {RAW}. Put the downloaded file in the data folder.")

con = duckdb.connect()
con.execute(
    f"""
    COPY (
        SELECT *, CAST(floor(timestamp / 86400) AS INTEGER) + 1 AS day
        FROM read_csv('{RAW.as_posix()}', delim='\t', header=true)
        WHERE hash(uid) % 10 = 0
    ) TO '{OUT.as_posix()}' (FORMAT parquet)
    """
)

print(
    con.execute(
        f"""
        SELECT count(*) AS impressions,
               count(DISTINCT uid) AS users,
               count(DISTINCT campaign) AS campaigns,
               sum(click) AS clicks,
               min(day) AS first_day,
               max(day) AS last_day
        FROM '{OUT.as_posix()}'
        """
    ).df().T.to_string(header=False)
)