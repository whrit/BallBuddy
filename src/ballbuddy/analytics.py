"""Cloud-backed analytical query: materialize verified parquet into temporary scratch."""

from pathlib import Path
from tempfile import TemporaryDirectory


def query_parquet(store, sha, sql="SELECT * FROM dataset LIMIT 20"):
    import duckdb

    # Operator-controlled SQL; local DuckDB only. Only trusted operator SQL is permitted; not an untrusted query service.
    with TemporaryDirectory(prefix="ballbuddy-parquet-") as d:
        p = Path(d) / "dataset.parquet"
        p.write_bytes(store.get(sha))
        con = duckdb.connect(config={"enable_external_access": True})
        try:
            con.read_parquet(str(p)).create_view("dataset")
            # Restrict to a single SELECT; do not expose via public server.
            if not sql.strip().lower().startswith(
                "select "
            ) or ";" in sql.rstrip().rstrip(";"):
                raise ValueError("single SELECT required")
            return con.execute(sql).fetchdf().to_dict("records")
        finally:
            con.close()
