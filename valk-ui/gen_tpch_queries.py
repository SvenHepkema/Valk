#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb

# Default output: site/data/tpch-queries.json relative to this script.
DEFAULT_OUT = Path(__file__).resolve().parent / "site" / "data" / "tpch-queries.json"


def build_queries() -> dict[str, str]:
    con = duckdb.connect()
    con.execute("INSTALL tpch; LOAD tpch;")
    rows = con.execute(
        "SELECT query_nr, query FROM tpch_queries() ORDER BY query_nr"
    ).fetchall()
    queries = {str(nr): sql for nr, sql in rows}

    # The query view assumes exactly the 22 canonical queries, keyed "1".."22".
    expected = {str(n) for n in range(1, 23)}
    missing = expected - queries.keys()
    if missing:
        raise SystemExit(f"tpch_queries() did not return queries: {sorted(missing)}")
    if any(not sql.strip() for sql in queries.values()):
        raise SystemExit("tpch_queries() returned an empty query body")
    return queries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"output path (default: {DEFAULT_OUT})",
    )
    args = ap.parse_args()

    queries = build_queries()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Keys sorted numerically so the file diffs cleanly across regenerations.
    ordered = {str(n): queries[str(n)] for n in range(1, 23)}
    args.out.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {len(ordered)} queries -> {args.out}")


if __name__ == "__main__":
    main()
