from dataclasses import dataclass
from pathlib import Path

import polars as pl


@dataclass(frozen=True)
class TablePolicy:
    sort_columns: bool = True
    only_keep_unique: bool = False


TABLE_POLICIES: dict[str, TablePolicy] = {
    "system": TablePolicy(sort_columns=False, only_keep_unique=True),
}


def policy_for(name: str) -> TablePolicy:
    return TABLE_POLICIES.get(name, TablePolicy())


def write_tables(dir_path: Path, tables: dict[str, pl.DataFrame]) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.write_parquet(dir_path / f"{name}.parquet", compression="lz4")


def read_tables(dir_path: Path) -> dict[str, pl.DataFrame]:
    return {path.stem: pl.read_parquet(path) for path in sorted(dir_path.glob("*.parquet"))}


def union_tables(table_sets: list[dict[str, pl.DataFrame]]) -> dict[str, pl.DataFrame]:
    frames_by_name: dict[str, list[pl.DataFrame]] = {}

    for tables in table_sets:
        for name, df in tables.items():
            frames_by_name.setdefault(name, []).append(df)

    result = {}
    for name, frames in frames_by_name.items():
        policy = policy_for(name)
        df = pl.concat(frames, how="diagonal_relaxed")

        if policy.sort_columns:
            df = df.select(sorted(df.columns))
        if policy.only_keep_unique:
            df = df.unique()

        result[name] = df

    return result
