import os
from sys import stderr
import uuid
from dataclasses import dataclass, field

import polars as pl

from abc import ABC, abstractmethod


@dataclass
class TableEntry:
    df: pl.DataFrame
    sort_columns: bool = True
    only_keep_unique: bool = False

    def get_table_parameters(self) -> dict:
        return {
            "only_keep_unique": self.only_keep_unique,
            "sort_columns": self.sort_columns,
        }


@dataclass
class Table:
    only_keep_unique: bool
    sort_columns: bool

    def entry_matches(self, entry: TableEntry) -> bool:
        matches = True
        matches &= self.only_keep_unique == entry.only_keep_unique
        matches &= self.sort_columns == entry.sort_columns
        return matches

    @abstractmethod
    def __len__(self) -> int:
        pass

    @property
    @abstractmethod
    def entries(self) -> list[TableEntry]:
        pass

    @abstractmethod
    def impl_add_entry(self, entry: TableEntry):
        pass

    def add_entry(self, entry: TableEntry):
        if self.sort_columns:
            entry.df = entry.df.select(sorted(entry.df.columns))

        assert self.entry_matches(entry)

        self.impl_add_entry(entry)

    def create_df(self) -> pl.DataFrame:
        columns = set(c for e in self.entries for c in e.df.columns)
        nulled_columns = set()
        for e in self.entries:
            if len(e.df.columns) != len(columns):
                for c in columns:
                    if c not in e.df.columns:
                        nulled_columns.add(c)

        for c in nulled_columns:
            print(
                f"Column {c} did not exist in all dfs.",
                file=stderr,
            )

        df = pl.concat([e.df for e in self.entries], how="diagonal")

        if self.sort_columns:
            df = df.select(sorted(df.columns))

        if self.only_keep_unique:
            df = df.unique()

        return df


@dataclass
class MemoryTable(Table):
    _entries: list[TableEntry] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    def impl_add_entry(self, entry: TableEntry):
        self.entries.append(entry)

    @property
    def entries(self) -> list[TableEntry]:
        return self.entries


@dataclass
class DiskTable(Table):
    path: str
    _disk_entries: list[dict] = field(default_factory=list)
    _cached_entries: list[TableEntry] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    def _get_path_for_id(self, id: str):
        return os.path.join(self.path, f"{id}.parquet")

    def impl_add_entry(self, entry: TableEntry):
        id = str(uuid.uuid4().int)
        entry.df.write_parquet(self._get_path_for_id(id))
        self._disk_entries.append(
            {
                "id": id,
                "sort_columns": entry.sort_columns,
                "only_keep_unique": entry.only_keep_unique,
            }
        )

    @property
    def entries(self) -> list:
        need_to_update_cache = len(self._disk_entries) != len(self._cached_entries)

        if need_to_update_cache:
            self._cached_entries = []

            for x in self._disk_entries:
                df = pl.read_parquet(self._get_path_for_id(x["id"]))
                self._cached_entries.append(
                    TableEntry(
                        df=df,
                        sort_columns=x["sort_columns"],
                        only_keep_unique=x["only_keep_unique"],
                    )
                )

        return self._cached_entries


class DataLake(ABC):
    @abstractmethod
    def add(self, commit: dict[str, TableEntry]):
        pass

    @abstractmethod
    def save(self, dir_path: str):
        pass


class MemoryDataLake:
    store: dict[str, MemoryTable]

    def __init__(self) -> None:
        self.store = {}

    def add(self, commit: dict[str, TableEntry]):
        for table, entry in commit.items():
            if table not in self.store:
                self.store[table] = MemoryTable(**entry.get_table_parameters())

            self.store[table].add_entry(entry)

    def save(self, dir_path: str):
        for key, store_entry in self.store.items():
            store_entry.create_df().write_parquet(
                os.path.join(dir_path, f"{key}.parquet"), compression="lz4"
            )


class DiskDataLake:
    path: str
    store: dict[str, DiskTable]

    def __init__(self, path: str) -> None:
        self.path = path
        self.store = {}

    def add(self, commit: dict[str, TableEntry]):
        for table, entry in commit.items():
            if table not in self.store:
                self.store[table] = DiskTable(**entry.get_table_parameters(), path=self.path)

            self.store[table].add_entry(entry)

    def save(self, dir_path: str):
        for key, store_entry in self.store.items():
            store_entry.create_df().write_parquet(
                os.path.join(dir_path, f"{key}.parquet"), compression="lz4"
            )
