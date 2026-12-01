import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

METADATA_FILENAME = "benchmark-metadata.json"


@dataclass(frozen=True)
class BenchmarkDir:
    path: Path
    source_dir: str
    tag: str
    metadata: dict[str, Any]


def load_benchmark_dir(path: Path, source_dir: str) -> BenchmarkDir | None:
    metadata_path = path / METADATA_FILENAME

    try:
        metadata = json.loads(metadata_path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        logging.warning(f"Could not read metadata for {path}: {e}")
        return None

    return BenchmarkDir(path=path, source_dir=source_dir, tag=path.name, metadata=metadata)


def discover_benchmark_dirs(input_root: Path) -> list[BenchmarkDir]:
    source_dir = input_root.name
    benchmark_dirs = []

    for candidate in sorted(input_root.iterdir()):
        if not candidate.is_dir():
            continue
        if not (candidate / METADATA_FILENAME).is_file():
            continue

        benchmark_dir = load_benchmark_dir(candidate, source_dir)
        if benchmark_dir is not None:
            benchmark_dirs.append(benchmark_dir)

    return benchmark_dirs
