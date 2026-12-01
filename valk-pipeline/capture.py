import dataclasses
import enum
import hashlib
import logging
from dataclasses import dataclass
from typing import Any

SEQUENCE_SEPARATOR = "\x1f"


class Profiler(enum.Enum):
    NONE = "none"
    NSYS = "nsys"
    NCU = "ncu"
    NCU_ROOFLINE = "ncu_roofline"


@dataclass(frozen=True)
class CaptureInfo:
    profiler: Profiler
    metrics: str | None
    sample: int


CAPTURE_KEYS = frozenset(f.name for f in dataclasses.fields(CaptureInfo))


def parse_profiler(metadata: dict[str, Any]) -> Profiler | None:
    raw_profiler = metadata.get("profiler")
    metrics = metadata.get("metrics")

    if raw_profiler == "none":
        return Profiler.NONE
    if raw_profiler == "nsys":
        return Profiler.NSYS
    if raw_profiler == "ncu":
        return Profiler.NCU
    if raw_profiler == "ncu_roofline":
        return Profiler.NCU_ROOFLINE

    logging.warning(f"Unknown profiler value: {raw_profiler!r}")
    return None


def parse_capture_info(metadata: dict[str, Any]) -> CaptureInfo | None:
    profiler = parse_profiler(metadata)
    if profiler is None:
        return None

    return CaptureInfo(
        profiler=profiler,
        metrics=metadata.get("metrics"),
        sample=metadata.get("sample", 1),
    )


def identity_key(metadata: dict[str, Any]) -> frozenset[tuple[str, Any]]:
    return frozenset((k, v) for k, v in metadata.items() if k not in CAPTURE_KEYS)


def kernel_sequence(kernel_names: list[str]) -> str:
    return SEQUENCE_SEPARATOR.join(kernel_names)


def run_signature(identity: frozenset[tuple[str, Any]], sequence: str) -> int:
    identity_part = SEQUENCE_SEPARATOR.join(f"{k}={v}" for k, v in sorted(identity))
    payload = f"{identity_part}{SEQUENCE_SEPARATOR}{sequence}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")
