#!/usr/bin/env python3
"""Build the ``query-plan.json`` consumed by the profiler frontend
(``js/views/query-plan.js``) from data sourced out of the datalake parquet.

This module is a *library*. The preprocessing pass (``preprocess.py``) owns all
parquet I/O; it hands this module two already-parsed inputs and writes the dict
this module returns:

* ``plan`` -- the value of the ``plan`` column on the ``queries`` row for one
  ``(gpu, sf, query)`` partition, JSON-decoded into a dict of the shape
  ``{"name": ..., "repetition": ..., "plan": [ <node>, ... ]}``. Each node
  carries ``node_id``, ``node_type``, ``engine_type``, ``device_type``,
  ``node_properties`` and ``node_inputs`` (child node_ids, positionally aligned
  to input ports). The repetition is already chosen upstream -- there is exactly
  one block per row.

* ``operator_stats`` -- the rows of the per-partition ``operators`` table
  (already filtered to this partition) as plain dicts. Each row links to a plan
  node by ``node_id`` and carries ``operator_id``, ``physical_operator``, and
  the flat port row counts ``num_rows_input_port_0`` /
  ``num_rows_input_port_1`` / ``num_rows_output_port_0``.

* ``nsys_regions`` -- the per-partition ``nsys_operators`` rows as dicts. Each
  region links to a node by ``node_id`` and carries a ``start``/``end`` cycle
  pair; these apportion the query's total time across nodes.

Node metrics are exactly the plan's ``node_properties`` (``schema`` dropped),
plus a derived ``selectivity`` on filter nodes and the per-node ``time``. The
operator type/id and the edge row counts come from ``operators``. Per-node time
is the query's total execution time split by each node's share of executed
cycles: a node's busy cycles are the sum of region ``(end - start)``, divided by
the full cycle span ``max(all ends) - min(all starts)``.

Invariants are checked with ``assert`` -- broken assumptions fail loud rather
than producing a silently-wrong plan. The caller is expected to treat a raised
exception as "skip query-plan.json for this partition", not as a fatal error.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

# ---------------------------------------------------------------------------
# Configuration -- edit these, do not regenerate them per run.
# ---------------------------------------------------------------------------

SCHEMA_VERSION: Final[int] = 1

# Placeholders for information the instrumentation does not yet carry.
#   target  -> per-node "device" key (sibling of "node_id")          [fallback]
#   table   -> source-node "table" key (from node_properties)        [fallback]
DUMMY_DEVICE: Final[str] = "gpu"
DUMMY_TABLE: Final[str] = "unknown_table"

ROOT_NODE_TYPE: Final[str] = "QUERY PLAN ROOT"

# Keyed on ``physical_operator`` (the underscore form, e.g. "TABLE_SOURCE") as
# it appears in the operators stats table -- NOT on the plan's spaced
# ``node_type`` ("TABLE SOURCE").
SOURCE_OPERATORS: Final[frozenset[str]] = frozenset({"TABLE_SOURCE"})
FILTER_OPERATORS: Final[frozenset[str]] = frozenset({"FILTER"})

# Property that must never surface in the plan view.
DROPPED_PROPERTY: Final[str] = "schema"


@dataclass(frozen=True)
class OpStyle:
    """Presentation for one physical operator: label, palette slot, colour."""

    label: str
    color_key: str
    color: str
    summary_metrics: tuple[str, ...] = ()  # shown when a node is collapsed


# Keyed by ``physical_operator``. Unknown operators get a title-cased label, the
# default colour, and -- per spec -- no summary metrics. No operator surfaces
# summary metrics: everything shows only in the expanded view.
OPERATOR_STYLE: Final[Mapping[str, OpStyle]] = {
    "HASH_JOIN": OpStyle("Join", "join", "#d62728"),
    "FILTER": OpStyle("Filter", "filter", "#1f77b4"),
    "PROJECT": OpStyle("Project", "project", "#2ca02c"),
    "GROUP_BY": OpStyle("Group By", "aggregate", "#ffce00"),
    "ORDER_BY": OpStyle("Order By", "sort", "#e377c2"),
    "TABLE_SOURCE": OpStyle("Table Source", "scan", "#8c564b"),
    "TABLE_SINK": OpStyle("Table Sink", "sink", "#9467bd"),
}
DEFAULT_COLOR_KEY: Final[str] = "default"
DEFAULT_COLOR: Final[str] = "#17becf"

# Optional metric-meta overrides. Any metric not listed is auto-described:
# label = title-cased key, format = "int" (or "duration" for time).
METRIC_META_OVERRIDES: Final[Mapping[str, dict[str, str]]] = {
    "time": {"label": "Time", "format": "duration"},
    "include_columns": {"label": "Columns", "format": "str"},
    # selectivity = filter output rows / input rows, in [0, 1]. NOTE: confirm
    # "float" is a format your query-plan.js understands; adjust this one token
    # if not (known-good formats elsewhere: "int", "duration", "str").
    "selectivity": {"label": "Selectivity", "format": "float"},
}


def _prettify(key: str) -> str:
    """``output_rows`` -> ``Output Rows``."""
    return " ".join(word.capitalize() for word in key.split("_"))


# ---------------------------------------------------------------------------
# Parsed model (frozen, validated on construction).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanNode:
    node_id: int
    node_type: str
    node_inputs: tuple[int, ...]  # child node_ids, positionally aligned to ports
    device_type: str
    engine_type: str
    table: str | None
    metrics: dict[str, str]  # node_properties, schema dropped, lists flattened

    @property
    def is_root(self) -> bool:
        return self.node_type == ROOT_NODE_TYPE


@dataclass(frozen=True)
class QueryBlock:
    name: str
    repetition: int
    nodes: tuple[PlanNode, ...]  # includes the QUERY PLAN ROOT


@dataclass(frozen=True)
class OperatorStat:
    node_id: int
    operator_id: int
    physical_operator: str
    # Positional input-port row counts (port 0, then port 1), trailing nulls
    # dropped so the length equals the node's real input-port count.
    input_port_rows: tuple[int, ...]
    output_rows: int | None  # num_rows_output_port_0 (may be null, e.g. a sink)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _parse_plan_node(raw: Mapping[str, Any]) -> PlanNode:
    properties: Mapping[str, Any] = raw.get("node_properties") or {}
    table = properties.get("table")

    metrics: dict[str, str] = {}
    for key, value in properties.items():
        if key == DROPPED_PROPERTY:
            continue
        if isinstance(value, dict):
            # No scalar rendering for nested dicts; the plan has none today.
            continue
        if isinstance(value, list):
            metrics[key] = ", ".join(str(item) for item in value)
            continue
        metrics[key] = str(value)

    return PlanNode(
        node_id=int(raw["node_id"]),
        node_type=str(raw["node_type"]),
        node_inputs=tuple(int(i) for i in raw.get("node_inputs", ())),
        device_type=str(raw.get("device_type", "")),
        engine_type=str(raw.get("engine_type", "")),
        table=str(table) if table is not None else None,
        metrics=metrics,
    )


def parse_plan(plan: Mapping[str, Any]) -> QueryBlock:
    """Turn one decoded ``plan`` column value into a validated :class:`QueryBlock`."""
    nodes = tuple(_parse_plan_node(node) for node in plan["plan"])
    assert nodes, "the plan contains no nodes"
    return QueryBlock(
        name=str(plan["name"]),
        repetition=int(plan["repetition"]),
        nodes=nodes,
    )


def _opt_int(value: Any) -> int | None:
    return int(value) if value is not None else None


def _parse_operator_stat(row: Mapping[str, Any]) -> OperatorStat:
    port0 = _opt_int(row.get("num_rows_input_port_0"))
    port1 = _opt_int(row.get("num_rows_input_port_1"))
    # Positional, trailing nulls dropped: () for a source, (p0,) for a unary
    # operator, (p0, p1) for a binary operator (join).
    input_port_rows = tuple(p for p in (port0, port1) if p is not None)
    return OperatorStat(
        node_id=int(row["node_id"]),
        operator_id=int(row["operator_id"]),
        physical_operator=str(row["physical_operator"]),
        input_port_rows=input_port_rows,
        output_rows=_opt_int(row.get("num_rows_output_port_0")),
    )


# ---------------------------------------------------------------------------
# Execution time (per-node share of the query total, by nsys region cycles)
# ---------------------------------------------------------------------------


def _node_cycles_from_regions(
    node_ids: frozenset[int],
    nsys_regions: Sequence[Mapping[str, Any]],
) -> dict[int, float]:
    """Split ``total_us`` across nodes by each node's share of executed cycles.

    Each nsys-operator region carries a ``start``/``end`` cycle pair. A node's
    busy cycles are the sum of ``(end - start)`` over all its regions; its share
    is ``node_cycles / total_cycles`` where ``total_cycles`` is the full cycle
    span ``max(all ends) - min(all starts)`` across every region. The node's
    time is ``share * total_us``.

    Nodes with no regions (e.g. a host-side sink) get 0 us. If there is no
    usable cycle data at all, fall back to an even split so the per-node times
    still sum to the query total.
    """
    if not node_ids:
        return {}

    node_cycles: dict[int, int] = {nid: 0 for nid in node_ids}
    starts: list[int] = []
    ends: list[int] = []
    for region in nsys_regions:
        start = region.get("start")
        end = region.get("end")
        if start is None or end is None:
            continue
        start, end = int(start), int(end)
        starts.append(start)
        ends.append(end)
        nid = region.get("node_id")
        if nid is not None and int(nid) in node_cycles:
            node_cycles[int(nid)] += end - start

    return {
        nid: node_cycles[nid] for nid in node_ids
    }


# ---------------------------------------------------------------------------
# Metadata blocks (palette / operatorTypes / metricMeta).
# ---------------------------------------------------------------------------


def _style_for(physical_operator: str) -> OpStyle:
    style = OPERATOR_STYLE.get(physical_operator)
    if style is not None:
        return style
    return OpStyle(
        label=_prettify(physical_operator),
        color_key=DEFAULT_COLOR_KEY,
        color=DEFAULT_COLOR,
    )


def _build_palette(types_present: Sequence[str]) -> dict[str, str]:
    palette = {DEFAULT_COLOR_KEY: DEFAULT_COLOR}
    for physical_operator in types_present:
        style = _style_for(physical_operator)
        palette[style.color_key] = style.color
    return palette


def _build_operator_types(types_present: Sequence[str]) -> dict[str, dict[str, Any]]:
    operator_types: dict[str, dict[str, Any]] = {}
    for physical_operator in types_present:
        style = _style_for(physical_operator)
        operator_types[physical_operator] = {
            "label": style.label,
            "colorKey": style.color_key,
            "summaryMetrics": list(style.summary_metrics),
        }
    return operator_types


def _build_metric_meta(metric_keys: Sequence[str]) -> dict[str, dict[str, str]]:
    meta: dict[str, dict[str, str]] = {}
    for key in metric_keys:
        if key in METRIC_META_OVERRIDES:
            meta[key] = dict(METRIC_META_OVERRIDES[key])
        else:
            meta[key] = {
                "label": _prettify(key),
                "format": "duration" if key == "time" else "int",
            }
    return meta


# ---------------------------------------------------------------------------
# Plan construction
# ---------------------------------------------------------------------------


def _node_id_str(node_id: int) -> str:
    # ASSUMPTION: `id` is plan-internal -- only `inputs[].from` and `root`
    # reference it. The frontend joins `operatorIds` (the real operator_id) to
    # external tables, never `id`. So "n<node_id>" is a safe, stable choice.
    return f"n{node_id}"


def _node_metrics(
    node: PlanNode, stat: OperatorStat, cycles: int
) -> dict[str, float | int | str]:
    # Metrics are the plan's node properties (schema already dropped) -- plus a
    # derived ``selectivity`` for filters, and the per-node ``time``.
    metrics: dict[str, float | int | str] = dict(node.metrics)
    if stat.physical_operator in FILTER_OPERATORS:
        in_rows = stat.input_port_rows[0] if stat.input_port_rows else None
        if in_rows and stat.output_rows is not None:
            metrics["selectivity"] = round(stat.output_rows / in_rows, 6)
    metrics["cycles"] = cycles
    return metrics


def build_query_plan(
    plan: Mapping[str, Any],
    operator_stats: Sequence[Mapping[str, Any]],
    nsys_regions: Sequence[Mapping[str, Any]],
    total_cycles: int,
) -> dict[str, Any]:
    """Build the ``query-plan.json`` dict for one query.

    ``plan`` is the decoded ``queries.plan`` value; ``operator_stats`` are the
    per-partition ``operators`` rows (port row counts + operator_id +
    physical_operator) as dicts; ``nsys_regions`` are the per-partition
    ``nsys_operators`` rows (``node_id`` + ``start``/``end`` cycles) used to
    apportion time; ``execution_time_ns`` is
    ``default_execution_time_cpu_counter_ns`` for the query.
    """
    block = parse_plan(plan)
    nodes_by_id = {n.node_id: n for n in block.nodes}

    roots = [n for n in block.nodes if n.is_root]
    assert len(roots) == 1, f"expected exactly 1 {ROOT_NODE_TYPE}; found {len(roots)}"
    root_node = roots[0]
    assert len(root_node.node_inputs) == 1, (
        f"{ROOT_NODE_TYPE} must have exactly 1 input; "
        f"found {len(root_node.node_inputs)}"
    )
    sink_node_id = root_node.node_inputs[0]
    assert sink_node_id in nodes_by_id, "root's child is not in the plan"

    # Executed (non-root) nodes, and the stats that match them by node_id.
    executed = [n for n in block.nodes if not n.is_root]
    node_ids = frozenset(n.node_id for n in executed)

    stats_by_node: dict[int, OperatorStat] = {}
    for raw in operator_stats:
        stat = _parse_operator_stat(raw)
        if stat.node_id not in node_ids:
            continue  # belongs to another query/partition
        assert stat.node_id not in stats_by_node, (
            f"two operator_statistics rows share node_id {stat.node_id}; "
            "node_ids must be unique within the plan"
        )
        stats_by_node[stat.node_id] = stat
    missing_stats = node_ids - stats_by_node.keys()
    assert not missing_stats, (
        f"no operator statistics for node_ids: {sorted(missing_stats)}"
    )

    cycles_by_node = _node_cycles_from_regions(node_ids, nsys_regions)

    out_nodes: list[dict[str, Any]] = []
    emitted_metric_keys: dict[str, None] = {}
    emitted_types: dict[str, None] = {}

    for node in executed:
        stat = stats_by_node[node.node_id]
        assert len(node.node_inputs) == len(stat.input_port_rows), (
            f"node {node.node_id}: {len(node.node_inputs)} plan inputs but "
            f"{len(stat.input_port_rows)} input ports with row counts"
        )

        inputs: list[dict[str, Any]] = []
        for index, child_id in enumerate(node.node_inputs):
            assert child_id in stats_by_node, (
                f"node {node.node_id} input {index} references unknown "
                f"child node {child_id}"
            )
            port_rows = stat.input_port_rows[index]
            child_out = stats_by_node[child_id].output_rows
            assert port_rows == child_out, (
                f"row mismatch on edge {child_id} -> {node.node_id}: "
                f"input port says {port_rows}, child output says {child_out}"
            )
            inputs.append({"from": _node_id_str(child_id), "rows": port_rows})

        metrics = _node_metrics(node, stat, cycles_by_node[node.node_id])
        for key in metrics:
            emitted_metric_keys.setdefault(key, None)
        emitted_types.setdefault(stat.physical_operator, None)

        out_node: dict[str, Any] = {
            "id": _node_id_str(node.node_id),
            "type": stat.physical_operator,
            "target": (node.device_type or DUMMY_DEVICE),
            "operatorIds": [stat.operator_id],
            "metrics": metrics,
            "inputs": inputs,
        }
        if stat.physical_operator in SOURCE_OPERATORS:
            out_node["table"] = node.table or DUMMY_TABLE
        out_nodes.append(out_node)

    types_present = list(emitted_types)
    return {
        "schemaVersion": SCHEMA_VERSION,
        # total_time is the sum of the per-node times (== the query's real
        # execution time, redistributed across nodes by row share).
        "total_cycles": total_cycles,
        "root": _node_id_str(sink_node_id),
        "palette": _build_palette(types_present),
        "operatorTypes": _build_operator_types(types_present),
        "metricMeta": _build_metric_meta(list(emitted_metric_keys)),
        "nodes": out_nodes,
    }


# ---------------------------------------------------------------------------
# Debug CLI (the production path is preprocess.py calling build_query_plan).
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build query-plan.json from a decoded plan dict and operator "
        "stats (debug helper; production goes through preprocess.py)."
    )
    parser.add_argument(
        "plan",
        type=Path,
        help='JSON file holding one decoded plan: {"name", "repetition", "plan":[...]}.',
    )
    parser.add_argument(
        "--stats",
        type=Path,
        required=True,
        help="JSON file: array of operator_statistics row dicts.",
    )
    parser.add_argument(
        "--nsys",
        type=Path,
        default=None,
        help="JSON file: array of nsys_operators rows ({node_id, start, end} "
        "cycles). If omitted, time is split evenly across nodes.",
    )
    parser.add_argument(
        "--exec-time-ns",
        type=int,
        required=True,
        help="default_execution_time_cpu_counter_ns for this query.",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="output path; stdout if omitted."
    )
    args = parser.parse_args(argv)

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    stats = json.loads(args.stats.read_text(encoding="utf-8"))
    nsys = json.loads(args.nsys.read_text(encoding="utf-8")) if args.nsys else []
    result = build_query_plan(plan, stats, nsys, args.exec_time_ns)

    text = json.dumps(result, indent=2) + "\n"
    if args.out is None:
        sys.stdout.write(text)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
