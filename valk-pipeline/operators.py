import json
import logging
import enum
import dataclasses

import polars as pl

def convert_query_string_to_int(value: str) -> int:
    return int(value[1:])


@dataclasses.dataclass
class Port:
    port_index: int
    num_rows: int
    num_cols: int

    @staticmethod
    def from_json(values: dict) -> "Port":
        return Port(
            port_index=values["port_index"],
            num_rows=values["num_rows"],
            num_cols=values["num_cols"],
        )


@dataclasses.dataclass
class Operator:
    operator_id: int
    node_id: int
    physical_operator: str

    input_ports: list[Port]
    output_ports: list[Port]

    @staticmethod
    def from_json(values: dict) -> "Operator":
        return Operator(
            operator_id=values["operator_id"],
            node_id=values["node_id"],
            physical_operator=values["physical_operator"],
            input_ports=[Port.from_json(x) for x in values["input_ports"]],
            output_ports=[Port.from_json(x) for x in values["output_ports"]],
        )

    def to_dict(self) -> dict:
        result = {
            "operator_id" : self.operator_id,
            "node_id" : self.node_id,
            "physical_operator" : self.physical_operator,
        }

        for i, p in enumerate(self.input_ports):
            result[f"num_rows_input_port_{i}"] = p.num_rows

        for i, p in enumerate(self.output_ports):
            result[f"num_rows_output_port_{i}"] = p.num_rows

        return result


@dataclasses.dataclass
class QueryNode:
    node_id: int
    node_type: str
    engine_type: str
    device_type: str
    node_properties: dict
    node_inputs: list[int]

    @staticmethod
    def from_json(values: dict) -> "QueryNode":
        return QueryNode(
            node_id=values["node_id"],
            node_type=values["node_type"],
            engine_type=values["engine_type"],
            device_type=values["device_type"],
            node_properties=values["node_properties"],
            node_inputs=[x for x in values["node_inputs"]],
        )


@dataclasses.dataclass
class QueryPlan:
    query: int
    repetition: int
    plan: list[QueryNode]
    original_json: dict

    def contains_node(self, node_id: int) -> bool:
        for n in self.plan:
            if n.node_id == node_id:
                return True

        return False

    @staticmethod
    def from_json(values: dict) -> "QueryPlan":
        return QueryPlan(
            query=convert_query_string_to_int(values["name"]),
            repetition=values["repetition"],
            plan=[QueryNode.from_json(x) for x in values["plan"]],
            original_json=values,
        )


@dataclasses.dataclass
class QueryExecutionTime:
    query: int
    repetition: int
    executor_time_ns: int
    barrier_time_ns: int

    @staticmethod
    def from_json(values: dict) -> "QueryExecutionTime":
        return QueryExecutionTime(
            query=int(values["name"][1:]),
            repetition=values["repetition"],
            executor_time_ns=values["executor_time_ns"],
            barrier_time_ns=values["maximus_barrier_time_ns"],
        )


class Query:
    query: int
    repetition: int
    plan: QueryPlan
    operators: list[Operator]
    executor_time_ns: int
    barrier_time_ns: int

    def __eq__(self, other: object) -> bool:
        same_type = isinstance(other, Query)

        if not same_type:
            return False

        result = self.query == other.query
        result &= self.repetition == other.repetition
        result &= self.plan == other.plan
        result &= self.operators == other.operators

        return result

    def __init__(
        self,
        plan: QueryPlan,
        operators: list[Operator],
        execution_time: QueryExecutionTime,
    ) -> None:
        assert (
            plan.query == execution_time.query
            and plan.repetition == execution_time.repetition
        )

        for o in operators:
            assert plan.contains_node(o.node_id)

        self.query = plan.query
        self.repetition = plan.repetition
        self.plan = plan
        self.operators = operators
        self.executor_time_ns = execution_time.executor_time_ns
        self.barrier_time_ns = execution_time.barrier_time_ns

    def operators_to_df(self):
        return pl.concat([pl.DataFrame(o.to_dict()) for o in self.operators], how="diagonal")


class LineType(enum.Enum):
    UNRECOGNIZED = 0
    PLAN = 1
    OPERATOR = 2
    TIME = 3

    @staticmethod
    def parse(line: dict) -> tuple["LineType", dict | None]:
        if "query" in line:
            return LineType.PLAN, line["query"]
        if "operator_statistics" in line:
            return LineType.OPERATOR, line["operator_statistics"]
        if "execution_time" in line:
            return LineType.TIME, line["execution_time"]

        return LineType.UNRECOGNIZED, None


def get_queries_from_file(path: str) -> list[Query]:
    try:
        with open(path, "r") as f:
            lines = f.readlines()

        json_lines = [json.loads(l) for l in lines]

        queries: list[Query] = []

        plan = None
        operators = []
        execution_time = None

        for jl in json_lines:
            line_type, content = LineType.parse(jl)

            if line_type == LineType.UNRECOGNIZED:
                continue
            if line_type == LineType.PLAN:
                assert plan == None
                assert len(operators) == 0
                assert execution_time == None
                assert content != None
                plan = QueryPlan.from_json(content)
            if line_type == LineType.OPERATOR:
                assert plan != None
                assert execution_time == None
                assert content != None
                operators.append(Operator.from_json(content))
            if line_type == LineType.TIME:
                assert plan != None
                assert len(operators) > 0
                assert execution_time == None
                assert content != None
                execution_time = QueryExecutionTime.from_json(content)

                queries.append(
                    Query(plan=plan, operators=operators, execution_time=execution_time)
                )

                plan = None
                operators = []
                execution_time = None

        assert plan == None
        assert len(operators) == 0
        assert execution_time == None

        return queries

    except:
        logging.warning(f"Failed to parse instrumentation for {path}")
        raise
