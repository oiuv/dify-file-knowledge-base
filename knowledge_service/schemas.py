import math
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from .settings import valid_knowledge_id

OPERATORS = Literal[
    "contains",
    "not contains",
    "start with",
    "end with",
    "is",
    "is not",
    "in",
    "not in",
    "empty",
    "not empty",
    "=",
    "≠",
    ">",
    "<",
    "≥",
    "≤",
    "before",
    "after",
]
NUMERIC_OPERATORS = {"=", "≠", ">", "<", "≥", "≤"}


def number(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("Expected a finite number")
    # Preserve integer/numeric-string precision beyond IEEE-754's 53-bit mantissa.
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Expected a finite number") from exc
    if not result.is_finite():
        raise ValueError("Expected a finite number")
    return result


def date_value(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return number(value)
    if not isinstance(value, str):
        raise ValueError("Expected an ISO-8601 date or Unix seconds")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (
        parsed.replace(tzinfo=timezone.utc).timestamp()
        if parsed.tzinfo is None
        else parsed.timestamp()
    )


class MetadataConditionItem(BaseModel):
    name: str = Field(min_length=1)
    comparison_operator: OPERATORS
    value: StrictStr | StrictInt | StrictFloat | list[StrictStr] | None = None

    @model_validator(mode="after")
    def check_operand(self):
        op, value = self.comparison_operator, self.value
        if op not in {"empty", "not empty"} and value is None:
            raise ValueError(f"value is required for {op}")
        if op in {"in", "not in"} and not isinstance(value, list):
            raise ValueError("in/not in requires an array of strings")
        if op in {"contains", "not contains", "start with", "end with"} and not isinstance(
            value, str
        ):
            raise ValueError(f"{op} requires a string")
        if op in NUMERIC_OPERATORS:
            number(value)
        if op in {"before", "after"}:
            date_value(value)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("value must be finite")
        return self


class MetadataCondition(BaseModel):
    logical_operator: Literal["and", "or"] = "and"
    conditions: list[MetadataConditionItem]


class RetrievalSetting(BaseModel):
    top_k: Annotated[StrictInt, Field(gt=0)]
    score_threshold: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)


class RetrievalRequest(BaseModel):
    knowledge_id: str
    query: str = Field(min_length=1)
    retrieval_setting: RetrievalSetting
    metadata_condition: MetadataCondition | None = None

    @field_validator("knowledge_id")
    @classmethod
    def validate_id(cls, value):
        return valid_knowledge_id(value)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value):
        if not value.strip():
            raise ValueError("query must not be blank")
        return value


class Record(BaseModel):
    content: str
    score: float = Field(ge=0, le=1, allow_inf_nan=False)
    title: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResponse(BaseModel):
    records: list[Record]


class ErrorResponse(BaseModel):
    error_code: int
    error_msg: str
