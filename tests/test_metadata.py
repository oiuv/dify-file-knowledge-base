import pytest
from pydantic import ValidationError

from knowledge_service.metadata import matches, matches_item
from knowledge_service.schemas import MetadataCondition, MetadataConditionItem


@pytest.mark.parametrize(
    "operator,stored,target,expected",
    [
        ("contains", "API guide", "guide", True),
        ("contains", ["api", "guide"], "guide", True),
        ("not contains", "API guide", "other", True),
        ("not contains", 42, "4", False),
        ("start with", "API guide", "API", True),
        ("end with", "API guide", "guide", True),
        ("is", "guide", "guide", True),
        ("is not", "guide", "article", True),
        ("in", "guide", ["article", "guide"], True),
        ("in", ["guide", "api"], ["api"], True),
        ("not in", "guide", ["article"], True),
        ("not in", ["api"], ["api"], False),
        ("empty", None, None, True),
        ("empty", [], None, True),
        ("empty", 0, None, False),
        ("not empty", "guide", None, True),
        ("=", "3", 3, True),
        ("≠", 3, 4, True),
        (">", 3, 2, True),
        ("<", 3, 4, True),
        ("≥", 3, 3, True),
        ("≤", 3, 3, True),
        (">", "invalid", 1, False),
        ("before", "2026-01-01", "2026-09-17", True),
        ("after", "2026-09-17T10:00:00+08:00", "2026-09-17T01:00:00Z", True),
        ("after", 100, 99, True),
        ("before", "not-a-date", "2026-09-17", False),
        ("is not", None, "value", False),
    ],
)
def test_documented_operators(operator, stored, target, expected):
    condition = MetadataConditionItem(name="field", comparison_operator=operator, value=target)
    assert matches_item({"field": stored}, condition) == expected


def test_boolean_conditions_and_nested_fields():
    items = [
        {"name": "author.name", "comparison_operator": "is", "value": "Alice"},
        {"name": "category", "comparison_operator": "is", "value": "api"},
    ]
    metadata = {"author": {"name": "Alice"}, "category": "other"}
    assert not matches(metadata, MetadataCondition(conditions=items))
    assert matches(metadata, MetadataCondition(logical_operator="or", conditions=items))
    assert matches(metadata, MetadataCondition(logical_operator="or", conditions=[]))
    assert matches(
        {}, MetadataCondition(conditions=[{"name": "missing", "comparison_operator": "empty"}])
    )


@pytest.mark.parametrize(
    "item",
    [
        {"name": ["field"], "comparison_operator": "is", "value": "x"},
        {"name": "field", "comparison_operator": "in", "value": "x"},
        {"name": "field", "comparison_operator": "is"},
        {"name": "field", "comparison_operator": ">", "value": "NaN"},
        {"name": "field", "comparison_operator": "before", "value": "yesterday"},
        {"name": "field", "comparison_operator": "unknown", "value": "x"},
    ],
)
def test_invalid_conditions_are_rejected(item):
    with pytest.raises(ValidationError):
        MetadataConditionItem(**item)
