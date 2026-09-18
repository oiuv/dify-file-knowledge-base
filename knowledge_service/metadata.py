from .schemas import NUMERIC_OPERATORS, MetadataCondition, MetadataConditionItem, date_value, number


def matches_item(metadata: dict, condition: MetadataConditionItem) -> bool:
    value = metadata.get(condition.name)
    # A literal key wins; dotted names also support nested frontmatter fields.
    if condition.name not in metadata and "." in condition.name:
        value = metadata
        for part in condition.name.split("."):
            value = value.get(part) if isinstance(value, dict) else None
    op, target = condition.comparison_operator, condition.value
    empty = value is None or value == "" or value == [] or value == {}
    if op == "empty":
        return empty
    if op == "not empty":
        return not empty
    if value is None:
        return False
    if op in {"contains", "not contains"}:
        if not isinstance(value, (str, list)):
            return False
        found = target in value
        return found if op == "contains" else not found
    if op in {"start with", "end with"}:
        return isinstance(value, str) and (
            value.startswith(target) if op == "start with" else value.endswith(target)
        )
    if op in {"is", "is not"}:
        return value == target if op == "is" else value != target
    if op in {"in", "not in"}:
        found = (
            any(item in target for item in value) if isinstance(value, list) else value in target
        )
        return found if op == "in" else not found
    try:
        if op in NUMERIC_OPERATORS:
            a, b = number(value), number(target)
            return {"=": a == b, "≠": a != b, ">": a > b, "<": a < b, "≥": a >= b, "≤": a <= b}[op]
        a, b = date_value(value), date_value(target)
        return a < b if op == "before" else a > b
    except (TypeError, ValueError, OverflowError):
        return False


def matches(metadata: dict, condition: MetadataCondition | None) -> bool:
    if condition is None or not condition.conditions:
        return True
    results = (matches_item(metadata, item) for item in condition.conditions)
    return all(results) if condition.logical_operator == "and" else any(results)
