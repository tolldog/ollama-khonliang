"""Context budget framework for MCP tool outputs.

External coding agents (Claude, Codex) pay per token. MCP tools should
declare an output budget and mechanically trim results to fit.

Usage:

    budget = ContextBudget(max_items=5, max_preview_chars=60)
    trimmed = fit_to_budget(items, budget)
"""

import json
from dataclasses import dataclass
from typing import Any

from khonliang.mcp.compact import truncate


@dataclass
class ContextBudget:
    """Declares the output ceiling for an MCP tool response.

    Attributes:
        max_tokens: Ceiling estimated at four characters per token in default
            ``json.dumps`` output.
        max_items: Maximum data rows to return (excluding the continuation marker).
        max_preview_chars: Per-item preview truncation length.
        priority_field: Sort/trim by this field (descending).
    """

    max_tokens: int = 500
    max_items: int = 10
    max_preview_chars: int = 80
    priority_field: str = "score"


# Presets for common tool patterns
BUDGET_COMPACT = ContextBudget(max_tokens=300, max_items=5, max_preview_chars=40)
BUDGET_BRIEF = ContextBudget(max_tokens=800, max_items=10, max_preview_chars=80)
BUDGET_FULL = ContextBudget(max_tokens=2000, max_items=25, max_preview_chars=200)


def fit_to_budget(
    items: list[dict[str, Any]],
    budget: ContextBudget,
    preview_fields: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Keep the highest-priority prefix of rows that fits the serialized budget.

    Args:
        items: List of dicts to constrain.
        budget: The output ceiling to enforce.
        preview_fields: Dict keys whose string values should be truncated
            to ``budget.max_preview_chars``. Defaults to
            ``["preview", "description", "summary"]``.

    Returns:
        A new list of dicts, sorted and trimmed. If any rows were omitted,
        the last element is the reserved marker ``{"_more": True}``.
        Original dicts are not mutated.

    Raises:
        ValueError: The budget cannot fit an empty JSON array or, when rows
            must be omitted, the continuation marker.
    """
    max_chars = budget.max_tokens * 4
    if max_chars < 2:  # JSON array brackets
        raise ValueError("Context budget cannot fit an empty JSON array")
    if not items:
        return []

    preview_fields = preview_fields or ["preview", "description", "summary"]

    # Sort by priority field (descending), missing values go last
    pf = budget.priority_field
    sorted_items = sorted(
        items,
        key=lambda x: (pf in x, x.get(pf, 0) if isinstance(x.get(pf), (int, float)) else 0),
        reverse=True,
    )

    marker = {"_more": True}
    marker_size = len(json.dumps(marker))
    size = 2  # brackets; dict sizes include all fields and JSON escaping
    continuation_end = 0
    result = []
    row_limit = min(len(sorted_items), budget.max_items)
    for index in range(row_limit):
        item = sorted_items[index]
        row = dict(item)  # shallow copy
        for pfield in preview_fields:
            if pfield in row and isinstance(row[pfield], str):
                row[pfield] = truncate(row[pfield], budget.max_preview_chars)
        size += len(json.dumps(row)) + (2 if result else 0)  # ", "
        if size > max_chars:
            break
        result.append(row)

        # Do not reserve marker space in the all-rows-fit case.
        if size + 2 + marker_size <= max_chars:
            continuation_end = len(result)

    if len(result) < len(items):
        if 2 + marker_size > max_chars:
            raise ValueError("Context budget cannot fit the continuation marker")
        del result[continuation_end:]
        result.append(marker)

    return result
