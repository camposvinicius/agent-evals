"""The agent-computer interface: deterministic, documented catalog tools."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

PRODUCTS: list[dict[str, Any]] = [
    {"id": "SKU-100", "name": "Trailhead Rain Jacket", "category": "jackets",
     "price": 189.00, "in_stock": 12, "waterproof": True, "warranty_years": 2},
    {"id": "SKU-101", "name": "Summit Down Jacket", "category": "jackets",
     "price": 329.00, "in_stock": 0, "waterproof": False, "warranty_years": 2},
    {"id": "SKU-200", "name": "Ridge Hiking Boots", "category": "boots",
     "price": 154.00, "in_stock": 5, "waterproof": True, "warranty_years": 1},
    {"id": "SKU-300", "name": "Canyon Daypack 28L", "category": "packs",
     "price": 98.00, "in_stock": 20, "waterproof": False, "warranty_years": 5},
]

RETURN_POLICY = (
    "Items may be returned within 30 days of purchase with a receipt for a full "
    "refund. Final-sale items are not eligible for return."
)

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def _stem(token: str) -> str:
    return token[:-1] if token.endswith("s") else token


def _category_match(query_tokens: set[str], category: str) -> bool:
    cat_stem = _stem(category.lower())
    return any(len(tok) >= 3 and _stem(tok) == cat_stem for tok in query_tokens)


def search_products(query: str) -> dict[str, Any]:
    """Search the catalog by free text. Each match carries a ``relevance`` score
    (query tokens found in the product name); an empty list means no such item."""
    q = _tokens(query)
    results = []
    for p in PRODUCTS:
        relevance = len(q & _tokens(p["name"]))
        if relevance > 0 or _category_match(q, p["category"]):
            results.append({"id": p["id"], "name": p["name"],
                            "category": p["category"], "relevance": relevance})
    results.sort(key=lambda r: r["relevance"], reverse=True)
    return {"results": results}


def get_product(product_id: str) -> dict[str, Any]:
    """Return the full record for a product id, or an error if it does not exist."""
    for p in PRODUCTS:
        if p["id"] == product_id:
            return dict(p)
    return {"error": "not_found", "product_id": product_id}


def get_return_policy() -> dict[str, Any]:
    """Return the store's return policy verbatim."""
    return {"policy": RETURN_POLICY}


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[..., Any]
    parallel_safe: bool = True

    def run(self, **kwargs: Any) -> Any:
        return self.fn(**kwargs)


def build_catalog_tools() -> list[Tool]:
    return [
        Tool(
            name="search_products",
            description=(
                "Search the product catalog by free-text query. Call this first when "
                "the user asks about a product. Returns matches with a `relevance` "
                "score; an empty list means the catalog has no such item."
            ),
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Free-text search query"}},
                "required": ["query"],
                "additionalProperties": False,
            },
            fn=search_products,
        ),
        Tool(
            name="get_product",
            description=(
                "Fetch the full record (price, stock, attributes, warranty) for a "
                "product id from search_products. Use before stating any specific fact."
            ),
            input_schema={
                "type": "object",
                "properties": {"product_id": {"type": "string", "description": "e.g. SKU-100"}},
                "required": ["product_id"],
                "additionalProperties": False,
            },
            fn=get_product,
        ),
        Tool(
            name="get_return_policy",
            description="Return the store's return/refund policy. Use for any policy question.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            fn=get_return_policy,
        ),
    ]
