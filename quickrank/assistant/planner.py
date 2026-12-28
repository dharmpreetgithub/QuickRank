"""Planners turn a message (plus conversation state) into a validated Plan.

A Plan is the structured understanding of one message: intent plus constraints. Both planners produce the
same schema, and the agent executes a Plan with deterministic handlers that call the tools, so an LLM
planner can change *what is searched for*, never which products exist or what they cost.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from quickrank.assistant.knowledge import MEALS, RECIPES
from quickrank.assistant.understanding import INTENTS, MessageUnderstanding


class Plan(BaseModel):
    intent: Literal[INTENTS]  # type: ignore[valid-type]
    query: str = Field(default="", max_length=100)
    max_price: float | None = Field(default=None, gt=0)
    budget: float | None = Field(default=None, gt=0)
    people: int | None = Field(default=None, ge=1, le=20)
    veg: bool | None = None
    qty: int | None = Field(default=None, ge=1, le=20)
    qty_requested: int | None = Field(default=None, ge=0)
    size: str | None = Field(default=None, max_length=20)
    pack: int | None = Field(default=None, ge=1, le=500)     # "12 wale": pieces per pack
    pack_pref: Literal["small", "big"] | None = None
    diet_unsure: bool = False
    k: int | None = Field(default=None, ge=1, le=10)
    sort: Literal["relevance", "price_asc", "price_desc", "unit_price"] = "relevance"
    types: list[str] = Field(default_factory=list, max_length=12)
    meal: str | None = None
    recipe: str | None = None
    refs: list[int] = Field(default_factory=list, max_length=10)
    refers_to_previous: bool = False
    unsupported: list[str] = Field(default_factory=list)
    corrections: dict = Field(default_factory=dict)
    cart_op: Literal["remove", "set", "inc", "clear"] | None = None
    edit: Literal["budget", "veg_on", "veg_off", "cheaper", "other", "bigger", "smaller", "swap", "qty",
                  "drop", "again", "line_qty", "extend", "people", "resize", "swap_text"] | None = None
    number: float | None = Field(default=None, ge=0)
    swap: list[str] = Field(default_factory=list, max_length=2)   # type keys, or words for swap_text
    veg_pref: Literal["on", "off"] | None = None
    category: str | None = Field(default=None, max_length=40)
    planner: str = "rules"

    @field_validator("meal")
    @classmethod
    def _meal(cls, v):
        if v is not None and v not in MEALS:
            raise ValueError(f"unknown meal {v!r}; known: {sorted(MEALS)}")
        return v

    @field_validator("recipe")
    @classmethod
    def _recipe(cls, v):
        if v is not None and v not in RECIPES:
            raise ValueError(f"unknown recipe {v!r}; known: {sorted(RECIPES)}")
        return v


class RulePlanner:
    """Deterministic and offline: regular expressions + QuickRank's query understanding."""
    name = "rules"

    def __init__(self, qu, type_keys: set[str]):
        self.nlu = MessageUnderstanding(qu)
        self.type_keys = type_keys

    def plan(self, text: str, state: dict | None = None) -> tuple[Plan, dict]:
        u = self.nlu.parse(text).to_dict()
        u.pop("text", None)
        u["types"] = [t for t in u["types"] if t in self.type_keys]
        return Plan(**u, planner=self.name), {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0}
