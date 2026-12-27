"""Shopping-assistant endpoints for the FastAPI service.

    POST /v1/assistant/conversations                    {store_id}        -> {conversation_id, ...}
    POST /v1/assistant/conversations/{id}/messages      {text}            -> reply, products, proposal, trace
    GET  /v1/assistant/conversations/{id}/cart                            -> the conversation's demo cart and bill
    GET  /v1/assistant/tools                                              -> tool names, descriptions, JSON schemas

A conversation belongs to the token's client (sub) and holds a demo cart: nothing is ordered or charged.
Each turn reads the service's live inventory, so stock events posted to /v1/inventory/events are seen by
the next message. Conversations are kept in memory (single worker), capped and expired after an hour idle.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

MAX_CONVERSATIONS = 500
IDLE_SECONDS = 3600


class ConversationIn(BaseModel):
    store_id: int = Field(ge=0)


class ConversationOut(BaseModel):
    conversation_id: str
    store_id: int
    store: str
    planner: str
    note: str = "Demo cart only: prices and stock are simulated; nothing is ordered or charged."


class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=300)
    confirmation: str | None = Field(default=None, max_length=40, pattern=r"^cnf-[0-9a-z]+$",
                                     description="the proposal a Yes button confirms; any other proposal is untouched")


class TraceStep(BaseModel):
    tool: str
    args: dict
    ok: bool
    ms: float
    summary: str | None = None
    error: str | None = None


class MessageOut(BaseModel):
    reply: str
    products: list[dict]
    proposal: dict | None = None
    cart: dict | None = None
    plan: dict
    trace: list[TraceStep]
    grounding: dict
    usage: dict
    ms: float


class Conversations:
    def __init__(self, shop, inventory, planner_factory=None):
        self.shop, self.inventory, self.planner_factory = shop, inventory, planner_factory
        self._items: OrderedDict[str, tuple[str, object, float]] = OrderedDict()
        self._lock = threading.Lock()

    def create(self, owner: str, store_id: int, user_id: int | None):
        from quickrank.assistant.agent import ShoppingAssistant
        from quickrank.storefront.shop import Session
        persona = next((k for k, v in self.shop.personas.items() if v["user_id"] == user_id), "new")
        a = ShoppingAssistant(self.shop, Session(store=store_id, persona=persona),
                              planner=self.planner_factory(self.shop) if self.planner_factory else None)
        cid = "conv-" + uuid.uuid4().hex[:16]
        with self._lock:
            self._expire()
            self._items[cid] = (owner, a, time.time())
            while len(self._items) > MAX_CONVERSATIONS:
                self._items.popitem(last=False)
        return cid, a

    def get(self, owner: str, cid: str):
        with self._lock:
            self._expire()
            item = self._items.get(cid)
            if item is None or item[0] != owner:        # someone else's conversation looks the same as a missing one
                raise HTTPException(404, "conversation not found")
            self._items[cid] = (owner, item[1], time.time())
            self._items.move_to_end(cid)
            return item[1]

    def _expire(self):
        cutoff = time.time() - IDLE_SECONDS
        for k in [k for k, (_o, _a, t) in self._items.items() if t < cutoff]:
            del self._items[k]

    def sync_stock(self):
        """Copy the live inventory into the shop (mis-priced items stay hidden)."""
        self.shop.qty[:] = self.inventory.qty
        self.shop.qty[:, self.shop.hidden] = 0


def build_router(require) -> APIRouter:
    r = APIRouter(prefix="/v1/assistant", tags=["assistant"])

    def convs(request: Request) -> Conversations:
        st = request.app.state
        if getattr(st, "conversations", None) is None:
            from quickrank.storefront.shop import Shop
            shop = Shop(st.bundle, st.inventory.qty, st.store_names, st.personas)
            factory = None
            from quickrank.assistant.llm import LLMPlanner, client_from_env
            client = client_from_env()
            if client is not None:
                from quickrank.assistant.planner import RulePlanner
                factory = lambda sh: LLMPlanner(client, RulePlanner(sh.eng.qu, set(sh.type_key)))  # noqa: E731
            st.conversations = Conversations(shop, st.inventory, factory)
        return st.conversations

    @r.get("/tools")
    async def tools(request: Request, claims: dict = Depends(require("search:read"))):
        from quickrank.assistant.tools import Toolbox
        from quickrank.storefront.shop import Session
        return {"tools": Toolbox(convs(request).shop, Session()).schemas()}

    @r.post("/conversations", response_model=ConversationOut, status_code=201)
    async def create(body: ConversationIn, request: Request, claims: dict = Depends(require("search:read"))):
        c = convs(request)
        if body.store_id >= c.shop.qty.shape[0]:
            raise HTTPException(404, "store_id not found")
        cid, a = c.create(claims["sub"], body.store_id, claims.get("uid"))
        return ConversationOut(conversation_id=cid, store_id=body.store_id, store=c.shop.stores[body.store_id],
                               planner=getattr(a.planner, "name", "rules"))

    @r.post("/conversations/{cid}/messages", response_model=MessageOut)
    async def message(cid: str, body: MessageIn, request: Request, claims: dict = Depends(require("search:read"))):
        c = convs(request)
        a = c.get(claims["sub"], cid)

        def turn():
            with c._lock:
                c.sync_stock()
                return a.respond(body.text, body.confirmation)
        return await run_in_threadpool(turn)

    @r.get("/conversations/{cid}/cart")
    async def cart(cid: str, request: Request, claims: dict = Depends(require("search:read"))):
        c = convs(request)
        a = c.get(claims["sub"], cid)
        v = c.shop.cart_view(a.s)
        return {"items": [{k: i[k] for k in ("id", "title", "qty", "price", "line_total", "available")} for i in v["items"]],
                **{k: v[k] for k in ("count", "subtotal", "delivery_fee", "total", "to_free")}}

    return r
