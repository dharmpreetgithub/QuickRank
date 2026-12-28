"""QuickRank storefront: the public demo on Streamlit Community Cloud.

This page is the *public demo only*. The production interface is the FastAPI service in
quickrank/serving/app.py (Docker image, CI-tested); it is not exposed by this host.

The page is one custom component (demo/storefront/*: CSS and JS mounted into the page, no iframe). It renders
a shopping UI and sends every user action here as an event; quickrank/storefront/shop.py answers with the real engines from
the published `artifacts-v2` release:
  * dark store (simulated, shoppable): QuickRank's SearchEngine, per-store stock, substitutes;
  * Amazon catalogue (real, 1,215,854 products): LiteCatalogEngine, verified to return the same results as
    the FastAPI CatalogEngine (scripts/compare_lite.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

RELEASE = "artifacts-v2"
URL = f"https://github.com/dharmpreetgithub/QuickRank/releases/download/{RELEASE}/quickrank-artifacts.tar.gz"
SHA256 = "42f05385d26eaacaa39de857811182355c49d482fa92e351abeac7bbe71cb803"
DATA = Path(os.getenv("QR_DEMO_DATA", Path.home() / ".cache" / "quickrank" / RELEASE))
UI = Path(__file__).resolve().parent / "storefront"
# Version of the storefront code, used as a cache key: Streamlit can hot-reload changed files without
# restarting, and cached objects built from old code must not survive that. Shown on the page as data-build.
_CODE = ("quickrank/storefront/shop.py", "quickrank/assistant", "demo/streamlit_app.py", "demo/storefront/icons.js",
         "demo/storefront/storefront.js", "demo/storefront/storefront.css")


def _memory() -> dict:
    """This process's memory and the container's limit (Linux), shown on the page as data-rss / data-mem-limit so
    the deployed footprint can be measured, not guessed."""
    out = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                out["rss_mb" if line.startswith("VmRSS") else "peak_mb"] = round(int(line.split()[1]) / 1024)
    except OSError:
        pass
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = Path(f).read_text().strip()
            if v.isdigit() and int(v) < 1 << 50:
                out["limit_mb"] = round(int(v) / 2**20)
            break
        except OSError:
            continue
    try:
        cur = Path("/sys/fs/cgroup/memory.current").read_text().strip()
        out["cgroup_mb"] = round(int(cur) / 2**20)
    except (OSError, ValueError):
        pass
    return out


def _code_bytes(rel: str) -> bytes:
    p = ROOT / rel
    files = sorted(p.rglob("*.py")) if p.is_dir() else [p] if p.exists() else []
    return b"".join(f.read_bytes() for f in files)


BUILD = hashlib.sha256(b"".join(_code_bytes(f) for f in _CODE)).hexdigest()[:12]


def _fresh_quickrank_modules() -> None:
    """Streamlit Community Cloud pulls new commits into a running app and re-runs this script, but modules it
    imported earlier stay loaded: new app code would then run against old `quickrank` classes (seen after a
    merge: the old Session had no `restored` field). When any quickrank source file changed, forget every
    quickrank module so this run imports the new code."""
    version = hashlib.sha256(_code_bytes("quickrank")).hexdigest()[:12]
    loaded = sys.modules.get("quickrank")
    if loaded is not None and getattr(loaded, "_qr_code_version", None) != version:
        for name in [n for n in sys.modules if n == "quickrank" or n.startswith("quickrank.")]:
            del sys.modules[name]
    import quickrank
    quickrank._qr_code_version = version
    return version


CODE_VERSION = _fresh_quickrank_modules()     # all of quickrank/, so a change anywhere rebuilds the shop
STOCK_EVENTS = ("place_order", "cancel_order", "reorder", "restore", "forget")
PAGES_UNCACHED = ("checkout", "order", "orders", "wishlist", "insights")   # cheap, and must reflect the cart right now

st.set_page_config(page_title="QuickRank · groceries in minutes (demo)", page_icon="🛒", layout="wide",
                   initial_sidebar_state="collapsed")


def ensure_artifacts() -> Path:
    from demo.release import ensure_release, is_verified
    if is_verified(DATA, SHA256):
        return DATA
    note = st.empty()
    t0 = time.time()
    r = ensure_release(
        DATA, URL, SHA256,
        on_wait=lambda: note.info("Another visitor is downloading the model release right now; waiting for it…"),
        on_download=lambda: note.info(f"First start: downloading the {RELEASE} model release (1.3 GB) and "
                                      "checking its SHA-256…"))
    if r["downloaded"]:
        note.success(f"Release verified ({r['bytes']:,} bytes, {time.time() - t0:.0f} s)")
    else:
        note.empty()
    return DATA


@st.cache_resource(show_spinner="Loading the 1.2M-product catalog engine…")
def catalog_engine(d: str):
    from quickrank.serving.catalog_lite import LiteCatalogEngine
    return LiteCatalogEngine(d)


@st.cache_resource(show_spinner="Loading the dark-store engine…")
def shop(data_dir: str, build: str):
    from quickrank.storefront.shop import load_shop
    return load_shop(Path(data_dir), catalog_engine(str(Path(data_dir) / "catalog")))


@st.cache_resource
def storefront_component(build: str):
    js = (UI / "icons.js").read_text() + "\n" + (UI / "storefront.js").read_text()
    return st.components.v2.component("quickrank_storefront", css=(UI / "storefront.css").read_text(), js=js,
                                      isolate_styles=False)


def view(sh, sess) -> dict:
    """The current page's data, cached per route, store and shopper for this visitor: cart clicks reuse it
    (cards read their quantities from cart_qty), so they don't re-run searches."""
    p = sess.route["page"]
    if p in PAGES_UNCACHED:
        return sh.page(sess)
    key = json.dumps({k: v for k, v in sess.route.items() if k != "remember"}, sort_keys=True)
    key += f"|{sess.store}|{sess.persona}"
    cache = st.session_state.setdefault("qr_views", {})
    if key not in cache:
        if len(cache) > 12:
            cache.clear()
        cache[key] = sh.page(sess)
    return cache[key]


def payload(sh, sess) -> dict:
    from quickrank.storefront.shop import DELIVERY_MINUTES
    send_vocab = not st.session_state.get("qr_vocab_sent")
    st.session_state.qr_vocab_sent = True
    try:
        page = view(sh, sess)
    except (ValueError, KeyError, IndexError) as e:       # e.g. a stale route: fall back to the home page
        st.session_state.qr_toast = f"Could not open that page ({e})."
        sess.route = {"page": "home"}
        page = view(sh, sess)
    return {
        "ack": st.session_state.qr_ack,
        "vocab": sh.vocab() if send_vocab else None,
        "vocab_categories": sh.vocab()["categories"],
        "meta": {"build": BUILD, "stores": sh.store_meta, "delivery_minutes": DELIVERY_MINUTES, "n_products": sh.n_shown,
                 "mem": _memory(),
                 "personas": {k: {"label": v["label"], "purchases": v["purchases"]} for k, v in sh.personas.items()}},
        "state": {"store": sess.store, "persona": sess.persona, "recent": list(sess.recent), "restored": sess.restored},
        "cart": sh.cart_view(sess), "cart_qty": {str(k): v for k, v in sess.cart.items()},
        "wishlist": list(sess.wishlist), "viewed": sh.cards(sess.viewed, sess), "orders_brief": sh.orders_brief(sess),
        "snapshot": sh.snapshot(sess) if sess.restored else None, "now": sh.clock(),
        "view": page,
        "chat": st.session_state.get("qr_chat", [])[-24:],
        "chat_pending": bool(assistant(sh, sess).state.pending),
        "toast": st.session_state.pop("qr_toast", None),
    }


def assistant(sh, sess):
    """One assistant per visitor, sharing the storefront Session (so one cart). Rebuilt if the shop is."""
    a = st.session_state.get("qr_assistant")
    if a is None or a.shop is not sh or a.s is not sess:
        from quickrank.assistant.agent import ShoppingAssistant
        a = st.session_state.qr_assistant = ShoppingAssistant(sh, sess)
    return a


def ask(sh, sess, text: str, confirmation: str | None = None) -> None:
    text = text.strip()[:300]
    if not text:
        return
    chat = st.session_state.setdefault("qr_chat", [])
    chat.append({"role": "user", "text": text})
    t = assistant(sh, sess).respond(text, confirmation)
    chat.append({"role": "assistant", "text": t["reply"], "products": t["products"][:8], "proposal": t["proposal"],
                 "plan": {k: v for k, v in t["plan"].items() if v not in (None, [], {}, "", False)},
                 "trace": t["trace"], "grounded": t["grounding"]["grounded"], "ms": t["ms"],
                 "tokens": t["usage"].get("tokens_in", 0) + t["usage"].get("tokens_out", 0)})
    del chat[:-40]
    st.session_state.qr_views = {}                     # the cart may have changed: rebuild page views


def main():
    d = ensure_artifacts()
    sh = shop(str(d), BUILD + CODE_VERSION)
    from quickrank.storefront.shop import Session
    if st.session_state.get("qr_build") != BUILD:       # new code under a running session: drop what the old built
        if not isinstance(st.session_state.get("qr_session"), Session):
            st.session_state.pop("qr_session", None)  # an old class's object; the browser's snapshot restores it
        for k in ("qr_views", "qr_assistant"):
            st.session_state.pop(k, None)
        st.session_state.qr_vocab_sent = False
        st.session_state.qr_build = BUILD
    sess = st.session_state.setdefault("qr_session", Session())
    st.session_state.setdefault("qr_ack", 0)

    def on_event():
        evt = st.session_state["storefront"].get("evt") or {}
        seq = int(evt.get("seq", 0))
        if seq <= st.session_state.qr_ack:                # already handled (Streamlit can replay a trigger)
            return
        st.session_state.qr_ack = seq
        try:
            if evt.get("type") == "need_vocab":
                st.session_state.qr_vocab_sent = False
            elif evt.get("type") == "ask":
                tok = evt.get("confirmation")
                ask(sh, sess, str(evt.get("text", "")), str(tok)[:40] if tok else None)
            elif evt.get("type") == "ask_clear":
                st.session_state.qr_chat = []
                assistant(sh, sess).tools.cancel_pending()
                assistant(sh, sess).state.pending = None
            else:
                if evt.get("type") == "forget":                # nothing of the old visit survives, chat included
                    st.session_state.qr_chat = []
                    st.session_state.pop("qr_assistant", None)
                st.session_state.qr_toast = sh.handle(sess, evt)
                if evt.get("type") in STOCK_EVENTS:              # stock or orders changed: cached pages are stale
                    st.session_state.qr_views = {}
        except ValueError as e:
            st.session_state.qr_toast = str(e)[:1].upper() + str(e)[1:]
        except (KeyError, TypeError, IndexError):
            st.session_state.qr_toast = "That action could not be completed."

    storefront_component(BUILD)(key="storefront", data=payload(sh, sess), on_evt_change=on_event)


main()
