"""Browser end-to-end check of the storefront: drives every screen and control in headless Chrome.

    streamlit run demo/streamlit_app.py --server.port 8702 &
    python scripts/storefront_e2e.py http://localhost:8702 --width 1280 --shots /tmp/shots

Needs `pip install playwright` and a Chrome/Chromium (CHROME env var, default /usr/bin/google-chrome).
Exits non-zero on the first failed check or on any JavaScript error in the page.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time

from playwright.sync_api import sync_playwright

IGNORED = ("metrics config", "Failed to post metrics", "ERR_TUNNEL_CONNECTION_FAILED", "Failed to load resource",
           "deactivating metrics")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?", default="http://localhost:8702")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--shots", default="")
    a = ap.parse_args()
    if a.shots:
        os.makedirs(a.shots, exist_ok=True)
    errors: list[str] = []
    passed = []

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("CHROME", "/usr/bin/google-chrome"), args=["--no-sandbox"])
        pg = browser.new_page(viewport={"width": a.width, "height": 900})
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        pg.on("console", lambda m: errors.append(f"console: {m.text}")
              if m.type == "error" and not any(s in m.text for s in IGNORED) else None)

        def idle(t=25.0):
            """Wait until Python has answered every event the page sent."""
            time.sleep(0.25)
            pg.wait_for_function("!document.querySelector('.qr-app').classList.contains('qr-loading')", timeout=t * 1000)
            time.sleep(0.2)

        def shot(name):
            if a.shots:
                pg.screenshot(path=f"{a.shots}/{name}_{a.width}.png", full_page=name.endswith("_full"))

        def check(name, cond):
            if not cond:
                raise AssertionError(name)
            passed.append(name)

        def cart_count():
            m = re.search(r"(\d+) items?", pg.get_attribute(".qr-cartbtn", "aria-label") or "")
            return int(m.group(1)) if m else 0

        def grid_prices():
            texts = pg.locator(".qr-page > .qr-grid .qr-price").all_inner_texts()
            return [float(t.replace("₹", "").replace(",", "")) for t in texts]

        def search(q):
            pg.fill(".qr-search input", q)
            pg.press(".qr-search input", "Enter")
            idle(60)

        pg.goto(a.url, timeout=300_000)
        pg.wait_for_selector(".qr-card", timeout=300_000)
        idle()
        shot("01_home")
        check("home: 12 category tiles", pg.locator(".qr-cat").count() == 12)
        check("home: shelves", pg.locator(".qr-section .qr-shelf").count() >= 5)
        check("home: picked-for-you shelf", "Picked for you" in pg.inner_text(".qr-page"))
        check("build marker on page", len(pg.get_attribute(".qr-app", "data-build") or "") == 12)
        logo, loc = pg.locator(".qr-logo").bounding_box(), pg.locator(".qr-loc").bounding_box()
        check("header: logo and delivery chip don't overlap", logo["x"] + logo["width"] <= loc["x"] + 1)
        eta = pg.locator(".qr-loc-eta").bounding_box()
        check("header: delivery chip fits", eta["x"] >= loc["x"] - 1)
        check("header: side margin", logo["x"] >= 8)

        # shelf arrow scrolls
        track = pg.locator(".qr-shelf-track").first
        x0 = track.evaluate("e => e.scrollLeft")
        if pg.locator(".qr-shelf .qr-next").first.is_visible():          # arrows are hidden on touch layouts
            pg.locator(".qr-shelf .qr-next").first.click()
            time.sleep(0.8)
            check("home: shelf arrow scrolls", track.evaluate("e => e.scrollLeft") > x0)
        else:
            check("home: shelf swipes", track.evaluate("e => e.scrollWidth > e.clientWidth"))

        # autocomplete from the real catalogue vocabulary (instant, client-side)
        pg.click(".qr-search input")
        pg.keyboard.type("panee", delay=40)
        pg.wait_for_selector(".qr-suggest-item", timeout=5000)
        shot("02_suggest")
        check("suggest: matches catalogue", "paneer" in pg.inner_text(".qr-suggest").lower())
        pg.keyboard.press("Escape")
        idle()

        # typo + size understanding, in-stock results, unavailable block, real Amazon section
        search("amul buter 500g")
        shot("03_search_full")
        txt = pg.inner_text(".qr-page")
        check("search: typo corrected", "buter → butter" in txt)
        check("search: size parsed", "size 500 g" in txt)
        check("search: main grid in stock only", pg.locator(".qr-page > .qr-grid .qr-card").count() > 0
              and pg.locator(".qr-page > .qr-grid .qr-card.qr-oos").count() == 0)
        check("search: amazon section", pg.locator(".qr-amz-item").count() > 0 and "REAL DATA" in txt)

        # each card shows its own product type's illustration, never another product's
        for q, key in (("tomato", "tomato"), ("potato", "potato"), ("onion", "onion")):
            search(q)
            arts = pg.locator(".qr-page > .qr-grid .qr-card-img").evaluate_all("els => els.map(e => e.dataset.art)")
            titles = pg.locator(".qr-page > .qr-grid .qr-card-title").all_inner_texts()
            own = [t for a, t in zip(arts, titles) if a == key]
            check(f"art: {q} cards", len(own) >= 3 and all(key in t.lower() for t in own) and all(arts)
                  and all(a == key for a, t in zip(arts, titles) if t.lower().endswith(f"{key} 500 g")))

        # Hinglish
        search("doodh 1 litre")
        check("search: hinglish", "milk" in pg.inner_text(".qr-interp").lower())

        # filters and sort
        pg.click(".qr-toolbar [data-f=veg]"); idle()
        check("filter: veg chip on", "qr-on" in pg.get_attribute(".qr-toolbar [data-f=veg]", "class"))
        pg.select_option(".qr-toolbar [data-change=sort]", "price_asc"); idle()
        prices = grid_prices()
        check("sort: price ascending", prices == sorted(prices) and len(prices) > 1)
        pg.click(".qr-toolbar [data-f=max_price]"); idle()
        prices = grid_prices()
        check("filter: under 100", all(x <= 100 for x in prices))
        pg.click(".qr-toolbar [data-f=max_price]"); idle()
        shot("04_filters")
        search("onion")
        pg.select_option(".qr-toolbar [data-change=sort]", "price_desc"); idle()
        titles = pg.locator(".qr-page > .qr-grid .qr-card-title").all_inner_texts()
        check("sort: price sort stays within onions", titles and all("onion" in t.lower() for t in titles)
              and pg.locator(".qr-scope").count() == 1)
        check("no simulator mis-priced items shown", max(grid_prices()) < 3000)
        pg.click(".qr-scope [data-act=relevance]"); idle()
        check("sort: back to relevance", pg.locator(".qr-scope").count() == 0)
        search("doodh 1 litre")

        # cart: add, increment, decrement
        pg.locator(".qr-page > .qr-grid .qr-add").first.click(); idle()
        check("cart: add", cart_count() == 1)
        pg.locator(".qr-page > .qr-grid .qr-step [data-act=inc]").first.click(); idle()
        check("cart: increment", cart_count() == 2)
        pg.locator(".qr-page > .qr-grid .qr-step [data-act=dec]").first.click(); idle()
        check("cart: decrement", cart_count() == 1)
        # rapid clicks reconcile to the right total
        btn = pg.locator(".qr-page > .qr-grid .qr-step [data-act=inc]").first
        for _ in range(3):
            btn.click()
        idle()
        check("cart: rapid clicks", cart_count() == 4)
        # a click on another product while the first is still being handled: both must land (queued, not lost)
        adds = pg.locator(".qr-page > .qr-grid .qr-add")
        p2, p3 = adds.nth(0).get_attribute("data-pid"), adds.nth(1).get_attribute("data-pid")
        adds.nth(0).click(); pg.locator(f'.qr-page > .qr-grid [data-act=add][data-pid="{p3}"]').click()
        idle()
        check("cart: two quick adds on different products both land", cart_count() == 6)
        # a lost trigger: the event is re-sent and applied exactly once
        pg.evaluate("window.__qrTestDrop = 1")
        pg.locator(f'.qr-page > .qr-grid [data-act=inc][data-pid="{p2}"]').click()
        idle(30)
        check("cart: a dropped event is re-sent and applied once", cart_count() == 7
              and int(pg.get_attribute(".qr-app", "data-retries") or 0) >= 1)
        for pid in (p2, p2, p3):
            pg.locator(f'.qr-page > .qr-grid [data-act=dec][data-pid="{pid}"]').click(); idle()
        check("cart: back to 4", cart_count() == 4)
        # three adds in the same tick: Streamlit keeps one trigger value per rerun, so without the client queue
        # two of these were lost (measured: 1 of 3 landed)
        added = pg.evaluate("""() => { const ids = []; for (let i = 0; i < 3; i++) {
            const b = document.querySelector('.qr-page > .qr-grid .qr-add'); ids.push(b.dataset.pid); b.click(); }
            return ids; }""")
        idle()
        check("cart: three adds in one tick all land", cart_count() == 7)
        for pid in added:
            pg.locator(f'.qr-page > .qr-grid [data-act=dec][data-pid="{pid}"]').click(); idle()
        check("cart: and are removed again", cart_count() == 4)

        # product page with unit price, similar items
        pg.locator(".qr-page > .qr-grid .qr-card-title").nth(1).click(); idle()
        shot("05_product")
        check("product: unit price", "per litre" in pg.inner_text(".qr-pdp") or "per kg" in pg.inner_text(".qr-pdp")
              or "per piece" in pg.inner_text(".qr-pdp"))
        check("product: no fake photo note", "photo not available" in pg.inner_text(".qr-pdp").lower())

        # category page with type sidebar
        pg.click(".qr-crumbs [data-act=category]"); idle()
        check("search box cleared after leaving search", pg.input_value(".qr-search input") == "")
        shot("06_category")
        check("category: sidebar", pg.locator(".qr-side button").count() > 2)
        pg.locator(".qr-side button").nth(1).click(); idle()
        check("category: type filter", pg.locator(".qr-side button.qr-on").count() == 1)
        pg.click(".qr-toolbar [data-f=in_stock]"); idle()
        check("category: in-stock toggle", pg.locator(".qr-page .qr-card.qr-oos").count() == 0)

        # out-of-stock card -> alternatives
        pg.click(".qr-toolbar [data-f=in_stock]"); idle()
        pg.locator(".qr-side button").first.click(); idle()
        if pg.locator(".qr-alt").count():
            pg.locator(".qr-alt").first.click(); idle()
            check("oos: alternatives page", "In-stock alternatives" in pg.inner_text(".qr-page")
                  or "Also in stock" in pg.inner_text(".qr-page"))
            shot("07_oos_product")

        # store switch (modal) changes availability; cart items not stocked there get flagged
        pg.click(".qr-loc"); pg.wait_for_selector(".qr-modal")
        shot("08_stores")
        check("stores: 24 listed", pg.locator(".qr-store").count() == 24)
        pg.locator(".qr-store").nth(5).click(); idle()
        check("stores: switched", "DS-" in pg.inner_text(".qr-loc") and "DS-DEL-00" not in pg.inner_text(".qr-loc"))

        # persona switch
        pg.click(".qr-profile"); pg.wait_for_selector(".qr-menu")
        pg.locator(".qr-menu-item[data-persona=vegetarian]").click(); idle()
        check("persona: switched", "Vegetarian" in (pg.get_attribute(".qr-profile", "aria-label") or ""))

        # drawer, checkout, demo order
        pg.click(".qr-cartbtn"); pg.wait_for_selector(".qr-drawer")
        shot("09_cart")
        if pg.locator(".qr-drawer [data-act=swap]").count():
            pg.locator(".qr-drawer [data-act=swap]").first.click(); idle()
        while pg.locator(".qr-drawer [data-act=remove]").count():
            pg.locator(".qr-drawer [data-act=remove]").first.click(); idle()
        if not pg.locator(".qr-drawer [data-act=checkout]").count():   # cart emptied by the store switch: add again
            pg.click(".qr-drawer [data-act=close]")
            search("chips")
            pg.locator(".qr-page > .qr-grid .qr-add").first.click(); idle()
            pg.click(".qr-cartbtn"); pg.wait_for_selector(".qr-drawer")
        check("cart: bill shown", "Grand total" in pg.inner_text(".qr-drawer"))
        pg.click(".qr-drawer [data-act=checkout]"); idle()
        shot("10_checkout")
        check("checkout: demo notice", "This is a demo" in pg.inner_text(".qr-page"))
        pg.click("[data-act=place]"); idle()
        shot("11_order")
        check("order: placed", "QR-DEMO-" in pg.inner_text(".qr-page"))
        check("order: cart emptied", cart_count() == 0)

        # recent searches
        pg.click(".qr-search input"); pg.fill(".qr-search input", "")
        pg.wait_for_selector(".qr-suggest-h")
        check("recent searches", "Recent searches" in pg.inner_text(".qr-suggest")
              and "doodh 1 litre" in pg.inner_text(".qr-suggest .qr-chips >> nth=0"))
        pg.click("[data-act=clearrecent]"); idle()
        pg.click(".qr-search input")
        check("recent cleared", "Recent searches" not in pg.inner_text(".qr-suggest"))
        pg.keyboard.press("Escape")

        # insights page and footer link
        pg.click(".qr-footer [data-act=insights]"); idle()
        shot("12_insights_full")
        t = pg.inner_text(".qr-page")
        # the page reads metrics from the loaded release's reports; ESCI (0.8448) is the same in every release so far
        check("insights: measured metrics", "0.8448" in t and re.search(r"\b0\.8[0-9]{3}\b.*NDCG@10 in the simulator", t, re.S)
              is not None and "not publicly deployed" in t)

        # shopping assistant: ask, see a proposal, nothing added until "Yes", trace visible, shared cart
        before = cart_count()
        pg.click(".qr-askbtn"); pg.wait_for_selector(".qr-chat")
        pg.fill(".qr-chat-input", "breakfast for a family of four under 300"); pg.press(".qr-chat-input", "Enter"); idle()
        shot("13_assistant")
        check("assistant: basket proposal shown", pg.locator(".qr-chat-confirm [data-act=ask_yes]").count() == 1
              and pg.locator(".qr-chat-prod").count() >= 3)
        check("assistant: nothing added before confirmation", cart_count() == before)
        prices = [float(t.split("₹")[1].split()[0].replace(",", "")) for t in
                  pg.locator(".qr-msg.qr-bot").last.locator(".qr-chat-prod .qr-line-sub").all_inner_texts()]
        check("assistant: basket within budget", 0 < sum(prices) <= 300)
        pg.click(".qr-chat-confirm [data-act=ask_yes]"); idle()
        check("assistant: confirmed items in the shop's cart", cart_count() == before + len(prices))
        pg.locator(".qr-how summary").last.click()
        check("assistant: trace shows the tool calls", "propose_cart_change" in pg.locator(".qr-how").last.inner_text())
        pg.fill(".qr-chat-input", "which paneer has the most protein"); pg.press(".qr-chat-input", "Enter"); idle()
        check("assistant: refuses nutrition claims", "no nutrition" in pg.locator(".qr-msg.qr-bot").last.inner_text())
        pg.click(".qr-chat [data-act=ask_close]")

        # logo returns home
        pg.click(".qr-logo"); idle()
        check("logo: home", pg.locator(".qr-cat").count() == 12)
        browser.close()

    for n in passed:
        print("ok  ", n)
    if errors:
        print("\nJS errors:\n  " + "\n  ".join(errors))
        return 1
    print(f"\n{len(passed)} checks passed at {a.width}px, no JS errors")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as e:
        print("FAILED:", e)
        sys.exit(1)
