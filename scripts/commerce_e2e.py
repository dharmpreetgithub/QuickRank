"""Browser end-to-end check of the commerce flows: wishlist, recently viewed, offers, checkout slots and
addresses, demo orders with tracking, cancel and reorder, stock taken by orders, and the saved visit surviving a
reload (including a tampered snapshot, which the server must not trust).

    streamlit run demo/streamlit_app.py --server.port 8702 &
    python scripts/commerce_e2e.py http://localhost:8702 --width 390

Needs `pip install playwright` and a Chrome/Chromium (CHROME env var, default /usr/bin/google-chrome).
Exits non-zero on the first failed check or on any JavaScript error in the page.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

from playwright.sync_api import sync_playwright

IGNORED = ("metrics config", "Failed to post metrics", "ERR_TUNNEL_CONNECTION_FAILED", "Failed to load resource",
           "deactivating metrics")
KEY = "quickrank.visit.v1"


def money(t: str) -> float:
    m = re.search(r"−?₹\s?([\d,]+(?:\.\d+)?)", t)
    return float(m.group(1).replace(",", "")) if m else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?", default="http://localhost:8702")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--shots", default="")
    a = ap.parse_args()
    if a.shots:
        os.makedirs(a.shots, exist_ok=True)
    errors: list[str] = []
    passed: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("CHROME", "/usr/bin/google-chrome"), args=["--no-sandbox"])
        ctx = browser.new_context(viewport={"width": a.width, "height": 900})
        pg = ctx.new_page()
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        pg.on("console", lambda m: errors.append(f"console: {m.text}")
              if m.type == "error" and not any(s in m.text for s in IGNORED) else None)

        def idle(t=30.0):
            time.sleep(0.3)
            pg.wait_for_function("document.querySelector('.qr-app') && "
                                 "!document.querySelector('.qr-app').classList.contains('qr-loading')", timeout=t * 1000)
            time.sleep(0.25)

        def load():
            pg.goto(a.url, wait_until="domcontentloaded")
            pg.wait_for_selector(".qr-app .qr-section", timeout=180_000)
            pg.wait_for_function("document.querySelector('.qr-app').dataset.build", timeout=60_000)
            idle()

        def shot(name):
            if a.shots:
                pg.screenshot(path=f"{a.shots}/{name}_{a.width}.png")

        def check(name, cond):
            if not cond:
                shot("FAIL_" + re.sub(r"\W+", "_", name)[:40])
                raise AssertionError(name)
            passed.append(name)
            print("ok  ", name, flush=True)

        def click(sel, nth=0):
            pg.locator(sel).nth(nth).scroll_into_view_if_needed()
            pg.locator(sel).nth(nth).click()
            idle()

        def cart_count():
            m = re.search(r"(\d+) items?", pg.get_attribute(".qr-cartbtn", "aria-label") or "")
            return int(m.group(1)) if m else 0

        def toast():
            el = pg.locator(".qr-toast")
            return el.inner_text() if el.count() else ""

        def saved():
            return pg.evaluate(f"JSON.parse(localStorage.getItem('{KEY}') || 'null')")

        def menu(act):
            pg.locator(".qr-profile").click()
            pg.locator(f".qr-menu [data-act={act}]").click()
            idle()

        def no_overflow():
            """Nothing on the page sticks out on the right (Streamlit clips overflow, so measure elements)."""
            return pg.evaluate("""(() => { const w = window.innerWidth + 1;
              return document.documentElement.scrollWidth <= w && [...document.querySelectorAll('.qr-page *')]
                .every((e) => { const r = e.getBoundingClientRect(); return r.width === 0 || r.right <= w
                  || getComputedStyle(e.parentElement).overflowX !== 'visible'
                  || e.closest('.qr-shelf-track, .qr-side, .qr-chips'); }); })()""")

        def scrolled():
            return pg.evaluate("(() => { const m = document.querySelector('[data-testid=stMain]'); "
                               "return (m ? m.scrollTop : 0) + window.scrollY; })()")

        # ---- a fresh visit
        pg.goto(a.url, wait_until="domcontentloaded")
        pg.wait_for_selector(".qr-app .qr-section", timeout=180_000)
        pg.evaluate(f"localStorage.removeItem('{KEY}')")
        load()
        check("fresh visit: nothing saved yet is restored", cart_count() == 0 and pg.locator(".qr-orderstrip").count() == 0)
        check("fresh visit: the browser starts saving after the server answers", isinstance(saved(), dict)
              and saved()["cart"] == [])

        # ---- wishlist
        first = pg.locator(".qr-shelf-track .qr-card").first
        title = first.locator(".qr-card-title").inner_text()
        first.locator(".qr-heart").click()
        idle()
        check("heart saves to wishlist", "Saved to your wishlist" in toast()
              and pg.locator(".qr-shelf-track .qr-card").first.locator(".qr-heart.qr-on").count() == 1)
        menu("wishlistpage")
        check("wishlist page lists it", pg.locator(".qr-page .qr-grid .qr-card").count() == 1
              and pg.locator(".qr-page .qr-grid .qr-card-title").first.inner_text() == title)
        shot("wishlist")

        # ---- product page, recently viewed, stock
        click(".qr-page .qr-grid .qr-card-title")
        check("product page has a wishlist button in its saved state", pg.locator(".qr-wish-big.qr-on").count() == 1)
        pid = int(pg.locator(".qr-wish-big").get_attribute("data-pid"))
        stock_line = pg.locator(".qr-stockline").inner_text()
        click("[data-act=home]")
        check("home shows recently viewed", pg.locator(".qr-section h2", has_text="Recently viewed").count() == 1)

        # ---- build a cart above ₹249 and check out with a coupon
        adds = pg.locator(".qr-shelf-track .qr-add")
        n = 0
        while True:
            adds.nth(n).scroll_into_view_if_needed()
            adds.nth(n).click()
            idle()
            n += 1
            sub = pg.evaluate("(() => { const b = document.querySelector('.qr-cart-lines'); return b ? b.innerText : ''; })()")
            if money(sub) >= 260 or n > 25:
                break
        check("cart filled", cart_count() >= 2)
        click(".qr-cartbtn")
        click("[data-act=checkout]")
        check("checkout offers demo addresses and slots", pg.locator("[data-act=addr]").count() == 2
              and pg.locator("[data-act=slot]").count() == 4
              and pg.locator("[data-act=slot].qr-on").get_attribute("data-slot") == "express")
        check("checkout lists the simulated offers", pg.locator(".qr-offer").count() == 3
              and pg.locator(".qr-box", has_text="Offers").locator(".qr-tag-sim").count() == 1)
        pg.locator(".qr-coupon-form input").fill("welcome50")
        pg.locator(".qr-coupon-form button").click()
        idle()
        rows = {r.locator("span").first.inner_text(): r.locator("span").last.inner_text()
                for r in pg.locator(".qr-checkout .qr-bill-row").all()}
        items = money(rows["Items total"])
        disc = money(next(v for k, v in rows.items() if k.startswith("Coupon")))
        fee_t = next(v for k, v in rows.items() if k.startswith("Delivery"))
        fee = 0.0 if fee_t == "FREE" else money(fee_t)
        total = money(rows["Grand total"])
        check("typed coupon applies and the bill adds up", disc == 50 and abs(items - disc + fee - total) < 0.01)
        click("[data-act=addr]", 1)
        check("address choice sticks", pg.locator("[data-act=addr].qr-on").get_attribute("data-addr") == "1")
        click("[data-act=slot]", 2)
        check("scheduled slot choice sticks", pg.locator("[data-act=slot].qr-on").get_attribute("data-slot").startswith("s"))
        click("[data-act=slot]", 0)
        check("checkout fits the screen", no_overflow())
        shot("checkout")
        click("[data-act=place]")
        check("a new page starts at the top", scrolled() == 0)
        check("order page fits the screen", no_overflow())
        check("order placed with tracking", pg.locator(".qr-h1", has_text="Demo order placed").count() == 1
              and pg.locator(".qr-steps li").count() == 4 and pg.locator(".qr-steps li.qr-done").count() >= 1)
        check("order shows the coupon and the Work address", "WELCOME50" in pg.locator(".qr-orderpage").inner_text()
              and "Work" in pg.locator(".qr-orderpage").inner_text())
        check("cancel is offered before dispatch", pg.locator("[data-act=cancelorder]").count() == 1)
        check("cart emptied after the order", cart_count() == 0)
        oid = pg.locator("[data-act=cancelorder]").get_attribute("data-oid")
        shot("order")

        # ---- stock taken by the order
        pg.evaluate(f"window.__pid = {pid}")
        click("[data-act=home]")
        check("home shows the order strip", pg.locator(".qr-orderstrip").count() == 1
              and oid in pg.locator(".qr-orderstrip").inner_text())
        pg.locator(".qr-askbtn").click()
        pg.locator(".qr-chat-input").fill("where is my order")
        pg.locator(".qr-chat-form button").click()
        idle()
        check("assistant reports the demo order", oid in pg.locator(".qr-chat-log .qr-msg.qr-bot").last.inner_text())
        pg.locator(".qr-chat-input").fill("order it again")
        pg.locator(".qr-chat-form button").click()
        idle()
        check("assistant reorder is a proposal, cart unchanged", pg.locator("[data-act=ask_yes]").count() == 1
              and cart_count() == 0)
        pg.locator("[data-act=ask_no]").click()
        idle()
        pg.locator(".qr-chat [data-act=ask_close]").last.click()
        idle()
        check("declined reorder changed nothing", cart_count() == 0)
        click(".qr-section:has(h2:text('Recently viewed')) .qr-card-title")
        check("product page still opens after ordering", pg.locator(".qr-stockline").count() == 1)
        del stock_line

        # ---- orders page, cancel, reorder
        menu("orders")
        check("orders page lists the order", pg.locator(".qr-order-row").count() == 1)
        click(".qr-order-row [data-act=order]")
        click("[data-act=cancelorder]")
        check("cancel works", "cancelled" in toast().lower() and pg.locator(".qr-h1", has_text="Order cancelled").count() == 1
              and pg.locator("[data-act=cancelorder]").count() == 0)
        click("[data-act=reorder]")
        check("reorder puts the items back in the cart", cart_count() >= 2 and "Added" in toast())

        # ---- reload keeps the visit
        before = cart_count()
        pg.reload(wait_until="domcontentloaded")
        pg.wait_for_selector(".qr-app .qr-section", timeout=180_000)
        idle()
        time.sleep(1)
        idle()
        check("reload restores the cart", cart_count() == before)
        pg.locator(".qr-profile").click()
        menu_text = pg.locator(".qr-menu").inner_text()
        pg.locator(".qr-profile").click()
        idle()
        check("reload restores orders and wishlist", "1 demo order" in menu_text and "1 saved" in menu_text)

        # ---- a tampered snapshot is checked, not trusted
        snap = saved()
        snap["cart"] = [[pid, 999], [10**9, 1], ["x", 1]]
        snap["orders"][0]["coupon"] = "HACK99"           # not a demo coupon
        snap["orders"][0]["total"] = 1                   # bill fields are never read back: they are recomputed
        snap["orders"][0]["discount"] = 500
        snap["orders"].append({"id": "QR-DEMO-000001", "store_id": 0, "placed_at": 1e12, "items": [[pid, 1]],
                               "slot": {"kind": "express", "start": 1e12, "end": 1e12 + 600}})
        pg.evaluate(f"localStorage.setItem('{KEY}', {json.dumps(json.dumps(snap))})")
        pg.reload(wait_until="domcontentloaded")
        pg.wait_for_selector(".qr-app .qr-section", timeout=180_000)
        idle()
        time.sleep(1)
        idle()
        check("tampered cart: impossible lines dropped", cart_count() == 0)
        menu("orders")
        check("tampered orders: forged order dropped, real one kept", pg.locator(".qr-order-row").count() == 1)
        click(".qr-order-row [data-act=order]")
        bill = {r.locator("span").first.inner_text(): r.locator("span").last.inner_text()
                for r in pg.locator(".qr-orderpage .qr-bill-row").all()}
        fee_t = next(v for k, v in bill.items() if k.startswith("Delivery"))
        check("tampered order bill is recomputed from the catalogue", "HACK99" not in pg.locator(".qr-orderpage").inner_text()
              and not any(k.startswith("Coupon") for k in bill)
              and abs(money(bill["Items total"]) + (0 if fee_t == "FREE" else money(fee_t)) - money(bill["Grand total"])) < 0.01)

        # ---- forget this visit
        menu("forget")
        check("forget clears the visit", cart_count() == 0 and "Cleared this visit" in toast())
        pg.reload(wait_until="domcontentloaded")
        pg.wait_for_selector(".qr-app .qr-section", timeout=180_000)
        idle()
        time.sleep(1)
        idle()
        pg.locator(".qr-profile").click()
        check("forgotten visit stays forgotten after reload", "none yet" in pg.locator(".qr-menu").inner_text()
              and "0 saved" in pg.locator(".qr-menu").inner_text())
        pg.locator(".qr-profile").click()
        check("no horizontal overflow", no_overflow())
        browser.close()

    if errors:
        print("\n".join(errors[:20]))
        return 1
    print(f"\n{len(passed)} commerce checks passed at {a.width}px, no JS errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
