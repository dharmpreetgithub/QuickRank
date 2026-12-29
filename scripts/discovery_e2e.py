"""Browser check of discovery: collections, type counts, price bands, pack sizes, category/collection and popular
suggestions. Same setup as scripts/commerce_e2e.py."""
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
    errors, passed = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("CHROME", "/usr/bin/google-chrome"), args=["--no-sandbox"])
        pg = browser.new_page(viewport={"width": a.width, "height": 900})
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        pg.on("console", lambda m: errors.append(f"console: {m.text}")
              if m.type == "error" and not any(s in m.text for s in IGNORED) else None)

        def idle():
            time.sleep(0.3)
            pg.wait_for_function("!document.querySelector('.qr-app').classList.contains('qr-loading')", timeout=30_000)
            time.sleep(0.25)

        def check(name, cond):
            if not cond:
                if a.shots:
                    slug = re.sub(r"\W+", "_", name)[:40]
                    pg.screenshot(path=f"{a.shots}/FAIL_{slug}_{a.width}.png")
                raise AssertionError(name)
            passed.append(name)
            print("ok  ", name, flush=True)

        def prices():
            texts = pg.locator(".qr-page .qr-grid .qr-price").all_inner_texts()
            return [float(t.replace("₹", "").replace(",", "")) for t in texts]

        pg.goto(a.url, wait_until="domcontentloaded")
        pg.wait_for_selector(".qr-app .qr-section", timeout=180_000)
        idle()
        check("home lists collections", pg.locator(".qr-coll").count() == 6)
        pg.locator(".qr-coll").first.scroll_into_view_if_needed()
        pg.locator(".qr-coll").first.click()
        idle()
        check("collection page opens with types and counts", pg.locator(".qr-h1").inner_text() == "Breakfast table"
              and pg.locator(".qr-side button small").count() >= 5 and pg.locator(".qr-page .qr-grid .qr-card").count() > 10)
        pg.locator(".qr-side button", has_text="Milk").first.click()
        idle()
        check("collection type filter", pg.locator(".qr-h1").inner_text() == "Milk"
              and all("milk" in t.lower() for t in pg.locator(".qr-page .qr-grid .qr-card-title").all_inner_texts()))
        pg.select_option(".qr-toolbar [data-change=price]", "50-100")
        idle()
        ps = prices()
        check("price band 50–100", ps and all(50 <= x <= 100 for x in ps))
        pg.select_option(".qr-toolbar [data-change=price]", "500-")
        idle()
        check("price band over 500", all(x >= 500 for x in prices()))
        pg.select_option(".qr-toolbar [data-change=price]", "-")
        idle()
        if a.shots:
            pg.screenshot(path=f"{a.shots}/collection_{a.width}.png")

        # pack sizes
        pg.locator(".qr-page .qr-grid .qr-card-title").first.click()
        idle()
        n = pg.locator(".qr-size").count()
        check("product page shows pack sizes", n >= 2 and pg.locator(".qr-size.qr-on").count() == 1)
        cur = pg.locator(".qr-pdp h1").inner_text()
        pg.locator(".qr-size:not(.qr-on)").first.click()
        idle()
        check("pack size switches product", pg.locator(".qr-pdp h1").inner_text() != cur and pg.locator(".qr-size").count() == n)
        if a.shots:
            pg.screenshot(path=f"{a.shots}/sizes_{a.width}.png")

        # suggestions
        inp = pg.locator(".qr-search input")
        inp.click()
        time.sleep(0.3)
        check("popular searches from the simulated logs", pg.locator(".qr-suggest-h", has_text="Popular").count() == 1)
        inp.type("dair", delay=40)
        time.sleep(0.5)
        check("category suggestion", pg.locator(".qr-suggest-item [class=qr-kind]", has_text="Category").count() >= 1
              or pg.locator(".qr-suggest-item", has_text="Category").count() >= 1)
        pg.locator(".qr-suggest-item", has_text="Category").first.click()
        idle()
        check("category suggestion opens the category", "Dairy" in pg.locator(".qr-h1").inner_text())
        inp.click()
        inp.type("party", delay=40)
        time.sleep(0.5)
        pg.locator(".qr-suggest-item", has_text="Collection").first.click()
        idle()
        check("collection suggestion opens the collection", pg.locator(".qr-h1").inner_text() == "Party night")
        inp.fill("xyzzqq")
        inp.press("Enter")
        idle()
        check("gibberish query says nothing matched by keyword", pg.locator(".qr-interp-weak").count() == 1)
        inp.fill("milk")
        inp.press("Enter")
        idle()
        check("real query has no weak-match notice", pg.locator(".qr-interp-weak").count() == 0)
        check("no horizontal overflow", pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"))
        browser.close()
    if errors:
        print("\n".join(errors[:20]))
        return 1
    print(f"\n{len(passed)} discovery checks passed at {a.width}px, no JS errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
