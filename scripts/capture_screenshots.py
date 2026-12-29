"""Capture the README screenshots from a running demo (local or live).

    python scripts/capture_screenshots.py http://localhost:8501 docs/screenshots

Every image is a real screenshot of the app at the URL given; nothing is drawn or edited afterwards.
Toasts are hidden before each shot so they don't cover the page. Needs Playwright and Chrome
(CHROME=/path/to/chrome, default: Playwright's Chromium).
"""
import argparse
import os
import time

from playwright.sync_api import sync_playwright


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with sync_playwright() as p:
        kw = {"executable_path": os.environ["CHROME"]} if os.environ.get("CHROME") else {}
        browser = p.chromium.launch(args=["--no-sandbox"], **kw)
        for width in (1280, 390):
            desktop = width > 600
            ctx = browser.new_context(viewport={"width": width, "height": 860 if desktop else 844},
                                      device_scale_factor=1 if desktop else 2)
            pg = ctx.new_page()

            def idle():
                time.sleep(0.35)
                pg.wait_for_function("document.querySelector('.qr-app') && "
                                     "!document.querySelector('.qr-app').classList.contains('qr-loading')", timeout=60_000)
                time.sleep(0.35)

            def top():
                pg.evaluate("(() => { const m = document.querySelector('[data-testid=stMain]');"
                            " if (m) m.scrollTop = 0; window.scrollTo(0, 0); })()")
                time.sleep(0.2)

            def shot(name):
                pg.evaluate("document.querySelectorAll('.qr-toast').forEach(t => t.remove())")
                time.sleep(0.1)
                pg.screenshot(path=f"{a.out}/{name}_{'desktop' if desktop else 'mobile'}.png")
                print("saved", name, width, flush=True)

            def search(q):
                i = pg.locator(".qr-search input")
                i.click()
                i.fill(q)
                i.press("Enter")
                idle()
                top()

            def click(sel, n=0):
                el = pg.locator(sel).nth(n)
                el.scroll_into_view_if_needed()
                el.click()
                idle()

            pg.goto(a.url)
            pg.wait_for_selector(".qr-app .qr-section", timeout=180_000)
            pg.evaluate("localStorage.removeItem('quickrank.visit.v1')")
            pg.reload()
            pg.wait_for_selector(".qr-app .qr-section", timeout=180_000)
            idle()
            shot("home")
            search("pyaaz 1kg")
            shot("search_hinglish")
            if desktop:
                search("eggs")
                if pg.locator(".qr-unavail").count():
                    pg.locator(".qr-unavail").first.scroll_into_view_if_needed()
                    time.sleep(0.3)
                    shot("search_substitutes")
                search("wireless earbuds for running")
                if pg.locator(".qr-amz-item").count():
                    pg.locator(".qr-amz-item").first.scroll_into_view_if_needed()
                    time.sleep(0.3)
                    shot("search_amazon_catalogue")
            search("milk")
            click(".qr-page > .qr-grid .qr-card-title")
            top()
            shot("product")
            click("[data-act=home]")
            for _ in range(6):
                click(".qr-shelf-track .qr-add", 0)
            click(".qr-cartbtn")
            click(".qr-drawer [data-act=checkout]")
            top()
            pg.locator("[data-form=coupon] input").fill("welcome50")
            pg.locator("[data-form=coupon] button").click()
            idle()
            top()
            shot("checkout")
            click("[data-act=place]")
            top()
            shot("order_tracking")
            pg.locator(".qr-askbtn").click()
            time.sleep(0.5)
            for m in ["I am vegetarian", "breakfast for 2 under 300"]:
                pg.locator(".qr-chat-input").fill(m)
                pg.locator(".qr-chat-form button").click()
                idle()
                time.sleep(0.4)
            shot("assistant")
            pg.keyboard.press("Escape")
            idle()
            if desktop:
                pg.locator(".qr-profile").click()
                pg.locator(".qr-menu [data-act=insights]").click()
                idle()
                top()
                shot("how_it_works")
            ctx.close()
        browser.close()


if __name__ == "__main__":
    main()
