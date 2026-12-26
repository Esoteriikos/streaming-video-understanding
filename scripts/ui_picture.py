"""Take the README picture of a running ``svu ui``.

The browser must be able to play the film, which needs Chrome or Edge and not plain Chromium.

    uv run --group browser python scripts/ui_picture.py "When is a cyclist riding along the street?"
"""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import sync_playwright


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("question")
    p.add_argument("--policy", default="uniform")
    p.add_argument("--url", default="http://127.0.0.1:8791/")
    p.add_argument("--browser", default="chrome", help="chrome or msedge")
    p.add_argument("--need-answer", action="store_true", help="fail without a model's answer")
    p.add_argument("--out", type=Path, default=Path("docs/ui.jpg"))
    args = p.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.browser)
        page = browser.new_page(viewport={"width": 1280, "height": 752}, device_scale_factor=1.5)
        page.goto(args.url + "#" + urlencode({"policy": args.policy, "q": args.question}))
        said = "#answer .said" if args.need_answer else "#answer strong, #answer .said"
        page.locator(said).first.wait_for(timeout=120_000)
        page.wait_for_timeout(1500)
        page.locator("#frames button").first.click()
        page.wait_for_timeout(2500)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=args.out, type="jpeg", quality=82)
        browser.close()
    print(f"wrote {args.out}, {args.out.stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main()
