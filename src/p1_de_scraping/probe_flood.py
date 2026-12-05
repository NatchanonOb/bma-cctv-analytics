"""
Probe: how does https://weather.bangkok.go.th/flood load its data?
Run from the repo root (venv active):  python src/p1_de_scraping/probe_flood.py
Needs:  pip install playwright requests   and   playwright install chromium

Prints:
  1. static HTML size vs browser-rendered HTML size (proves a browser is needed)
  2. the XHR/fetch requests the page makes (revealing the GetData JSON API)
  3. how many tables/rows the rendered page has
Also saves a screenshot and rendered HTML to data/cache/.
"""

import os

import requests
from playwright.sync_api import sync_playwright

URL = "https://weather.bangkok.go.th/flood"
OUT = os.path.join("data", "cache")
os.makedirs(OUT, exist_ok=True)

# 1. what a plain HTTP client sees
try:
    static_html = requests.get(URL, timeout=30, headers={"User-Agent": "Mozilla/5.0"}).text
    print(f"[static]   requests.get -> {len(static_html):,} chars | table rows: {static_html.lower().count('<tr')}")
except Exception as e:
    static_html = ""
    print(f"[static]   requests.get FAILED: {e!r}")

# 2. what a real browser sees
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    calls = []
    page.on(
        "response",
        lambda r: calls.append((r.status, r.request.resource_type, r.url))
        if r.request.resource_type in ("xhr", "fetch")
        else None,
    )
    page.goto(URL, wait_until="networkidle", timeout=90_000)
    page.wait_for_timeout(5_000)

    html = page.content()
    page.screenshot(path=os.path.join(OUT, "flood_probe.png"), full_page=True)
    with open(os.path.join(OUT, "flood_probe.html"), "w", encoding="utf-8") as fh:
        fh.write(html)

    print(f"[browser]  rendered     -> {len(html):,} chars | title: {page.title()!r}")
    print(f"[browser]  tables: {page.locator('table').count()} | table rows: {page.locator('tr').count()}")
    print(f"[browser]  XHR/fetch calls ({len(calls)}):")
    for status, kind, url in calls:
        print(f"   {status} {kind:5s} {url}")
    browser.close()

print(f"\nSaved screenshot + HTML in {OUT}/ (flood_probe.png / flood_probe.html)")