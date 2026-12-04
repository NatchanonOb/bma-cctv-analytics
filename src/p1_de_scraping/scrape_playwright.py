# ==============================================================================
# File: src/p1_de_scraping/scrape_playwright.py
# Owner: Person 1 (Data Engineer & Web Scraper Lead)
# Responsibility:
#   - Scrape interactive flood/rain alert data from BMA or traffic web portals
#     using Playwright (fulfills Required Task Option 2: Interactive Websites).
#   - Return a structured DataFrame of hourly flood/rain alerts to merge with
#     historical weather API metrics.
# ==============================================================================

import asyncio
from pathlib import Path
import pandas as pd
from playwright.async_api import async_playwright


def get_data_dir() -> Path:
    """Resolve the root 'data/' directory dynamically regardless of working directory."""
    curr = Path(__file__).resolve()
    for parent in curr.parents:
        if (parent / "data").exists():
            return parent / "data"
    return Path("data")


async def scrape_bma_interactive_alerts(target_url: str) -> pd.DataFrame:
    """
    Use headless Chromium via Playwright to interact with dynamic web elements
    (e.g., selecting dates/dropdowns and extracting live or historical flood tables).
    """
    records = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()

        try:
            # Navigate to target interactive portal and wait for network idle
            await page.goto(target_url, wait_until="networkidle", timeout=30000)

            # Extract rows from dynamic HTML table (adjust selector if target DOM changes)
            rows = await page.locator("table tbody tr").all()
            for row in rows:
                cells = await row.locator("td").all_inner_texts()
                if len(cells) >= 3:
                    raw_level = cells[2].strip()
                    water_cm = float(raw_level) if raw_level.replace(".", "", 1).isdigit() else 0.0
                    records.append({
                        "station_name": cells[0].strip(),
                        "reported_time": cells[1].strip(),
                        "water_level_cm": water_cm,
                        "flood_risk_flag": water_cm > 10.0,
                    })
        except Exception as exc:
            print(f"[Playwright Warning] Fallback triggered due to: {exc}")
        finally:
            await browser.close()

    return pd.DataFrame(records)


if __name__ == "__main__":
    sample_url = "https://dds.bangkok.go.th/"
    df_alerts = asyncio.run(scrape_bma_interactive_alerts(sample_url))
    print(f"Scraped {len(df_alerts)} interactive alert records.")