"""Render an HTML figure (e.g. framework.html from framework.py) to vector PDF and 5x PNG with headless Chromium.
Usage (from code/): python rend1.py framework   -> ../figures/framework.pdf, ../figures/framework.png
Requires: pip install playwright && playwright install chromium (or set CHROME to a local Chrome executable)."""
import asyncio, os, sys
from playwright.async_api import async_playwright


async def main(n):
    os.makedirs('../figures', exist_ok=True)
    async with async_playwright() as p:
        exe = os.environ.get('CHROME')
        b = await p.chromium.launch(executable_path=exe) if exe else await p.chromium.launch()
        pg = await b.new_page(device_scale_factor=5, viewport={'width': 760, 'height': 600})
        await pg.goto('file://' + os.path.abspath(f'{n}.html'))
        el = await pg.query_selector('.fig'); bb = await el.bounding_box()
        await el.screenshot(path=f'../figures/{n}.png'); h = bb['height'] / 96 * 25.4
        await pg.pdf(path=f'../figures/{n}.pdf', width='183mm', height=f'{h + 0.5:.1f}mm', print_background=True)
        print(n, round(h, 1), 'mm')
        await b.close()

asyncio.run(main(sys.argv[1]))
