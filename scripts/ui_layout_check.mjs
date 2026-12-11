import { chromium } from 'playwright-core';

const EDGE = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const BASE = 'http://127.0.0.1:8000';
const browser = await chromium.launch({ executablePath: EDGE, headless: true });

for (const width of [768, 1024, 1280]) {
  for (const mode of ['customer', 'merchant']) {
    const page = await browser.newPage({ viewport: { width, height: 900 } });
    await page.goto(`${BASE}/?mode=${mode}`, { waitUntil: 'networkidle', timeout: 60000 });
    const info = await page.evaluate(() => {
      const vw = document.documentElement.clientWidth;
      const bad = [];
      for (const el of document.querySelectorAll('*')) {
        const r = el.getBoundingClientRect();
        if (r.width > 0 && (r.right > vw + 0.5 || r.left < -0.5)) {
          bad.push(`${el.tagName}.${String(el.className).slice(0, 40)}`);
        }
      }
      return { vw, scrollWidth: document.documentElement.scrollWidth, bad: bad.slice(0, 8) };
    });
    console.log(`${width} ${mode}`, JSON.stringify(info));
    await page.close();
  }
}
await browser.close();
