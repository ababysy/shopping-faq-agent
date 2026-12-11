import { chromium } from 'playwright-core';

const EDGE = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const BASE = 'http://127.0.0.1:8000';

const browser = await chromium.launch({ executablePath: EDGE, headless: true });

async function probe(label, url, viewport) {
  const page = await browser.newPage({ viewport });
  await page.goto(url, { waitUntil: 'networkidle', timeout: 60000 });
  const info = await page.evaluate(() => {
    const vw = document.documentElement.clientWidth;
    const bad = [];
    for (const el of document.querySelectorAll('*')) {
      const r = el.getBoundingClientRect();
      if (r.width > 0 && (r.right > vw + 0.5 || r.left < -0.5)) {
        bad.push({
          tag: el.tagName,
          cls: String(el.className).slice(0, 70),
          left: Math.round(r.left),
          right: Math.round(r.right),
          width: Math.round(r.width),
        });
      }
    }
    return {
      viewport: { width: vw, height: document.documentElement.clientHeight },
      scrollWidth: document.documentElement.scrollWidth,
      bodyScrollWidth: document.body.scrollWidth,
      bad: bad.slice(0, 20),
    };
  });
  console.log(`\n[${label}]`, JSON.stringify(info, null, 2));
  await page.close();
}

async function shot(label, url, viewport, ask, out) {
  const page = await browser.newPage({ viewport });
  await page.goto(url, { waitUntil: 'networkidle', timeout: 60000 });
  if (ask) {
    await page.fill('#input', ask);
    await page.press('#input', 'Enter');
    await page.waitForFunction(
      () => document.querySelectorAll('.msg').length >= 3 && !document.querySelector('#send').disabled,
      { timeout: 90000 }
    );
    await page.waitForTimeout(700);
  }
  await page.screenshot({ path: out });
  console.log(`[shot] ${label} -> ${out}`);
  await page.close();
}

await probe('merchant-390', `${BASE}/?mode=merchant`, { width: 390, height: 844 });
await probe('customer-390', `${BASE}/?mode=customer`, { width: 390, height: 844 });
await probe('merchant-1440', `${BASE}/?mode=merchant`, { width: 1440, height: 900 });

await shot(
  'customer-order-1440',
  `${BASE}/?mode=customer`,
  { width: 1440, height: 900 },
  '帮我查订单 SO2026000141 到哪了',
  'shots/ui-customer-order-1440.png'
);
await shot(
  'merchant-stock-1440',
  `${BASE}/?mode=merchant`,
  { width: 1440, height: 900 },
  '现在库存怎么样',
  'shots/ui-merchant-stock-1440.png'
);
await shot(
  'customer-390',
  `${BASE}/?mode=customer`,
  { width: 390, height: 844 },
  '什么时候发货',
  'shots/ui-customer-ask-390.png'
);
await shot(
  'merchant-390',
  `${BASE}/?mode=merchant`,
  { width: 390, height: 844 },
  '现在库存怎么样',
  'shots/ui-merchant-ask-390.png'
);

await browser.close();
