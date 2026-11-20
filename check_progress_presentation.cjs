const { chromium } = require('/tmp/whk-html-tools/node_modules/playwright');
const path = require('path');

(async () => {
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  const filename = process.argv[2] || 'PJ7_PROGRESS_PRESENTATION.html';
  const screenshotPrefix = process.argv[3] || 'pj7-slide';
  const target = 'file://' + path.resolve(__dirname, filename);
  await page.goto(target, { waitUntil: 'load' });
  const slideCount = await page.locator('.slide').count();
  const reports = [];
  for (let index = 0; index < slideCount; index++) {
    if (index > 0) await page.keyboard.press('ArrowRight');
    await page.waitForTimeout(420);
    const report = await page.locator('.slide.active').evaluate((slide) => ({
      title: slide.dataset.title,
      scrollHeight: slide.scrollHeight,
      clientHeight: slide.clientHeight,
      scrollWidth: slide.scrollWidth,
      clientWidth: slide.clientWidth,
    }));
    reports.push(report);
    if ([0, 3, 7, 12, 14, 15].includes(index)) {
      await page.screenshot({ path: `/tmp/${screenshotPrefix}-${String(index + 1).padStart(2, '0')}.png` });
    }
  }
  const videoReport = await page.locator('video').evaluateAll((videos) => videos.map((video) => ({
    readyState: video.readyState,
    duration: video.duration,
    videoWidth: video.videoWidth,
    videoHeight: video.videoHeight,
    error: video.error && video.error.message,
  })));
  console.log(JSON.stringify({ slideCount, reports, videoReport }, null, 2));
  await browser.close();
})();
