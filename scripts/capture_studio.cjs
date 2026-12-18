'use strict';

// Refresh the README screenshots from a built offline study served on loopback, for example:
//   python scripts/build_studio.py
//   python -m http.server 8080 --bind 127.0.0.1 --directory artifacts/studio
//   npm install --prefix /tmp/atlas --no-save --ignore-scripts playwright-core@1.56.1
//   NODE_PATH=/tmp/atlas/node_modules CHROME_PATH=<path to Chrome> node scripts/capture_studio.cjs
const assert = require('node:assert/strict');
const path = require('node:path');
const {chromium} = require('playwright-core');

const url = new URL(process.env.STUDIO_URL || 'http://127.0.0.1:8080/');
const docs = path.join(__dirname, '..', 'docs');

async function settle(page) {
  await page.evaluate(async () => {
    for (const image of document.querySelectorAll('img[loading=lazy]')) image.loading = 'eager';
    await document.fonts.ready;
    await Promise.all([...document.images].map(image => image.decode().catch(() => null)));
  });
}

async function open(browser, scheme, size, hash) {
  const page = await browser.newPage({viewport: size, colorScheme: scheme, reducedMotion: 'reduce'});
  await page.route('**/*', route => {
    if (new URL(route.request().url()).origin === url.origin) return route.continue();
    return route.abort();
  });
  await page.goto(new URL(hash, url).href);
  await page.waitForFunction(() => document.querySelectorAll('#subjects button').length === 5);
  assert.equal(await page.locator('html').getAttribute('data-theme'), scheme);
  return page;
}

async function capture() {
  assert.ok(['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname), 'Use a loopback Studio URL');
  const browser = await chromium.launch({executablePath: process.env.CHROME_PATH, headless: true});
  try {
    const inspector = await open(browser, 'light', {width: 1440, height: 980}, '#inspector');
    assert.match(await inspector.locator('#photo').getAttribute('src'), /horses\.jpg$/);
    await inspector.evaluate(() => window.scrollTo(0, 0));
    await settle(inspector);
    await inspector.screenshot({path: path.join(docs, 'inspector.png')});
    await inspector.close();

    const study = await open(browser, 'dark', {width: 1440, height: 1366}, '#study');
    await study.locator('#study').waitFor();
    assert.equal(await study.locator('#latest').getAttribute('aria-pressed'), 'true');
    await study.locator('#mistakes').click();
    assert.equal(await study.locator('#records button').count(), 6);
    await study.mouse.move(0, 0);
    // Start at the appendix title so the six error cards fit whole in the frame.
    await study.evaluate(() => window.scrollTo(0, document.getElementById('study').offsetTop - 28));
    await settle(study);
    await study.screenshot({path: path.join(docs, 'study.png')});
    await study.close();
    console.log('Wrote docs/inspector.png and docs/study.png.');
  } finally {
    await browser.close();
  }
}

capture().catch(error => { console.error(error); process.exitCode = 1; });
