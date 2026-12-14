'use strict';

// Test the local inspector with a real inference service and the bundled PNG.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('playwright-core');

const url = new URL(process.env.STUDIO_URL || 'http://127.0.0.1:8020/');
const upload = path.join(__dirname, '..', 'data', 'images', 'test_horse1.png');

async function checkWidths(page) {
  for (const width of [320, 390, 768, 1440]) {
    await page.setViewportSize({width, height: 900});
    await page.evaluate(() => document.fonts.ready);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
  }
}

async function checkPhoto(page, count) {
  await page.waitForFunction(n => ['#subjects', '#boxes'].every(
    id => document.querySelectorAll(id + ' button').length === n
  ), count);
  await page.locator('#photo').evaluate(photo => photo.decode());
}

async function check() {
  assert.ok(['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname), 'Use a loopback Studio URL');
  const browser = await chromium.launch({executablePath: process.env.CHROME_PATH, headless: true});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 900}, reducedMotion: 'reduce'});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('response', response => {
      if (response.status() >= 400) errors.push(response.status() + ' ' + response.url());
    });
    await page.route('**/*', route => {
      if (new URL(route.request().url()).origin === url.origin) return route.continue();
      errors.push(route.request().url());
      return route.abort();
    });
    await page.goto(url.href);
    await checkPhoto(page, 5);
    await page.locator('#service.online').waitFor();
    assert.match(await page.locator('#photo').getAttribute('src'), /horses\.jpg$/);
    await checkWidths(page);
    const fonts = await page.evaluate(() => [...document.fonts].filter(font => font.status === 'loaded').length);
    assert.ok(fonts >= 3, 'Expected display, body and monospace fonts');
    const theme = () => page.locator('html').getAttribute('data-theme');
    const initial = await theme();
    assert.ok(['dark', 'light'].includes(initial));
    await page.locator('#theme').click();
    assert.equal(await theme(), initial === 'dark' ? 'light' : 'dark');
    await page.locator('#theme').click();
    assert.equal(await theme(), initial);

    const subjects = page.locator('#subjects button');
    await subjects.nth(1).click();
    assert.equal(await subjects.nth(1).getAttribute('aria-pressed'), 'true');
    assert.equal(await subjects.first().getAttribute('aria-pressed'), 'false');
    assert.equal(await page.locator('#boxes button').nth(1).getAttribute('aria-pressed'), 'true');
    const cutoff = page.locator('#cutoff');
    // Threshold comparisons use the full score before presentation rounding.
    const score = require('../docs/samples.json').samples[0].horses[1].top3[0].score;
    await cutoff.fill(String(Math.ceil(score * 100)));
    assert.equal(await page.locator('#verdict').textContent(), 'Review');
    await cutoff.press('ArrowLeft');
    assert.equal(await page.locator('#verdict').textContent(), 'Accepted');
    for (const [key, value, verdict] of [['End', '100', 'Review'], ['Home', '0', 'Accepted']]) {
      await cutoff.press(key);
      assert.equal(await cutoff.inputValue(), value);
      assert.equal((await page.locator('#verdict').textContent()).trim(), verdict);
    }
    const samples = page.locator('#samples button');
    await samples.nth(1).click();
    await checkPhoto(page, 1);
    await samples.nth(2).click();
    await checkPhoto(page, 7);
    const pendingDownload = page.waitForEvent('download');
    await page.locator('#save').click();
    const download = await pendingDownload;
    assert.match(download.suggestedFilename(), /\.json$/);
    const report = JSON.parse(fs.readFileSync(await download.path(), 'utf8'));
    assert.equal(report.horses.length, 7);
    assert.equal(report.abstain, 0);
    assert.equal(report.recorded_sample, true);
    await samples.first().click();
    await checkPhoto(page, 5);

    const pendingUpload = page.waitForResponse(response =>
      response.request().method() === 'POST' && new URL(response.url()).pathname === '/api/analyze'
    );
    await page.locator('#file').setInputFiles(upload);
    const response = await pendingUpload;
    assert.equal(response.status(), 200);
    assert.equal(response.request().headers()['content-type'], 'image/png');
    await page.locator('#feedback').filter({hasText: 'Analysis complete'}).waitFor();
    await checkPhoto(page, 1);
    assert.match(await page.locator('#photo').getAttribute('src'), /^blob:/);
    assert.equal(await page.locator('#filename').textContent(), path.basename(upload));

    await page.locator('#studyLink').click();
    await page.locator('#study').waitFor();
    assert.deepEqual((await page.locator('#matrix td').allTextContents()).map(Number),
      require('../docs/augmented-test.json').confusion_matrix.flat());
    await page.locator('#mistakes').click();
    assert.equal(await page.locator('#records button').count(), 6);
    await page.locator('#baseline').click();
    const matrix = await page.locator('#matrix td').allTextContents();
    assert.equal(matrix.length, 49);
    assert.deepEqual(matrix.map(Number), require('../docs/grouped-test.json').confusion_matrix.flat());
    const records = page.locator('#records button');
    assert.equal(await records.count(), 72);
    await page.locator('#changed').click();
    assert.equal(await records.count(), 7);
    await page.locator('#review').click();
    assert.equal(await records.count(), 12);
    const policy = page.locator('#policyRange');
    await policy.press('Home');
    assert.equal(await records.count(), 0);
    await policy.press('End');
    assert.equal(await records.count(), 72);
    await page.locator('#resetPolicy').click();
    assert.equal(await records.count(), 12);
    await page.locator('#mistakes').click();
    assert.equal(await records.count(), 14);
    await checkWidths(page);
    await records.first().click();
    await page.locator('#detail').waitFor();
    await page.locator('#original').evaluate(image => image.decode());
    await page.keyboard.press('Escape');
    await page.locator('#detail').waitFor({state: 'hidden'});
    await page.locator('#latest').click();
    await page.locator('#matrix button.hit').first().click();
    assert.equal(await records.count(), require('../docs/augmented-test.json').confusion_matrix[0][0]);
    await page.locator('#inspectLink').click();
    await page.locator('#photo').waitFor();
    assert.deepEqual(errors, []);
    console.log('Studio passed sample selection, cutoff, JSON, live upload, study and layout checks.');
  } finally {
    await browser.close();
  }
}

check().catch(error => { console.error(error); process.exitCode = 1; });
