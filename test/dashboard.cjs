const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright-core');

async function check(page, name, width, height, folder) {
  await page.setViewportSize({width, height});
  await page.goto(process.env.BM50_URL || 'http://127.0.0.1:8871');
  await page.waitForFunction(() => document.querySelector('#loading').hidden);
  const error = await page.textContent('#error');
  assert.equal(error, '');
  assert.deepEqual(await page.locator('#pose option').evaluateAll(opts=>opts.map(o=>o.value)),
                   ['x90','x-90','y90','y-90']);
  assert.equal(await page.inputValue('#time'), '0');
  assert.equal(await page.getAttribute('#time', 'max'), '800');
  const pixels = () => page.locator('#world').evaluate(canvas => {
    const image = document.createElement('canvas');
    image.width = canvas.width;
    image.height = canvas.height;
    const ctx = image.getContext('2d');
    ctx.drawImage(canvas, 0, 0);
    const data = ctx.getImageData(0, 0, image.width, image.height).data;
    let count = 0, sumY = 0, edge = 0;
    for (let i = 0; i < data.length; i += 4) {
      if (data[i] < 140 && data[i+2] > data[i] + 15) {
        count++;
        const x = i/4 % image.width, y = Math.floor(i/4/image.width);
        sumY += y;
        if (x < 2 || x >= image.width-2 || y < 2 || y >= image.height-2) edge++;
      }
    }
    return {count, center:sumY/count, edge};
  });
  const capture = label => page.screenshot({path:path.join(folder,`bm50-${name}-${label}.png`),fullPage:true});
  await capture('initial');
  const first = await pixels();
  assert.ok(first.count > 500 && !first.edge, JSON.stringify(first));
  await page.click('#next');
  assert.equal(await page.inputValue('#time'),'1');
  await page.click('#play');
  await page.waitForFunction(() => Number(document.querySelector('#time').value) > 10);
  await page.click('#play');
  await page.locator('#time').press('End');
  await capture('final');
  const last = await pixels();
  assert.ok(last.count > 500 && !last.edge, JSON.stringify({first,last}));
  assert.equal(await page.inputValue('#time'),'800');
  await page.locator('#world').dragTo(page.locator('#world'), {sourcePosition:{x:140,y:140},targetPosition:{x:220,y:200}});
  assert.notDeepEqual(await pixels(),last);
  assert.equal(await page.evaluate(()=>document.body.scrollWidth),width);
  await page.click('#torques');
  assert.match(await page.textContent('#read0'), /N·m/);
  await page.click('#trainingTab');
  await page.waitForSelector('#matrix button');
  assert.equal(await page.locator('#matrix button').count(),20);
  assert.match(await page.textContent('#testScore'), /0 \/ 20/);
  assert.ok(await page.locator('#matrix').evaluate(el=>el.scrollWidth<=el.clientWidth));
  await capture('training');
  await page.locator('#matrix button').first().click();
  await page.waitForFunction(()=>document.querySelector('#time').max==='800');
  assert.equal(await page.inputValue('#seed'),'10042');
  await page.click('#hold');
  await page.waitForFunction(()=>document.querySelector('#loading').hidden);
  assert.equal(await page.textContent('#result'),'未站稳');
  assert.equal(await page.textContent('#error'),'');
}

(async () => {
  const browser = await chromium.launch({channel:'msedge',args:['--enable-unsafe-swiftshader']});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror',err=>errors.push(err.message));
    for (const [name,w,h] of [['desktop',1440,900],['mobile',390,844]]) {
      await check(page,name,w,h,process.argv[2]);
    }
    assert.deepEqual(errors,[]);
  } finally { await browser.close(); }
})();
