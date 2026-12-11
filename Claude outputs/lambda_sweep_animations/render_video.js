// Render one sweep scene to PNG frames: node render.js <scene dir> <out dir> <fps>
const { chromium } = require('playwright'); const fs = require('fs'); const path = require('path');
(async () => {
  const dir = path.resolve(process.argv[2]); const out = path.resolve(process.argv[3]); const fps = +(process.argv[4] || 30);
  fs.mkdirSync(out, { recursive: true });
  const b = await chromium.launch(); const pg = await b.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  const errs = []; pg.on('pageerror', e => errs.push(String(e)));
  await pg.goto('file://' + path.join(__dirname, 'preview', 'harness.html'));
  const css = fs.readFileSync(path.join(dir, 'base.css'), 'utf8') +
    '\n#stage { --ground:#F4EFE4 !important; --sans: Inter, Arial, sans-serif; background:#F4EFE4 } body { background:#F4EFE4 }';
  await pg.evaluate((css) => { document.getElementById('base').textContent = css; }, css);
  await pg.addScriptTag({ content: '(function(){' + fs.readFileSync(path.join(dir, 'scene-sweep.js'), 'utf8') + '})()' });
  await pg.evaluate(() => { const s = scenes.sweep; s.init(kit); s.render(0); });
  const dur = await pg.evaluate(() => kit.dur);
  const n = Math.round(dur * fps);
  for (let f = 0; f <= n; f++) {
    await pg.evaluate((t) => scenes.sweep.render(t), f / fps);
    await pg.screenshot({ path: path.join(out, 'f' + String(f).padStart(5, '0') + '.png') });
  }
  console.log('frames', n + 1, 'errors:', errs); await b.close();
})();
