// Render still frames of one animation's scene outside the Motion player, with a minimal stand-in for its kit.
//   node run.js ../H0_40 0,7,12.5,18,27      (needs Node with Playwright and its Chromium)
// Writes frame_<t>.png here and prints the times at which each labelled output changes class
// (0 benign unflagged, 1 benign flagged, 2 harmful flagged, 3 harmful unflagged).
const { chromium } = require('playwright'); const fs = require('fs'); const path = require('path');
(async () => {
  const dir = path.resolve(process.argv[2] || '../H0_40');
  const times = (process.argv[3] || '0,7,12.5,18,27').split(',').map(Number);
  const b = await chromium.launch(); const pg = await b.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  const errs = []; pg.on('pageerror', e => errs.push(String(e)));
  await pg.goto('file://' + path.join(__dirname, 'harness.html'));
  await pg.evaluate((css) => { document.getElementById('base').textContent = css; }, fs.readFileSync(path.join(dir, 'base.css'), 'utf8'));
  await pg.addScriptTag({ content: '(function(){' + fs.readFileSync(path.join(dir, 'scene-sweep.js'), 'utf8') + '})()' });
  const info = await pg.evaluate(() => { const s = scenes.sweep; s.init(kit); s.render(0);
    return s.flips.map(f => f.map(x => x.t.toFixed(2) + 's:' + x.from + '>' + x.to).join(' ')); });
  console.log('class changes (A..E):', JSON.stringify(info));
  for (const t of times) { await pg.evaluate((t) => scenes.sweep.render(t), t); await pg.screenshot({ path: path.join(__dirname, 'frame_' + String(t).replace('.', '_') + '.png') }); }
  console.log('errors:', errs); await b.close();
})();
