// Render one lambda-sweep scene as a cropped, square video frame sequence for the slides:
// only the output-space plot is kept (the readout, captions, curves and status rows are hidden),
// a small lambda counter is drawn inside the plot, and both scenes share one lambda schedule.
//   node render_crop.js <scene dir> <out dir> [fps]
// Then: ffmpeg -framerate 30 -i <out dir>/f%05d.png -c:v libx264 -pix_fmt yuv420p -crf 20 out.mp4
const { chromium } = require('playwright'); const fs = require('fs'); const path = require('path');
// shared schedule: lambda = 0 until 3 s, log sweep to 0.2 by 12 s, hold to 15.5 s, log sweep to 10 by 23 s, hold to 28 s
const SCHEDULE = 'SWEEP.uAt = (t) => t < 3 ? null : t < 12 ? lerp(-3, SWEEP.U1, SWEEP.ez(seg(t, 3, 12))) : t < 15.5 ? SWEEP.U1 : lerp(SWEEP.U1, 1, SWEEP.ez(seg(t, 15.5, 23)));';
(async () => {
  const dir = path.resolve(process.argv[2]); const out = path.resolve(process.argv[3]); const fps = +(process.argv[4] || 30);
  fs.mkdirSync(out, { recursive: true });
  let src = fs.readFileSync(path.join(dir, 'scene-sweep.js'), 'utf8');
  const re = /^SWEEP\.uAt = .*$/m; if (!re.test(src)) throw new Error('no uAt line'); src = src.replace(re, SCHEDULE);
  const b = await chromium.launch(); const pg = await b.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  const errs = []; pg.on('pageerror', e => errs.push(String(e)));
  await pg.goto('file://' + path.join(__dirname, 'preview', 'harness.html'));
  const css = fs.readFileSync(path.join(dir, 'base.css'), 'utf8') +
    '\n#stage { --ground:#F4EFE4 !important; --sans: Inter, Arial, sans-serif; background:#F4EFE4 } body { background:#F4EFE4 }' +
    '\n.lam-counter { position:absolute; right:22px; top:14px; font-size:46px; line-height:54px; font-weight:700;' +
    ' font-variant-numeric:tabular-nums; color:var(--second); background:rgba(244,239,228,0.85); padding:2px 10px; border-radius:6px }';
  await pg.evaluate((css) => { document.getElementById('base').textContent = css; }, css);
  await pg.addScriptTag({ content: '(function(){' + src + '})()' });
  await pg.evaluate(() => {
    const s = scenes.sweep; s.init(kit); s.render(0);
    const plot = kit.stage.querySelector('.sweep-plot');
    for (const el of Array.from(plot.parentElement.children)) if (el !== plot) el.style.display = 'none';
    const c = document.createElement('div'); c.className = 'lam-counter'; plot.appendChild(c);
    window.__frame = (t) => { s.render(t); c.textContent = 'λ = ' + kit.stage.querySelector('.sweep-num').textContent; };
  });
  const plotBox = await pg.evaluate(() => { const r = kit.stage.querySelector('.sweep-plot').getBoundingClientRect(); return { x: r.left, y: r.top, width: r.width, height: r.height }; });
  const dur = await pg.evaluate(() => kit.dur), n = Math.round(dur * fps);
  for (let f = 0; f <= n; f++) {
    await pg.evaluate((t) => window.__frame(t), f / fps);
    await pg.screenshot({ path: path.join(out, 'f' + String(f).padStart(5, '0') + '.png'), clip: plotBox });
  }
  console.log('frames', n + 1, 'crop', JSON.stringify(plotBox), 'errors:', errs); await b.close();
})();
