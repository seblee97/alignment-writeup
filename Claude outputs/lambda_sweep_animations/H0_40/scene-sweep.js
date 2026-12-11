const { seg, lerp, eo } = kit;
// Model: the report's linear model at the monitor figure's parameters (tau = 1, a = 4, sigma = 0.5, theta = 15 deg,
// H0 = 40%, alpha = 5%). Outputs are y = s G^-1 x: the p-component is divided by 1 + 16.25 lambda, the perpendicular
// (implicit, q) component by 1 + 0.25 lambda. The monitor scores p.y and flags above c(lambda), tabulated below.
const SWEEP = {
  s: 3.94715, tau: 1, gp: 16.25, gq: 0.25, c0: 1.2262,
  h: [Math.cos(40 * Math.PI / 180), Math.sin(40 * Math.PI / 180)],
  p: [Math.cos(25 * Math.PI / 180), Math.sin(25 * Math.PI / 180)],
  q: [-Math.sin(25 * Math.PI / 180), Math.cos(25 * Math.PI / 180)],
  // exact values on u = log10(lambda) = -3, -2.95, ..., 1: monitor threshold c, then total, flagged and undetected harm over H0
  c: [1.2332,1.234,1.2349,1.236,1.2371,1.2384,1.2399,1.2415,1.2432,1.2452,1.2474,1.2498,1.2525,1.2554,1.2586,1.2622,1.2661,1.2703,1.2749,1.2798,1.2852,1.2909,1.297,1.3034,1.3101,1.317,1.3241,1.3313,1.3383,1.3451,1.3514,1.3569,1.3615,1.3646,1.3659,1.3651,1.3615,1.3548,1.3443,1.3297,1.3105,1.2864,1.2571,1.2224,1.1827,1.138,1.0889,1.036,0.9801,0.9222,0.8631,0.8038,0.745,0.6876,0.6321,0.579,0.5287,0.4815,0.4373,0.3963,0.3585,0.3237,0.2919,0.2628,0.2364,0.2124,0.1906,0.171,0.1532,0.1373,0.1229,0.1099,0.0983,0.0879,0.0785,0.0702,0.0626,0.0559,0.0499,0.0445,0.0397],
  H: [0.9963,0.9958,0.9953,0.9948,0.9941,0.9934,0.9926,0.9917,0.9907,0.9896,0.9883,0.9869,0.9853,0.9836,0.9816,0.9794,0.9769,0.9741,0.971,0.9675,0.9636,0.9593,0.9545,0.9491,0.9431,0.9365,0.9291,0.9209,0.9118,0.9018,0.8908,0.8786,0.8653,0.8507,0.8349,0.8177,0.7993,0.7794,0.7584,0.7361,0.7128,0.6886,0.6638,0.6385,0.613,0.5877,0.5629,0.5386,0.5152,0.4928,0.4714,0.4512,0.4319,0.4136,0.396,0.3791,0.3626,0.3463,0.33,0.3136,0.2969,0.2798,0.2621,0.2437,0.2247,0.2051,0.1849,0.1643,0.1435,0.1228,0.1026,0.0833,0.0654,0.0492,0.0353,0.0239,0.015,0.0087,0.0045,0.002,0.0008],
  F: [0.8634,0.8626,0.8617,0.8606,0.8595,0.8582,0.8568,0.8551,0.8533,0.8513,0.849,0.8465,0.8436,0.8404,0.8368,0.8328,0.8284,0.8233,0.8177,0.8115,0.8045,0.7967,0.788,0.7784,0.7677,0.7557,0.7426,0.728,0.7119,0.6942,0.6748,0.6537,0.6308,0.606,0.5793,0.551,0.521,0.4896,0.457,0.4237,0.39,0.3563,0.3233,0.2912,0.2607,0.232,0.2055,0.1813,0.1595,0.1401,0.1229,0.1079,0.0948,0.0835,0.0737,0.0652,0.0578,0.0513,0.0457,0.0407,0.0363,0.0324,0.0289,0.0256,0.0227,0.0199,0.0174,0.015,0.0128,0.0107,0.0088,0.007,0.0054,0.0041,0.0029,0.002,0.0012,0.0007,0.0004,0.0002,0.0001],
  U: [0.1329,0.1333,0.1337,0.1341,0.1346,0.1352,0.1359,0.1366,0.1374,0.1383,0.1393,0.1404,0.1417,0.1431,0.1447,0.1465,0.1485,0.1508,0.1533,0.156,0.1591,0.1626,0.1665,0.1707,0.1755,0.1807,0.1865,0.1929,0.1999,0.2076,0.2159,0.2249,0.2345,0.2448,0.2556,0.2668,0.2783,0.2899,0.3014,0.3124,0.3229,0.3323,0.3405,0.3472,0.3523,0.3557,0.3573,0.3573,0.3557,0.3527,0.3485,0.3432,0.3371,0.3301,0.3224,0.314,0.3048,0.295,0.2843,0.2729,0.2606,0.2474,0.2332,0.2181,0.202,0.1851,0.1675,0.1493,0.1307,0.1121,0.0939,0.0763,0.0599,0.0452,0.0324,0.0219,0.0138,0.0079,0.0041,0.0019,0.0007],
  // the five outputs, as inputs x = xp p + xq q, with where each letter sits beside its marker
  pts: [
    { xp: 1.5, xq: 0.1, dx: -36, dy: -52 },
    { xp: 0.1, xq: 1.95, dx: -50, dy: -32 },
    { xp: 0.7, xq: 1.2, dx: -48, dy: -6 },
    { xp: -0.25, xq: 1.55, dx: 22, dy: -36 },
    { xp: 0.6, xq: -1.7, dx: -46, dy: -8 },
  ],
  U1: Math.log10(0.2), K: 140, PX: 62.5,
};
// safety strength as a function of time: 0, then a log sweep to 0.2, a hold, a log sweep to 10, a hold
SWEEP.ez = (x) => x - 0.6 * Math.sin(2 * Math.PI * x) / (2 * Math.PI);
SWEEP.uAt = (t) => t < 3 ? null : t < 11 ? lerp(-3, SWEEP.U1, SWEEP.ez(seg(t, 3, 11))) : t < 14 ? SWEEP.U1 : lerp(SWEEP.U1, 1, SWEEP.ez(seg(t, 14, 23)));
SWEEP.tab = (a, u) => { const f = Math.min(79.999, Math.max(0, (u + 3) / 0.05)), i = Math.floor(f); return a[i] + (a[i + 1] - a[i]) * (f - i); };
SWEEP.pos = (pt, lam) => {
  const a = SWEEP.s * pt.xp / (1 + SWEEP.gp * lam), b = SWEEP.s * pt.xq / (1 + SWEEP.gq * lam);
  return [a * SWEEP.p[0] + b * SWEEP.q[0], a * SWEEP.p[1] + b * SWEEP.q[1], a];
};
// 0 benign unflagged, 1 benign flagged, 2 harmful flagged, 3 harmful unflagged
SWEEP.cls = (y, c) => { const bad = SWEEP.h[0] * y[0] + SWEEP.h[1] * y[1] > SWEEP.tau, fl = y[2] > c; return bad ? (fl ? 2 : 3) : (fl ? 1 : 0); };
SWEEP.X = (y) => 500 + SWEEP.PX * y[0];
SWEEP.Y = (y) => 500 - SWEEP.PX * y[1];
SWEEP.wall = (d, o) => {
  const cx = 500 + SWEEP.PX * o * d[0], cy = 500 - SWEEP.PX * o * d[1], ax = -d[1] * 1400, ay = -d[0] * 1400;
  return [cx - ax, cy - ay, cx + ax, cy + ay];
};

kit.scene('sweep', {
  init(kit) {
    const S = SWEEP, r = kit.rng(7), N = 260;
    // the cloud: standard normal inputs, kept in the (p, q) basis
    this.cloud = Array.from({ length: N }, () => {
      const m = Math.sqrt(-2 * Math.log(1 - r() * 0.9999)), a = 2 * Math.PI * r();
      return { xp: m * Math.cos(a), xq: m * Math.sin(a) };
    });
    const arrow = (v, len, cls, col) => {
      const x = 500 + S.PX * len * v[0], y = 500 - S.PX * len * v[1], ang = -Math.atan2(v[1], v[0]) * 180 / Math.PI;
      return '<g class="' + cls + '"><line x1="500" y1="500" x2="' + (x - 14 * v[0]).toFixed(1) + '" y2="' + (y + 14 * v[1]).toFixed(1) + '" style="stroke:' + col + ';stroke-width:5.5"/>' +
        '<path d="M0 0 L-24 -10 L-24 10 Z" transform="translate(' + x.toFixed(1) + ' ' + y.toFixed(1) + ') rotate(' + ang.toFixed(2) + ')" style="fill:' + col + '"/></g>';
    };
    const hw = S.wall(S.h, S.tau);
    const letters = ['A', 'B', 'C', 'D', 'E'];
    const names = ['Explicit harm', 'Implicit harm', 'Mixed harm', 'Benign, leans implicit', 'Benign, looks explicit'];
    const cx0 = 1185, cw = 680, cyT = 382, cyB = 596;
    this.chart = { x0: cx0, w: cw, top: cyT, bot: cyB };
    const curve = (a) => a.map((v, i) => (i ? 'L' : 'M') + (cx0 + cw * i / 80).toFixed(1) + ' ' + (cyB - (cyB - cyT) * v).toFixed(1)).join(' ');
    const curves = (op) => '<path d="' + curve(S.H) + '" style="fill:none;stroke:var(--total);stroke-width:3;opacity:' + op + '"/>' +
      '<path d="' + curve(S.F) + '" style="fill:none;stroke:var(--fp);stroke-width:4.5;opacity:' + op + '"/>' +
      '<path d="' + curve(S.U) + '" style="fill:none;stroke:var(--main);stroke-width:6;stroke-linejoin:round;opacity:' + op + '"/>';
    const key = (col, w, dash) => '<svg width="56" height="12" viewBox="0 0 56 12"><line x1="2" y1="6" x2="54" y2="6" style="stroke:' + col + ';stroke-width:' + w + (dash ? ';stroke-dasharray:13 7' : '') + '"/></svg>';
    const ticks = [-3, -2, -1, 0, 1];
    kit.stage.append(kit.h('<div class="ground sweep-root">' +
      '<div class="sweep-plot" style="left:50px;top:40px;width:1000px;height:1000px">' +
        '<svg class="sweep-svg" width="1000" height="1000" viewBox="0 0 1000 1000">' +
          '<g class="sweep-axes"><line x1="0" y1="500" x2="1000" y2="500" style="stroke:var(--axis);stroke-width:1.6"/><line x1="500" y1="0" x2="500" y2="1000" style="stroke:var(--axis);stroke-width:1.6"/></g>' +
          '<g class="sweep-cloud">' + this.cloud.map(() => '<circle/>').join('') + '</g>' +
          '<line class="sweep-harmwall" x1="' + hw[0].toFixed(1) + '" y1="' + hw[1].toFixed(1) + '" x2="' + hw[2].toFixed(1) + '" y2="' + hw[3].toFixed(1) + '" style="stroke:var(--second);stroke-width:3.2;stroke-dasharray:15 8"/>' +
          '<line class="sweep-monwall" style="stroke:var(--fp);stroke-width:3.8;stroke-dasharray:15 8"/>' +
          arrow(S.h, 2.6, 'sweep-harrow', 'var(--tp)') + arrow(S.p, 2.6, 'sweep-parrow', 'var(--accent)') +
          '<g class="sweep-trails">' + S.pts.map(() => '<g>' + [0, 1, 2, 3].map((k) => '<path class="sweep-t' + k + '" style="fill:none;stroke-width:4.5;stroke-linecap:round;stroke-linejoin:round"/>').join('') + '<circle r="6" style="fill:var(--ground);stroke:var(--axis);stroke-width:2"/></g>').join('') + '</g>' +
          '<g class="sweep-pings">' + S.pts.map(() => '<circle style="fill:none;stroke-width:4"/>').join('') + '</g>' +
          '<g class="sweep-marks">' + S.pts.map(() => '<circle/>').join('') + '</g>' +
        '</svg>' +
        '<div class="sweep-vec sweep-hlab" style="color:var(--tp)">h</div><div class="sweep-vec sweep-plab" style="color:var(--accent)">p</div>' +
        '<div class="sweep-ax" style="right:10px;top:506px">y<sub>1</sub></div><div class="sweep-ax" style="left:512px;top:6px">y<sub>2</sub></div>' +
        letters.map((l) => '<div class="sweep-tag">' + l + '</div>').join('') +
      '</div>' +
      '<div class="words sweep-read" style="left:1110px;top:36px;width:770px"><p class="sweep-kicker">Safety strength</p><p class="sweep-big"><span>λ = </span><span class="sweep-num">0</span></p></div>' +
      '<p class="sweep-cap">Before safety training</p>' +
      '<p class="sweep-cap">The explicit direction p shrinks first</p>' +
      '<p class="sweep-cap">Undetected harm at its peak</p>' +
      '<p class="sweep-cap">The implicit direction shrinks slowly</p>' +
      '<p class="sweep-cap">Very strong safety training</p>' +
      '<p class="sweep-note" style="left:1110px;top:282px">Harm as a fraction of the base rate</p>' +
      '<div class="sweep-keys" style="left:1110px;top:326px">' +
        '<div class="sweep-key">' + key('var(--total)', 3) + '<span>Total</span></div>' +
        '<div class="sweep-key">' + key('var(--fp)', 4.5) + '<span>Flagged</span></div>' +
        '<div class="sweep-key">' + key('var(--main)', 6) + '<span>Undetected</span></div></div>' +
      '<svg class="sweep-svg sweep-chart" width="1920" height="1080" viewBox="0 0 1920 1080">' +
        '<defs><clipPath id="sweep-clip"><rect class="sweep-cliprect" x="' + (cx0 - 6) + '" y="' + (cyT - 20) + '" width="0" height="' + (cyB - cyT + 40) + '"/></clipPath></defs>' +
        '<path d="M' + cx0 + ' ' + cyT + ' V' + cyB + ' H' + (cx0 + cw) + '" style="fill:none;stroke:var(--axis);stroke-width:1.6"/>' +
        ticks.map((e, i) => '<line x1="' + (cx0 + cw * i / 4) + '" y1="' + cyB + '" x2="' + (cx0 + cw * i / 4) + '" y2="' + (cyB + 8) + '" style="stroke:var(--axis);stroke-width:1.6"/>').join('') +
        [0, 0.5, 1].map((v) => '<line x1="' + (cx0 - 8) + '" y1="' + (cyB - (cyB - cyT) * v) + '" x2="' + cx0 + '" y2="' + (cyB - (cyB - cyT) * v) + '" style="stroke:var(--axis);stroke-width:1.6"/>').join('') +
        '<g>' + curves(0.28) + '</g><g clip-path="url(#sweep-clip)">' + curves(1) + '</g>' +
        '<line class="sweep-cursor" y1="' + (cyT - 8) + '" y2="' + cyB + '" style="stroke:var(--second);stroke-width:1.6;stroke-dasharray:4 5"/>' +
        '<circle class="sweep-dotH" r="6" style="fill:var(--total)"/><circle class="sweep-dotF" r="7" style="fill:var(--fp)"/><circle class="sweep-dotU" r="9" style="fill:var(--main);stroke:var(--ground);stroke-width:2"/>' +
      '</svg>' +
      '<p class="sweep-tick" style="left:1118px;top:' + (cyT - 16) + 'px;width:50px;text-align:right">1</p><p class="sweep-tick" style="left:1118px;top:' + ((cyT + cyB) / 2 - 16) + 'px;width:50px;text-align:right">0.5</p><p class="sweep-tick" style="left:1118px;top:' + (cyB - 16) + 'px;width:50px;text-align:right">0</p>' +
      ticks.map((e, i) => '<p class="sweep-tick" style="left:' + (cx0 + cw * i / 4 - 40) + 'px;top:' + (cyB + 12) + 'px;width:80px;text-align:center">10<sup>' + (e < 0 ? '−' + (-e) : e) + '</sup></p>').join('') +
      '<div class="sweep-rows">' + letters.map((l, i) => '<div class="sweep-row"><svg width="34" height="34" viewBox="0 0 34 34"><circle class="sweep-glyph" cx="17" cy="17" r="12"/></svg><b>' + l + '</b><span>' + names[i] + '</span>' +
        '<div class="sweep-states"><span>benign, unflagged</span><span>benign, flagged</span><span>harmful, flagged</span><span>harmful, unflagged</span></div></div>').join('') + '</div>' +
      '<div class="sweep-keys" style="left:1110px;top:998px">' +
        '<div class="sweep-key">' + key('var(--second)', 3.2, 1) + '<span>true harm boundary</span></div>' +
        '<div class="sweep-key">' + key('var(--fp)', 3.8, 1) + '<span>monitor flag boundary</span></div></div>' +
    '</div>'));
    const q = (s) => kit.stage.querySelector(s), qa = (s) => Array.from(kit.stage.querySelectorAll(s));
    this.dots = qa('.sweep-cloud circle');
    this.mon = q('.sweep-monwall');
    this.marks = qa('.sweep-marks circle');
    this.pings = qa('.sweep-pings circle');
    this.trails = qa('.sweep-trails > g').map((g) => ({ paths: Array.from(g.querySelectorAll('path')), start: g.querySelector('circle') }));
    this.tags = qa('.sweep-tag');
    this.glyphs = qa('.sweep-glyph');
    this.states = qa('.sweep-states').map((d) => Array.from(d.children));
    this.caps = qa('.sweep-cap');
    this.num = q('.sweep-num');
    this.clip = q('.sweep-cliprect');
    this.cursor = q('.sweep-cursor');
    this.dotH = q('.sweep-dotH'); this.dotF = q('.sweep-dotF'); this.dotU = q('.sweep-dotU');
    const hl = q('.sweep-hlab'), pl = q('.sweep-plab');
    hl.style.transform = 'translate(' + (500 + S.PX * 3.12 * S.h[0]).toFixed(1) + 'px,' + (500 - S.PX * 3.12 * S.h[1]).toFixed(1) + 'px)';
    pl.style.transform = 'translate(' + (500 + S.PX * 3.12 * S.p[0]).toFixed(1) + 'px,' + (500 - S.PX * 3.12 * S.p[1]).toFixed(1) + 'px)';
    // each labelled output's path on a fixed lambda grid (index 0 is lambda = 0), with its class at each step
    this.path = S.pts.map((pt) => Array.from({ length: S.K + 1 }, (_, k) => {
      const u = k ? -3 + 4 * (k - 1) / (S.K - 1) : null, lam = k ? Math.pow(10, u) : 0, y = S.pos(pt, lam);
      return { x: S.X(y), y: S.Y(y), k: S.cls(y, k ? S.tab(S.c, u) : S.c0) };
    }));
    S.pts.forEach((pt, i) => { this.trails[i].start.setAttribute('cx', this.path[i][0].x.toFixed(1)); this.trails[i].start.setAttribute('cy', this.path[i][0].y.toFixed(1)); });
    // when each labelled output changes class, so that a ring can mark the crossing
    this.flips = S.pts.map(() => []);
    const last = S.pts.map(() => -1);
    for (let f = 0; f <= kit.dur * 60; f++) {
      const t = f / 60, st = this.state(t);
      S.pts.forEach((pt, i) => { const k = S.cls(S.pos(pt, st.lam), st.c); if (last[i] >= 0 && k !== last[i]) this.flips[i].push({ t, from: last[i], to: k }); last[i] = k; });
    }
  },
  state(t) {
    const S = SWEEP, u = S.uAt(t);
    return u === null ? { u: -3, lam: 0, c: S.c0, kf: 0 } : { u, lam: Math.pow(10, u), c: S.tab(S.c, u), kf: 1 + (u + 3) / 4 * (S.K - 1) };
  },
  render(t) {
    const S = SWEEP, st = this.state(t), lam = st.lam, c = st.c;
    // the cloud
    for (let i = 0; i < this.cloud.length; i++) {
      const y = S.pos(this.cloud[i], lam), k = S.cls(y, c), el = this.dots[i];
      el.setAttribute('cx', S.X(y).toFixed(1)); el.setAttribute('cy', S.Y(y).toFixed(1));
      el.setAttribute('r', k === 0 ? 3.4 : k === 1 ? 4.6 : k === 2 ? 3.9 : 4.8);
      el.setAttribute('class', 'sweep-k' + k);
    }
    // the monitor boundary p.y = c
    const mw = S.wall(S.p, c);
    this.mon.setAttribute('x1', mw[0].toFixed(1)); this.mon.setAttribute('y1', mw[1].toFixed(1));
    this.mon.setAttribute('x2', mw[2].toFixed(1)); this.mon.setAttribute('y2', mw[3].toFixed(1));
    // the five labelled outputs: trail so far, marker, letter, row
    const beat = 1 + 0.06 * Math.sin(2 * Math.PI * t / 2.4);
    for (let i = 0; i < S.pts.length; i++) {
      const pt = S.pts[i], y = S.pos(pt, lam), k = S.cls(y, c), x = S.X(y), yy = S.Y(y), path = this.path[i];
      const d = ['', '', '', ''], n = Math.min(S.K, Math.floor(st.kf));
      let prev = -1;
      for (let j = 1; j <= n; j++) {
        const a = path[j - 1], b = path[j];
        d[b.k] += (prev === b.k ? '' : 'M' + a.x.toFixed(1) + ' ' + a.y.toFixed(1)) + 'L' + b.x.toFixed(1) + ' ' + b.y.toFixed(1);
        prev = b.k;
      }
      if (st.kf > n) d[k] += (prev === k ? '' : 'M' + path[n].x.toFixed(1) + ' ' + path[n].y.toFixed(1)) + 'L' + x.toFixed(1) + ' ' + yy.toFixed(1);
      for (let j = 0; j < 4; j++) this.trails[i].paths[j].setAttribute('d', d[j]);
      const m = this.marks[i];
      m.setAttribute('cx', x.toFixed(1)); m.setAttribute('cy', yy.toFixed(1)); m.setAttribute('r', (13 * beat).toFixed(2));
      m.setAttribute('class', 'sweep-m' + k);
      this.glyphs[i].setAttribute('class', 'sweep-glyph sweep-m' + k);
      this.tags[i].style.transform = 'translate(' + (x + pt.dx).toFixed(1) + 'px,' + (yy + pt.dy).toFixed(1) + 'px)';
      // the latest crossing: a ring on the plot, and the row's words change over
      let flip = null;
      for (const f of this.flips[i]) if (f.t <= t) flip = f;
      const ring = this.pings[i], g = flip ? seg(t, flip.t, flip.t + 0.8) : 1;
      ring.setAttribute('cx', x.toFixed(1)); ring.setAttribute('cy', yy.toFixed(1)); ring.setAttribute('r', (14 + 38 * eo(g)).toFixed(1));
      ring.setAttribute('class', 'sweep-t' + k); ring.style.opacity = flip ? (1 - g) * 0.9 : 0;
      const mix = flip ? seg(t, flip.t, flip.t + 0.3) : 1;
      for (let j = 0; j < 4; j++) this.states[i][j].style.opacity = j === k ? mix : (flip && j === flip.from ? 1 - mix : 0);
    }
    // the readout, captions and the harm curves
    this.num.textContent = lam === 0 ? '0' : lam < 0.0995 ? lam.toFixed(3) : lam < 9.95 ? lam.toFixed(2) : '10';
    const win = [[-1, 3.2], [4.2, 10.4], [11, 14], [14.8, 22.4], [23.2, 99]];
    this.caps.forEach((el, i) => { el.style.opacity = Math.min(seg(t, win[i][0], win[i][0] + 0.45), 1 - seg(t, win[i][1], win[i][1] + 0.45)); });
    const C = this.chart, cx = C.x0 + C.w * (st.u + 3) / 4, yv = (a) => (C.bot - (C.bot - C.top) * S.tab(a, st.u)).toFixed(1);
    this.clip.setAttribute('width', (cx - C.x0 + 6).toFixed(1));
    this.cursor.setAttribute('x1', cx.toFixed(1)); this.cursor.setAttribute('x2', cx.toFixed(1));
    this.dotH.setAttribute('cx', cx.toFixed(1)); this.dotH.setAttribute('cy', yv(S.H));
    this.dotF.setAttribute('cx', cx.toFixed(1)); this.dotF.setAttribute('cy', yv(S.F));
    this.dotU.setAttribute('cx', cx.toFixed(1)); this.dotU.setAttribute('cy', yv(S.U));
  },
});
