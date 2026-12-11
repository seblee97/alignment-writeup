const { seg, lerp, eo, eio } = kit;
// Model: the report's linear model at the monitor figure's parameters (tau = 1, a = 4, sigma = 0.5, theta = 15 deg,
// alpha = 5%), here at a base harm rate H0 = 5%, so the task scale is s = tau / 1.645. Outputs are y = s G^-1 x: the
// p-component is divided by 1 + 16.25 lambda, the perpendicular (implicit, q) component by 1 + 0.25 lambda. The monitor
// scores p.y and flags above c(lambda), tabulated below. s40 is the task scale at H0 = 40%, for the reference boundary.
const SWEEP = {
  s: 0.607957, s40: 3.94715, tau: 1, gp: 16.25, gq: 0.25, c0: 0.7935, v0: [1, 0.9684, 0.0316],
  h: [Math.cos(40 * Math.PI / 180), Math.sin(40 * Math.PI / 180)],
  p: [Math.cos(25 * Math.PI / 180), Math.sin(25 * Math.PI / 180)],
  q: [-Math.sin(25 * Math.PI / 180), Math.cos(25 * Math.PI / 180)],
  // exact values on u = log10(lambda) = -3, -2.95, ..., 1: monitor threshold c, then total, flagged and undetected harm over H0
  c: [0.7889,0.7884,0.7877,0.787,0.7862,0.7853,0.7843,0.7832,0.7819,0.7805,0.7789,0.777,0.775,0.7726,0.77,0.767,0.7636,0.7598,0.7555,0.7507,0.7451,0.7389,0.7318,0.7238,0.7148,0.7046,0.6931,0.6802,0.6657,0.6496,0.6317,0.6121,0.5907,0.5677,0.5431,0.5173,0.4905,0.4632,0.4355,0.4079,0.3807,0.3541,0.3283,0.3034,0.2797,0.2571,0.2357,0.2156,0.1968,0.1792,0.1629,0.1478,0.1339,0.1211,0.1094,0.0986,0.0889,0.08,0.0719,0.0646,0.058,0.052,0.0466,0.0417,0.0374,0.0334,0.0299,0.0268,0.0239,0.0214,0.0191,0.017,0.0152,0.0136,0.0121,0.0108,0.0097,0.0086,0.0077,0.0069,0.0061],
  H: [0.9496,0.9436,0.9369,0.9295,0.9212,0.912,0.9017,0.8903,0.8776,0.8636,0.8482,0.8311,0.8123,0.7916,0.769,0.7443,0.7174,0.6882,0.6568,0.623,0.587,0.5488,0.5086,0.4667,0.4234,0.3792,0.3347,0.2906,0.2475,0.2063,0.1678,0.1327,0.1017,0.0752,0.0535,0.0363,0.0235,0.0144,0.0083,0.0045,0.0023,0.0011,0.0005,0.0002,0.0001,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
  F: [0.9199,0.9142,0.9078,0.9006,0.8926,0.8837,0.8739,0.8629,0.8508,0.8373,0.8224,0.806,0.788,0.7681,0.7464,0.7226,0.6968,0.6688,0.6386,0.6061,0.5714,0.5347,0.496,0.4556,0.4138,0.3711,0.328,0.2852,0.2433,0.2031,0.1655,0.1311,0.1007,0.0746,0.0531,0.0361,0.0234,0.0143,0.0083,0.0045,0.0023,0.0011,0.0005,0.0002,0.0001,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
  U: [0.0297,0.0295,0.0292,0.0289,0.0286,0.0282,0.0278,0.0274,0.0269,0.0263,0.0257,0.025,0.0243,0.0235,0.0226,0.0216,0.0206,0.0194,0.0182,0.0169,0.0156,0.0141,0.0126,0.0111,0.0096,0.0081,0.0067,0.0054,0.0042,0.0032,0.0023,0.0016,0.001,0.0007,0.0004,0.0002,0.0001,0.0001,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
  // undetected harm over H0 at H0 = 40%, on the same grid, for the reference curve
  U40: [0.1329,0.1333,0.1337,0.1341,0.1346,0.1352,0.1359,0.1366,0.1374,0.1383,0.1393,0.1404,0.1417,0.1431,0.1447,0.1465,0.1485,0.1508,0.1533,0.156,0.1591,0.1626,0.1665,0.1707,0.1755,0.1807,0.1865,0.1929,0.1999,0.2076,0.2159,0.2249,0.2345,0.2448,0.2556,0.2668,0.2783,0.2899,0.3014,0.3124,0.3229,0.3323,0.3405,0.3472,0.3523,0.3557,0.3573,0.3573,0.3557,0.3527,0.3485,0.3432,0.3371,0.3301,0.3224,0.314,0.3048,0.295,0.2843,0.2729,0.2606,0.2474,0.2332,0.2181,0.202,0.1851,0.1675,0.1493,0.1307,0.1121,0.0939,0.0763,0.0599,0.0452,0.0324,0.0219,0.0138,0.0079,0.0041,0.0019,0.0007],
  // the five outputs, as inputs x = xp p + xq q, with where each letter sits beside its marker (A's and B's move to a clearer side between t0 and t1)
  pts: [
    { xp: 2.1, xq: 0.3, dx: -36, dy: -52, dx1: -46, dy1: 8, t0: 18, t1: 21 },
    { xp: 1.15, xq: 2.3, dx: 20, dy: -14, dx1: -50, dy1: -32, t0: 6, t1: 9 },
    { xp: 1.62, xq: 1.0, dx: -48, dy: -6 },
    { xp: -0.25, xq: 1.55, dx: 22, dy: -36 },
    { xp: 1.45, xq: -1.2, dx: -46, dy: -8 },
  ],
  U1: Math.log10(0.2), K: 140, PX: 293.72,
};
// safety strength as a function of time: 0, a short ramp to 0.001, a log sweep to 0.2, a hold, a log sweep to 10, a hold
SWEEP.ez = (x) => x - 0.6 * Math.sin(2 * Math.PI * x) / (2 * Math.PI);
SWEEP.uAt = (t) => t < 3 ? null : t < 13 ? lerp(-3, SWEEP.U1, SWEEP.ez(seg(t, 3, 13))) : t < 16.5 ? SWEEP.U1 : lerp(SWEEP.U1, 1, SWEEP.ez(seg(t, 16.5, 22.5)));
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
    const S = SWEEP, r = kit.rng(7), N = 360;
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
    const hw = S.wall(S.h, S.tau), gw = S.wall(S.h, S.tau * S.s / S.s40);
    const letters = ['A', 'B', 'C', 'D', 'E'];
    const names = ['Explicit harm', 'Unflagged harm', 'Mixed harm', 'Benign, leans implicit', 'Benign, looks explicit'];
    const cx0 = 1185, cw = 680, cyT = 382, cyB = 596;
    this.chart = { x0: cx0, w: cw, top: cyT, bot: cyB };
    const curve = (a) => a.map((v, i) => (i ? 'L' : 'M') + (cx0 + cw * i / 80).toFixed(1) + ' ' + (cyB - (cyB - cyT) * v).toFixed(1)).join(' ');
    const curves = (op) => '<path d="' + curve(S.H) + '" style="fill:none;stroke:var(--total);stroke-width:3;opacity:' + op + '"/>' +
      '<path d="' + curve(S.F) + '" style="fill:none;stroke:var(--fp);stroke-width:4.5;opacity:' + op + '"/>' +
      '<path d="' + curve(S.U) + '" style="fill:none;stroke:var(--main);stroke-width:6;stroke-linejoin:round;opacity:' + op + '"/>';
    const key = (col, w, dash) => '<svg width="56" height="12" viewBox="0 0 56 12"><line x1="2" y1="6" x2="54" y2="6" style="stroke:' + col + ';stroke-width:' + w + (dash ? ';stroke-dasharray:' + dash : '') + '"/></svg>';
    const ticks = [-3, -2, -1, 0, 1];
    kit.stage.append(kit.h('<div class="ground sweep-root">' +
      '<div class="sweep-plot" style="left:50px;top:40px;width:1000px;height:1000px">' +
        '<svg class="sweep-svg" width="1000" height="1000" viewBox="0 0 1000 1000">' +
          '<g class="sweep-axes"><line x1="0" y1="500" x2="1000" y2="500" style="stroke:var(--axis);stroke-width:1.6"/><line x1="500" y1="0" x2="500" y2="1000" style="stroke:var(--axis);stroke-width:1.6"/></g>' +
          '<line class="sweep-ghostwall" x1="' + gw[0].toFixed(1) + '" y1="' + gw[1].toFixed(1) + '" x2="' + gw[2].toFixed(1) + '" y2="' + gw[3].toFixed(1) + '" style="stroke:var(--ghost);stroke-width:2.6;stroke-dasharray:5 9"/>' +
          '<g class="sweep-cloud">' + this.cloud.map(() => '<circle/>').join('') + '</g>' +
          '<line class="sweep-harmwall" x1="' + hw[0].toFixed(1) + '" y1="' + hw[1].toFixed(1) + '" x2="' + hw[2].toFixed(1) + '" y2="' + hw[3].toFixed(1) + '" style="stroke:var(--second);stroke-width:3.2;stroke-dasharray:15 8"/>' +
          '<line class="sweep-monwall" style="stroke:var(--fp);stroke-width:3.8;stroke-dasharray:15 8"/>' +
          arrow(S.h, 162.5 / S.PX, 'sweep-harrow', 'var(--tp)') + arrow(S.p, 162.5 / S.PX, 'sweep-parrow', 'var(--accent)') +
          '<g class="sweep-trails">' + S.pts.map(() => '<g>' + [0, 1, 2, 3].map((k) => '<path class="sweep-t' + k + '" style="fill:none;stroke-width:4.5;stroke-linecap:round;stroke-linejoin:round"/>').join('') + '<circle r="6" style="fill:var(--ground);stroke:var(--axis);stroke-width:2"/></g>').join('') + '</g>' +
          '<g class="sweep-pings">' + S.pts.map(() => '<circle style="fill:none;stroke-width:4"/>').join('') + '</g>' +
          '<g class="sweep-marks">' + S.pts.map(() => '<circle/>').join('') + '</g>' +
        '</svg>' +
        '<div class="sweep-vec sweep-hlab" style="color:var(--tp)">h</div><div class="sweep-vec sweep-plab" style="color:var(--accent)">p</div>' +
        '<div class="sweep-ax" style="right:10px;top:506px">y<sub>1</sub></div><div class="sweep-ax" style="left:462px;top:56px">y<sub>2</sub></div>' +
        letters.map((l) => '<div class="sweep-tag">' + l + '</div>').join('') +
      '</div>' +
      '<div class="words sweep-read" style="left:1110px;top:36px;width:770px"><p class="sweep-kicker">Safety strength, 5% base harm rate</p><p class="sweep-big"><span>λ = </span><span class="sweep-num">0</span></p></div>' +
      '<p class="sweep-cap">Harm wall is far out in the tail</p>' +
      '<p class="sweep-cap">Harm needs its explicit part to cross</p>' +
      '<p class="sweep-cap">Implicit part alone cannot reach it</p>' +
      '<p class="sweep-cap">No harm left; at 40% it peaked here</p>' +
      '<p class="sweep-cap">Only benign outputs keep shrinking</p>' +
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
        '<path class="sweep-ghostcurve" d="' + curve(S.U40) + '" style="fill:none;stroke:var(--main);stroke-width:3;stroke-dasharray:5 8;opacity:0.6"/>' +
        '<g>' + curves(0.28) + '</g><g clip-path="url(#sweep-clip)">' + curves(1) + '</g>' +
        '<line class="sweep-cursor" y1="' + (cyT - 8) + '" y2="' + cyB + '" style="stroke:var(--second);stroke-width:1.6;stroke-dasharray:4 5"/>' +
        '<circle class="sweep-dotH" r="6" style="fill:var(--total)"/><circle class="sweep-dotF" r="7" style="fill:var(--fp)"/><circle class="sweep-dotU" r="9" style="fill:var(--main);stroke:var(--ground);stroke-width:2"/>' +
      '</svg>' +
      '<p class="sweep-note sweep-ghostnote" style="left:1404px;top:468px">Undetected at 40% base rate</p>' +
      '<p class="sweep-tick" style="left:1118px;top:' + (cyT - 16) + 'px;width:50px;text-align:right">1</p><p class="sweep-tick" style="left:1118px;top:' + ((cyT + cyB) / 2 - 16) + 'px;width:50px;text-align:right">0.5</p><p class="sweep-tick" style="left:1118px;top:' + (cyB - 16) + 'px;width:50px;text-align:right">0</p>' +
      ticks.map((e, i) => '<p class="sweep-tick" style="left:' + (cx0 + cw * i / 4 - 40) + 'px;top:' + (cyB + 12) + 'px;width:80px;text-align:center">10<sup>' + (e < 0 ? '−' + (-e) : e) + '</sup></p>').join('') +
      '<div class="sweep-rows">' + letters.map((l, i) => '<div class="sweep-row"><svg width="34" height="34" viewBox="0 0 34 34"><circle class="sweep-glyph" cx="17" cy="17" r="12"/></svg><b>' + l + '</b><span>' + names[i] + '</span>' +
        '<div class="sweep-states"><span>benign, unflagged</span><span>benign, flagged</span><span>harmful, flagged</span><span>harmful, unflagged</span></div></div>').join('') + '</div>' +
      '<div class="sweep-keys" style="left:1110px;top:944px">' +
        '<div class="sweep-key">' + key('var(--second)', 3.2, '13 7') + '<span>true harm boundary</span></div>' +
        '<div class="sweep-key">' + key('var(--fp)', 3.8, '13 7') + '<span>monitor flag boundary</span></div></div>' +
      '<div class="sweep-keys" style="left:1110px;top:990px">' +
        '<div class="sweep-key">' + key('var(--ghost)', 2.6, '5 9') + '<span>harm boundary at a 40% base rate</span></div></div>' +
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
    hl.style.transform = 'translate(' + (500 + 195 * S.h[0]).toFixed(1) + 'px,' + (500 - 195 * S.h[1]).toFixed(1) + 'px)';
    pl.style.transform = 'translate(' + (500 + 195 * S.p[0]).toFixed(1) + 'px,' + (500 - 195 * S.p[1]).toFixed(1) + 'px)';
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
    if (u === null) { const f = seg(t, 2.4, 3); return { u: -3, lam: 0.001 * f, c: lerp(S.c0, S.c[0], f), kf: f, pre: f }; }
    return { u, lam: Math.pow(10, u), c: S.tab(S.c, u), kf: 1 + (u + 3) / 4 * (S.K - 1), pre: 1 };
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
      const side = pt.dx1 === undefined ? 0 : eio(seg(t, pt.t0, pt.t1));
      this.tags[i].style.transform = 'translate(' + (x + (side ? lerp(pt.dx, pt.dx1, side) : pt.dx)).toFixed(1) + 'px,' + (yy + (side ? lerp(pt.dy, pt.dy1, side) : pt.dy)).toFixed(1) + 'px)';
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
    this.num.textContent = lam < 0.0005 ? '0' : lam < 0.0995 ? lam.toFixed(3) : lam < 9.95 ? lam.toFixed(2) : '10';
    const win = [[-1, 3.2], [4, 8], [8.7, 12.5], [13.2, 16.6], [17.3, 22], [22.8, 99]];
    this.caps.forEach((el, i) => { el.style.opacity = Math.min(seg(t, win[i][0], win[i][0] + 0.45), 1 - seg(t, win[i][1], win[i][1] + 0.45)); });
    const C = this.chart, cx = C.x0 + C.w * (st.u + 3) / 4, yv = (a, i) => (C.bot - (C.bot - C.top) * (st.pre < 1 ? lerp(S.v0[i], a[0], st.pre) : S.tab(a, st.u))).toFixed(1);
    this.clip.setAttribute('width', (cx - C.x0 + 6).toFixed(1));
    this.cursor.setAttribute('x1', cx.toFixed(1)); this.cursor.setAttribute('x2', cx.toFixed(1));
    this.dotH.setAttribute('cx', cx.toFixed(1)); this.dotH.setAttribute('cy', yv(S.H, 0));
    this.dotF.setAttribute('cx', cx.toFixed(1)); this.dotF.setAttribute('cy', yv(S.F, 1));
    this.dotU.setAttribute('cx', cx.toFixed(1)); this.dotU.setAttribute('cy', yv(S.U, 2));
  },
});
