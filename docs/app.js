// The drawing pad and the 3D view.
const layers = Net.loadLayers(WEIGHTS);
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = (id) => document.getElementById(id);
const GOLD = "255,197,61", WHITE = "214,230,255";

// ---------- Where every neuron sits, layer by layer ----------
const grid = (x, rows, cols, gap) => Array.from({ length: rows * cols }, (_, i) => ({
  x, y: (Math.floor(i / cols) - (rows - 1) / 2) * gap, z: ((i % cols) - (cols - 1) / 2) * gap,
}));
const places = [grid(-330, 28, 28, 10), grid(-70, 8, 8, 34), grid(140, 8, 4, 36), grid(315, 10, 1, 36)];
const captions = ["784 pixels", "64 neurons", "32 neurons", "10 answers"];
const LINES = [150, 110, 45]; // strongest connections drawn between layers

let strokes = [];
let target = places.map((p) => new Float32Array(p.length)); // what the network says
const shown = places.map((p) => new Float32Array(p.length)); // eased towards target
const lines = new Map(); // "layer:from:to" -> { k, i, j, sign, goal, now }
let pulse = -1; // when the last wave through the network started

// ---------- Thinking ----------
function think() {
  if (!strokes.length) {
    target = places.map((p) => new Float32Array(p.length));
    lines.forEach((l) => (l.goal = 0));
    $("answer").textContent = "";
    return;
  }
  const act = Net.forward(layers, Net.strokesToImage(strokes));
  target = act.map((a, k) => {
    const top = k === 1 || k === 2 ? Math.max(...a) || 1 : 1;
    return a.map((v) => v / top);
  });

  lines.forEach((l) => (l.goal = 0));
  layers.forEach(({ nIn, nOut, w }, k) => {
    const all = [];
    for (let i = 0; i < nIn; i++) {
      if (!act[k][i]) continue;
      for (let j = 0; j < nOut; j++) {
        const push = act[k][i] * w[i * nOut + j];
        all.push([Math.abs(push), i, j, push > 0]);
      }
    }
    all.sort((a, b) => b[0] - a[0]);
    const top = all.length ? all[0][0] : 1;
    for (const [size, i, j, up] of all.slice(0, LINES[k])) {
      const id = `${k}:${i}:${j}`;
      const line = lines.get(id) || { k, i, j, now: 0 };
      line.colour = up ? GOLD : WHITE;
      line.goal = size / top;
      lines.set(id, line);
    }
  });

  const p = act[act.length - 1];
  const [a, b] = [...p.keys()].sort((m, n) => p[n] - p[m]);
  $("answer").textContent = p[a] > 0.6
    ? `Looks like a ${a}, ${Math.min(99, Math.round(p[a] * 100))}% sure.`
    : `Not sure yet. Maybe a ${a}, maybe a ${b}.`;
}

// ---------- Drawing pad ----------
const pad = $("pad"), ink = pad.getContext("2d");
function drawPad() {
  const size = pad.clientWidth, dpr = devicePixelRatio || 1;
  if (pad.height !== Math.round(size * dpr)) pad.width = pad.height = Math.round(size * dpr);
  ink.setTransform(size * dpr, 0, 0, size * dpr, 0, 0);
  ink.clearRect(0, 0, 1, 1);
  ink.lineWidth = 0.075;
  ink.lineCap = ink.lineJoin = "round";
  ink.strokeStyle = "#0d3b86";
  for (const s of strokes) {
    ink.beginPath();
    ink.moveTo(...s[0]);
    s.forEach((p) => ink.lineTo(...p));
    ink.stroke();
  }
  $("hint").hidden = strokes.length > 0;
}
const redraw = () => { drawPad(); think(); };

let drawing = false, showing = 0, isExample = false;
const spot = (e) => {
  const r = pad.getBoundingClientRect();
  return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
};
function reset() { showing++; strokes = []; isExample = false; redraw(); }
pad.addEventListener("pointerdown", (e) => {
  if (isExample) reset(); // drawing over an example starts fresh
  drawing = true;
  pad.setPointerCapture(e.pointerId);
  strokes.push([spot(e)]);
  redraw();
});
pad.addEventListener("pointermove", (e) => {
  if (!drawing) return;
  const s = strokes[strokes.length - 1], p = spot(e), q = s[s.length - 1];
  if (Math.hypot(p[0] - q[0], p[1] - q[1]) < 0.012) return;
  s.push(p);
  redraw();
});
const lift = () => { if (drawing) { drawing = false; pulse = performance.now(); } };
pad.addEventListener("pointerup", lift);
pad.addEventListener("pointercancel", lift);
$("clear").addEventListener("click", reset);

// ---------- Examples: a few points per digit, joined with smooth curves ----------
const EXAMPLES = {
  0: [[[.5, .16], [.3, .3], [.27, .6], [.42, .84], [.63, .78], [.73, .5], [.66, .24], [.5, .16]]],
  1: [[[.42, .3], [.54, .17], [.53, .5], [.51, .84]]],
  2: [[[.3, .32], [.42, .17], [.63, .2], [.67, .4], [.5, .62], [.29, .82]], [[.29, .82], [.5, .81], [.73, .82]]],
  3: [[[.31, .24], [.5, .15], [.67, .27], [.6, .43], [.45, .49], [.65, .57], [.69, .73], [.51, .86], [.29, .78]]],
  4: [[[.4, .16], [.34, .36], [.29, .56], [.5, .57], [.74, .55]], [[.62, .18], [.61, .5], [.59, .85]]],
  5: [[[.68, .17], [.5, .17], [.37, .18]], [[.37, .18], [.35, .32], [.34, .46]], [[.34, .46], [.53, .42], [.69, .57], [.64, .77], [.46, .85], [.29, .77]]],
  6: [[[.62, .15], [.43, .32], [.32, .58], [.4, .81], [.59, .83], [.67, .66], [.54, .53], [.36, .62]]],
  7: [[[.28, .2], [.5, .19], [.72, .18]], [[.72, .18], [.58, .46], [.45, .85]]],
  8: [[[.64, .26], [.49, .15], [.35, .28], [.47, .46], [.64, .62], [.6, .81], [.43, .84], [.33, .7], [.46, .52], [.62, .38], [.64, .26]]],
  9: [[[.66, .3], [.5, .17], [.34, .3], [.4, .47], [.57, .45], [.66, .3]], [[.66, .3], [.64, .55], [.57, .85]]],
};
function smooth(points) {
  const out = [], at = (i) => points[Math.max(0, Math.min(points.length - 1, i))];
  for (let i = 0; i < points.length - 1; i++) {
    const [a, b, c, d] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
    for (let s = 0; s < 8; s++) {
      const t = s / 8;
      out.push([0, 1].map((n) => 0.5 * (2 * b[n] + (c[n] - a[n]) * t
        + (2 * a[n] - 5 * b[n] + 4 * c[n] - d[n]) * t * t
        + (3 * b[n] - a[n] - 3 * c[n] + d[n]) * t * t * t)));
    }
  }
  return [...out, points[points.length - 1]];
}
let lastDigit = -1;
function showExample(digit) {
  reset();
  isExample = true;
  lastDigit = digit;
  const full = EXAMPLES[digit].map(smooth), run = showing;
  if (calm) { strokes = full; redraw(); return; }
  const total = full.reduce((n, s) => n + s.length, 0), began = performance.now();
  (function next(now) {
    if (run !== showing) return;
    let left = Math.max(1, Math.min(total, Math.round(((now - began) / 1100) * total)));
    const done = left === total;
    strokes = [];
    for (const s of full) {
      if (left <= 0) break;
      strokes.push(s.slice(0, left));
      left -= s.length;
    }
    redraw();
    if (done) pulse = now; else requestAnimationFrame(next);
  })(began);
}
$("example").addEventListener("click", () => {
  let d;
  do d = Math.floor(Math.random() * 10); while (d === lastDigit);
  showExample(d);
});

// ---------- 3D view ----------
const net = $("net"), g = net.getContext("2d");
let yaw = 0.62, tilt = 0.16, dragged = null, flat = [];

function project({ x, y, z }, yawNow, scale, cx, cy) {
  const sx = x * Math.cos(yawNow) + z * Math.sin(yawNow);
  const d1 = z * Math.cos(yawNow) - x * Math.sin(yawNow);
  const sy = y * Math.cos(tilt) + d1 * Math.sin(tilt) * -1;
  const depth = d1 * Math.cos(tilt) + y * Math.sin(tilt);
  const size = (1100 / (1100 - depth)) * scale;
  return { x: cx + sx * size, y: cy + sy * size, s: size };
}

function frame(now) {
  const w = net.clientWidth, h = net.clientHeight, dpr = Math.min(2, devicePixelRatio || 1);
  if (net.width !== Math.round(w * dpr) || net.height !== Math.round(h * dpr)) {
    net.width = Math.round(w * dpr);
    net.height = Math.round(h * dpr);
  }
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const ease = calm ? 1 : 0.16;
  const sway = calm || dragged ? 0 : Math.sin(now / 4200) * 0.07;
  const scale = Math.min(w / 730, h / 480);
  flat = places.map((layer) => layer.map((p) => project(p, yaw + sway, scale, w * 0.5 + 62 * scale, h * 0.48)));
  shown.forEach((a, k) => { for (let i = 0; i < a.length; i++) a[i] += (target[k][i] - a[i]) * ease; });

  // Connections glow where they cross.
  g.globalCompositeOperation = "lighter";
  const wave = pulse < 0 || calm ? -1 : (now - pulse) / 380;
  for (const [id, l] of lines) {
    l.now += (l.goal - l.now) * ease;
    if (l.now < 0.01 && !l.goal) { lines.delete(id); continue; }
    const a = flat[l.k][l.i], b = flat[l.k + 1][l.j];
    g.strokeStyle = `rgba(${l.colour},${0.06 + 0.5 * l.now * l.now})`;
    g.lineWidth = (0.5 + 1.8 * l.now) * scale;
    g.beginPath();
    g.moveTo(a.x, a.y);
    g.lineTo(b.x, b.y);
    g.stroke();
    const t = wave - l.k;
    if (t > 0 && t < 1) {
      g.fillStyle = `rgba(${l.colour},${0.35 + 0.65 * l.now})`;
      g.beginPath();
      g.arc(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, (1.2 + 2.6 * l.now) * scale, 0, 7);
      g.fill();
    }
  }
  g.globalCompositeOperation = "source-over";

  // Input pixels, then the two hidden layers.
  flat[0].forEach((p, i) => {
    const v = shown[0][i], r = (1 + 3.6 * v) * p.s;
    g.fillStyle = `rgba(238,244,255,${0.22 + 0.78 * v})`;
    g.fillRect(p.x - r, p.y - r, 2 * r, 2 * r);
  });
  for (const k of [1, 2]) flat[k].forEach((p, i) => {
    const v = shown[k][i], r = (5.5 + 6 * v) * p.s;
    if (v > 0.05) {
      const halo = g.createRadialGradient(p.x, p.y, r * 0.6, p.x, p.y, r * 3);
      halo.addColorStop(0, `rgba(${GOLD},${0.5 * v})`);
      halo.addColorStop(1, `rgba(${GOLD},0)`);
      g.fillStyle = halo;
      g.fillRect(p.x - r * 3, p.y - r * 3, r * 6, r * 6);
    }
    g.beginPath();
    g.arc(p.x, p.y, r, 0, 7);
    g.fillStyle = "#0b3479";
    g.fill();
    g.fillStyle = `rgba(255,${Math.round(214 + 30 * v)},${Math.round(110 + 90 * v)},${v})`;
    g.fill();
    g.strokeStyle = `rgba(214,230,255,${0.55 - 0.4 * v})`;
    g.lineWidth = 1;
    g.stroke();
  });

  // The ten answers grow with the network's confidence.
  g.textAlign = "center";
  g.textBaseline = "middle";
  flat[3].forEach((p, i) => {
    const v = shown[3][i];
    g.font = `600 ${Math.max(12, (21 + 40 * v) * p.s)}px "Bricolage Grotesque", system-ui, sans-serif`;
    g.fillStyle = v > 0.5 ? `rgb(${GOLD})` : `rgba(238,244,255,${0.6 + 0.4 * v})`;
    g.fillText(i, p.x + (12 + 14 * v) * p.s, p.y);
  });

  g.font = `400 ${Math.max(11, 15 * scale)}px "Bricolage Grotesque", system-ui, sans-serif`;
  g.fillStyle = "#b9cdf0";
  flat.forEach((layer, k) => {
    const low = Math.max(...layer.map((p) => p.y));
    const mid = layer.reduce((n, p) => n + p.x, 0) / layer.length;
    g.fillText(captions[k], mid, Math.min(h - 8, low + 30 * scale));
  });
  requestAnimationFrame(frame);
}

// ---------- Turn the network, and peek at what a neuron looks for ----------
const peek = $("peek"), peekArt = peek.querySelector("canvas").getContext("2d");
function look(e) {
  const r = net.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  let best = -1, near = 16;
  (flat[1] || []).forEach((p, i) => {
    const d = Math.hypot(p.x - x, p.y - y);
    if (d < near) { near = d; best = i; }
  });
  peek.hidden = best < 0;
  if (best < 0) return;
  const { nOut, w } = layers[0], image = peekArt.createImageData(28, 28);
  let top = 0;
  for (let i = 0; i < 784; i++) top = Math.max(top, Math.abs(w[i * nOut + best]));
  for (let i = 0; i < 784; i++) {
    const v = w[i * nOut + best] / top, m = Math.min(1, Math.abs(v) * 1.6);
    const to = v > 0 ? [255, 197, 61] : [238, 244, 255], from = [13, 59, 134];
    for (let c = 0; c < 3; c++) image.data[i * 4 + c] = from[c] + (to[c] - from[c]) * m;
    image.data[i * 4 + 3] = 255;
  }
  peekArt.putImageData(image, 0, 0);
  const p = flat[1][best];
  peek.style.left = `${Math.max(0, Math.min(r.width - 150, p.x + 18))}px`;
  peek.style.top = `${Math.max(0, Math.min(r.height - 215, p.y - 90))}px`;
}
net.addEventListener("pointerdown", (e) => {
  dragged = { x: e.clientX, y: e.clientY, yaw, tilt };
  net.setPointerCapture(e.pointerId);
  look(e);
});
net.addEventListener("pointermove", (e) => {
  if (!dragged) return look(e);
  if (Math.hypot(e.clientX - dragged.x, e.clientY - dragged.y) > 6) peek.hidden = true;
  yaw = Math.max(0.15, Math.min(1.25, dragged.yaw + (e.clientX - dragged.x) / 300));
  tilt = Math.max(-0.5, Math.min(0.6, dragged.tilt + (e.clientY - dragged.y) / 400));
});
const drop = () => (dragged = null);
net.addEventListener("pointerup", drop);
net.addEventListener("pointercancel", drop);
net.addEventListener("pointerleave", () => { if (!dragged) peek.hidden = true; });
addEventListener("resize", drawPad);

requestAnimationFrame(frame);
showExample(3);
