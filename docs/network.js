// Runs the trained network in the browser. No libraries.
(() => {
  // Unpack the weights that src/train.py exported: W1, b1, W2, b2, W3, b3.
  function loadLayers({ sizes, data }) {
    const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
    const flat = new Float32Array(bytes.buffer);
    let at = 0;
    const take = (n) => flat.subarray(at, (at += n));
    return sizes.slice(1).map((nOut, i) => ({
      nIn: sizes[i], nOut, w: take(sizes[i] * nOut), b: take(nOut),
    }));
  }

  // Returns the activations of every layer, input first.
  function forward(layers, input) {
    const activations = [input];
    layers.forEach(({ nIn, nOut, w, b }, k) => {
      const x = activations[k];
      const z = Float32Array.from(b);
      for (let i = 0; i < nIn; i++) {
        if (x[i] === 0) continue;
        for (let j = 0; j < nOut; j++) z[j] += x[i] * w[i * nOut + j];
      }
      if (k < layers.length - 1) {
        activations.push(z.map((v) => Math.max(v, 0)));
      } else {
        const top = Math.max(...z);
        const e = z.map((v) => Math.exp(v - top));
        const sum = e.reduce((a, v) => a + v, 0);
        activations.push(e.map((v) => v / sum));
      }
    });
    return activations;
  }

  const PEN = 2.5; // line thickness in the 28 x 28 picture

  function distance(px, py, [ax, ay], [bx, by]) {
    const dx = bx - ax, dy = by - ay, len = dx * dx + dy * dy;
    const t = len ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len)) : 0;
    return Math.hypot(px - ax - t * dx, py - ay - t * dy);
  }

  function paint(strokes) {
    const image = new Float32Array(784);
    for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
      let d = Infinity;
      for (const s of strokes) {
        for (let i = 0; i < s.length; i++) d = Math.min(d, distance(x, y, s[i], s[i + 1] || s[i]));
      }
      image[y * 28 + x] = Math.max(0, Math.min(1, PEN / 2 + 0.5 - d));
    }
    return image;
  }

  // Turn pen strokes into a picture like the training digits: about 20 pixels
  // tall, with its centre of mass in the middle.
  function strokesToImage(strokes) {
    const all = strokes.flat();
    if (!all.length) return new Float32Array(784);
    const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const scale = (20 - PEN) / Math.max(x1 - x0, y1 - y0, 0.15);
    const fit = (ox, oy) => strokes.map((s) => s.map(([x, y]) =>
      [(x - (x0 + x1) / 2) * scale + ox, (y - (y0 + y1) / 2) * scale + oy]));

    const first = paint(fit(13.5, 13.5));
    let mass = 0, mx = 0, my = 0;
    first.forEach((v, i) => { mass += v; mx += v * (i % 28); my += v * Math.floor(i / 28); });
    return paint(fit(27.5 - mx / mass, 27.5 - my / mass));
  }

  globalThis.Net = { loadLayers, forward, strokesToImage };
})();
