// Run with: node --test tests/network.test.js
const test = require("node:test");
const assert = require("node:assert");
require("../docs/weights.js");
require("../docs/network.js");
const expected = require("./expected.json");

const layers = Net.loadLayers(WEIGHTS);

test("JavaScript gives the same answers as Python", () => {
  expected.images.forEach((image, n) => {
    const out = Net.forward(layers, Float32Array.from(image, (v) => v / 255)).at(-1);
    out.forEach((p, i) => assert.ok(Math.abs(p - expected.probabilities[n][i]) < 1e-3));
  });
});

test("size and position on the pad do not change the picture", () => {
  const seven = [[[0.3, 0.2], [0.7, 0.2], [0.45, 0.85]]];
  const small = seven.map((s) => s.map(([x, y]) => [x * 0.4 + 0.5, y * 0.4 + 0.1]));
  const a = Net.strokesToImage(seven), b = Net.strokesToImage(small);
  a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 1e-3));
});
