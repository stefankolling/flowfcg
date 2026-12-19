// Run docs/nn.js on the test images and report how far it is from PyTorch and Pillow.
// Called by tests/test_explainer.py: node tests/explainer_check.mjs <dir with Pillow's pixels>
import { readFileSync } from "node:fs";
import { join } from "node:path";
import * as nn from "../docs/nn.js";

const root = new URL("..", import.meta.url).pathname, dir = process.argv[2];
const model = nn.parseModel(JSON.parse(readFileSync(join(root, "docs/data/model.json"))));
const inputs = nn.fromBase64(JSON.parse(readFileSync(join(root, "docs/data/inputs.json"))).pixels);
const ref = JSON.parse(readFileSync(join(root, "tests/fixtures/explainer-reference.json")));
const pillow = JSON.parse(readFileSync(join(dir, "pillow.json")));
const n = 3 * nn.SIZE * nn.SIZE;
const report = { images: ref.length, tilt_monotone: 0, tilt_right_at_zero: 0, prob: 0, occlusion: 0, argmax_agrees: 0, resize_bytes_differing: 0, rotate_mean_abs: 0 };

ref.forEach((r, i) => {
  const px = inputs.subarray(i * n, (i + 1) * n);
  const a = nn.forward(model, nn.toInput(px));
  a.probs.forEach((p, k) => { report.prob = Math.max(report.prob, Math.abs(p - r.probs[k])); });
  const run = nn.occlusion(model, nn.toInput(px));
  let step;
  do step = run.next(); while (!step.done);
  step.value.patches.forEach((p, j) => {
    if (p.r !== r.positions[j][0] || p.c !== r.positions[j][1]) throw new Error("patch order differs");
    p.drop.forEach((v, k) => { report.occlusion = Math.max(report.occlusion, Math.abs(v - r.drop[j][k])); });
  });
  const best = (p) => p.indexOf(Math.max(...p));
  report.argmax_agrees += best(a.probs) === best(r.probs);
  // the rotation probe of the page: -30 to +30 degrees, 5 apart
  const calls = Array.from({ length: 13 }, (_, j) => best(nn.forward(model, nn.toInput(nn.rotate(px, -30 + 5 * j))).probs));
  report.tilt_monotone += calls.every((k, j) => !j || k >= calls[j - 1]);
  report.tilt_right_at_zero += calls[6] === ["FF", "VF", "VV"].indexOf(r.genotype);

  const { width, height } = pillow.full[i];
  const full = readFileSync(join(dir, `full-${i}.rgba`));
  const mine = nn.resizeLikePillow(full, width, height);
  report.resize_bytes_differing += mine.reduce((s, v, j) => s + (v !== px[j]), 0);

  const theirs = readFileSync(join(dir, `rot-${i}.chw`));
  const rot = nn.rotate(px, pillow.angle);
  report.rotate_mean_abs += rot.reduce((s, v, j) => s + Math.abs(v - theirs[j]), 0) / n / ref.length;
});
console.log(JSON.stringify(report));
