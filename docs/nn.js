// FcgCnn in plain JavaScript: the forward pass, occlusion maps, and the image preparation
// the Python code does (Pillow's bilinear resize to 64 x 64, pixels / 255).
// No dependencies, so the page and tests/test_explainer.py (through Node) share it.
//
// Tensors are flat Float32Arrays in PyTorch's (channel, row, column) order.

export const SIZE = 64;

// ---------------------------------------------------------------- model

/** Base64 text -> bytes. */
export function fromBase64(text) {
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(text);
  const s = atob(text), out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

/** docs/data/model.json (its weights are float32, little-endian, in base64) -> named tensors. */
export function parseModel(meta) {
  const all = new Float32Array(fromBase64(meta.weights).buffer);
  const t = {};
  for (const { name, shape, offset } of meta.tensors) {
    const n = shape.reduce((a, b) => a * b, 1);
    t[name] = { data: all.subarray(offset, offset + n), shape };
  }
  return { ...meta, t };
}

/** 3 x 3 convolution, stride 1, no padding (PyTorch's Conv2d: a cross-correlation). */
export function conv(x, cin, size, w, b) {
  const cout = b.length, out = size - 2, y = new Float32Array(cout * out * out);
  for (let o = 0; o < cout; o++) {
    for (let r = 0; r < out; r++) {
      for (let c = 0; c < out; c++) {
        let s = b[o];
        for (let i = 0; i < cin; i++) {
          const wi = (o * cin + i) * 9, xi = i * size * size;
          for (let kr = 0; kr < 3; kr++) {
            const row = xi + (r + kr) * size + c;
            s += x[row] * w[wi + kr * 3] + x[row + 1] * w[wi + kr * 3 + 1] + x[row + 2] * w[wi + kr * 3 + 2];
          }
        }
        y[(o * out + r) * out + c] = s;
      }
    }
  }
  return y;
}

export const relu = (x) => x.map((v) => (v > 0 ? v : 0));

/** 2 x 2 max-pool, stride 2; a last odd row or column is dropped, as in PyTorch. Also
 * returns, for each output, the flat index of its maximum (the first one on a tie). */
export function maxPool(x, ch, size) {
  const out = Math.floor(size / 2), y = new Float32Array(ch * out * out), arg = new Int32Array(y.length);
  for (let k = 0; k < ch; k++) {
    for (let r = 0; r < out; r++) {
      for (let c = 0; c < out; c++) {
        let best = -Infinity, at = -1;
        for (let dr = 0; dr < 2; dr++) {
          for (let dc = 0; dc < 2; dc++) {
            const i = (k * size + 2 * r + dr) * size + 2 * c + dc;
            if (x[i] > best) { best = x[i]; at = i; }
          }
        }
        const o = (k * out + r) * out + c;
        y[o] = best; arg[o] = at;
      }
    }
  }
  return { y, arg };
}

/** y = W x + b for W of shape (out, in). */
export function dense(x, w, b) {
  const n = x.length, y = new Float32Array(b.length);
  for (let o = 0; o < b.length; o++) {
    let s = b[o];
    for (let i = 0, j = o * n; i < n; i++, j++) s += w[j] * x[i];
    y[o] = s;
  }
  return y;
}

export function softmax(z) {
  const m = Math.max(...z), e = Array.from(z, (v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Every intermediate result for one input x (3 x 64 x 64, values 0 to 1). */
export function forward(model, x) {
  const { t } = model, h = t["conv1.bias"].data.length;
  const conv1 = conv(x, 3, SIZE, t["conv1.weight"].data, t["conv1.bias"].data);   // 10 x 62 x 62
  const relu1 = relu(conv1);
  const pool1 = maxPool(relu1, h, SIZE - 2);                                           // 10 x 31 x 31
  const conv2 = conv(pool1.y, h, 31, t["conv2.weight"].data, t["conv2.bias"].data); // 10 x 29 x 29
  const relu2 = relu(conv2);
  const pool2 = maxPool(relu2, h, 29);                                                 // 10 x 14 x 14
  const fc1 = dense(pool2.y, t["fc1.weight"].data, t["fc1.bias"].data);               // 128
  const hidden = relu(fc1);
  const logits = dense(hidden, t["fc2.weight"].data, t["fc2.bias"].data);             // 3
  return { x, conv1, relu1, pool1, conv2, relu2, pool2, fc1, hidden, logits, probs: softmax(logits) };
}

/** Log-odds of each class, z_k - log(sum of e^z_j over the other classes): unlike a
 * probability close to 1, they keep changing when the evidence does. */
export function logOdds(z) {
  return Array.from(z, (zk, k) => {
    let m = -Infinity, s = 0;
    z.forEach((v, j) => { if (j !== k && v > m) m = v; });
    z.forEach((v, j) => { if (j !== k) s += Math.exp(v - m); });
    return zk - (m + Math.log(s));
  });
}

/** Occlusion (Zeiler and Fergus 2014): set one patch x patch square of the input to white
 * (no cells), every step pixels, and record how far each class's log-odds drop. A generator
 * that yields after each row of patches, so a page can stay responsive; it returns
 * { patches: [{ r, c, drop: [3] }], map: 3 x 64 x 64, each pixel the mean drop of the
 * patches covering it }. */
export function* occlusion(model, x, patch = 8, step = 4) {
  const n = SIZE * SIZE, base = logOdds(forward(model, x).logits);
  const sum = new Float64Array(3 * n), count = new Float64Array(n), patches = [];
  for (let r = 0; r + patch <= SIZE; r += step) {
    for (let c = 0; c + patch <= SIZE; c += step) {
      const y = x.slice();
      for (let ch = 0; ch < 3; ch++) {
        for (let i = r; i < r + patch; i++) y.fill(1, ch * n + i * SIZE + c, ch * n + i * SIZE + c + patch);
      }
      const lo = logOdds(forward(model, y).logits), drop = base.map((b, k) => b - lo[k]);
      patches.push({ r, c, drop });
      for (let i = r; i < r + patch; i++) {
        for (let j = c; j < c + patch; j++) {
          count[i * SIZE + j]++;
          for (let k = 0; k < 3; k++) sum[k * n + i * SIZE + j] += drop[k];
        }
      }
    }
    yield r;
  }
  const map = new Float32Array(3 * n);
  for (let k = 0; k < 3; k++) for (let i = 0; i < n; i++) map[k * n + i] = count[i] ? sum[k * n + i] / count[i] : 0;
  return { patches, map };
}

// ---------------------------------------------------------------- images

const BITS = 22; // Pillow's PRECISION_BITS for 8-bit images

/** Pillow's precompute_coeffs + normalize_coeffs_8bpc for the bilinear filter. */
function coeffs(inSize, outSize) {
  const scale = inSize / outSize, fscale = Math.max(scale, 1), support = fscale;
  const ksize = Math.ceil(support) * 2 + 1, ss = 1 / fscale;
  const kk = new Float64Array(outSize * ksize), bounds = new Int32Array(outSize * 2);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let ww = 0, xmin = Math.trunc(center - support + 0.5), xmax = Math.trunc(center + support + 0.5);
    if (xmin < 0) xmin = 0;
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    for (let x = 0; x < xmax; x++) {
      let d = Math.abs((x + xmin - center + 0.5) * ss);
      const w = d < 1 ? 1 - d : 0;
      kk[xx * ksize + x] = w; ww += w;
    }
    for (let x = 0; x < xmax; x++) if (ww !== 0) kk[xx * ksize + x] /= ww;
    bounds[2 * xx] = xmin; bounds[2 * xx + 1] = xmax;
  }
  const k = new Int32Array(kk.length);
  for (let i = 0; i < kk.length; i++) k[i] = Math.trunc(kk[i] < 0 ? -0.5 + kk[i] * (1 << BITS) : 0.5 + kk[i] * (1 << BITS));
  return { k, bounds, ksize };
}

const clip8 = (s) => Math.min(255, Math.max(0, Math.floor(s / (1 << BITS))));

/** Pillow's Image.resize((64, 64), BILINEAR) of an RGB(A) image, bit for bit: a horizontal
 * pass, then a vertical one, each rounding to 8 bits. Alpha is dropped, as by
 * convert("RGB"). Returns 3 x 64 x 64 bytes. */
export function resizeLikePillow(rgba, width, height, out = SIZE) {
  const H = coeffs(width, out), V = coeffs(height, out);
  const first = V.bounds[0], last = V.bounds[2 * out - 2] + V.bounds[2 * out - 1], rows = last - first;
  const tmp = new Uint8Array(rows * out * 3);
  const half = 1 << (BITS - 1);
  for (let y = 0; y < rows; y++) {
    const src = (y + first) * width * 4;
    for (let x = 0; x < out; x++) {
      const xmin = H.bounds[2 * x], n = H.bounds[2 * x + 1], kb = x * H.ksize;
      let r = half, g = half, b = half;
      for (let i = 0; i < n; i++) {
        const p = src + (xmin + i) * 4, w = H.k[kb + i];
        r += rgba[p] * w; g += rgba[p + 1] * w; b += rgba[p + 2] * w;
      }
      const o = (y * out + x) * 3;
      tmp[o] = clip8(r); tmp[o + 1] = clip8(g); tmp[o + 2] = clip8(b);
    }
  }
  const px = new Uint8Array(3 * out * out);
  for (let y = 0; y < out; y++) {
    const ymin = V.bounds[2 * y] - first, n = V.bounds[2 * y + 1], kb = y * V.ksize;
    for (let x = 0; x < out; x++) {
      let r = half, g = half, b = half;
      for (let i = 0; i < n; i++) {
        const p = ((ymin + i) * out + x) * 3, w = V.k[kb + i];
        r += tmp[p] * w; g += tmp[p + 1] * w; b += tmp[p + 2] * w;
      }
      const o = y * out + x;
      px[o] = clip8(r); px[out * out + o] = clip8(g); px[2 * out * out + o] = clip8(b);
    }
  }
  return px;
}

/** 3 x n x n bytes -> the model's input (values / 255, as torchvision's ToTensor). */
export const toInput = (px) => Float32Array.from(px, (v) => v / 255);

/** Rotate a 3 x n x n byte image counter-clockwise by deg degrees about its centre, with
 * bilinear sampling and a white fill (what Pillow's rotate does, though not bit for bit). */
export function rotate(px, deg, n = SIZE) {
  if (!deg) return px;
  const a = (deg * Math.PI) / 180, cos = Math.cos(a), sin = Math.sin(a), c = n / 2;
  const out = new Uint8Array(px.length).fill(255), nn = n * n;
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const dx = x + 0.5 - c, dy = y + 0.5 - c;
      const sx = cos * dx - sin * dy + c - 0.5, sy = sin * dx + cos * dy + c - 0.5;
      const x0 = Math.floor(sx), y0 = Math.floor(sy), fx = sx - x0, fy = sy - y0;
      if (x0 < -1 || y0 < -1 || x0 >= n || y0 >= n) continue;
      for (let ch = 0; ch < 3; ch++) {
        const at = (yy, xx) => (yy < 0 || xx < 0 || yy >= n || xx >= n ? 255 : px[ch * nn + yy * n + xx]);
        const v = (1 - fy) * ((1 - fx) * at(y0, x0) + fx * at(y0, x0 + 1)) + fy * ((1 - fx) * at(y0 + 1, x0) + fx * at(y0 + 1, x0 + 1));
        out[ch * nn + y * n + x] = Math.round(v);
      }
    }
  }
  return out;
}
