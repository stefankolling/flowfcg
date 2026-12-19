// The explainer page: draws what docs/nn.js computes. Data: docs/data/ (docs/build.py).
import * as nn from "./nn.js";

{
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
  const fmt = (v, d = 3) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
  const pct = (p) => (p < 0.001 ? "<0.1 %" : p > 0.999 ? ">99.9 %" : `${(p * 100).toFixed(1)} %`);
  const S = nn.SIZE, C = ["FF", "VF", "VV"], NAMES = { FF: "Phe/Phe", VF: "Val/Phe", VV: "Val/Val" };
  const GROUP = { H: "healthy donor", P: "patient" };
  const ANGLES = Array.from({ length: 13 }, (_, i) => -30 + 5 * i);
  const still = matchMedia("(prefers-reduced-motion: reduce)");

  // Overview columns after the input. Each layer shares the colour scale of its conv.
  const LAYERS = [
    { key: "conv1", title: "Conv 1", size: 62, kind: "conv", scale: "s1", from: "x" },
    { key: "relu1", title: "ReLU", size: 62, kind: "relu", scale: "s1", from: "conv1" },
    { key: "pool1", title: "Max-pool", size: 31, kind: "pool", scale: "s1", from: "relu1" },
    { key: "conv2", title: "Conv 2", size: 29, kind: "conv", scale: "s2", from: "pool1" },
    { key: "relu2", title: "ReLU", size: 29, kind: "relu", scale: "s2", from: "conv2" },
    { key: "pool2", title: "Max-pool", size: 14, kind: "pool", scale: "s2", from: "relu2" },
  ];
  const BY = Object.fromEntries(LAYERS.map((l) => [l.key, l]));
  const CHANNELS = ["red", "green", "blue"];

  const st = { model: null, examples: [], inputs: null, ex: 0, px: null, a: null, full: null, grey: null,
    sel: { layer: "conv1", m: 0 }, pos: { r: 0, c: 0 }, unit: 0, timer: 0, calls: null, name: "", occ: null, occToken: 0 };

  // ------------------------------------------------------------ colours

  const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  const swatch = document.createElement("i");
  swatch.hidden = true;
  document.body.append(swatch);
  function css(name) {
    swatch.style.color = `var(${name})`;
    probe.fillStyle = "#000";
    probe.fillStyle = getComputedStyle(swatch).color;
    probe.fillRect(0, 0, 1, 1);
    return Array.from(probe.getImageData(0, 0, 1, 1).data.slice(0, 3));
  }
  let LUT, INK, BG, POS, NEG;
  function palette() {
    const n = css("--neg"), z = css("--mid"), p = css("--pos");
    LUT = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = (i / 255) * 2 - 1, e = t < 0 ? n : p, a = Math.abs(t);
      for (let k = 0; k < 3; k++) LUT[i * 3 + k] = z[k] + (e[k] - z[k]) * a;
    }
    INK = `rgb(${css("--ink")})`; BG = `rgb(${css("--bg")})`; POS = p; NEG = n;
  }

  // ------------------------------------------------------------ drawing

  const layerData = (key) => (key === "x" ? st.a.x : key.startsWith("pool") ? st.a[key].y : st.a[key]);
  const sizeOf = (key) => (key === "x" ? S : BY[key].size);
  const mapOf = (key, m) => { const n = sizeOf(key) ** 2; return layerData(key).subarray(m * n, (m + 1) * n); };
  const scaleOf = (key) => (key === "x" ? 1 : st[BY[key].scale]);
  const maxAbs = (v) => v.reduce((m, x) => Math.max(m, Math.abs(x)), 0) || 1;

  /** Paint values into a canvas of their own size: "grey" 0..1, "div" signed / scale, "rgb" CHW bytes. */
  function paint(canvas, values, size, mode, scale = 1) {
    canvas.width = canvas.height = size;
    const ctx = canvas.getContext("2d"), d = ctx.createImageData(size, size), n = size * size;
    for (let i = 0; i < n; i++) {
      let r, g, b;
      if (mode === "rgb") { r = values[i]; g = values[n + i]; b = values[2 * n + i]; }
      else if (mode === "grey") { r = g = b = values[i] * 255; }
      else {
        const j = Math.round((Math.max(-1, Math.min(1, values[i] / scale)) + 1) * 127.5) * 3;
        r = LUT[j]; g = LUT[j + 1]; b = LUT[j + 2];
      }
      d.data.set([r, g, b, 255], i * 4);
    }
    ctx.putImageData(d, 0, 0);
    return canvas;
  }
  const native = (values, size, mode, scale) => paint(document.createElement("canvas"), values, size, mode, scale);
  const modeOf = (key) => (key === "x" ? "grey" : "div");
  const nativeMap = (key, m) => native(mapOf(key, m), sizeOf(key), modeOf(key), scaleOf(key));

  /** Draw a small canvas into a displayed one, sharp, with outlined boxes {r, c, n} in its pixels. */
  function blit(target, src, boxes = [], smooth = false) {
    const dpr = devicePixelRatio || 1, w = Math.round((target.clientWidth || 200) * dpr);
    if (target.width !== w) { target.width = w; target.height = w; }
    const ctx = target.getContext("2d");
    ctx.imageSmoothingEnabled = smooth;
    ctx.clearRect(0, 0, w, w);
    ctx.drawImage(src, 0, 0, w, w);
    const s = w / src.width;
    for (const b of boxes) {
      ctx.lineWidth = 4 * dpr; ctx.strokeStyle = BG; ctx.strokeRect(b.c * s, b.r * s, b.n * s, b.n * s);
      ctx.lineWidth = 2 * dpr; ctx.strokeStyle = INK; ctx.strokeRect(b.c * s, b.r * s, b.n * s, b.n * s);
    }
  }

  function bars(el, probs) {
    const top = probs.indexOf(Math.max(...probs));
    el.innerHTML = C.map((c, k) => `<div class="bar${k === top ? " top" : ""}"><b>${c}</b>
      <div class="track"><div class="fill" style="width:${(probs[k] * 100).toFixed(2)}%"></div></div>
      <output>${pct(probs[k])}</output></div>`).join("");
  }

  // ------------------------------------------------------------ overview

  function buildNet() {
    const net = $("net");
    const tile = (key, m, label) => `<button class="map" data-layer="${key}" data-m="${m}" aria-label="${label}"><canvas class="pix"></canvas></button>`;
    const cols = [`<div class="col"><h3>Input<span>3 channels, 64 × 64</span></h3>
      <canvas id="input-img" class="pix input-img" width="64" height="64"></canvas>
      <div class="chan">${CHANNELS.map((c, i) => `<div>${tile("x", i, `Input, ${c} channel`)}<small>${c}</small></div>`).join("")}</div></div>`];
    for (const l of LAYERS) {
      cols.push(`<div class="col"><h3>${l.title}<span>${l.size} × ${l.size}</span></h3>
        ${Array.from({ length: 10 }, (_, m) => tile(l.key, m, `${l.title}, map ${m + 1}`)).join("")}</div>`);
    }
    cols.push(`<div class="col"><h3>Dense<span>128 units</span></h3><button id="strip" class="strip" aria-label="Dense layer, 128 units"
      style="height:calc(var(--tile) * 10 + 36px)"><canvas class="pix" width="1" height="128"></canvas></button></div>`);
    cols.push(`<div class="col"><h3>Output<span>softmax</span></h3><button id="out" class="out" aria-label="Output probabilities"><div id="out-bars" class="bars"></div></button></div>`);
    net.insertAdjacentHTML("beforeend", cols.join(""));
    net.addEventListener("click", (e) => {
      const b = e.target.closest(".map");
      if (b) select({ layer: b.dataset.layer, m: +b.dataset.m });
      else if (e.target.closest("#strip")) select({ layer: "dense" });
      else if (e.target.closest("#out")) select({ layer: "out" });
    });
    net.addEventListener("pointerover", (e) => {
      const b = e.target.closest(".map");
      if (!b || !st.a) return;
      const v = mapOf(b.dataset.layer, +b.dataset.m);
      let lo = Infinity, hi = -Infinity;
      for (const x of v) { if (x < lo) lo = x; if (x > hi) hi = x; }
      tip(e, `${b.getAttribute("aria-label")}: ${fmt(lo, 2)} to ${fmt(hi, 2)}`);
    });
    net.addEventListener("pointermove", (e) => { if (!$("tip").hidden) place(e); });
    net.addEventListener("pointerout", (e) => { if (e.target.closest(".map")) $("tip").hidden = true; });
  }

  function tip(e, text) { const t = $("tip"); t.textContent = text; t.hidden = false; place(e); }
  function place(e) {
    const t = $("tip"), x = Math.min(e.clientX + 14, innerWidth - t.offsetWidth - 8);
    t.style.left = `${x}px`; t.style.top = `${e.clientY + 16}px`;
  }

  function drawNet() {
    paint($("input-img"), st.px, S, "rgb");
    for (const b of $("net").querySelectorAll(".map")) {
      const key = b.dataset.layer, m = +b.dataset.m;
      paint(b.firstChild, mapOf(key, m), sizeOf(key), modeOf(key), scaleOf(key));
    }
    // one column of 128 units, on the red half of the scale (ReLU outputs are never negative)
    const strip = $("strip").firstChild, ctx = strip.getContext("2d");
    strip.width = 1; strip.height = 128;
    const d = ctx.createImageData(1, 128);
    st.a.hidden.forEach((v, j) => {
      const i = Math.round((Math.min(1, v / st.sh) + 1) * 127.5) * 3;
      d.data.set([LUT[i], LUT[i + 1], LUT[i + 2], 255], j * 4);
    });
    ctx.putImageData(d, 0, 0);
    bars($("out-bars"), st.a.probs);
    wires();
  }

  function wires() {
    const svg = $("wires"), net = $("net"), box = net.getBoundingClientRect(), s = st.sel;
    const at = (sel) => [...net.querySelectorAll(sel)];
    let src = [], dst = [];
    if (s.layer === "dense") { src = at('[data-layer="pool2"]'); dst = [$("strip")]; }
    else if (s.layer === "out") { src = [$("strip")]; dst = [$("out")]; }
    else if (s.layer !== "x") {
      const l = BY[s.layer];
      src = l.kind === "conv" ? at(`[data-layer="${l.from}"]`) : at(`[data-layer="${l.from}"][data-m="${s.m}"]`);
      dst = at(`[data-layer="${s.layer}"][data-m="${s.m}"]`);
    }
    const lines = [];
    for (const a of src) for (const b of dst) {
      const p = a.getBoundingClientRect(), q = b.getBoundingClientRect();
      lines.push(`<line x1="${p.right - box.left}" y1="${p.top + p.height / 2 - box.top}" x2="${q.left - box.left}" y2="${q.top + q.height / 2 - box.top}"/>`);
    }
    svg.innerHTML = lines.join("");
    for (const b of net.querySelectorAll(".on")) b.classList.remove("on");
    for (const b of dst) b.classList.add("on");
    if (s.layer === "x") at(`[data-layer="x"][data-m="${s.m}"]`).forEach((b) => b.classList.add("on"));
  }

  // ------------------------------------------------------------ detail panel

  function stop() { clearInterval(st.timer); st.timer = 0; const b = $("play"); if (b) b.textContent = "Play"; }

  function select(sel, keepPos = false) {
    stop();
    st.sel = sel;
    if (sel.layer === "dense") st.unit = bestUnit();
    else if (sel.layer !== "out" && !keepPos) {
      const key = sel.layer, l = BY[key], v = mapOf(key, sel.m);
      let at = 0;
      v.forEach((x, i) => { if (Math.abs(x) > Math.abs(v[at])) at = i; });
      const size = sizeOf(key), r = Math.floor(at / size), c = at % size;
      // a conv window starts where the map departs most from its background (its corner)
      let far = 0;
      v.forEach((x, i) => { if (Math.abs(x - v[0]) > Math.abs(v[far] - v[0])) far = i; });
      st.pos = l?.kind === "conv" ? { r: Math.floor(far / size), c: far % size } : { r, c };
    }
    renderDetail();
    wires();
  }

  function bestUnit() {
    const k = st.a.probs.indexOf(Math.max(...st.a.probs)), w = st.model.t["fc2.weight"].data;
    let best = 0, bv = -Infinity;
    st.a.hidden.forEach((h, j) => { const v = h * w[k * 128 + j]; if (v > bv) { bv = v; best = j; } });
    return best;
  }

  function renderDetail() {
    const s = st.sel, el = $("detail");
    if (s.layer === "x") return renderInput(el, s.m);
    if (s.layer === "dense") return renderDense(el);
    if (s.layer === "out") return renderOut(el);
    const l = BY[s.layer];
    if (l.kind === "conv") return renderConv(el, l, s.m);
    return renderPair(el, l, s.m);
  }

  /** Make a big canvas follow the pointer and the arrow keys; calls move({r, c}). */
  function track(canvas, size, move) {
    const go = (e) => {
      const b = canvas.getBoundingClientRect();
      const c = Math.floor(((e.clientX - b.left) / b.width) * size), r = Math.floor(((e.clientY - b.top) / b.height) * size);
      if (r >= 0 && c >= 0 && r < size && c < size) { stop(); move({ r, c }); }
    };
    canvas.addEventListener("pointermove", go);
    canvas.addEventListener("pointerdown", go);
    canvas.tabIndex = 0;
    canvas.addEventListener("keydown", (e) => {
      const d = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key];
      if (!d) return;
      e.preventDefault(); stop();
      move({ r: Math.max(0, Math.min(size - 1, st.pos.r + d[0])), c: Math.max(0, Math.min(size - 1, st.pos.c + d[1])) });
    });
  }

  function renderInput(el, m) {
    el.innerHTML = `<h2>Input · ${CHANNELS[m]} channel</h2>
      <p class="how">The model sees the plot as three 64 × 64 channels, red, green and blue, each
      scaled from 0 to 1 (pixel value / 255). The white background is 1 in all three. Inside the
      population the channels differ: the red channel is bright where cells are dense (red in the
      plot) and dark where they are sparse (blue), the blue channel the other way round.</p>
      <div class="pair"><figure><canvas id="big" class="big"></canvas><figcaption id="eq" class="eq"></figcaption></figure></div>`;
    const src = nativeMap("x", m), big = $("big");
    const move = (p) => {
      st.pos = p;
      blit(big, src, [{ r: p.r, c: p.c, n: 1 }]);
      const v = mapOf("x", m)[p.r * S + p.c];
      $("eq").innerHTML = `row ${p.r + 1}, column ${p.c + 1}: ${Math.round(v * 255)} / 255 = <span class="res">${fmt(v)}</span>`;
    };
    track(big, S, move);
    move(st.pos.r < S ? st.pos : { r: 0, c: 0 });
  }

  function renderConv(el, l, m) {
    const W = st.model.t[`${l.key}.weight`].data, bias = st.model.t[`${l.key}.bias`].data[m];
    const cin = l.from === "x" ? 3 : 10, inSize = sizeOf(l.from), out = l.size, ws = W.subarray(m * cin * 9, (m + 1) * cin * 9);
    const names = l.from === "x" ? CHANNELS.map((c) => `${c} channel`) : Array.from({ length: 10 }, (_, i) => `pool 1, map ${i + 1}`);
    const input = l.from === "x" ? "the input's three colour channels" : "the ten maps of the first max-pool";
    el.innerHTML = `<h2>${l.title} · map ${m + 1} of 10</h2>
      <p class="how">This map slides a 3 × 3 window over ${input}, with its own 3 × 3 kernel for
      each (${cin} × 9 = ${cin * 9} weights). At every position it multiplies the 9 values under the
      window by the kernel's weights and adds all ${cin * 9} products and a bias of ${fmt(bias)}.
      Without padding, the map is 2 pixels narrower than its input (${inSize} → ${out}).${l.from === "x"
        ? " On the white background all three channels are 1, so every window there gives the same value: the population shows up as a departure from it." : ""} Hover over,
      tap or use the arrow keys on the map to move the window; click a row for its numbers.</p>
      <div class="dgrid"><div><div class="rows" id="rows">${names.map((n, i) => `<button class="row" data-i="${i}">
        <canvas class="cv pix"></canvas><canvas class="k pix"></canvas><span class="part"><span>${esc(n)}</span><br><output></output></span></button>`).join("")}</div>
        <div class="work" id="work"></div></div>
      <div><canvas id="big" class="big"></canvas><p id="eq" class="eq"></p>
        <div class="controls"><button id="play" class="act" type="button">Play</button></div></div></div>`;
    const rows = [...el.querySelectorAll(".row")], ks = maxAbs(ws);
    const srcs = rows.map((_, i) => nativeMap(l.from, i));
    rows.forEach((row, i) => blit(row.children[1], native(ws.subarray(i * 9, i * 9 + 9), 3, "div", ks)));
    const outSrc = nativeMap(l.key, m), inData = layerData(l.from), big = $("big");
    let pick = 0;
    const move = (p) => {
      st.pos = p;
      const parts = [], patches = [];
      rows.forEach((row, i) => {
        let s = 0;
        const patch = [];
        for (let kr = 0; kr < 3; kr++) for (let kc = 0; kc < 3; kc++) {
          const v = inData[(i * inSize + p.r + kr) * inSize + p.c + kc];
          patch.push(v); s += v * ws[i * 9 + kr * 3 + kc];
        }
        parts.push(s); patches.push(patch);
        blit(row.children[0], srcs[i], [{ r: p.r, c: p.c, n: 3 }]);
        row.querySelector("output").textContent = fmt(s);
        row.classList.toggle("on", i === pick);
      });
      blit(big, outSrc, [{ r: p.r, c: p.c, n: 1 }]);
      const total = parts.reduce((a, b) => a + b, 0) + bias, value = mapOf(l.key, m)[p.r * out + p.c];
      const terms = cin === 3 ? parts.map((v, i) => `${CHANNELS[i]} ${fmt(v, 4)}`).join(" + ") : `the ${cin} rows ${fmt(total - bias, 4)}`;
      $("eq").innerHTML = `row ${p.r + 1}, column ${p.c + 1}:<br>${terms} + bias ${fmt(bias, 4)} = <span class="res">${fmt(value, 4)}</span>`;
      const table = (cap, vals, d) => `<table><caption>${cap}</caption>${[0, 1, 2].map((r) => `<tr>${[0, 1, 2].map((c) => `<td>${fmt(vals[r * 3 + c], d)}</td>`).join("")}</tr>`).join("")}</table>`;
      const w = Array.from(ws.subarray(pick * 9, pick * 9 + 9)), x = patches[pick];
      $("work").innerHTML = table(`${esc(names[pick])}: values`, x, 2) + table("× kernel weights", w, 2)
        + table(`= products, sum ${fmt(parts[pick])}`, x.map((v, j) => v * w[j]), 3);
      if (Math.abs(total - value) > 1e-4) console.warn("conv sum differs", total, value);
    };
    $("rows").addEventListener("click", (e) => { const r = e.target.closest(".row"); if (r) { pick = +r.dataset.i; move(st.pos); } });
    track(big, out, move);
    const step = () => { const c = st.pos.c + 1 < out ? st.pos.c + 1 : 0, r = c ? st.pos.r : (st.pos.r + 1) % out; move({ r, c }); };
    $("play").addEventListener("click", () => {
      if (st.timer) return stop();
      st.timer = setInterval(step, 45); $("play").textContent = "Pause";
    });
    move(st.pos.r < out ? st.pos : { r: 0, c: 0 });
    if (!still.matches) { st.timer = setInterval(step, 45); $("play").textContent = "Pause"; }
  }

  function renderPair(el, l, m) {
    const relu = l.kind === "relu", inSize = sizeOf(l.from), out = l.size;
    el.innerHTML = `<h2>${l.title} · map ${m + 1} of 10</h2>
      <p class="how">${relu
        ? "ReLU keeps every positive value and sets every negative one to zero: the blue disappears, the red stays. Without it, the stacked layers would add up to one linear function."
        : `Max-pooling keeps the largest value of each 2 × 2 block, which halves the width and height (${inSize} → ${out}) and lets the next layer see a wider area.${inSize % 2 ? " The last odd row and column are dropped." : ""}`}
      Hover over, tap or use the arrow keys on the right-hand map.</p>
      <div class="pair"><figure><canvas id="before" class="big"></canvas><figcaption>${relu ? BY[l.from].title : "ReLU"}, map ${m + 1}</figcaption></figure>
      <figure><canvas id="big" class="big"></canvas><figcaption>${l.title}, map ${m + 1}</figcaption></figure></div>
      <p id="eq" class="eq"></p>`;
    const a = nativeMap(l.from, m), b = nativeMap(l.key, m), fromV = mapOf(l.from, m), toV = mapOf(l.key, m);
    const move = (p) => {
      st.pos = p;
      const v = toV[p.r * out + p.c];
      if (relu) {
        blit($("before"), a, [{ r: p.r, c: p.c, n: 1 }]);
        $("eq").innerHTML = `row ${p.r + 1}, column ${p.c + 1}: max(0, ${fmt(fromV[p.r * inSize + p.c])}) = <span class="res">${fmt(v)}</span>`;
      } else {
        blit($("before"), a, [{ r: 2 * p.r, c: 2 * p.c, n: 2 }]);
        const four = [0, 1, inSize, inSize + 1].map((d) => fmt(fromV[2 * p.r * inSize + 2 * p.c + d]));
        $("eq").innerHTML = `row ${p.r + 1}, column ${p.c + 1}: max(${four.join(", ")}) = <span class="res">${fmt(v)}</span>`;
      }
      blit($("big"), b, [{ r: p.r, c: p.c, n: 1 }]);
    };
    track($("big"), out, move);
    move(st.pos.r < out && st.pos.c < out ? st.pos : { r: 0, c: 0 });
  }

  function renderDense(el) {
    const W = st.model.t["fc1.weight"].data, B = st.model.t["fc1.bias"].data, x = st.a.pool2.y, n = x.length;
    const k = st.a.probs.indexOf(Math.max(...st.a.probs));
    el.innerHTML = `<h2>Dense layer · unit <span id="u"></span> of 128</h2>
      <p class="how">Flattening lines up the 10 × 14 × 14 = 1,960 values of the last max-pool.
      Each of the 128 units multiplies all of them by its own weights, adds a bias and passes the
      sum through a ReLU. This layer holds 99 % of the model's weights. The unit shown first is the
      one that adds most to the score of the predicted genotype, ${C[k]}. Bars: all 128 units'
      outputs; click one to pick it.</p>
      <div id="units" class="units" role="img" aria-label="Outputs of the 128 units"></div>
      <div class="controls"><button id="prev" class="act" type="button">Previous unit</button><button id="next" class="act" type="button">Next unit</button></div>
      <div class="dgrid"><div><h3>The unit's weights, as ten 14 × 14 maps</h3><div id="wt" class="wtiles"></div>
        <h3>Weight × input: where its sum comes from</h3><div id="wx" class="wtiles"></div></div>
        <div><p id="eq" class="eq"></p></div></div>`;
    const hmax = Math.max(...st.a.hidden) || 1;
    $("units").innerHTML = Array.from(st.a.hidden, (h) => `<i style="height:${Math.max(1, (h / hmax) * 100)}%"></i>`).join("");
    const show = (j) => {
      st.unit = j;
      const w = W.subarray(j * n, (j + 1) * n), wx = w.map((v, i) => v * x[i]);
      const sw = maxAbs(w), sx = maxAbs(wx), tiles = () => '<canvas class="pix"></canvas>'.repeat(10);
      $("wt").innerHTML = tiles(); $("wx").innerHTML = tiles();
      [[$("wt"), w, sw], [$("wx"), wx, sx]].forEach(([box, v, s]) => box.querySelectorAll("canvas").forEach((cv, c) => paint(cv, v.subarray(c * 196, (c + 1) * 196), 14, "div", s)));
      const sum = wx.reduce((a, b) => a + b, 0), z = st.a.fc1[j];
      $("u").textContent = j + 1;
      $("eq").innerHTML = `Σ weight × input = ${fmt(sum)}<br>+ bias ${fmt(B[j])} = ${fmt(z)}<br>ReLU: max(0, ${fmt(z)}) = <span class="res">${fmt(st.a.hidden[j])}</span><br><br>
        Its weight in the output: FF ${fmt(st.model.t["fc2.weight"].data[j])}, VF ${fmt(st.model.t["fc2.weight"].data[128 + j])}, VV ${fmt(st.model.t["fc2.weight"].data[256 + j])}`;
      [...$("units").children].forEach((b, i) => b.classList.toggle("on", i === j));
    };
    const pickAt = (e) => { const b = $("units").getBoundingClientRect(); show(Math.max(0, Math.min(127, Math.floor(((e.clientX - b.left) / b.width) * 128)))); };
    $("units").addEventListener("pointerdown", pickAt);
    $("units").addEventListener("pointermove", (e) => { if (e.buttons) pickAt(e); });
    $("prev").addEventListener("click", () => show((st.unit + 127) % 128));
    $("next").addEventListener("click", () => show((st.unit + 1) % 128));
    show(st.unit);
  }

  function renderOut(el) {
    const W = st.model.t["fc2.weight"].data, B = st.model.t["fc2.bias"].data, z = st.a.logits;
    const e = Array.from(z, (v) => Math.exp(v)), sum = e.reduce((a, b) => a + b, 0);
    const top = (k) => Array.from(st.a.hidden, (h, j) => [h * W[k * 128 + j], j]).sort((a, b) => b[0] - a[0]).slice(0, 3)
      .map(([v, j]) => `unit ${j + 1} (${fmt(v, 2)})`).join(", ");
    el.innerHTML = `<h2>Output · softmax</h2>
      <p class="how">The last layer gives each genotype a score, its logit: the 128 unit outputs times
      that genotype's 128 weights, plus a bias. Softmax turns the three scores into probabilities
      that add up to 1: p = e<sup>z</sup> / (e<sup>z FF</sup> + e<sup>z VF</sup> + e<sup>z VV</sup>).
      Only the differences between the scores matter.</p>
      <div class="eq">${C.map((c, k) => `${c}: z = ${fmt(z[k])} (bias ${fmt(B[k])}); e<sup>z</sup> = ${e[k].toPrecision(4)}; p = ${e[k].toPrecision(4)} / ${sum.toPrecision(4)} = <span class="res">${st.a.probs[k].toFixed(4)}</span><br>`).join("")}
      <br>Largest contributions to the ${C[st.a.probs.indexOf(Math.max(...st.a.probs))]} score: ${top(st.a.probs.indexOf(Math.max(...st.a.probs)))}</div>`;
  }

  // ------------------------------------------------------------ occlusion

  function buildOcc() {
    $("occ").innerHTML = C.map((c, k) => `<figure><canvas id="occ-${k}"></canvas>
      <figcaption><b>${c}</b> ${NAMES[c]}<output id="occp-${k}"></output></figcaption></figure>`).join("");
  }

  function greyOf(src) {
    const c = document.createElement("canvas"), w = (c.width = src.width), h = (c.height = src.height);
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(src, 0, 0);
    const d = ctx.getImageData(0, 0, w, h);
    for (let i = 0; i < d.data.length; i += 4) {
      const y = 0.299 * d.data[i] + 0.587 * d.data[i + 1] + 0.114 * d.data[i + 2], v = 255 - (255 - y) * 0.45;
      d.data[i] = d.data[i + 1] = d.data[i + 2] = v;
    }
    ctx.putImageData(d, 0, 0);
    return c;
  }

  /** Run the occlusion in slices, so the page stays responsive; a newer image cancels it. */
  function runOcc() {
    const token = ++st.occToken, run = nn.occlusion(st.model, nn.toInput(st.px));
    st.occ = null;
    drawOcc();
    const slice = () => {
      if (token !== st.occToken) return;
      const step = run.next();
      if (!step.done) {
        $("occ-note").textContent = `Blanking patches… row ${step.value / 4 + 1} of 15`;
        return setTimeout(slice, 0);
      }
      st.occ = step.value.map;
      drawOcc();
    };
    setTimeout(slice, 0);
  }

  function drawOcc() {
    const bg = st.grey || greyOf(native(st.px, S, "rgb")), n = S * S, map = st.occ;
    const scale = map ? maxAbs(map) : 1;
    C.forEach((_, k) => {
      const cv = $(`occ-${k}`);
      blit(cv, bg, [], true);
      $(`occp-${k}`).textContent = pct(st.a.probs[k]);
      if (!map) return;
      const heat = document.createElement("canvas");
      heat.width = heat.height = S;
      const hctx = heat.getContext("2d"), d = hctx.createImageData(S, S);
      for (let i = 0; i < n; i++) {
        const v = map[k * n + i] / scale, col = v > 0 ? POS : NEG;
        d.data.set([col[0], col[1], col[2], Math.round(Math.min(1, Math.abs(v)) * 235)], i * 4);
      }
      hctx.putImageData(d, 0, 0);
      const ctx = cv.getContext("2d");
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(heat, 0, 0, cv.width, cv.width);
    });
    if (map) $("occ-note").textContent = `The plot in grey. Red: blanking that patch lowers the genotype's log-odds, so it was evidence for it; blue: blanking it raises them. All three maps share one scale; solid colour is the largest change for this plot, ${fmt(scale, 1)}.`;
  }

  // ------------------------------------------------------------ tilt

  function tiltLive() {
    const deg = +$("tilt").value, px = nn.rotate(st.px, deg), a = nn.forward(st.model, nn.toInput(px));
    $("tilt-out").textContent = `${deg > 0 ? "+" : ""}${deg}°`;
    const cv = $("tilt-img");
    blit(cv, native(px, S, "rgb"));
    bars($("tilt-bars"), a.probs);
    for (const c of $("tilt-table").querySelectorAll(".now")) c.classList.remove("now");
    const col = ANGLES.indexOf(deg);
    if (col >= 0) $("tilt-table").querySelectorAll(`[data-a="${col}"]`).forEach((c) => c.classList.add("now"));
  }

  function tiltAll() {
    const n = 3 * S * S, calls = [];
    let i = 0;
    const next = () => {
      const px = st.inputs.subarray(i * n, (i + 1) * n);
      calls.push(ANGLES.map((deg) => { const p = nn.forward(st.model, nn.toInput(nn.rotate(px, deg))).probs; return p.indexOf(Math.max(...p)); }));
      $("tilt-summary").textContent = `Running all 18 test plots at 13 angles… ${i + 1} of 18`;
      if (++i < st.examples.length) setTimeout(next, 0);
      else { st.calls = calls; tiltTable(); }
    };
    setTimeout(next, 0);
  }

  function tiltTable() {
    const ex = st.examples, calls = st.calls;
    const head = `<tr><th></th>${ANGLES.map((a, j) => `<th data-a="${j}">${a > 0 ? "+" : ""}${a}°</th>`).join("")}</tr>`;
    const body = ex.map((e, i) => `<tr class="${i && ex[i - 1].genotype !== e.genotype ? "sep" : ""}" data-i="${i}"><th scope="row">${esc(e.subject)} ${esc(e.genotype)}</th>${calls[i].map((k, j) => `<td class="${C[k]}" data-a="${j}">${C[k]}</td>`).join("")}</tr>`).join("");
    $("tilt-table").innerHTML = `<thead>${head}</thead><tbody>${body}</tbody>`;
    const at = (deg) => ANGLES.indexOf(deg), of = (g) => ex.map((e, i) => [e, i]).filter(([e]) => e.genotype === g).map(([, i]) => i);
    const count = (g, deg, test) => of(g).filter((i) => test(calls[i][at(deg)])).length;
    const zero = at(0), monotone = calls.filter((row) => row.every((k, j) => !j || k >= row[j - 1])).length;
    const ff = of("FF").length, vf = of("VF").length, vv = of("VV").length;
    $("tilt-summary").textContent = `Tilted 20° steeper, ${count("FF", 20, (k) => k > 0)} of ${ff} FF plots are called VF or VV, and ${count("VF", 20, (k) => k === 2)} of ${vf} VF plots VV. `
      + `Tilted 20° flatter, ${count("VV", -20, (k) => k < 2)} of ${vv} VV plots are called VF or FF, and ${count("VF", -20, (k) => k === 0)} of ${vf} VF plots FF. `
      + `As a plot gets steeper, the call moves only towards more V alleles in ${monotone} of 18 plots`
      + `${calls.every((row, i) => row[zero] === C.indexOf(ex[i].genotype)) ? ", and at 0° all 18 are right." : "."}`;
    $("tilt-table").querySelector("tbody").addEventListener("click", (e) => { const r = e.target.closest("tr"); if (r) choose(+r.dataset.i); });
    tiltLive();
  }

  // ------------------------------------------------------------ images

  function buildThumbs() {
    const n = 3 * S * S;
    $("thumbs").innerHTML = C.map((g) => `<div class="group"><b>${g}</b>${st.examples.map((e, i) => e.genotype === g
      ? `<button class="thumb" data-i="${i}" aria-pressed="false" aria-label="${esc(e.subject)}, ${esc(GROUP[e.group])}, genotype ${g}" title="${esc(e.subject)}"><canvas></canvas></button>` : "").join("")}</div>`).join("");
    for (const b of $("thumbs").querySelectorAll(".thumb")) {
      const i = +b.dataset.i;
      paint(b.firstChild, st.inputs.subarray(i * n, (i + 1) * n), S, "rgb");
    }
    $("thumbs").addEventListener("click", (e) => { const b = e.target.closest(".thumb"); if (b) choose(+b.dataset.i); });
  }

  function choose(i) {
    const n = 3 * S * S, e = st.examples[i];
    st.ex = i; st.name = "";
    st.px = st.inputs.subarray(i * n, (i + 1) * n);
    st.grey = null;
    show();
    const img = new Image();
    img.onload = () => { if (st.ex === i && !st.name) { st.grey = greyOf(img); drawOcc(); } };
    img.src = `data/${e.file}`;
  }

  async function upload(file) {
    try {
      const bmp = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      const c = document.createElement("canvas");
      c.width = bmp.width; c.height = bmp.height;
      const ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(bmp, 0, 0);
      st.px = nn.resizeLikePillow(ctx.getImageData(0, 0, c.width, c.height).data, c.width, c.height);
      st.ex = -1; st.name = file.name; st.grey = greyOf(c);
      show();
    } catch (err) {
      $("subject").textContent = `Could not read ${file.name}: ${err.message}`;
    }
  }

  function show() {
    st.a = nn.forward(st.model, nn.toInput(st.px));
    st.s1 = maxAbs(st.a.conv1); st.s2 = maxAbs(st.a.conv2); st.sh = Math.max(...st.a.hidden) || 1;
    const k = st.a.probs.indexOf(Math.max(...st.a.probs)), e = st.examples[st.ex];
    for (const b of $("thumbs").querySelectorAll(".thumb")) b.setAttribute("aria-pressed", String(+b.dataset.i === st.ex));
    if (st.name) $("subject").textContent = `Your plot: ${st.name}`;
    else $("subject").textContent = `${e.subject} · ${GROUP[e.group]} · sample ${e.timepoint} · PCR genotype ${e.genotype} (${NAMES[e.genotype]})`;
    $("verdict").innerHTML = `Model: <span class="hit">${C[k]}</span> (${NAMES[C[k]]}), ${pct(st.a.probs[k])}`
      + (st.name ? "" : C[k] === e.genotype ? " · matches PCR" : ` · PCR says ${e.genotype}`);
    for (const r of $("tilt-table").querySelectorAll("tr")) r.querySelector("th")?.style.setProperty("font-weight", +r.dataset.i === st.ex ? "700" : "");
    drawNet();
    select(st.sel, true);
    runOcc();
    tiltLive();
  }

  function params() {
    const rows = [["Conv 1", "conv1"], ["Conv 2", "conv2"], ["Dense, 128", "fc1"], ["Output", "fc2"]]
      .map(([label, key]) => [label, st.model.t[`${key}.weight`].data.length + st.model.t[`${key}.bias`].data.length]);
    const total = rows.reduce((a, [, n]) => a + n, 0);
    $("params").innerHTML = rows.map(([label, n]) => `<div class="param"><span>${label}</span><div class="track"><div class="fill" style="width:${(n / total) * 100}%"></div></div><output>${n.toLocaleString("en")}</output></div>`).join("")
      + `<p class="note">${total.toLocaleString("en")} weights and biases; ${((rows[2][1] / total) * 100).toFixed(1)} % of them in the first dense layer.</p>`;
  }

  // ------------------------------------------------------------ start

  async function fetchJson(url, label) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: ${res.status}`);
    const total = +res.headers.get("Content-Length") || 0, reader = res.body.getReader(), parts = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); got += value.length;
      $("subject").textContent = `Loading ${label}… ${Math.round(got / 1024)} KB${total ? ` of ${Math.round(total / 1024)} KB` : ""}`;
    }
    const out = new Uint8Array(got);
    let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return JSON.parse(new TextDecoder().decode(out));
  }

  async function start(saved) {
    try {
      palette();
      st.examples = await fetchJson("data/examples.json", "the plot list");
      st.model = nn.parseModel(await fetchJson("data/model.json", "the model"));
      st.inputs = nn.fromBase64((await fetchJson("data/inputs.json", "the test plots")).pixels);
      buildNet(); buildThumbs(); buildOcc(); params();
      if (saved?.sel) st.sel = saved.sel;
      if (Number.isFinite(saved?.tilt)) $("tilt").value = saved.tilt;
      const first = Math.max(0, st.examples.findIndex((e) => e.genotype === "VF"));
      choose(Number.isInteger(saved?.ex) && saved.ex >= 0 && saved.ex < st.examples.length ? saved.ex : first);
      if (!saved?.sel) select({ layer: "conv1", m: strongest() });
      tiltAll();
      $("tilt").addEventListener("input", () => requestAnimationFrame(tiltLive));
      $("file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) upload(f); });
      window.claude?.hot?.snapshot?.(() => ({ ex: st.ex, tilt: +$("tilt").value, sel: st.sel }));
      const redraw = () => { palette(); drawNet(); renderDetail(); drawOcc(); tiltLive(); };
      matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
      const themeWatch = new MutationObserver(redraw);
      themeWatch.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
      let pending = 0;
      const sizeWatch = new ResizeObserver(() => { cancelAnimationFrame(pending); pending = requestAnimationFrame(() => { wires(); drawOcc(); }); });
      sizeWatch.observe($("net"));
    } catch (err) {
      $("subject").textContent = `The explainer could not start: ${err.message}`;
      throw err;
    }
  }

  /** The first conv map with the strongest response, a good first thing to look at. */
  function strongest() {
    let best = 0, bv = -1;
    for (let m = 0; m < 10; m++) { const v = maxAbs(mapOf("relu1", m)); if (v > bv) { bv = v; best = m; } }
    return best;
  }

  const hot = window.claude?.hot;
  if (hot?.ready) hot.ready(start); else start(hot?.data ?? {});
}
