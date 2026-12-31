/* ClickLens: in-browser thumbnail ranking.
   The model (EfficientNet-B0, exported by scripts/export_web.py) returns class
   probabilities, a Grad-CAM map per class, and a 1280-d embedding. */
(function () {
  'use strict';

  const SIZE = 224, RESIZE = 256, MAX = 4;
  const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
  const LABELS = ['Low', 'Medium', 'High'];
  const WORDS = { High: 'outperformed', Medium: 'average', Low: 'underperformed' };
  const $ = (id) => document.getElementById(id);
  const pct = (v) => Math.round(v * 100) + '%';

  ort.env.wasm.wasmPaths = new URL('vendor/', document.baseURI).href;
  ort.env.wasm.numThreads = 1;

  let sessionPromise = null, libraryPromise = null;
  const items = [];   // { name, img, url }

  /* ---------- loading ---------- */

  function setStatus(text) { $('status').textContent = text; }

  async function fetchWithProgress(url, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error('Could not load ' + url);
    const total = Number(res.headers.get('content-length')) || 0;
    if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
    const reader = res.body.getReader();
    const chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      onProgress(Math.min(1, got / total));
    }
    const out = new Uint8Array(got);
    let at = 0;
    for (const c of chunks) { out.set(c, at); at += c.length; }
    return out;
  }

  function loadModel() {
    if (!sessionPromise) {
      sessionPromise = (async () => {
        $('progress').hidden = false;
        setStatus('Downloading the model…');
        const bytes = await fetchWithProgress('model/clicklens.onnx', (p) => { $('bar').style.width = (p * 100) + '%'; });
        setStatus('Starting the model…');
        const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
        $('progress').hidden = true;
        setStatus('Model ready. Everything runs on this device.');
        return session;
      })().catch((err) => { sessionPromise = null; $('progress').hidden = true; throw err; });
    }
    return sessionPromise;
  }

  function loadLibrary() {
    if (!libraryPromise) {
      libraryPromise = Promise.all([
        fetch('data/library.json').then((r) => r.json()),
        fetch('data/embeddings.bin').then((r) => r.arrayBuffer()),
      ]).then(([meta, buf]) => ({ meta, vectors: new Int8Array(buf) }))
        .catch((err) => { libraryPromise = null; throw err; });
    }
    return libraryPromise;
  }

  /* ---------- model ---------- */

  // Pillow's bilinear resize averages over a window that grows with the
  // shrink factor. Browsers resize differently, and the model is sensitive
  // enough to notice, so the same filter is reproduced here.
  function axisWeights(inSize, outSize, start, count) {
    const scale = inSize / outSize, support = Math.max(scale, 1);
    const taps = [];
    for (let o = start; o < start + count; o++) {
      const centre = (o + 0.5) * scale;
      const lo = Math.max(0, Math.floor(centre - support + 0.5));
      const hi = Math.min(inSize, Math.floor(centre + support + 0.5));
      const w = new Float32Array(hi - lo);
      let sum = 0;
      for (let i = lo; i < hi; i++) {
        const x = Math.abs((i - centre + 0.5) / support);
        w[i - lo] = x < 1 ? 1 - x : 0;
        sum += w[i - lo];
      }
      for (let i = 0; i < w.length; i++) w[i] /= sum;
      taps.push({ lo, w });
    }
    return taps;
  }

  // Same geometry as the training pipeline: shorter side to 256, centre crop 224.
  // Returns the tensor plus the crop as fractions of the source image.
  function preprocess(img) {
    const w = img.naturalWidth, h = img.naturalHeight;
    const canvas = document.createElement('canvas');
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0);
    const src = ctx.getImageData(0, 0, w, h).data;

    const ow = w <= h ? RESIZE : Math.floor(RESIZE * w / h);
    const oh = w <= h ? Math.floor(RESIZE * h / w) : RESIZE;
    const left = Math.round((ow - SIZE) / 2), top = Math.round((oh - SIZE) / 2);
    const cols = axisWeights(w, ow, left, SIZE), rows = axisWeights(h, oh, top, SIZE);
    const y0 = rows[0].lo, last = rows[SIZE - 1], y1 = last.lo + last.w.length;

    // Horizontal pass over the source rows the crop needs, then vertical.
    const mid = new Uint8ClampedArray((y1 - y0) * SIZE * 3);
    for (let y = y0; y < y1; y++) {
      for (let x = 0; x < SIZE; x++) {
        const { lo, w: wt } = cols[x];
        let r = 0, g = 0, b = 0;
        for (let i = 0; i < wt.length; i++) {
          const at = (y * w + lo + i) * 4;
          r += src[at] * wt[i]; g += src[at + 1] * wt[i]; b += src[at + 2] * wt[i];
        }
        const to = ((y - y0) * SIZE + x) * 3;
        mid[to] = r; mid[to + 1] = g; mid[to + 2] = b;   // clamped array rounds like Pillow
      }
    }
    const n = SIZE * SIZE;
    const data = new Float32Array(3 * n);
    for (let y = 0; y < SIZE; y++) {
      const { lo, w: wt } = rows[y];
      for (let x = 0; x < SIZE; x++) {
        for (let c = 0; c < 3; c++) {
          let v = 0;
          for (let i = 0; i < wt.length; i++) v += mid[((lo - y0 + i) * SIZE + x) * 3 + c] * wt[i];
          v = Math.min(255, Math.max(0, Math.round(v)));
          data[c * n + y * SIZE + x] = (v / 255 - MEAN[c]) / STD[c];
        }
      }
    }
    return { data, crop: { x: left / ow, y: top / oh, w: SIZE / ow, h: SIZE / oh } };
  }

  async function analyse(img) {
    const session = await loadModel();
    const { data, crop } = preprocess(img);
    const out = await session.run({ image: new ort.Tensor('float32', data, [1, 3, SIZE, SIZE]) });
    const probs = Array.from(out.probs.data);
    return {
      probs, crop,
      cam: Array.from(out.cams.data.slice(98, 147)),   // class High, 7 x 7
      embedding: out.embedding.data,
    };
  }

  /* ---------- similar thumbnails ---------- */

  function neighbours(lib, embedding, niche, skipId, k) {
    const { meta, vectors } = lib;
    const d = meta.dim;
    let norm = 0;
    for (let j = 0; j < d; j++) norm += embedding[j] * embedding[j];
    norm = Math.sqrt(norm) * meta.scale;
    const scored = [];
    for (let i = 0; i < meta.count; i++) {
      const row = meta.rows[i];
      if (niche && row[1] !== niche) continue;
      let dot = 0;
      const off = i * d;
      for (let j = 0; j < d; j++) dot += embedding[j] * vectors[off + j];
      // Skip the thumbnail itself when it is already in the dataset.
      if (row[0] === skipId || dot / norm > 0.995) continue;
      scored.push([dot / norm, i]);
    }
    scored.sort((a, b) => b[0] - a[0]);
    return scored.slice(0, k).map(([sim, i]) => ({ sim, id: meta.rows[i][0], niche: meta.rows[i][1], label: meta.rows[i][2], title: meta.rows[i][3], channel: meta.rows[i][4] }));
  }

  /* ---------- drawing ---------- */

  function drawHeat(canvas, img, cam, crop) {
    const W = canvas.width = 640;
    const H = canvas.height = Math.round(640 * img.naturalHeight / img.naturalWidth);
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, W, H);
    const cx = crop.x * W, cy = crop.y * H, cw = crop.w * W, ch = crop.h * H;

    const max = Math.max.apply(null, cam) || 1;
    const small = document.createElement('canvas');
    small.width = small.height = 7;
    const sctx = small.getContext('2d');
    const im = sctx.createImageData(7, 7);
    for (let i = 0; i < 49; i++) {
      const v = cam[i] / max;
      im.data[i * 4] = 255;
      im.data[i * 4 + 1] = Math.round(225 - 150 * v);
      im.data[i * 4 + 2] = Math.round(20 + 10 * v);
      im.data[i * 4 + 3] = Math.round(215 * Math.pow(v, 1.4));
    }
    sctx.putImageData(im, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    // Each of the 7 cells covers 1/7 of the crop; drawing cell centres to cell centres.
    ctx.save();
    ctx.beginPath(); ctx.rect(cx, cy, cw, ch); ctx.clip();
    ctx.drawImage(small, cx, cy, cw, ch);
    ctx.restore();

    // Everything outside the crop never reached the model.
    ctx.fillStyle = 'rgba(15, 14, 12, 0.62)';
    ctx.fillRect(0, 0, cx, H); ctx.fillRect(cx + cw, 0, W - cx - cw, H);
    ctx.fillRect(cx, 0, cw, cy); ctx.fillRect(cx, cy + ch, cw, H - cy - ch);
    ctx.strokeStyle = 'rgba(244, 239, 228, 0.75)';
    ctx.setLineDash([6, 5]); ctx.lineWidth = 1.5;
    ctx.strokeRect(cx + .75, cy + .75, cw - 1.5, ch - 1.5);
  }

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }

  function renderSlots() {
    const box = $('slots');
    box.textContent = '';
    for (let i = 0; i < MAX; i++) {
      const slot = el('div', 'slot');
      const it = items[i];
      if (it) {
        slot.classList.add('filled');
        const img = el('img'); img.src = it.url; img.alt = 'Thumbnail ' + String.fromCharCode(65 + i);
        const x = el('button', 'x', '×'); x.type = 'button'; x.setAttribute('aria-label', 'Remove thumbnail ' + String.fromCharCode(65 + i));
        x.addEventListener('click', () => { items.splice(i, 1); renderSlots(); });
        slot.append(img, el('span', 'letter', String.fromCharCode(65 + i)), x);
      } else {
        slot.textContent = i < 2 ? 'Option ' + String.fromCharCode(65 + i) : 'Optional';
      }
      box.append(slot);
    }
    $('run').disabled = items.length < 2;
    $('clear').hidden = items.length === 0;
  }

  function loadImage(url, cross) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      if (cross) img.crossOrigin = 'anonymous';
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('Could not load image'));
      img.src = url;
    });
  }

  // YouTube serves a full-size thumbnail for most videos and a small one for all.
  async function loadYouTube(id) {
    try {
      const img = await loadImage('https://i.ytimg.com/vi/' + id + '/maxresdefault.jpg', true);
      if (img.naturalWidth > 320) return img;
    } catch (e) { /* use the small one */ }
    const small = await loadImage('https://i.ytimg.com/vi/' + id + '/mqdefault.jpg', true);
    if (small.naturalWidth < 200) throw new Error('Thumbnail no longer available');
    return small;
  }

  async function addFiles(fileList) {
    const files = Array.from(fileList);   // the input's live list empties when its value is reset
    for (const file of files) {
      if (items.length >= MAX) break;
      if (!file.type.startsWith('image/')) continue;
      const url = URL.createObjectURL(file);
      try { items.push({ name: file.name, url, img: await loadImage(url) }); }
      catch (e) { setStatus('Could not read ' + file.name + '.'); }
    }
    renderSlots();
  }

  async function run() {
    $('run').disabled = true;
    try {
      const niche = $('niche').value;
      const [lib] = await Promise.all([loadLibrary().catch(() => null), loadModel()]);
      const rows = [];
      for (let i = 0; i < items.length; i++) {
        setStatus('Reading thumbnail ' + (i + 1) + ' of ' + items.length + '…');
        await new Promise((r) => setTimeout(r, 20));
        const res = await analyse(items[i].img);
        rows.push(Object.assign({ item: items[i], letter: String.fromCharCode(65 + i) }, res,
          { kin: lib ? neighbours(lib, res.embedding, niche, items[i].id, 20) : [] }));
      }
      rows.sort((a, b) => b.probs[2] - a.probs[2]);
      renderResults(rows);
      const gap = rows[0].probs[2] - rows[1].probs[2];
      setStatus(gap < 0.05 ? 'Too close to call between the top two.' : 'Done. Option ' + rows[0].letter + ' ranks first.');
    } catch (err) {
      setStatus('Something went wrong: ' + err.message);
    }
    $('run').disabled = items.length < 2;
  }

  function renderResults(rows) {
    const list = $('cards');
    list.textContent = '';
    rows.forEach((r, i) => {
      const card = el('li', 'card' + (i === 0 ? ' win' : ''));
      const shot = el('div', 'shot');
      const img = el('img'); img.src = r.item.url; img.alt = 'Thumbnail ' + r.letter;
      const canvas = el('canvas');
      drawHeat(canvas, r.item.img, r.cam, r.crop);
      shot.append(el('span', 'rank', (i === 0 ? 'Top pick · ' : '#' + (i + 1) + ' · ') + 'Option ' + r.letter), img, canvas);

      const read = el('div', 'read');
      const scoreRow = el('div', 'score-row');
      const score = el('div', 'score', pct(r.probs[2]));
      score.append(el('small', null, 'outperform score'));
      scoreRow.append(score);
      read.append(scoreRow, el('div', 'name', r.item.name));

      const dist = el('div', 'dist');
      [2, 1, 0].forEach((c) => {
        const line = el('div');
        const track = el('i'); const fill = el('b', LABELS[c]); fill.style.width = (r.probs[c] * 100) + '%';
        track.append(fill);
        line.append(el('span', null, LABELS[c]), track, el('span', null, pct(r.probs[c])));
        dist.append(line);
      });
      read.append(dist);

      if (r.kin.length) {
        const kin = el('div', 'kin');
        kin.append(el('h4', null, 'Closest thumbnails in the dataset'));
        const row = el('div', 'kin-row');
        r.kin.slice(0, 4).forEach((k) => {
          const a = el('a'); a.href = 'https://www.youtube.com/watch?v=' + k.id; a.target = '_blank'; a.rel = 'noopener';
          a.title = k.title + ' · ' + k.channel + ' · ' + WORDS[k.label];
          const t = el('img'); t.loading = 'lazy'; t.alt = k.title; t.src = 'https://i.ytimg.com/vi/' + k.id + '/mqdefault.jpg';
          a.append(t, el('span', 'chip ' + k.label, k.label));
          row.append(a);
        });
        const counts = { High: 0, Medium: 0, Low: 0 };
        r.kin.forEach((k) => { counts[k.label]++; });
        kin.append(row, el('p', 'kin-sum', 'Of the ' + r.kin.length + ' closest: ' + counts.High + ' outperformed, ' + counts.Medium + ' average, ' + counts.Low + ' underperformed.'));
        read.append(kin);
      }
      card.append(shot, read);
      list.append(card);
    });
    $('results').hidden = false;
    $('results').classList.toggle('no-heat', !$('heat').checked);
    $('results').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  /* ---------- real pairs from the held-out set ---------- */

  async function drawPair() {
    const lib = await loadLibrary();
    const rows = lib.meta.rows;
    const niche = lib.meta.niches[Math.floor(Math.random() * lib.meta.niches.length)];
    const pool = (label) => rows.filter((r) => r[5] === 1 && r[1] === niche && r[2] === label);
    const pickFrom = (list) => list[Math.floor(Math.random() * list.length)];
    for (let tries = 0; tries < 8; tries++) {
      const hi = pickFrom(pool('High')), lo = pickFrom(pool('Low'));
      if (hi[4] === lo[4]) continue;   // different channels make a fairer pair
      try {
        const [a, b] = await Promise.all([loadYouTube(hi[0]), loadYouTube(lo[0])]);
        const pair = [{ row: hi, img: a }, { row: lo, img: b }];
        if (Math.random() < 0.5) pair.reverse();
        return { niche, pair };
      } catch (e) { /* thumbnail gone, try another */ }
    }
    throw new Error('Could not load a pair from YouTube');
  }

  async function loadExample() {
    $('example').disabled = true;
    setStatus('Fetching two real thumbnails…');
    try {
      const { niche, pair } = await drawPair();
      items.length = 0;
      pair.forEach((p) => items.push({ name: p.row[3], url: p.img.src, img: p.img, id: p.row[0] }));
      $('niche').value = niche;
      renderSlots();
      setStatus('Loaded a ' + niche + ' pair. One outperformed, one underperformed.');
    } catch (err) { setStatus(err.message + '.'); }
    $('example').disabled = false;
  }

  const duel = { pair: null, you: 0, model: 0, rounds: 0, busy: false };

  async function newDuel() {
    $('next').hidden = true;
    $('verdict').textContent = 'Loading a pair…';
    document.querySelectorAll('.duel-card').forEach((b, i) => {
      b.disabled = true; b.classList.remove('won', 'lost'); $('duel-tag-' + i).textContent = '';
    });
    try {
      const { niche, pair } = await drawPair();
      duel.pair = pair;
      pair.forEach((p, i) => { $('duel-img-' + i).src = p.img.src; $('duel-img-' + i).alt = p.row[3]; });
      document.querySelectorAll('.duel-card').forEach((b) => { b.disabled = false; });
      $('verdict').textContent = niche.charAt(0).toUpperCase() + niche.slice(1) + '. Which one outperformed?';
    } catch (err) {
      $('verdict').textContent = 'Could not reach YouTube for thumbnails. Try again in a moment.';
      $('next').hidden = false;
    }
  }

  async function guess(side) {
    if (duel.busy || !duel.pair) return;
    duel.busy = true;
    document.querySelectorAll('.duel-card').forEach((b) => { b.disabled = true; });
    $('verdict').textContent = 'Asking the model…';
    try {
      const scores = [];
      for (const p of duel.pair) scores.push((await analyse(p.img)).probs[2]);
      const truth = duel.pair[0].row[2] === 'High' ? 0 : 1;
      const modelPick = scores[0] >= scores[1] ? 0 : 1;
      duel.rounds++; duel.you += side === truth ? 1 : 0; duel.model += modelPick === truth ? 1 : 0;
      [0, 1].forEach((i) => {
        const tag = $('duel-tag-' + i);
        if (i === truth) tag.append(el('span', 't-truth', 'Outperformed'));
        if (i === side) tag.append(el('span', 't-you', 'You'));
        if (i === modelPick) tag.append(el('span', 't-model', 'Model ' + pct(scores[i])));
        document.querySelector('.duel-card[data-side="' + i + '"]').classList.add(i === truth ? 'won' : 'lost');
      });
      const youOk = side === truth, modelOk = modelPick === truth;
      $('verdict').textContent = youOk && modelOk ? 'Both right.' : youOk ? 'You got it. The model missed.' : modelOk ? 'The model got it. You missed.' : 'Both wrong.';
      $('tally-you').textContent = duel.you + '/' + duel.rounds;
      $('tally-model').textContent = duel.model + '/' + duel.rounds;
    } catch (err) {
      $('verdict').textContent = 'The model could not run: ' + err.message;
    }
    $('next').hidden = false;
    duel.busy = false;
  }

  /* ---------- accuracy section ---------- */

  function renderTrust(m) {
    const shipped = m.shipped_checkpoint_original_test_split;
    const video = m.retrained_video_split && m.retrained_video_split.pooled;
    const channel = m.retrained_channel_split && m.retrained_channel_split.pooled;
    const bars = [];
    if (shipped) bars.push({ label: 'Original test set', sub: shipped.n + ' videos held out at random. Their channels are also in the training set.', v: shipped.accuracy });
    if (video) bars.push({ label: 'Retrained, random split', sub: 'Same recipe, 5 folds split by video.', v: video.accuracy });
    if (channel) bars.push({ label: 'Retrained, unseen channels', sub: 'Same recipe, 5 folds where no channel appears on both sides.', v: channel.accuracy, key: true });
    bars.push({ label: 'Guessing', sub: 'Three equal classes.', v: 1 / 3, base: true });

    const chart = $('chart');
    chart.textContent = '';
    bars.forEach((b) => {
      const bar = el('div', 'bar' + (b.key ? ' key' : '') + (b.base ? ' base' : ''));
      const top = el('div', 'bar-top');
      top.append(el('span', null, b.label), el('b', null, pct(b.v)));
      const track = el('div', 'bar-track'); const fill = el('div', 'bar-fill'); fill.dataset.w = (b.v * 100) + '%';
      track.append(fill);
      bar.append(top, track, el('div', 'bar-sub', b.sub));
      chart.append(bar);
    });
    chart.append(el('div', 'chart-key', 'Three-class accuracy. Dashed line marks guessing.'));
    chart.setAttribute('aria-label', bars.map((b) => b.label + ' ' + pct(b.v)).join(', '));
    const grow = () => chart.querySelectorAll('.bar-fill').forEach((f) => { f.style.width = f.dataset.w; });
    if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver((e) => { if (e[0].isIntersecting) { grow(); io.disconnect(); } }, { threshold: 0.25 });
      io.observe(chart);
    } else grow();

    const points = $('trust-points');
    points.textContent = '';
    const add = (t) => points.append(el('li', null, t));
    if (shipped && channel) {
      add('When the test videos come from channels the model trained on, it is right ' + pct(shipped.accuracy) + ' of the time. When they come from channels it has never seen, ' + pct(channel.accuracy) + ', which is about what guessing gets.');
      add('Given one high performer and one low performer, it picks correctly ' + pct(shipped.high_beats_low) + ' of the time on familiar channels and ' + pct(channel.high_beats_low) + ' on unseen ones. A coin flip gets 50%.');
      add('So the model mostly recognises channels. ' + pct(m.same_label_share_within_channel) + ' of videos carry their channel\'s most common label, and a channel\'s thumbnails look alike.');
      add('The original project reported only the first number. The unseen-channel test was added in this update, and it is the one that matters if you are not one of the ' + m.n_channels + ' channels in the data.');
    }
  }

  /* ---------- wiring ---------- */

  function init() {
    renderSlots();
    $('pick').addEventListener('click', () => $('file').click());
    $('file').addEventListener('change', (e) => { addFiles(e.target.files); e.target.value = ''; });
    $('run').addEventListener('click', run);
    $('clear').addEventListener('click', () => { items.length = 0; renderSlots(); $('results').hidden = true; });
    $('example').addEventListener('click', loadExample);
    $('heat').addEventListener('change', (e) => $('results').classList.toggle('no-heat', !e.target.checked));
    $('next').addEventListener('click', newDuel);
    document.querySelectorAll('.duel-card').forEach((b) => b.addEventListener('click', () => guess(Number(b.dataset.side))));

    const bench = $('compare');
    ['dragenter', 'dragover'].forEach((t) => bench.addEventListener(t, (e) => { e.preventDefault(); bench.classList.add('over'); }));
    ['dragleave', 'drop'].forEach((t) => bench.addEventListener(t, (e) => { e.preventDefault(); bench.classList.remove('over'); }));
    bench.addEventListener('drop', (e) => addFiles(e.dataTransfer.files));
    document.addEventListener('paste', (e) => {
      const files = Array.from(e.clipboardData ? e.clipboardData.files : []);
      if (files.length) addFiles(files);
    });

    fetch('data/metrics.json').then((r) => r.json()).then(renderTrust).catch(() => {
      $('chart').textContent = 'Evaluation results could not be loaded.';
    });

    // Start the spot check when it scrolls into view, so the page stays light until then.
    const spot = $('spot');
    if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver((e) => { if (e[0].isIntersecting) { newDuel(); io.disconnect(); } }, { rootMargin: '200px' });
      io.observe(spot);
    } else newDuel();
  }

  window.ClickLens = { analyse, loadImage, loadYouTube };
  document.addEventListener('DOMContentLoaded', init);
})();
