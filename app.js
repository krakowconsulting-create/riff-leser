import { BasicPitch } from './bp/inference.js';
import { outputToNotesPoly, addPitchBendsToNoteEvents, noteFramesToTime } from './bp/toMidi.js';
import * as M from './music.js';

{
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const SR = 22050;
window.__riff = null;

// ---------- Zustand ----------
const S = {
  notes: [], clusters: [], chords: [], tab: null, duration: 0,
  tuning: 'standard', title: '', file: null, audioUrl: null, decoded: null, savedId: null,
};

// ---------- Einstellungen ----------
const tunSel = $('tuning');
tunSel.innerHTML = Object.entries(M.TUNINGS).map(([k, v]) => `<option value="${k}">${esc(v.name)}</option>`).join('');

function setStatus(on, text, p) {
  $('status').classList.toggle('on', on);
  $('status').classList.toggle('busy', on && p != null && p > 0 && p < 1);
  if (text != null) $('msg').textContent = text;
  if (p != null) $('prog').style.width = Math.round(p * 100) + '%';
}

// ---------- Modell ----------
async function loadModel() {
  const base = new URL('./model/', import.meta.url).href;
  const [m, w] = await Promise.all([fetch(base + 'model.json').then(r => r.json()), fetch(base + 'weights.json').then(r => r.json())]);
  const bin = atob(w.b64), bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return tf.loadGraphModel(tf.io.fromMemory({
    modelTopology: m.modelTopology, format: m.format, generatedBy: m.generatedBy, convertedBy: m.convertedBy,
    signature: m.signature, weightSpecs: m.weightsManifest[0].weights, weightData: bytes.buffer,
  }));
}
let bp = null, backendInfo = '';
const isIOS = /iP(hone|ad|od)/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
// iPhones rechnen in WebGL oft nur mit halber Genauigkeit; dann liefert das Modell keine Töne. Dort WASM nehmen.
async function pickBackend(force) {
  await tf.ready();
  let f32 = false;
  try { f32 = tf.getBackend() === 'webgl' && tf.env().getBool('WEBGL_RENDER_FLOAT32_CAPABLE'); } catch {}
  const want = force || (/backend=webgl/.test(location.search) && f32 && !isIOS ? 'webgl' : 'wasm');
  if (want === 'wasm' && tf.wasm) {
    tf.wasm.setWasmPaths(new URL('./lib/tfwasm/', import.meta.url).href);
    try { if (!(await tf.setBackend('wasm'))) throw 0; } catch { await tf.setBackend('cpu'); }
  } else if (want !== tf.getBackend()) await tf.setBackend(want);
  await tf.ready();
  backendInfo = tf.getBackend();
}
function model() {
  if (!globalThis.tf) throw new Error('TensorFlow konnte nicht geladen werden.');
  if (!bp) bp = new BasicPitch(loadModel());
  return bp;
}

// ---------- Audio laden und umrechnen ----------
async function decode(arrayBuf) {
  const C = window.AudioContext || window.webkitAudioContext;
  const ctx = new C();
  try { return await ctx.decodeAudioData(arrayBuf); } finally { ctx.close?.(); }
}

async function resample(buf, from, to, focus) {
  const start = Math.max(0, Math.min(from, buf.duration));
  const end = Math.max(start + 0.5, Math.min(to || buf.duration, buf.duration));
  const len = Math.ceil((end - start) * SR);
  const off = new OfflineAudioContext(1, len, SR);
  const src = off.createBufferSource();
  src.buffer = buf;
  let node = src;
  if (focus) {
    const hp = off.createBiquadFilter(); hp.type = 'highpass'; hp.frequency.value = 70;
    const lp = off.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 5000;
    node.connect(hp); hp.connect(lp); node = lp;
  }
  node.connect(off.destination);
  src.start(0, start, end - start);
  const r = await off.startRendering();
  return { samples: r.getChannelData(0), offset: start };
}


// ---------- Gitarre aus dem Mix isolieren (HT-Demucs 6 Stems, onnxruntime-web) ----------
// Nur in der eigenständigen Web-App verfügbar (im Claude-Artifact blockiert die Seite externe Downloads).
const canIsolate = !window.claude;
const DEMUCS_URL = 'https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/htdemucs_6s_fp16weights.onnx';
const DM_SR = 44100, DM_N = 343980, DM_OVER = Math.floor(DM_N / 4), DM_STRIDE = DM_N - DM_OVER, GUITAR_ROW = 4;
let ortSession = null;
function loadScript(src) {
  return new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error('Konnte ' + src + ' nicht laden')); document.head.appendChild(s); });
}
async function demucs() {
  if (ortSession) return ortSession;
  if (!window.ort) await loadScript('lib/ort/ort.wasm.min.js');
  ort.env.wasm.wasmPaths = new URL('./lib/ort/', location.href).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(navigator.hardwareConcurrency || 2, 4) : 1;
  // Modell laden, mit Fortschritt; der Service Worker hebt es danach offline auf
  const resp = await fetch(DEMUCS_URL);
  if (!resp.ok) throw new Error('Gitarren-Modell nicht erreichbar (' + resp.status + ')');
  const total = +resp.headers.get('content-length') || 136e6;
  const reader = resp.body.getReader(), parts = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read(); if (done) break;
    parts.push(value); got += value.length;
    setStatus(true, `Gitarren-Modell wird geladen (nur beim ersten Mal) … ${Math.round(got / 1e6)} von ${Math.round(total / 1e6)} MB`, 0.02 + 0.2 * Math.min(1, got / total));
  }
  const bytes = new Uint8Array(got); let o = 0; for (const p of parts) { bytes.set(p, o); o += p.length; }
  parts.length = 0;
  setStatus(true, 'Gitarren-Modell wird gestartet …', 0.22);
  ortSession = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  return ortSession;
}
async function isolateGuitar(buf, from, to) {
  const sess = await demucs();
  const start = Math.max(0, Math.min(from, buf.duration));
  const end = Math.max(start + 0.5, Math.min(to || buf.duration, buf.duration));
  const len = Math.ceil((end - start) * DM_SR);
  const off = new OfflineAudioContext(2, len, DM_SR);
  const src = off.createBufferSource(); src.buffer = buf; src.connect(off.destination); src.start(0, start, end - start);
  const st = await off.startRendering();
  const mix = [st.getChannelData(0), st.getChannelData(st.numberOfChannels > 1 ? 1 : 0)];
  const out = new Float32Array(len), weight = new Float32Array(len);
  const win = new Float32Array(DM_N).fill(1);
  for (let i = 0; i < DM_OVER; i++) { const v = i / DM_OVER; win[i] = v; win[DM_N - 1 - i] = v; }
  const chunk = new Float32Array(2 * DM_N);
  const n = Math.max(1, Math.ceil(len / DM_STRIDE));
  const t0 = performance.now();
  for (let i = 0; i < n; i++) {
    const a = i * DM_STRIDE, b = Math.min(a + DM_N, len);
    if (a >= len) break;
    const left = i ? Math.round((performance.now() - t0) / i * (n - i) / 1000) : null;
    setStatus(true, `Gitarre wird herausgefiltert … Teil ${i + 1} von ${n}${left != null ? `, noch ca. ${M.fmtTime(left)}` : ''}`, 0.25 + 0.45 * i / n);
    await new Promise(r => setTimeout(r, 0));
    chunk.fill(0);
    for (let c = 0; c < 2; c++) chunk.subarray(c * DM_N, c * DM_N + (b - a)).set(mix[c].subarray(a, b));
    const res = await sess.run({ mix: new ort.Tensor('float32', chunk, [1, 2, DM_N]) });
    const stems = res.stems.data, base = GUITAR_ROW * 2 * DM_N;
    for (let s = 0; s < b - a; s++) {
      const w = (a === 0 && s < DM_OVER) ? 1 : (b === len && s > b - a - DM_OVER ? 1 : win[s]);
      out[a + s] += (stems[base + s] + stems[base + DM_N + s]) * 0.5 * w;
      weight[a + s] += w;
    }
    res.stems.dispose?.();
  }
  for (let s = 0; s < len; s++) out[s] /= Math.max(weight[s], 1e-8);
  const ab = new AudioBuffer({ length: len, numberOfChannels: 1, sampleRate: DM_SR });
  ab.copyToChannel(out, 0);
  S.guitarBlob = wavBlob(out, DM_SR); S.guitarOffset = start;
  return ab;
}
if (canIsolate) { $('isoWrap').hidden = false; $('guitarWrap').hidden = false; }

// Tonhöhenkurve (in 1/3-Halbtönen) -> Bending-Stärke (0, ½, 1, 1½) und Vibrato
function techFromBends(pb) {
  if (!pb || pb.length < 4) return { bend: 0, vib: 0 };
  const mx = Math.max(...pb.slice(Math.floor(pb.length * 0.15)));
  const semis = mx / 3;
  const bend = semis >= 0.4 ? Math.min(2, Math.round(semis * 2) / 2) : 0;
  const mean = pb.reduce((a, b) => a + b, 0) / pb.length;
  let cross = 0, amp = 0;
  for (let i = 1; i < pb.length; i++) { if ((pb[i] - mean) * (pb[i - 1] - mean) < 0) cross++; amp = Math.max(amp, Math.abs(pb[i] - mean)); }
  const vib = !bend && cross >= 4 && amp >= 0.8 && amp < 3 ? 1 : 0;
  return { bend, vib };
}

// ---------- Analyse ----------
async function analyze() {
  if (!S.decoded) return;
  stopPlayback();
  $('rerun').disabled = true; $('demo').disabled = true;
  setStatus(true, 'Modell wird geladen …', 0.02);
  try {
    const from = parseFloat($('from').value) || 0;
    const to = parseFloat($('to').value) || 0;
    let src = S.decoded, f0 = from, t0 = to, shift = 0;
    if (canIsolate && $('isolate').checked) {
      src = await isolateGuitar(S.decoded, from, to);
      shift = Math.max(0, Math.min(from, S.decoded.duration)); f0 = 0; t0 = 0;
    }
    const r0 = await resample(src, f0, t0, $('focus').checked);
    const samples = r0.samples, offset = r0.offset + shift;
    if (!backendInfo) { setStatus(true, 'Rechenkern wird vorbereitet …', 0.04); await pickBackend(); }
    const m = model();
    const frames = [], onsets = [], contours = [];
    const secs = samples.length / SR;
    await m.evaluateModel(samples, (f, o, c) => { frames.push(...f); onsets.push(...o); contours.push(...c); },
      p => setStatus(true, `Töne werden erkannt … ${Math.round(p * 100)} % von ${M.fmtTime(secs)}`, 0.05 + p * 0.9));
    const sens = +$('sens').value / 100;
    const onsetT = 0.65 - sens * 0.35, frameT = 0.38 - sens * 0.16;
    const raw = noteFramesToTime(addPitchBendsToNoteEvents(contours,
      outputToNotesPoly(frames, onsets, onsetT, frameT, 9, true, 1400, 75)));
    const notes = raw.map(n => ({
      t: +(n.startTimeSeconds + offset).toFixed(3), d: +n.durationSeconds.toFixed(3), p: n.pitchMidi,
      a: +n.amplitude.toFixed(2), ...techFromBends(n.pitchBends),
    })).filter(n => n.d > 0.05);
    S.savedId = null;
    loadResult({ notes, duration: S.decoded.duration, tuning: tunSel.value, title: S.title });
    if (!notes.length && backendInfo === 'webgl') {
      // Sicherheitsnetz: noch einmal mit WASM rechnen
      bp = null; await pickBackend('wasm');
      $('rerun').disabled = false; $('demo').disabled = false;
      return await analyze();
    }
    setStatus(true, notes.length ? `${notes.length} Töne erkannt.` : 'Keine Töne erkannt. Versuch einen anderen Abschnitt oder eine höhere Empfindlichkeit.', 1);
    if (notes.length) setTimeout(() => setStatus(false), 2500);
  } catch (e) {
    console.error(e);
    setStatus(true, 'Analyse fehlgeschlagen: ' + (e.message || e), 0);
  } finally {
    $('rerun').disabled = false; $('demo').disabled = false;
  }
}


// Sehr kurze Akkorde (unter 0,4 s) flackern nur: dem Nachbarn zuschlagen
function mergeShortChords(chs) {
  const out = [];
  for (const c of chs) {
    const last = out[out.length - 1];
    if (last && (c.end - c.t < 0.4 || last.name === c.name)) { last.end = c.end; continue; }
    if (!last && c.end - c.t < 0.4 && chs.length > 1) { c._short = true; }
    out.push({ ...c });
  }
  if (out.length > 1 && out[0]._short) { out[1].t = out[0].t; out.shift(); }
  return out;
}
// Griffmuster: aufeinanderfolgende Einzeltöne/Doppelgriffe in derselben Lage = ein fester Griff zum Runterspielen
function buildBlocks(cl) {
  const blocks = []; let cur = null;
  cl.forEach((c, i) => {
    const ns = c.notes.filter(n => n.s >= 0);
    c.block = -1;
    if (!ns.length || ns.length >= 3) { cur = null; return; }
    const pos = c.pos ?? 1;
    if (!cur || pos !== cur.pos || c.t - cur.end > 1.2) { cur = { pos, t: c.t, end: c.end, cells: new Map(), i0: i, i1: i }; blocks.push(cur); }
    ns.forEach(n => { const k = n.s + '-' + n.f; if (!cur.cells.has(k)) cur.cells.set(k, { s: n.s, f: n.f, fi: n.f === 0 ? 0 : n.fi || 1 }); });
    cur.end = Math.max(cur.end, c.end); cur.i1 = i; c.block = blocks.length - 1;
  });
  blocks.forEach(b => { b.cells = [...b.cells.values()]; });
  // Nachbar-Muster zusammenlegen, wenn alle Töne in eine Hand-Lage passen (4 Bünde) -> weniger Lagenwechsel
  const span = cells => { const f = cells.filter(c => c.f > 0).map(c => c.f); return f.length ? [Math.min(...f), Math.max(...f)] : null; };
  const merged = [];
  for (const b of blocks) {
    const a = merged[merged.length - 1];
    if (a && b.t - a.end < 1.5) {
      const u = a.cells.concat(b.cells.filter(x => !a.cells.some(y => y.s === x.s && y.f === x.f)));
      const sp = span(u);
      if (!sp || sp[1] - sp[0] <= 3) { a.cells = u; a.end = Math.max(a.end, b.end); a.i1 = b.i1; continue; }
    }
    merged.push(b);
  }
  merged.forEach((b, bi) => {
    const sp = span(b.cells); b.pos = sp ? Math.max(1, sp[1] - sp[0] <= 3 ? sp[0] : b.pos) : 1;
    // Finger passend zur Lage: Zeigefinger = erster Bund des Musters
    b.cells.forEach(c => { c.fi = c.f === 0 ? 0 : Math.max(1, Math.min(4, c.f - b.pos + 1)); });
    for (let i = b.i0; i <= b.i1; i++) { const c = cl[i]; if (c.block >= 0 || c.notes.some(n => n.s >= 0 && c.notes.filter(m => m.s >= 0).length < 3)) { c.block = bi; c.notes.forEach(n => { if (n.s >= 0 && n.f > 0) { const cc = b.cells.find(x => x.s === n.s && x.f === n.f); if (cc) n.fi = cc.fi; } }); } }
  });
  return merged;
}
function blockDiagram(b) {
  const W = 110, H = 130, x0 = 18, y0 = 26, dx = 15, dy = 20;
  const fr = b.cells.filter(c => c.f > 0).map(c => c.f);
  const maxF = fr.length ? Math.max(...fr) : 0, minF = fr.length ? Math.min(...fr) : 1;
  const base = maxF <= 4 ? 1 : Math.min(minF, b.pos || minF), rows = Math.max(4, maxF - base + 1);
  const ink = 'currentColor', dyy = dy * 4 / rows;
  let s = `<svg viewBox="0 0 ${W} ${H}" aria-hidden="true">`;
  s += base === 1 ? `<rect x="${x0}" y="${y0 - 4}" width="${dx * 5}" height="4" fill="${ink}"/>` : `<text x="${x0 - 6}" y="${y0 + dyy * 0.7}" font-size="12" text-anchor="end" fill="${ink}">${base}</text>`;
  for (let i = 0; i <= rows; i++) s += `<line x1="${x0}" x2="${x0 + dx * 5}" y1="${y0 + i * dyy}" y2="${y0 + i * dyy}" stroke="${ink}" opacity=".5"/>`;
  for (let i = 0; i < 6; i++) s += `<line x1="${x0 + i * dx}" x2="${x0 + i * dx}" y1="${y0}" y2="${y0 + 4 * dy}" stroke="${ink}" opacity=".7"/>`;
  for (const c of b.cells) {
    const x = x0 + c.s * dx;
    if (c.f === 0) s += `<circle class="bc" data-k="${c.s}-0" cx="${x}" cy="${y0 - 13}" r="5" fill="none" stroke="${ink}" stroke-width="1.5"/>`;
    else { const y = y0 + (c.f - base + 0.5) * dyy; s += `<g class="bc" data-k="${c.s}-${c.f}"><circle cx="${x}" cy="${y}" r="7" fill="#e0452b" opacity=".55"/><text x="${x}" y="${y + 4}" font-size="10" font-weight="700" text-anchor="middle" fill="#fff">${c.fi}</text></g>`; }
  }
  return s + '</svg>';
}
function blockHi(boxId, c) {
  const box = $(boxId); if (!box) return;
  const want = new Set(c ? c.notes.filter(n => n.s >= 0).map(n => n.s + '-' + n.f) : []);
  box.querySelectorAll('.bc').forEach(el => el.classList.toggle('hi', want.has(el.dataset.k)));
}
function drawBlock(b, c) {
  const g = $('fbBlock'); if (!g) return;
  if (!b) { g.innerHTML = ''; g.dataset.k = ''; return; }
  const k = b.t + '|' + b.pos;
  if (g.dataset.k !== k) {
    g.dataset.k = k;
    g.innerHTML = b.cells.filter(x => x.f > 0).map(x => `<g class="bcell" data-k="${x.s}-${x.f}"><circle cx="${dotX(x.f)}" cy="${sy(x.s)}" r="12" fill="rgba(239,228,208,.16)" stroke="${SCOL[x.s]}" stroke-width="2.5"/><text x="${dotX(x.f)}" y="${sy(x.s) + 5}" font-size="13" font-weight="700" text-anchor="middle" fill="#efe4d0" font-family="Barlow">${x.fi}</text></g>`).join('');
    g.classList.remove('in'); void g.getBBox(); g.classList.add('in');
    fbShow(Math.max(0, (b.pos || 1) - 1), (b.pos || 1) + 4);
  }
}
// Griffbrett nur verschieben, wenn die nötigen Bünde nicht mehr zu sehen sind
function fbShow(f0, f1) {
  const wrap = document.querySelector('.fbwrap'); if (!wrap || wrap.scrollWidth <= wrap.clientWidth + 4) return;
  const k = wrap.scrollWidth / FB.W, a = (f0 <= 0 ? 0 : fx(f0 - 1)) * k, b = fx(Math.min(FB.frets, f1)) * k;
  const l = wrap.scrollLeft, r = l + wrap.clientWidth;
  if (a >= l + 8 && b <= r - 8) return;
  const target = Math.max(0, Math.min(wrap.scrollWidth - wrap.clientWidth, a - (wrap.clientWidth - (b - a)) * 0.35));
  wrap.scrollTo({ left: target, behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
}
function partAt(t) { return (S.parts || []).find(p => t >= p.t - 0.05 && t < p.end + 0.05) || null; }
function loadResult({ notes, duration, tuning, title }) {
  window.__riff = S;
  notes.sort((a, b) => a.t - b.t);
  S.notes = notes; S.duration = duration; S.tuning = tuning in M.TUNINGS ? tuning : 'standard'; S.title = title || '';
  tunSel.value = S.tuning;
  const open = M.TUNINGS[S.tuning].open;
  S.clusters = M.annotateTechniques(M.assignFingers(M.assignTab(M.clusterNotes(notes), open)));
  S.clusters.forEach(c => c.notes.forEach(n => { n.bend = n.bend || 0; }));
  S.chords = M.detectChords(notes, duration);
  S.chords = mergeShortChords(S.chords);
  S.chords.forEach(ch => { ch.strings = M.stringsIn(S.clusters, ch.t, ch.end); });
  S.blocks = buildBlocks(S.clusters);
  markPlucks(S.clusters);
  S.clusters.forEach(c => { c.strum = c.pluck ? null : M.strumInfo(c); c.notes.forEach(n => { if (n.f === 0) n.bend = 0; }); });
  $('nowTitle').textContent = S.title;
  $('seek').max = duration; $('seek').value = 0;
  if (typeof L !== 'undefined') { if (L.on) stopLearn(); if (L.trainer) stopTrainer(); } if (typeof P !== 'undefined' && (P.on || !$('ppanel').hidden)) stopPlay();
  $('lStart').disabled = $('tStart').disabled = $('pStart').disabled = !notes.length;
  $('gStart').disabled = !S.chords.length && !notes.length;
  $('play').disabled = !notes.length; $('copy').disabled = !notes.length; $('save').disabled = !notes.length;
  if (!$('rname').value && S.title) $('rname').value = S.title;
  drawFretboard(); renderChords(); renderTab(); renderParts(); offerMark();
  if (typeof setTab === 'function' && document.body.dataset.tab !== 'song') setTab('song');
  curCluster = -2; curChord = -2;
  update(true); hwDirty = true;
}

// ---------- Griffbrett ----------
const FB = { W: 1000, H: 190, nut: 92, frets: 15, top: 22, bot: 168 };
const fx = f => {
  const L = FB.W - FB.nut - 14, k = 1 - 2 ** (-FB.frets / 12);
  return FB.nut + L * (1 - 2 ** (-f / 12)) / k;
};
const sy = s => FB.bot - (s * (FB.bot - FB.top)) / 5; // Saite 0 (tief) unten, hohe e oben
function drawFretboard() {
  const open = M.TUNINGS[S.tuning].open, labs = M.stringLabels(open);
  const maxF = Math.max(15, ...S.notes.map(n => n.f || 0));
  FB.frets = Math.min(22, maxF);
  let s = `<defs><marker id="arr" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="#ffd36b"/></marker><marker id="arrw" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="3.5" markerHeight="3.5" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="#fff"/></marker></defs><rect x="0" y="0" width="${FB.W}" height="${FB.H}" fill="#3a2519"/>`;
  s += `<rect x="${FB.nut}" y="${FB.top - 10}" width="${FB.W - FB.nut}" height="${FB.bot - FB.top + 20}" fill="#24160f"/>`;
  for (const f of [3, 5, 7, 9, 15, 17, 19, 21]) if (f <= FB.frets) s += `<circle cx="${(fx(f) + fx(f - 1)) / 2}" cy="${(FB.top + FB.bot) / 2}" r="7" fill="#d9ccb5" opacity=".55"/>`;
  if (FB.frets >= 12) for (const y of [0.3, 0.7]) s += `<circle cx="${(fx(12) + fx(11)) / 2}" cy="${FB.top + (FB.bot - FB.top) * y}" r="7" fill="#d9ccb5" opacity=".55"/>`;
  s += `<rect x="${FB.nut - 6}" y="${FB.top - 10}" width="7" height="${FB.bot - FB.top + 20}" fill="#efe4d0"/>`;
  for (let f = 1; f <= FB.frets; f++) {
    s += `<line x1="${fx(f)}" x2="${fx(f)}" y1="${FB.top - 10}" y2="${FB.bot + 10}" stroke="#b9b2a6" stroke-width="3"/>`;
    s += `<text x="${(fx(f) + fx(f - 1)) / 2}" y="${FB.H - 3}" fill="#a89580" font-size="12" text-anchor="middle" font-family="Barlow">${f}</text>`;
  }
  for (let i = 0; i < 6; i++) {
    s += `<path class="str" id="str${i}" d="M${FB.nut - 2} ${sy(i)} H${FB.W}" fill="none" stroke="#d8c39a" stroke-width="${3.2 - i * 0.45}"/>`;
    s += `<text x="11" y="${sy(i) + 5}" fill="#efe4d0" font-size="14" font-weight="600" text-anchor="middle" font-family="Barlow">${esc(labs[i])}</text>`;
  }
  s += `<g id="fbBlock" class="fbblock"></g><g id="fbGrip" class="grip"></g><g id="fbNext"></g><g id="fbDots"></g><g id="fbTech"></g><g id="fbStrum"></g>`;
  $('fb').innerHTML = s;
}
const SCOL = ['#c58bff', '#6fb1ff', '#5fd3b0', '#ffd36b', '#ffa24c', '#ff6a4a'];
const dotX = f => (f === 0 ? FB.nut - 20 : (fx(f) + fx(f - 1)) / 2);
function drawDots(c, next) {
  const sc = typeof L !== 'undefined' && L.on && L.cur ? L.cur : c;
  if (typeof L !== 'undefined' && L.on && L.mode !== 'notes') c = next = null;
  const dots = c ? c.notes.filter(n => n.s >= 0).map(n => {
    const col = SCOL[n.s], x = dotX(n.f), y = sy(n.s);
    return `<g class="dw" data-s="${n.s}"><circle class="ring" cx="${x}" cy="${y}" r="13" stroke="${col}"/>` +
      `<g class="dot" style="color:${col}"><circle cx="${x}" cy="${y}" r="14" fill="${col}" stroke="#fff" stroke-width="2"/>` +
      `<text x="${x}" y="${y + 5}" fill="#1a0f0a" font-size="13" font-weight="700" text-anchor="middle" font-family="Barlow">${esc(M.noteName(n.p))}</text></g></g>`;
  }).join('') : '';
  drawTechMarks(c);
  drawStrum(sc);
  const nx = next ? next.notes.filter(n => n.s >= 0).map(n =>
    `<circle cx="${dotX(n.f)}" cy="${sy(n.s)}" r="12" fill="none" stroke="#efe4d0" stroke-width="2" stroke-dasharray="4 3" opacity=".7"/>`).join('') : '';
  $('fbDots').innerHTML = dots; if (!S.chords.length) $('fbNext').innerHTML = nx;
}

// ---------- Akkorde ----------
function diagram(shape) {
  const W = 110, H = 130, x0 = 18, y0 = 26, dx = 15, dy = 20;
  const fr = shape.frets, fretted = fr.filter(f => f > 0);
  const maxF = fretted.length ? Math.max(...fretted) : 0;
  const minF = fretted.length ? Math.min(...fretted) : 1;
  const base = maxF <= 4 ? 1 : minF;
  let s = `<svg viewBox="0 0 ${W} ${H}" aria-hidden="true">`;
  const ink = 'currentColor';
  s += base === 1 ? `<rect x="${x0}" y="${y0 - 4}" width="${dx * 5}" height="4" fill="${ink}"/>`
    : `<text x="${x0 - 6}" y="${y0 + dy * 0.7}" font-size="12" text-anchor="end" fill="${ink}">${base}</text>`;
  for (let i = 0; i <= 4; i++) s += `<line x1="${x0}" x2="${x0 + dx * 5}" y1="${y0 + i * dy}" y2="${y0 + i * dy}" stroke="${ink}" opacity=".5"/>`;
  for (let i = 0; i < 6; i++) s += `<line x1="${x0 + i * dx}" x2="${x0 + i * dx}" y1="${y0}" y2="${y0 + 4 * dy}" stroke="${ink}" opacity=".7"/>`;
  // Barré
  const barre = shape.fingers.filter(f => f === 1).length > 1;
  if (barre) {
    const ss = fr.map((f, i) => (shape.fingers[i] === 1 ? i : -1)).filter(i => i >= 0);
    const f = fr[ss[0]];
    s += `<rect x="${x0 + ss[0] * dx - 6}" y="${y0 + (f - base + 0.5) * dy - 6}" width="${(ss[ss.length - 1] - ss[0]) * dx + 12}" height="12" rx="6" fill="#e0452b"/>`;
  }
  fr.forEach((f, i) => {
    const x = x0 + i * dx;
    if (f < 0) { if (!shape.riff) s += `<text x="${x}" y="${y0 - 9}" font-size="12" text-anchor="middle" fill="${ink}">×</text>`; }
    else if (f === 0) s += `<circle cx="${x}" cy="${y0 - 13}" r="4" fill="none" stroke="${ink}"/>`;
    else {
      const y = y0 + (f - base + 0.5) * dy;
      s += `<circle cx="${x}" cy="${y}" r="7" fill="#e0452b"/>`;
      if (shape.fingers[i]) s += `<text x="${x}" y="${y + 4}" font-size="10" font-weight="700" text-anchor="middle" fill="#fff">${shape.fingers[i]}</text>`;
    }
  });
  return s + '</svg>';
}

function renderChords() {
  const open = M.TUNINGS[S.tuning].open;
  if (!S.chords.length) {
    $('chips').innerHTML = '<div class="empty">Keine klaren Akkorde erkannt. Das ist bei Riffs und Solos aus Einzeltönen normal.</div>';
    $('shapes').innerHTML = ''; return;
  }
  $('chips').innerHTML = S.chords.map((c, i) =>
    `<button class="chip" data-i="${i}" data-t="${c.t}"><b>${esc(c.name)}</b><small>${M.fmtTime(c.t)}</small></button>`).join('');
  const seen = [...new Map(S.chords.map(c => [c.name, c])).values()];
  $('shapes').innerHTML = seen.map(c => {
    const sh = M.chordShape(c.name, c.root, c.type, open);
    return `<div class="shape" data-name="${esc(c.name)}"><h3>${esc(c.name)}</h3>${sh ? diagram(sh) : '<p class="muted">kein Griff</p>'}</div>`;
  }).join('');
}

// ---------- Tabulatur ----------
let charW = 9;
function measure() {
  const span = document.createElement('span');
  span.textContent = '-'.repeat(50);
  span.style.visibility = 'hidden';
  $('tab').appendChild(span);
  charW = span.getBoundingClientRect().width / 50 || 9;
  span.remove();
}
function renderTab() {
  const pre = $('tab');
  if (!S.clusters.length) { pre.textContent = 'Keine Töne erkannt.'; S.tab = null; return; }
  measure();
  const width = Math.max(40, Math.floor((pre.clientWidth - 30) / charW));
  const open = M.TUNINGS[S.tuning].open;
  S.tab = M.buildTab(S.clusters, open, width);
  const { lines, labs, lw } = S.tab;
  pre.innerHTML = lines.map(l => {
    const rows = [`<span class="tl">${' '.repeat(lw + 1)}${M.fmtTime(l.t)}</span>`];
    for (let s = 5; s >= 0; s--) {
      let r = esc(labs[s].padEnd(lw)) + '|';
      for (const c of l.cols) {
        if (c.bar) r += '|';
        r += '-'.repeat(c.gap);
        const cell = c.cells[s];
        r += cell ? `<span class="n" data-i="${c.i}">${cell}</span>${'-'.repeat(c.w - cell.length)}` : '-'.repeat(c.w);
      }
      rows.push(r + '--|');
    }
    return rows.join('\n');
  }).join('\n\n');
  tabSpans = new Map();
  pre.querySelectorAll('.n').forEach(el => {
    const i = +el.dataset.i;
    if (!tabSpans.has(i)) tabSpans.set(i, []);
    tabSpans.get(i).push(el);
  });
}
let tabSpans = new Map();

// ---------- Wiedergabe ----------
const audio = new Audio();
audio.preload = 'auto';
audio.preservesPitch = true; audio.webkitPreservesPitch = true;
let audioOffset = 0, actx = null, playing = false, clockStart = 0, posStart = 0, rate = 1, nextNote = 0, voices = [];
const hasAudio = () => !!S.audioUrl;
function ctx() {
  if (!actx) actx = new (window.AudioContext || window.webkitAudioContext)();
  return actx;
}
function now() {
  if (hasAudio()) return audio.currentTime + audioOffset;
  return playing ? posStart + (ctx().currentTime - clockStart) * rate : posStart;
}
function synthOn() { return !hasAudio() || $('synth').checked; }
function pluck(n, when) {
  const c = ctx(), dur = Math.min(2.5, Math.max(0.15, n.d / rate));
  const f = M.midiToHz(n.p);
  const o1 = c.createOscillator(), o2 = c.createOscillator(), lp = c.createBiquadFilter(), g = c.createGain();
  o1.type = 'sawtooth'; o2.type = 'triangle'; o1.frequency.value = f; o2.frequency.value = f * 1.002;
  lp.type = 'lowpass'; lp.frequency.setValueAtTime(Math.min(8000, f * 8), when); lp.frequency.exponentialRampToValueAtTime(Math.max(200, f * 1.5), when + dur);
  const v = 0.12 * (0.5 + n.a);
  g.gain.setValueAtTime(0.0001, when); g.gain.exponentialRampToValueAtTime(v, when + 0.005);
  g.gain.exponentialRampToValueAtTime(0.0001, when + dur + 0.25);
  o1.connect(lp); o2.connect(lp); lp.connect(g); g.connect(c.destination);
  o1.start(when); o2.start(when); o1.stop(when + dur + 0.3); o2.stop(when + dur + 0.3);
  voices.push(o1, o2);
  o1.onended = () => { voices = voices.filter(x => x !== o1 && x !== o2); };
}
function silence() { voices.forEach(v => { try { v.stop(); } catch {} }); voices = []; }
function resetPtr(t) {
  silence();
  nextNote = S.notes.findIndex(n => n.t >= t - 0.01);
  if (nextNote < 0) nextNote = S.notes.length;
}
function schedule() {
  if (!playing || !synthOn()) return;
  const t = now(), c = ctx();
  while (nextNote < S.notes.length && S.notes[nextNote].t < t + 0.15 * rate) {
    const n = S.notes[nextNote++];
    if (n.t >= t - 0.05) pluck(n, c.currentTime + Math.max(0, (n.t - t) / rate));
  }
}
async function play() {
  if (!S.notes.length) return;
  const c = ctx(); if (c.state === 'suspended') await c.resume();
  const t0 = now() >= loopEnd() - 0.05 ? loopStart() : now();
  if (hasAudio()) {
    audio.currentTime = Math.max(0, t0 - audioOffset); audio.playbackRate = rate; audio.muted = !$('orig').checked;
    try { await audio.play(); } catch (e) { console.error(e); return; }
  } else { posStart = t0; clockStart = c.currentTime; }
  playing = true; resetPtr(t0);
  $('play').classList.add('playing');
  $('play').textContent = '❚❚ Pause'; $('play').setAttribute('aria-label', 'Pause');
}
function stopPlayback() {
  if (hasAudio()) audio.pause(); else posStart = now();
  playing = false; silence();
  $('play').classList.remove('playing');
  $('play').textContent = '▶ Abspielen'; $('play').setAttribute('aria-label', 'Abspielen');
}
function seek(t) {
  t = Math.max(0, Math.min(S.duration, t));
  if (hasAudio()) audio.currentTime = Math.max(0, t - audioOffset);
  else { posStart = t; clockStart = actx ? actx.currentTime : 0; }
  resetPtr(t); update(true); hwDirty = true;
}
const loopStart = () => (parseFloat($('from').value) || 0);
const loopEnd = () => Math.min(S.duration, parseFloat($('to').value) || S.duration);

$('play').addEventListener('click', () => (playing ? stopPlayback() : play()));
$('seek').addEventListener('input', e => seek(+e.target.value));
$('speed').addEventListener('change', e => {
  const t = now(); rate = +e.target.value;
  if (hasAudio()) audio.playbackRate = rate; else { posStart = t; clockStart = actx ? actx.currentTime : 0; }
  resetPtr(t);
});
$('orig').addEventListener('change', e => { audio.muted = !e.target.checked; });
$('synth').addEventListener('change', () => resetPtr(now()));
audio.addEventListener('ended', () => stopPlayback());
let guitarUrl = null;
$('guitarOnly').addEventListener('change', async e => {
  if (!S.audioUrl) return;
  // Noch keine Gitarrenspur? Dann zuerst herausfiltern (mit Hinweis), danach umschalten.
  if (e.target.checked && !S.guitarBlob) {
    e.target.checked = false;
    if (!S.decoded) return;
    $('isolate').checked = true;
    document.querySelector('details.opts').open = true;
    setStatus(true, 'Für „Nur die Gitarre hören“ wird die Gitarre jetzt aus dem Mix gefiltert. Das dauert einen Moment …', 0.01);
    await analyze();
    if (!S.guitarBlob) return;
    e.target.checked = true;
  }
  const t = now(), was = playing;
  if (was) stopPlayback();
  if (e.target.checked && S.guitarBlob) {
    if (guitarUrl) URL.revokeObjectURL(guitarUrl);
    guitarUrl = URL.createObjectURL(S.guitarBlob);
    audio.src = guitarUrl; audioOffset = S.guitarOffset || 0;
  } else { audio.src = S.audioUrl; audioOffset = 0; }
  await new Promise(r => audio.addEventListener('loadedmetadata', r, { once: true }));
  seek(t);
  if (was) play();
});

// ---------- Anzeige-Schleife ----------
let curCluster = -2, curChord = -2;
function findCluster(t) {
  let lo = 0, hi = S.clusters.length - 1, r = -1;
  while (lo <= hi) { const m = (lo + hi) >> 1; if (S.clusters[m].t <= t + 0.02) { r = m; lo = m + 1; } else hi = m - 1; }
  return r;
}
function update(force) {
  const t = now();
  if (playing && P.on && t >= Math.min(S.duration, loopEnd() + 0.4 * rate) - 0.02) finishPlay();
  else if (playing && t >= loopEnd() - 0.02) {
    if ($('loop').checked) { seek(loopStart()); trainerLap(); }
    else if (!hasAudio()) { stopPlayback(); seek(S.duration); }
  }
  $('time').textContent = `${M.fmtTime(t)} / ${M.fmtTime(S.duration)}`;
  if (document.activeElement !== $('seek')) $('seek').value = t;
  let ci = findCluster(t);
  if (ci >= 0 && t - S.clusters[ci].end > 1.2) ci = -1;
  if (ci !== curCluster || force) {
    tabSpans.get(curCluster)?.forEach(e => e.classList.remove('on'));
    curCluster = ci;
    const c = S.clusters[ci], next = S.clusters[findCluster(t) + 1];
    drawDots(c, next);
    const els = tabSpans.get(ci);
    if (els) {
      els.forEach(e => e.classList.add('on'));
      if (playing) {
        const pre = $('tab'), r = els[0].getBoundingClientRect(), pr = pre.getBoundingClientRect();
        if (r.top < pr.top + 10 || r.bottom > pr.bottom - 10) pre.scrollTop += r.top - pr.top - pr.height / 3;
        if (r.left < pr.left + 10 || r.right > pr.right - 10) pre.scrollLeft += r.left - pr.left - pr.width / 2;
      }
    }
    $('nowNotes').textContent = c ? c.notes.filter(n => n.s >= 0).map(n => `${M.noteName(n.p)} (Saite ${6 - n.s}, Bund ${n.f})`).join(' · ') : (S.notes.length ? 'Pause' : 'Noch nichts geladen');
  }
  const chi = S.chords.findIndex(c => t >= c.t && t < c.end);
  if (force) gripKey = '';
  updateGrips(t, chi);
  if (chi !== curChord || force) {
    curChord = chi;
    const ch = S.chords[chi];
    const nc = $('nowChord');
    if (nc.textContent !== (ch ? ch.name : '–')) { nc.textContent = ch ? ch.name : '–'; nc.classList.remove('pop'); void nc.offsetWidth; nc.classList.add('pop'); }
    document.querySelectorAll('.chip.on,.shape.on').forEach(e => e.classList.remove('on'));
    if (ch) {
      const chip = document.querySelector(`.chip[data-i="${chi}"]`);
      chip?.classList.add('on');
      if (playing && chip) { const box = $('chips'); box.scrollLeft = chip.offsetLeft - box.clientWidth / 3; }
      document.querySelector(`.shape[data-name="${CSS.escape(ch.name)}"]`)?.classList.add('on');
    }
  }
}



// ---------- Spieltechniken auf dem Griffbrett ----------
const BEND_TXT = b => ({ 0.5: '½', 1: '1', 1.5: '1½', 2: '2' }[b] || String(b));
const bendDir = s => (s >= 3 ? 1 : -1); // hohe Saiten Richtung Bass-Saiten drücken, tiefe Richtung Boden ziehen
function drawTechMarks(c) {
  const g = $('fbTech'); if (!g) return;
  if (!c) { g.innerHTML = ''; return; }
  g.innerHTML = c.notes.filter(n => n.s >= 0).map(n => {
    const x = dotX(n.f), y = sy(n.s);
    if (n.bend) {
      const d = bendDir(n.s), len = 18 + n.bend * 14, y2 = y + d * len;
      return `<g class="tk bendmark"><path d="M${x + 20} ${y} L${x + 20} ${y2}" stroke="#ffd36b" stroke-width="3" marker-end="url(#arr)"/>` +
        `<rect x="${x + 28}" y="${y2 - 11}" width="${n.bend === 0.5 ? 26 : 30}" height="20" rx="6" fill="#ffd36b"/>` +
        `<text x="${x + 28 + (n.bend === 0.5 ? 13 : 15)}" y="${y2 + 4}" fill="#2b1b13" font-size="13" font-weight="700" text-anchor="middle" font-family="Barlow">${BEND_TXT(n.bend)}</text></g>`;
    }
    if (n.vib) return `<path class="tk vibmark" d="M${x + 18} ${y - 18} q4 -6 8 0 t8 0 t8 0 t8 0" stroke="#5fd3b0" stroke-width="2.5" fill="none"/>`;
    if (n.tech === 'h' || n.tech === 'p') return `<g class="tk"><circle cx="${x}" cy="${y - 22}" r="9" fill="#6fb1ff"/><text x="${x}" y="${y - 18}" fill="#10202e" font-size="12" font-weight="700" text-anchor="middle">${n.tech.toUpperCase()}</text></g>`;
    if (n.tech === '/' || n.tech === '\\') { const x0 = dotX(n.from); return `<path class="tk slidemark" d="M${x0} ${y} L${x} ${y}" stroke="#ff9a7a" stroke-width="5" stroke-linecap="round" opacity=".7"/>`; }
    return '';
  }).join('');
}
// Geschlagen oder gezupft? Aus dem Audio nur schätzbar:
// Akkord mit übersprungenen Saiten -> gezupft; Einzeltöne, die über mehrere Saiten springen und weiterklingen -> Zupfmuster (Arpeggio)
function markPlucks(cl) {
  cl.forEach(c => { c.pluck = false; });
  cl.forEach(c => {
    const ss = [...new Set(c.notes.filter(n => n.s >= 0).map(n => n.s))].sort((a, b) => a - b);
    if (ss.length >= 2 && ss.some((x, i) => i && x - ss[i - 1] >= 2)) c.pluck = true;
  });
  const single = c => c.notes.filter(n => n.s >= 0).length === 1;
  for (let i = 0; i + 3 < cl.length; i++) {
    const w = cl.slice(i, i + 4);
    if (!w.every(single) || w[3].t - w[0].t > 1.4) continue;
    const n = w.map(c => c.notes.find(x => x.s >= 0));
    const strings = new Set(n.map(x => x.s));
    let ring = 0, jump = 0;
    for (let k = 1; k < 4; k++) { if (n[k - 1].t + n[k - 1].d > n[k].t + 0.03) ring++; jump = Math.max(jump, Math.abs(n[k].s - n[k - 1].s)); }
    if (strings.size >= 3 && ring >= 2 && jump >= 2) w.forEach(c => { c.pluck = true; });
  }
}
const PIMA = s => (s <= 2 ? 'p' : s === 3 ? 'i' : s === 4 ? 'm' : 'a');
const PIMA_NAME = { p: 'Daumen', i: 'Zeigefinger', m: 'Mittelfinger', a: 'Ringfinger' };
function strikeOf(c) {
  if (!c) return null;
  const strings = [...new Set(c.notes.filter(n => n.s >= 0).map(n => n.s))].sort((a, b) => a - b);
  if (!strings.length) return null;
  let dir = c.strum?.dir || null;
  let pluck = !!c.pluck;
  if (!pluck && c.end != null && !c.notes.some(n => n.d)) { const inR = S.clusters.filter(x => x.t >= c.t - 0.02 && x.t < c.end); pluck = inR.length > 1 && inR.filter(x => x.pluck).length / inR.length > 0.5; }
  if (pluck) return { strings, lo: strings[0], hi: strings[strings.length - 1], dir: 'pluck' };
  if (!dir && strings.length >= 2) {
    // Akkord-Schritt: Richtung vom erkannten Anschlag in der Nähe übernehmen
    const near = S.clusters.filter(x => x.strum && Math.abs(x.t - c.t) < 0.6).sort((x, y) => Math.abs(x.t - c.t) - Math.abs(y.t - c.t))[0];
    dir = near ? near.strum.dir : strings.length >= 3 ? 'down?' : null;
  }
  return { strings, lo: strings[0], hi: strings[strings.length - 1], dir };
}
let strikeKey = '', bodyDrawn = false, pickAnim = 0;
const BY = s => 42 + (5 - s) * 31; // gleiche Reihenfolge wie das Griffbrett: hohe e-Saite oben
const BX = { pick: 330, fing: 360, x: 112 };
function drawBody() {
  const labs = M.stringLabels(M.TUNINGS[S.tuning].open);
  let h = `<defs>
    <radialGradient id="bWood" cx="70%" cy="35%" r="95%"><stop offset="0" stop-color="#d0632a"/><stop offset=".45" stop-color="#7a240f"/><stop offset="1" stop-color="#1c0906"/></radialGradient>
    <linearGradient id="bGloss" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff" stop-opacity=".25"/><stop offset=".55" stop-color="#fff" stop-opacity="0"/></linearGradient>
    <linearGradient id="bChrome" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#f4f4f4"/><stop offset=".5" stop-color="#9a9a9a"/><stop offset="1" stop-color="#e0e0e0"/></linearGradient>
    <filter id="bBlur"><feGaussianBlur stdDeviation="3"/></filter>
  </defs>
  <rect width="600" height="240" fill="#140c08"/>
  <path d="M60 -10 C200 -24 330 2 420 -4 C520 -10 610 8 610 8 V250 C520 232 420 254 330 244 C220 232 140 256 60 250 Z" fill="url(#bWood)"/>
  <path d="M60 -10 C200 -24 330 2 420 -4 C520 -10 610 8 610 8 V100 C430 80 250 100 60 82 Z" fill="url(#bGloss)"/>
  <rect x="0" y="22" width="92" height="196" rx="6" fill="#2a1a12"/>
  <line x1="40" x2="40" y1="22" y2="218" stroke="#b9b2a6" stroke-width="3"/><line x1="84" x2="84" y1="22" y2="218" stroke="#b9b2a6" stroke-width="3"/>`;
  for (const x of [190, 410]) {
    h += `<rect x="${x}" y="24" width="64" height="192" rx="10" fill="#0c0c0c" stroke="#3a3a3a" stroke-width="2"/>`;
    for (let s = 0; s < 6; s++) for (const dx of [18, 46]) h += `<circle cx="${x + dx}" cy="${BY(s)}" r="4.5" fill="url(#bChrome)"/>`;
  }
  h += `<rect x="514" y="28" width="16" height="184" rx="5" fill="url(#bChrome)"/><rect x="560" y="22" width="26" height="196" rx="8" fill="url(#bChrome)"/>`;
  h += `<text x="${BX.pick}" y="234" fill="#f1d9c0" opacity=".6" font-size="12" text-anchor="middle" font-family="Barlow">hier anschlagen</text>`;
  for (let s = 0; s < 6; s++) {
    const y = BY(s), w = 1.4 + (5 - s) * 0.45;
    h += `<line class="bglow" id="bg${s}" x1="0" x2="580" y1="${y}" y2="${y}" stroke="${SCOL[s]}" stroke-width="${w + 9}" filter="url(#bBlur)"/>`;
    h += `<g class="bs" id="bs${s}"><line x1="0" x2="580" y1="${y}" y2="${y}" stroke="#e9dcc4" stroke-width="${w}"/><line class="bcol" x1="92" x2="570" y1="${y}" y2="${y}" stroke="${SCOL[s]}" stroke-width="${w + 1.5}" opacity="0"/></g>`;
    h += `<g id="bm${s}"></g><text x="18" y="${y + 6}" fill="#efe4d0" font-size="17" font-weight="700" font-family="Barlow" text-anchor="middle">${esc(labs[s])}</text>`;
  }
  h += `<g id="bFing"></g>`;
  h += `<g id="bTrail"></g><g id="bPick"><path d="M0 -26 C19 -26 26 -12 22 0 C17 15 7 26 0 29 C-7 26 -17 15 -22 0 C-26 -12 -19 -26 0 -26 Z" fill="#e0452b" stroke="#fff" stroke-width="2.5"/><path d="M-10 -15 C-3 -19 5 -19 10 -13" stroke="#fff" stroke-opacity=".5" stroke-width="3" fill="none" stroke-linecap="round"/></g>`;
  $('bsvg').innerHTML = h; bodyDrawn = true;
}
function renderStrike(st) {
  const box = $('strike'); if (!box) return;
  if (!st) { if (!S.clusters.length) { box.hidden = true; } else { for (let s = 0; s < 6; s++) $('bs' + s)?.classList.add('off'); } strikeKey = ''; return; }
  if (!bodyDrawn) drawBody();
  box.hidden = false;
  const key = st.strings.join() + st.dir;
  const up = st.dir === 'up', one = st.strings.length === 1 && st.dir !== 'pluck', pl = st.dir === 'pluck';
  $('bFing').innerHTML = pl ? st.strings.map(x => `<g class="bf" data-s="${x}" transform="translate(${BX.fing} ${BY(x) - 20})"><circle r="15" fill="#fff3e0" stroke="${SCOL[x]}" stroke-width="4"/><text y="6" text-anchor="middle" font-size="18" font-weight="700" fill="#2b1b13" font-family="Barlow">${PIMA(x)}</text></g>`).join('') : '';
  $('bPick').style.opacity = pl ? '0' : '1';
  if (pl) {
    const used = [...new Set(st.strings.map(PIMA))];
    $('bDir').className = 'bdir one';
    $('bDir').innerHTML = `<b aria-hidden="true">✋</b><span>Zupfen (geschätzt)<small>${used.map(f => f + ' = ' + PIMA_NAME[f]).join(' · ')}</small></span>`;
  } else {
  $('bDir').className = 'bdir' + (up ? ' up' : '') + (one ? ' one' : '');
  $('bDir').innerHTML = `<b aria-hidden="true">${one ? '•' : up ? '↑' : '↓'}</b><span>${one ? `${6 - st.strings[0]}. Saite anschlagen` : up ? 'Aufschlag' : 'Abschlag'}<small>${one ? 'nur diese eine' : `Saite ${6 - st.lo} bis ${6 - st.hi}, Plektrum ${up ? 'nach oben' : 'zum Boden'}${st.dir === 'down?' ? ' (geschätzt)' : ''}`}</small></span>`;
  }
  for (let s = 0; s < 6; s++) {
    const on = st.strings.includes(s), y = BY(s);
    $('bs' + s).classList.toggle('off', !on);
    $('bs' + s).querySelector('.bcol').setAttribute('opacity', on ? '1' : '0');
    $('bm' + s).innerHTML = on ? '' : `<g class="bx"><line x1="${BX.x - 9}" y1="${y - 9}" x2="${BX.x + 9}" y2="${y + 9}"/><line x1="${BX.x + 9}" y1="${y - 9}" x2="${BX.x - 9}" y2="${y + 9}"/></g>`;
  }
  if (key !== strikeKey) { strikeKey = key; sweepStrike(st); }
}
// Plektrum fährt durch die angeschlagenen Saiten, jede Saite schwingt, wenn es vorbeikommt
function sweepStrike(st) {
  if (!bodyDrawn) return;
  cancelAnimationFrame(pickAnim);
  if (st.dir === 'pluck') {
    // Finger zupfen: kurz in die Saite und zurück, Bass (Daumen) zuerst, dann die anderen
    st.strings.slice().sort((a, b) => a - b).forEach((s0, k) => setTimeout(() => {
      const f = document.querySelector(`#bFing .bf[data-s="${s0}"]`);
      if (f) { f.animate([{ transform: `translate(${BX.fing}px,${BY(s0) - 20}px)` }, { transform: `translate(${BX.fing - 8}px,${BY(s0) - 3}px)` }, { transform: `translate(${BX.fing + 8}px,${BY(s0) - 28}px)` }, { transform: `translate(${BX.fing}px,${BY(s0) - 20}px)` }], { duration: 380, easing: 'ease-out' }); }
      setTimeout(() => { for (const id of ['bs' + s0, 'bg' + s0]) { const el = $(id); el.classList.remove('pl'); void el.getBBox(); el.classList.add('pl'); } }, 120);
    }, k * 90));
    return;
  }
  const order = st.strings.slice().sort((a, b) => a - b); // tiefe E zuerst = Abschlag
  if (st.dir === 'up') order.reverse();
  const y0 = BY(order[0]) + (BY(order[0]) > BY(order[order.length - 1]) ? 26 : -26) * (order.length > 1 ? 1 : 0) + (order.length > 1 ? 0 : -40);
  const y1 = order.length > 1 ? BY(order[order.length - 1]) + (BY(order[order.length - 1]) > BY(order[0]) ? 26 : -26) : BY(order[0]) + 6;
  const dur = order.length > 1 ? 180 + order.length * 45 : 260, x = BX.pick, t0 = performance.now(), hitDone = new Set();
  const pick = $('bPick'), trail = $('bTrail');
  const red = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const frame = now2 => {
    const k = Math.min(1, (now2 - t0) / dur), e = k < .5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2, y = red ? y1 : y0 + (y1 - y0) * e;
    pick.setAttribute('transform', `translate(${x} ${y}) rotate(${order.length > 1 ? (y1 > y0 ? 18 : -18) : 0})`);
    trail.innerHTML = red ? '' : `<path d="M${x - 14} ${y0} L${x + 14} ${y0} L${x + 6} ${y} L${x - 6} ${y} Z" fill="#ffd36b" opacity="${0.35 * (1 - k)}"/>`;
    for (const s of order) if (!hitDone.has(s) && ((y1 > y0 && y >= BY(s)) || (y1 < y0 && y <= BY(s)) || (order.length === 1 && k > .7))) {
      hitDone.add(s);
      for (const id of ['bs' + s, 'bg' + s]) { const el = $(id); el.classList.remove('pl'); void el.getBBox(); el.classList.add('pl'); }
    }
    if (k < 1) pickAnim = requestAnimationFrame(frame);
    else setTimeout(() => { trail.innerHTML = ''; }, 120);
  };
  pickAnim = requestAnimationFrame(frame);
}
window.__strike = { renderStrike, sweepStrike, markPlucks };
// im Lernmodus die Anschlag-Bewegung alle 2,5 s wiederholen, damit man sie nicht verpasst
setInterval(() => { if (L.on && L.cur && !playing) { const st = strikeOf(L.cur); if (st) { sweepStrike(st); drawStrum(L.cur, true); } } }, 2500);
function drawStrum(c, again) {
  const g = $('fbStrum'); if (!g) return;
  const st = c ? (c.strum || strikeOf(c)) : null;
  if (!again) renderStrike(c ? strikeOf(c) : null);
  for (let s = 0; s < 6; s++) $('str' + s)?.classList.toggle('dim', !!st && !st.strings.includes(s));
  if (!st) { g.innerHTML = ''; return; }
  // links vom Sattel: Kreis = anschlagen, X = nicht spielen
  let marks = '';
  for (let s = 0; s < 6; s++) {
    const y = sy(s), x = 31;
    marks += st.strings.includes(s) ? `<circle cx="${x}" cy="${y}" r="7" fill="${SCOL[s]}" stroke="#fff" stroke-width="1.5"/>` : `<g class="xmark"><line x1="${x - 6}" y1="${y - 6}" x2="${x + 6}" y2="${y + 6}"/><line x1="${x + 6}" y1="${y - 6}" x2="${x - 6}" y2="${y + 6}"/></g>`;
  }
  const order = st.strings.slice(); if (st.dir === 'up') order.reverse();
  order.forEach((s, k) => setTimeout(() => {
    const el = $('str' + s); if (!el) return;
    el.classList.add('glow'); setTimeout(() => el.classList.remove('glow'), 380);
  }, k * 45));
  let arrow = '';
  if (st.strings.length > 1) {
    const yA = sy(st.dir === 'up' ? st.hi : st.lo), yB = sy(st.dir === "up" ? st.lo : st.hi), x = 50;
    arrow = `<line x1="${x}" x2="${x}" y1="${yA}" y2="${yB}" stroke="#fff" stroke-width="4" stroke-linecap="round" marker-end="url(#arrw)" class="sw"/>`;
  }
  g.innerHTML = `<g class="strum">${marks}${arrow}</g>`;
}
// Bendings und Vibrato pro Bild: Saite biegt sich, Punkt wandert mit
let bentStrings = new Set();
function bendFrame(t) {
  const c = S.clusters[curCluster], want = new Map();
  if (c && playing || (c && L.on)) for (const n of c.notes) {
    if (n.s < 0 || !(n.bend || n.vib)) continue;
    const prog = L.on && !playing ? (0.5 + 0.5 * Math.sin(performance.now() / 380)) : Math.max(0, Math.min(1, (t - n.t) / Math.max(0.15, n.d * 0.35)));
    if (!L.on && t > n.t + n.d + 0.15) continue;
    const ease = 1 - (1 - prog) ** 3;
    let dy = n.bend ? bendDir(n.s) * n.bend * 16 * ease : 0;
    if (n.vib) dy += Math.sin(performance.now() / 1000 * 2 * Math.PI * 6) * 4;
    want.set(n.s, { dy, x: dotX(n.f) });
  }
  for (let s = 0; s < 6; s++) {
    const w = want.get(s), el = $('str' + s); if (!el) continue;
    const y = sy(s);
    if (w) {
      const { x, dy } = w, yy = y + dy, k = 70;
      el.setAttribute('d', `M${FB.nut - 2} ${y} L${Math.max(FB.nut, x - k * 2)} ${y} C${x - k} ${y} ${x - k * 0.4} ${yy} ${x} ${yy} C${x + k * 0.4} ${yy} ${x + k} ${y} ${Math.min(FB.W, x + k * 2)} ${y} L${FB.W} ${y}`);
      document.querySelectorAll(`#fbDots .dw[data-s="${s}"]`).forEach(d => { d.style.transform = `translate(0px,${dy}px)`; });
      bentStrings.add(s);
    } else if (bentStrings.has(s)) {
      el.setAttribute('d', `M${FB.nut - 2} ${y} H${FB.W}`); bentStrings.delete(s);
      document.querySelectorAll(`#fbDots .dw[data-s="${s}"]`).forEach(d => { d.style.transform = ''; });
    }
  }
}

// ---------- Griffe: jetzt greifen, als Nächstes, umgreifen ----------
function shapeOf(ch) {
  if (!ch) return null;
  const base = M.chordShape(ch.name, ch.root, ch.type, M.TUNINGS[S.tuning].open);
  if (!base || !ch.strings || ch.strings.length < 2) return base;
  // nur die Saiten anschlagen, die im Song wirklich klingen (zusammenhängender Bereich)
  const lo = ch.strings[0], hi = ch.strings[ch.strings.length - 1];
  const frets = base.frets.map((f, s) => (s < lo || s > hi ? -1 : f));
  if (frets.filter(f => f >= 0).length < 2) return base;
  return { frets, fingers: M.fingersFor(frets), masked: frets.join() !== base.frets.join() };
}
const strNums = arr => arr.map(s => 6 - s);
function strikeText(sh, dir) {
  if (!sh) return '';
  const play = sh.frets.map((f, s) => (f >= 0 ? s : -1)).filter(s => s >= 0);
  if (!play.length) return '';
  const hi = 6 - play[0], lo = 6 - play[play.length - 1];
  const arrow = dir === 'up' ? ' · ↑ Aufschlag' : dir === 'down' ? ' · ↓ Abschlag' : dir === 'down?' ? ' · ↓ Abschlag (geschätzt)' : '';
  return `Anschlagen: Saite ${hi}–${lo}${play.length === 6 ? ' (alle)' : ''}${arrow}`;
}
function drawGrip(shape) {
  const g = $('fbGrip'); if (!g) return;
  // feste Finger-Elemente, die per CSS-Übergang zum neuen Griff gleiten
  if (!g.dataset.init) {
    g.dataset.init = 1;
    g.innerHTML = `<rect id="gBarre" class="gb" x="-8" y="0" width="16" height="0" rx="8" fill="rgba(239,228,208,.55)"/>` +
      [1, 2, 3, 4].map(k => `<g class="fing" id="fing${k}"><circle r="13" fill="#efe4d0" stroke="#e0452b" stroke-width="2.5"/><text y="5" fill="#2b1b13" font-size="15" font-weight="700" text-anchor="middle" font-family="Barlow">${k}</text></g>`).join('') +
      `<g id="gMarks"></g>`;
  }
  const place = (el, x, y, show) => { el.style.transform = `translate(${x}px,${y}px)`; el.style.opacity = show ? 1 : 0; };
  const used = new Set();
  let barre = null;
  if (shape) {
    const by = {};
    shape.frets.forEach((f, s) => { const k = shape.fingers[s]; if (f > 0 && k) (by[k] = by[k] || []).push({ s, f }); });
    for (const [k, ps] of Object.entries(by)) {
      const top = ps.reduce((a, b) => (b.s > a.s ? b : a)), low = ps.reduce((a, b) => (b.s < a.s ? b : a));
      place($('fing' + k), dotX(low.f), sy(low.s), true); used.add(+k);
      if (ps.length > 1) barre = { x: dotX(low.f), y1: sy(top.s), y2: sy(low.s) };
    }
  }
  for (const k of [1, 2, 3, 4]) if (!used.has(k)) $('fing' + k).style.opacity = 0;
  const b = $('gBarre');
  if (barre) { b.style.transform = `translate(${barre.x}px,${barre.y1 - 8}px)`; b.setAttribute('height', barre.y2 - barre.y1 + 16); b.style.opacity = 1; }
  else b.style.opacity = 0;
  $('gMarks').innerHTML = shape ? shape.frets.map((f, s) => f < 0 && shape.riff ? '' : f < 0
    ? `<text class="mk" x="${FB.nut - 20}" y="${sy(s) + 5}" fill="#ff9a7a" font-size="16" font-weight="700" text-anchor="middle">×</text>`
    : f === 0 ? `<circle class="mk" cx="${FB.nut - 20}" cy="${sy(s)}" r="7" fill="none" stroke="#efe4d0" stroke-width="2"/>` : '').join('') : '';
}
// Vorschau: kurz vor dem Wechsel erscheinen die Zielpunkte gestrichelt und pulsieren
function drawPreview(shape, show) {
  const g = $('fbNext'); if (!g) return;
  if (!show || !shape) { if (g.dataset.prev) { g.innerHTML = ''; g.dataset.prev = ''; } return; }
  const key = shape.frets.join();
  if (g.dataset.prev === key) return;
  g.dataset.prev = key;
  g.innerHTML = shape.frets.map((f, s) => f > 0 ? `<circle class="pv" cx="${dotX(f)}" cy="${sy(s)}" r="13" fill="none" stroke="#ffd36b" stroke-width="2.5" stroke-dasharray="5 4"/>` : '').join('');
}
const SNAME = s => `${6 - s}. Saite`;
function moveHints(a, b) {
  if (!b) return [];
  const pos = sh => { const m = new Map(); sh.frets.forEach((f, s) => { if (f > 0 && sh.fingers[s]) { const k = sh.fingers[s]; if (!m.has(k)) m.set(k, []); m.get(k).push({ s, f }); } }); return m; };
  const A = a ? pos(a) : new Map(), B = pos(b), out = [];
  for (const [fi, ps] of [...B.entries()].sort((x, y) => x[0] - y[0])) {
    const p = ps[0], q = A.get(fi)?.[0], barre = ps.length > 1 ? ` (Barré über ${ps.length} Saiten)` : '';
    if (q && q.s === p.s && q.f === p.f) out.push({ c: 'stay', t: `Finger ${fi} bleibt liegen: ${SNAME(p.s)}, Bund ${p.f}${barre}` });
    else if (q) out.push({ c: 'move', t: `Finger ${fi} wandert zu ${SNAME(p.s)}, Bund ${p.f}${barre}` });
    else out.push({ c: 'new', t: `Finger ${fi} neu auf ${SNAME(p.s)}, Bund ${p.f}${barre}` });
  }
  const open = b.frets.map((f, s) => (f === 0 ? 6 - s : null)).filter(Boolean), mute = b.frets.map((f, s) => (f < 0 ? 6 - s : null)).filter(Boolean);
  if (open.length) out.push({ c: '', t: `Leer anschlagen: Saite ${open.join(', ')}` });
  if (mute.length && !b.riff) out.push({ c: '', t: `Nicht anschlagen: Saite ${mute.join(', ')}` });
  return out;
}
let gripKey = '';
function techText(n) {
  if (n.bend) return ` · ziehen ${BEND_TXT(n.bend)} Ton (klingt wie Bund ${n.f + n.bend * 2})`;
  if (n.vib) return ' · Vibrato';
  if (n.tech === 'h') return ` · Hammer-on von Bund ${n.from}`;
  if (n.tech === 'p') return ` · Pull-off von Bund ${n.from}`;
  if (n.tech === '/' || n.tech === '\\') return ` · Slide von Bund ${n.from}`;
  return '';
}
function noteLine(sh, c) {
  if (!sh || !c) return '';
  return c.notes.filter(n => n.s >= 0).map(n => `${n.f === 0 ? 'leer' : 'Finger ' + n.fi} · ${SNAME(n.s)} · Bund ${n.f}${techText(n)}`).join('\n');
}
function updateGrips(t, chi) {
  const box = $('grips');
  if (!S.clusters.length) { box.hidden = true; drawGrip(null); return; }
  box.hidden = false;
  // Akkord-Modus, wenn gerade mehrere Töne zusammen klingen und ein Akkord erkannt ist; sonst Riff/Solo-Modus
  let ci = findCluster(t); if (ci >= 0 && t - S.clusters[ci].end > 1.2) ci = -1;
  const ccur = S.clusters[ci], part = partAt(t);
  // Anzeige-Art hängt am Song-Teil, nicht am einzelnen Ton (sonst springt sie hin und her)
  const chordMode = chi >= 0 && (part ? part.type === 'chord' : !!ccur && ccur.notes.filter(n => n.s >= 0).length >= 3);
  let cur, nxt, sa, sb, nameA, nameB, dt, span, key, blk = null, nblk = null;
  if (L.on && L.cur && L.mode !== 'notes') {
    const nx = L.list[L.i + 1];
    sa = L.cur.shape; sb = nx ? nx.shape : null; nameA = L.cur.label; nameB = nx ? nx.label : 'Fertig';
    if (gripKey === 'L' + L.i) return;
    gripKey = 'L' + L.i;
    $('gIn').textContent = ''; $('gCount').style.width = '0%';
    $('gNowName').textContent = nameA; $('gNowDia').innerHTML = diagram(sa); $('gNowSub').textContent = strikeText(sa);
    $('gNextName').textContent = nameB; $('gNextDia').innerHTML = sb ? diagram(sb) : ''; $('gNextSub').textContent = '';
    for (const el of document.querySelectorAll('.gcard')) { el.classList.remove('swap'); void el.offsetWidth; el.classList.add('swap'); }
    const hints = moveHints(sa, sb);
    $('gMove').innerHTML = hints.map(h => `<li class="${h.c}">${esc(h.t)}</li>`).join('') || '<li>Gleicher Griff: loslassen und neu greifen</li>';
    drawGrip(sa); drawPreview(null, false); drawBlock(null);
    return;
  }
  if (chordMode) {
    cur = S.chords[chi]; nxt = S.chords[chi + 1] || null;
    sa = shapeOf(cur); sb = shapeOf(nxt); nameA = cur.name; nameB = nxt ? nxt.name : 'Ende';
    dt = nxt ? Math.max(0, nxt.t - t) : 0; span = nxt ? Math.max(0.5, nxt.t - cur.t) : 1;
    key = 'c' + chi;
  } else {
    // Riff/Solo: das ganze Griffmuster der aktuellen Lage zeigen, der gespielte Ton leuchtet darin
    const bs = S.blocks || [];
    let bi = ccur && ccur.block >= 0 ? ccur.block : bs.findIndex(b => t >= b.t - 0.05 && t <= b.end + 0.3);
    if (bi < 0) bi = bs.findIndex(b => b.t > t);
    // sehr kurze Ausreißer-Muster (1–2 Töne, unter 0,6 s) wechseln die Karte nicht
    const shortB = b => b && b.cells.length <= 2 && b.end - b.t < 0.6;
    while (bi > 0 && shortB(bs[bi])) bi--;
    let nj = bi + 1; while (nj < bs.length && shortB(bs[nj])) nj++;
    blk = bs[bi] || null; nblk = bi >= 0 ? bs[nj] || null : null;
    cur = blk; nxt = nblk;
    nameA = blk ? (blk.pos <= 1 ? 'Lage 1' : `Lage ${blk.pos}`) : '–';
    nameB = nblk ? (nblk.pos <= 1 ? 'Lage 1' : `Lage ${nblk.pos}`) : 'Ende';
    dt = nblk ? Math.max(0, nblk.t - t) : 0; span = nblk && blk ? Math.max(0.3, nblk.t - blk.t) : 1;
    key = 'b' + bi;
  }
  $('gIn').textContent = nxt ? `in ${dt.toFixed(1).replace('.', ',')} s` : '';
  $('gCount').style.width = nxt ? Math.min(100, (1 - dt / span) * 100) + '%' : '0%';
  $('gnextCard').classList.toggle('soon', !!nxt && chordMode && dt < 1.2);
  drawPreview(sb, playing && !!nxt && chordMode && dt < 1.2);
  if (!chordMode && blk) blockHi('gNowDia', ccur);
  if (key === gripKey) return;
  gripKey = key;
  $('gNowName').textContent = nameA;
  $('gNextName').textContent = nameB;
  if (chordMode) {
    $('gNowDia').innerHTML = sa ? diagram(sa) : '';
    $('gNextDia').innerHTML = sb ? diagram(sb) : '';
    $('gNowSub').textContent = strikeText(sa, ccur?.strum?.dir);
    $('gNextSub').textContent = nxt ? strikeText(sb) : '';
    const hints = moveHints(sa, sb);
    $('gMove').innerHTML = hints.length ? hints.map(h => `<li class="${h.c}">${esc(h.t)}</li>`).join('') : '<li>Kein Wechsel</li>';
    drawBlock(null); drawGrip(sa);
    if (sa) { const fr = sa.frets.filter(f => f > 0); if (fr.length) fbShow(Math.min(...fr) - 1, Math.max(...fr)); }
  } else {
    $('gNowDia').innerHTML = blk ? blockDiagram(blk) : '';
    $('gNextDia').innerHTML = nblk ? blockDiagram(nblk) : '';
    const sub = b => b ? `${b.pos <= 1 ? 'Erste Lage' : `Zeigefinger an Bund ${b.pos}`} · ${b.cells.length} ${b.cells.length === 1 ? 'Ton' : 'Töne'} im Muster` : '';
    $('gNowSub').textContent = sub(blk) + (blk ? '\nGriff halten und die Töne runterspielen' : '');
    $('gNextSub').textContent = sub(nblk);
    const mv = [];
    if (blk && nblk) {
      if (nblk.pos === blk.pos) mv.push({ c: 'stay', t: 'Hand bleibt in derselben Lage' });
      else mv.push({ c: 'move', t: `Hand rutscht von Bund ${blk.pos} nach Bund ${nblk.pos} (${nblk.pos > blk.pos ? 'Richtung Korpus' : 'Richtung Kopf'})` });
    }
    const techs = blk ? [...new Set(S.clusters.slice(blk.i0, blk.i1 + 1).flatMap(c => c.notes.map(n => n.bend ? 'Bending' : n.vib ? 'Vibrato' : n.tech === 'h' ? 'Hammer-on' : n.tech === 'p' ? 'Pull-off' : n.tech ? 'Slide' : '')).filter(Boolean))] : [];
    if (techs.length) mv.push({ c: 'new', t: 'Achte auf: ' + techs.join(', ') });
    $('gMove').innerHTML = mv.length ? mv.map(h => `<li class="${h.c}">${esc(h.t)}</li>`).join('') : '<li>Kein Wechsel</li>';
    drawGrip(null); drawBlock(blk);
    blockHi('gNowDia', ccur);
  }
  for (const el of document.querySelectorAll('.gcard')) { el.classList.remove('swap'); void el.offsetWidth; el.classList.add('swap'); }
}

// ---------- Tipps & Tricks als Gedankenblase ----------
const TIPS = {
  bend: n => `Bending: Zieh mit 2 oder 3 Fingern zusammen, nicht nur mit einem. Der Ton soll so hoch klingen wie Bund ${n.f + n.bend * 2}.`,
  vib: () => 'Vibrato kommt aus dem Handgelenk, nicht aus dem Finger. Schön gleichmäßig wie eine Welle.',
  h: n => `Hammer-on: Lass den Finger kräftig und senkrecht auf Bund ${n.f} fallen. Nicht neu anschlagen.`,
  p: n => `Pull-off: Zupf den Finger leicht zur Seite weg. Der Finger auf Bund ${n.f} liegt schon bereit.`,
  slide: n => `Slide: Druck halten, während du von Bund ${n.from} nach ${n.f} gleitest, sonst bricht der Ton ab.`,
  barre: () => 'Barré: Leg den Zeigefinger leicht auf die Knochenkante und den Daumen mittig hinter den Hals. Ziehen statt drücken.',
  anchor: (k, sname) => `Finger ${k} bleibt liegen. Nimm ihn beim Wechsel als Anker, dann sitzt der neue Griff schneller.`,
  strings: (a, b) => `Nur Saite ${a} bis ${b} anschlagen. Die übrigen Saiten mit Handballen oder Daumen leicht abdämpfen.`,
  power: () => 'Powerchord: Nur 2 bis 3 Saiten. Leg den Zeigefinger locker über die anderen Saiten, dann klingen sie nicht mit.',
  high: () => 'Hohe Lage: Daumen etwas tiefer hinter den Hals, dann reichen die Finger weiter.',
  shift: p => `Lagenwechsel zu Bund ${p}: Schau schon vorher auf das Ziel, nicht auf die Finger.`,
  trainer: () => 'Erst sauber, dann schnell. Wenn es bei einem Tempo hakt, lieber noch eine Runde langsamer.',
  learn: () => 'Greif erst, schau, ob alle Töne klingen, und spiel dann. Langsam ist hier schneller.',
  idle: () => 'Tipp: Wähl unten bei „Lernen“ ein Riff, Solo oder einen Akkord aus und übe nur diesen Teil.',
};
let tipKey = '', tipShown = 0, tipClosedKey = '', tipLastCheck = 0;
function tipFor(t) {
  if (L.trainer) return ['trainer', TIPS.trainer()];
  let ci = findCluster(t); const c = S.clusters[ci];
  if (c && t - c.end < 0.6) {
    const ns = c.notes.filter(n => n.s >= 0);
    const n = ns.find(x => x.bend) || ns.find(x => x.vib) || ns.find(x => x.tech);
    if (n?.bend) return ['bend' + ci, TIPS.bend(n)];
    if (n?.vib) return ['vib', TIPS.vib()];
    if (n?.tech === 'h' || n?.tech === 'p') return [n.tech, TIPS[n.tech](n)];
    if (n?.tech) return ['slide', TIPS.slide(n)];
    const prev = S.clusters[ci - 1];
    if (prev && c.pos != null && prev.pos != null && Math.abs(c.pos - prev.pos) >= 4) return ['shift' + c.pos, TIPS.shift(c.pos)];
    if (c.pos >= 9 && ns.length < 3) return ['high', TIPS.high()];
  }
  const chi = S.chords.findIndex(x => t >= x.t && t < x.end), ch = S.chords[chi];
  if (ch && c && c.notes.filter(n => n.s >= 0).length >= 3) {
    const sa = shapeOf(ch), sb = shapeOf(S.chords[chi + 1]);
    if (ch.type === '5') return ['power', TIPS.power()];
    if (sa && sa.fingers.filter(f => f === 1).length > 1) return ['barre', TIPS.barre()];
    if (sa && sb) { const st = moveHints(sa, sb).find(h => h.c === 'stay'); if (st) return ['anchor' + chi, TIPS.anchor(st.t.match(/Finger (\d)/)[1])]; }
    if (sa) { const play = sa.frets.map((f, s) => (f >= 0 ? s : -1)).filter(s => s >= 0); if (play.length && play.length < 6) return ['str' + chi, TIPS.strings(6 - play[0], 6 - play[play.length - 1])]; }
  }
  if (L.on) return ['learn', TIPS.learn()];
  return null;
}
function showTip(key, text) {
  const el = $('tip');
  tipKey = key; tipShown = performance.now();
  $('tipText').textContent = text;
  el.hidden = false; el.classList.remove('out'); el.style.animation = 'none'; void el.offsetWidth; el.style.animation = '';
}
function hideTip() { const el = $('tip'); if (el.hidden) return; el.classList.add('out'); setTimeout(() => { if (el.classList.contains('out')) el.hidden = true; }, 300); tipKey = ''; }
function tipTick(t) {
  const nowMs = performance.now();
  if (nowMs - tipLastCheck < 300) return; tipLastCheck = nowMs;
  if (!$('tips').checked || !S.notes.length) { hideTip(); return; }
  const r = tipFor(t);
  if (!r) { if (tipKey && nowMs - tipShown > 5000) hideTip(); return; }
  const [key, text] = r, base = key.replace(/\d+$/, '');
  if (key === tipKey || key === tipClosedKey) return;
  if (tipKey && nowMs - tipShown < 3500) return; // jede Blase mindestens 3,5 s stehen lassen
  if (base === tipKey.replace(/\d+$/, '') && nowMs - tipShown < 12000) return; // gleiche Art nicht ständig wiederholen
  showTip(key, text);
}
$('tipx').addEventListener('click', () => { tipClosedKey = tipKey; hideTip(); });
try { const v = localStorage.getItem('riffleser.tips'); if (v === '0') $('tips').checked = false; } catch {}
$('tips').addEventListener('change', e => { try { localStorage.setItem('riffleser.tips', e.target.checked ? '1' : '0'); } catch {} if (!e.target.checked) hideTip(); });

// ---------- Notenbahn ----------
const hw = $('hw'), hctx = hw.getContext('2d');
let hwDirty = true, hwW = 0, hwH = 0;
const hwRO = new ResizeObserver(() => {
  const r = hw.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
  hwW = r.width; hwH = r.height; hw.width = Math.round(r.width * dpr); hw.height = Math.round(r.height * dpr);
  hctx.setTransform(dpr, 0, 0, dpr, 0, 0); hwDirty = true;
});
hwRO.observe(hw);
const hwPPS = () => Math.max(70, hwW * 0.72 / 4);
function rr(x, y, w, h, r) { hctx.beginPath(); hctx.roundRect ? hctx.roundRect(x, y, w, h, r) : hctx.rect(x, y, w, h); }
function drawHW(t) {
  if (!hwW) return;
  const W = hwW, H = hwH, hit = Math.max(60, W * 0.22), pps = hwPPS(), lane = (H - 20) / 6;
  hctx.clearRect(0, 0, W, H);
  // Spuren
  for (let s = 0; s < 6; s++) {
    const y = 10 + (5 - s) * lane;
    hctx.fillStyle = s % 2 ? 'rgba(255,255,255,0.025)' : 'rgba(255,255,255,0.05)';
    hctx.fillRect(0, y, W, lane);
    hctx.fillStyle = SCOL[s]; hctx.globalAlpha = 0.9; hctx.fillRect(0, y + 2, 4, lane - 4); hctx.globalAlpha = 1;
  }
  // Sekundenraster
  hctx.fillStyle = 'rgba(239,228,208,0.35)'; hctx.font = '11px Barlow, sans-serif';
  for (let k = Math.floor(t - hit / pps); k <= t + (W - hit) / pps; k++) {
    const x = hit + (k - t) * pps;
    hctx.fillRect(x, 10, 1, H - 20);
    if (k >= 0 && k % 2 === 0) hctx.fillText(M.fmtTime(k), x + 3, H - 1);
  }
  // Töne
  const t0 = t - hit / pps - 2, t1 = t + (W - hit) / pps;
  let i = 0, lo = 0, hi = S.notes.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (S.notes[m].t < t0) lo = m + 1; else hi = m; }
  hctx.textAlign = 'center'; hctx.textBaseline = 'middle';
  for (i = lo; i < S.notes.length && S.notes[i].t < t1; i++) {
    const n = S.notes[i];
    if (!(n.s >= 0)) continue;
    const x = hit + (n.t - t) * pps, w = Math.max(20, n.d * pps), y = 10 + (5 - n.s) * lane + lane * 0.14, h = lane * 0.72;
    if (x + w < 0) continue;
    const active = t >= n.t - 0.01 && t <= n.t + Math.max(n.d, 0.12);
    const past = x + w < hit && !active;
    hctx.globalAlpha = past ? 0.25 : 1;
    if (active) { hctx.shadowColor = SCOL[n.s]; hctx.shadowBlur = 18; }
    hctx.fillStyle = SCOL[n.s]; rr(x, y, w, h, Math.min(8, h / 2)); hctx.fill();
    hctx.shadowBlur = 0;
    hctx.fillStyle = '#1a0f0a'; hctx.font = `700 ${Math.round(h * (w < 28 ? 0.5 : 0.62))}px Barlow, sans-serif`;
    const lab = (n.tech === 'h' || n.tech === 'p' ? n.tech : n.tech ? n.tech : '') + n.f + (n.bend ? '↗' + BEND_TXT(n.bend) : '') + (n.vib ? '~' : '');
    hctx.fillText(lab, x + Math.min(w, 22 + lab.length * 5) / 2, y + h / 2 + 1);
    if (n.vib && w > 40) { hctx.strokeStyle = 'rgba(26,15,10,.6)'; hctx.lineWidth = 1.5; hctx.beginPath(); for (let k = 0; k < w - 30; k += 2) hctx.lineTo(x + 26 + k, y + h / 2 + Math.sin(k / 3) * 3); hctx.stroke(); }
    if (n.bend && w > 30) { hctx.strokeStyle = 'rgba(26,15,10,.55)'; hctx.lineWidth = 2; hctx.beginPath(); hctx.moveTo(x + 6, y + h - 3); hctx.quadraticCurveTo(x + w * 0.4, y + h - 3, x + w - 6, y + 3); hctx.stroke(); }
  }
  hctx.globalAlpha = 1;
  // Anschlag: Klammer über die angeschlagenen Saiten mit Richtung
  for (const c of S.clusters) {
    if (!c.strum || c.t < t0 || c.t > t1) continue;
    const x = hit + (c.t - t) * pps - 9, yTop = 10 + (5 - c.strum.hi) * lane + 3, yBot = 10 + (5 - c.strum.lo) * lane + lane - 3;
    hctx.globalAlpha = x < hit - 12 ? 0.3 : 1;
    hctx.strokeStyle = '#efe4d0'; hctx.lineWidth = 2.5; hctx.beginPath(); hctx.moveTo(x, yTop); hctx.lineTo(x, yBot); hctx.stroke();
    const up = c.strum.dir === 'up', ya = up ? yTop : yBot, s2 = up ? 6 : -6;
    hctx.fillStyle = '#efe4d0'; hctx.beginPath(); hctx.moveTo(x - 5, ya + s2); hctx.lineTo(x + 5, ya + s2); hctx.lineTo(x, ya); hctx.fill();
  }
  hctx.globalAlpha = 1;
  drawJudges(t, t0, t1, hit, pps, lane);
  hctx.textAlign = 'start'; hctx.textBaseline = 'alphabetic';
  // Spiellinie
  const g = hctx.createLinearGradient(hit - 14, 0, hit + 14, 0);
  g.addColorStop(0, 'rgba(224,69,43,0)'); g.addColorStop(0.5, 'rgba(224,69,43,0.35)'); g.addColorStop(1, 'rgba(224,69,43,0)');
  hctx.fillStyle = g; hctx.fillRect(hit - 14, 0, 28, H);
  hctx.fillStyle = '#efe4d0'; hctx.fillRect(hit - 1.5, 4, 3, H - 8);
  if (!S.notes.length) {
    hctx.fillStyle = 'rgba(239,228,208,0.6)'; hctx.font = '15px Barlow, sans-serif'; hctx.textAlign = 'center';
    hctx.fillText('Hier fliegen die Töne vorbei, sobald etwas geladen ist.', W / 2, H / 2); hctx.textAlign = 'start';
  }
}
function drawJudges(t, t0, t1, hit, pps, lane) {
  const nowMs = performance.now();
  let fresh = null;
  for (const c of S.clusters) {
    if (!c.judge || c.t < t0 || c.t > t1) continue;
    const [, col] = JUDGE[c.judge.k], x = hit + (c.t - t) * pps;
    const ss = c.notes.filter(n => n.s >= 0).map(n => n.s), hi = Math.max(...ss), lo = Math.min(...ss);
    const yT = 10 + (5 - hi) * lane + 2, yB = 10 + (5 - lo) * lane + lane - 2;
    const age = (nowMs - c.judge.at) / 1000;
    hctx.strokeStyle = col; hctx.lineWidth = 3;
    if (age < 0.5) { hctx.shadowColor = col; hctx.shadowBlur = 20 * (1 - age * 2); }
    rr(x - 6, yT, 12 + Math.max(10, (c.end - c.t) * pps * 0.5), yB - yT, 6); hctx.stroke(); hctx.shadowBlur = 0;
    if (c.judge.k === 'wrong' || c.judge.k === 'miss') { hctx.beginPath(); hctx.moveTo(x - 5, yT + 5); hctx.lineTo(x + 7, yB - 5); hctx.moveTo(x + 7, yT + 5); hctx.lineTo(x - 5, yB - 5); hctx.stroke(); }
    if (age < 0.9 && (!fresh || c.judge.at > fresh.judge.at)) fresh = c;
  }
  if (fresh) {
    const age = (nowMs - fresh.judge.at) / 900, [txt, col] = JUDGE[fresh.judge.k];
    hctx.globalAlpha = 1 - age; hctx.fillStyle = col; hctx.font = `700 ${Math.round(22 + 10 * (1 - age))}px "Barlow Condensed", sans-serif`;
    hctx.textAlign = 'center'; hctx.fillText(txt, hit, 30 - age * 18 + 6); hctx.globalAlpha = 1;
    // Funken beim Treffer
    if (fresh.judge.k === 'perfect' || fresh.judge.k === 'good') {
      for (let k = 0; k < 10; k++) { const a = k / 10 * Math.PI * 2 + fresh.t, r = 8 + age * 46; hctx.globalAlpha = (1 - age) * 0.9; hctx.fillStyle = k % 2 ? col : '#fff4d6'; hctx.beginPath(); hctx.arc(hit + Math.cos(a) * r, hwH / 2 + Math.sin(a) * r * 0.7, 3 * (1 - age) + 1, 0, 7); hctx.fill(); }
      hctx.globalAlpha = 1;
    }
    hwDirty = true;
  }
}
let drag = null;
hw.addEventListener('pointerdown', e => { if (!S.notes.length) return; drag = { x: e.clientX, t: now() }; hw.setPointerCapture(e.pointerId); });
hw.addEventListener('pointermove', e => { if (!drag) return; seek(drag.t - (e.clientX - drag.x) / hwPPS()); hwDirty = true; });
hw.addEventListener('pointerup', () => { drag = null; });
hw.addEventListener('pointercancel', () => { drag = null; });
let vibOn = new Set();
function vibrate(t) {
  const want = new Set();
  if (playing) for (const c of [S.clusters[curCluster]]) if (c && t <= c.end) c.notes.forEach(n => n.s >= 0 && want.add(n.s));
  for (let s = 0; s < 6; s++) {
    const on = want.has(s);
    if (on !== vibOn.has(s)) $('str' + s)?.classList.toggle('vib', on);
  }
  vibOn = want;
}
function loop() {
  if (playing) { schedule(); update(false); }
  if (playing || hwDirty || drag) { const t = now(); drawHW(t); vibrate(t); hwDirty = false; }
  if (playing || L.on || bentStrings.size) bendFrame(now());
  if (playing || L.on) tipTick(now());
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);

$('tab').addEventListener('click', e => {
  const el = e.target.closest('.n'); if (!el) return;
  seek(S.clusters[+el.dataset.i].t - 0.03);
});
$('chips').addEventListener('click', e => {
  const el = e.target.closest('.chip'); if (el) seek(+el.dataset.t);
});
let rz; const ro = new ResizeObserver(() => { clearTimeout(rz); rz = setTimeout(() => { if (S.clusters.length) { renderTab(); update(true); } }, 150); });
ro.observe($('tab'));

$('copy').addEventListener('click', async () => {
  if (!S.tab) return;
  const head = `${S.title || 'Riff'} · Stimmung: ${M.TUNINGS[S.tuning].name}\nAkkorde: ${S.chords.map(c => c.name).join(' ')}\n\n`;
  try { await navigator.clipboard.writeText(head + M.tabToText(S.tab)); $('copy').textContent = 'Kopiert'; }
  catch { $('copy').textContent = 'Kopieren nicht möglich'; }
  setTimeout(() => { $('copy').textContent = 'Tab kopieren'; }, 1800);
});



// ---------- Eingang: Mikrofon oder Audio-Interface ----------
const INKEY = 'riffleser.input';
function savedInput() { try { return localStorage.getItem(INKEY) || ''; } catch { return ''; } }
function audioConstraints() {
  const id = $('input').value || savedInput();
  // Für Gitarre: keine Echo-/Rauschunterdrückung und keine automatische Lautstärke
  const a = { echoCancellation: false, noiseSuppression: false, autoGainControl: false };
  if (id) a.deviceId = { exact: id };
  return { audio: a };
}
async function getInput() {
  try { return await navigator.mediaDevices.getUserMedia(audioConstraints()); }
  catch (e) {
    // gespeicherter Eingang nicht mehr da (z. B. Interface abgesteckt): auf Standard zurückfallen
    if ($('input').value || savedInput()) { $('input').value = ''; try { localStorage.removeItem(INKEY); } catch {} return navigator.mediaDevices.getUserMedia(audioConstraints()); }
    throw e;
  } finally { listInputs(); }
}
async function listInputs() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  let devs = [];
  try { devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'audioinput'); } catch { return; }
  const sel = $('input'), keep = sel.value || savedInput();
  const opts = [{ id: '', name: 'Standard (iPhone-Mikrofon oder eingestecktes Interface)' }]
    .concat(devs.filter(d => d.deviceId && d.deviceId !== 'default').map((d, i) => ({ id: d.deviceId, name: d.label || `Eingang ${i + 1}` })));
  sel.innerHTML = opts.map(o => `<option value="${esc(o.id)}">${esc(o.name)}</option>`).join('');
  sel.value = opts.some(o => o.id === keep) ? keep : '';
}


// ---------- Vollbild beim Lernen ----------
let wakeLock = null;
async function enterFocus() {
  if (document.body.classList.contains('focus')) return;
  document.body.classList.add('focus');
  $('focusExit').hidden = false;
  // zwei Spalten (im Querformat nebeneinander, im Hochformat per CSS ineinander verschränkt)
  const w = document.querySelector('.stage>.wrap'), fl = document.createElement('div'), fr = document.createElement('div');
  fl.id = 'fleft'; fr.id = 'fright';
  ['.now', '.fbstage', '.hwhead', '#hw', '.player'].forEach(q => fl.appendChild(document.querySelector(q)));
  ['.grips', '#lpanel', '.learn'].forEach(q => { const el = document.querySelector(q); if (el) fr.appendChild(el); });
  w.append(fl, fr);
  try { if (document.documentElement.requestFullscreen && !window.claude) await document.documentElement.requestFullscreen({ navigationUI: 'hide' }); } catch {}
  try { wakeLock = await navigator.wakeLock?.request('screen'); } catch {}
  $('top').scrollTop = 0; window.scrollTo(0, 0);
  setTimeout(() => { hwRO.disconnect(); hwRO.observe(hw); if (S.clusters.length) update(true); }, 50);
}
function exitFocus() {
  if (!document.body.classList.contains('focus')) return;
  document.body.classList.remove('focus');
  $('focusExit').hidden = true;
  const w = document.querySelector('.stage>.wrap');
  if (L.on) document.querySelector('.fbstage').after($('lpanel'));
  ['.now', '.grips', '.fbstage', '.hwhead', '#hw', '.player', '.learn'].forEach(q => w.appendChild(document.querySelector(q)));
  if (!L.on) $('learn').appendChild($('lpanel'));
  $('fleft')?.remove(); $('fright')?.remove();
  try { if (document.fullscreenElement) document.exitFullscreen(); } catch {}
  try { wakeLock?.release(); } catch {} wakeLock = null;
  setTimeout(() => { hwRO.disconnect(); hwRO.observe(hw); }, 50);
}
document.addEventListener('visibilitychange', async () => { if (document.visibilityState === 'visible' && document.body.classList.contains('focus')) { try { wakeLock = await navigator.wakeLock?.request('screen'); } catch {} } });

// ---------- Lernen ----------
const L = { on: false, list: [], i: 0, mic: null, an: null, buf: null, fbuf: null, stable: 0, raf: 0, mute: 0, t0: 0, hits: 0, trainer: false, round: 0 };
const canMic = !!(navigator.mediaDevices?.getUserMedia) && !window.claude;
function chordStep(ch) {
  const sh = shapeOf(ch); if (!sh) return null;
  const open = M.TUNINGS[S.tuning].open;
  const notes = sh.frets.map((f, s) => (f >= 0 ? { s, f, p: open[s] + f, fi: sh.fingers[s], t: ch.t, d: 1, a: 0.7 } : null)).filter(Boolean);
  return { t: ch.t, end: ch.end, notes, shape: sh, label: ch.name };
}
function startGrips() {
  const a = loopStart(), b = loopEnd();
  const list = S.chords.filter(c => c.end > a && c.t < b).map(chordStep).filter(Boolean);
  startLearn(list, 'grips');
}
function startChordDrill(name) {
  const ch = S.chords.find(c => c.name === name); if (!ch) return;
  const st = chordStep(ch); if (!st) return;
  startLearn([1, 2, 3, 4].map(() => ({ ...st })), 'drill');
}
function learnRange() {
  const a = loopStart(), b = loopEnd();
  return S.clusters.filter(c => c.t >= a - 0.01 && c.t < b && c.notes.some(n => n.s >= 0));
}
async function startLearn(list, mode) {
  if (L.trainer) stopTrainer(); if (P.on) stopPlay();
  stopPlayback();
  L.mode = Array.isArray(list) ? mode : 'notes';
  L.list = Array.isArray(list) ? list : learnRange();
  L.needRelease = false;
  if (!L.list.length) return;
  L.on = true; L.i = 0; L.hits = 0; L.micHits = 0; L.t0 = Date.now(); L.pkey = L.mode === 'drill' ? 'c:' + L.list[0].label : partKey();
  $('lpanel').hidden = false; $('lpanel').classList.remove('done');
  // Panel direkt unter das Griffbrett, damit beides zusammen sichtbar ist
  if (document.body.classList.contains('focus')) $('fright').insertBefore($('lpanel'), $('fright').querySelector('.learn'));
  else document.querySelector('.fbstage').after($('lpanel'));
  enterFocus();
  $('lStart').textContent = 'Von vorn';
  showStep();
  if (!L.mic) await openLearnMic(); else micState('ok');
}
function stopLearn() {
  L.on = false; L.cur = null; gripKey = ''; $('lpanel').hidden = true; $('learn').appendChild($('lpanel'));
  if (!L.trainer) exitFocus(); $('lStart').textContent = 'Schritt für Schritt üben';
  cancelAnimationFrame(L.raf); L.raf = 0;
  if (L.mic) { L.mic.getTracks().forEach(t => t.stop()); L.mic = null; }
}
function showStep() {
  const c = L.list[L.i];
  if (!c) return;
  seek(c.t + 0.001);
  L.cur = c; gripKey = '';
  $('lPos').textContent = L.mode === 'drill' ? `${c.label} greifen · ${L.i + 1} von ${L.list.length}` : L.mode === 'grips' ? `Griff ${L.i + 1} von ${L.list.length}: ${c.label}` : `Ton ${L.i + 1} von ${L.list.length}`;
  $('lProg').style.width = (L.i / L.list.length * 100) + '%';
  const ns = c.notes.filter(n => n.s >= 0);
  const how = ns.length === 1 ? `${ns[0].f === 0 ? 'Leere' : 'Finger ' + ns[0].fi + ' auf'} ${6 - ns[0].s}. Saite${ns[0].f ? ', Bund ' + ns[0].f : ''}${techText(ns[0]).replace(' · ', ', ')}. ` : '';
  $('lHint').textContent = L.mode === 'drill' ? (L.i ? 'Loslassen, Hand kurz weg, und noch einmal greifen und anschlagen.' : 'Greif den Akkord wie gezeigt und schlag alle markierten Saiten an.')
    : L.mode === 'grips' ? 'Greif den Akkord und schlag an. Die Pfeile zeigen dir, wie du umgreifst.'
    : how + (ns.length > 1 ? `Greif ${ns.length} Töne zusammen und schlag sie an.` : (L.mic ? 'Spiel ihn, es geht von selbst weiter.' : 'Dann auf Weiter tippen.'));
  if (L.mode !== 'notes') seek(Math.min(c.t + 0.05, (c.end ?? c.t + 0.1) - 0.01));
  L.stable = 0; L.stepAt = performance.now(); L.okFrames = 0;
}
function step(d) {
  L.i = Math.max(0, Math.min(L.list.length - 1, L.i + d)); showStep();
}
function hit() {
  L.hits++;
  const p = $('lpanel'); p.classList.remove('hit'); void p.offsetWidth; p.classList.add('hit');
  const fb = $('fb'); fb.classList.remove('hitflash'); void fb.offsetWidth; fb.classList.add('hitflash');
  if (L.i >= L.list.length - 1) {
    const secs = Math.round((Date.now() - L.t0) / 1000);
    $('lPos').textContent = L.mode === 'drill' ? `${L.cur.label} sitzt!` : 'Geschafft!';
    $('lHint').textContent = `${L.list.length} Töne in ${M.fmtTime(secs)}. Jetzt mit dem Tempo-Trainer im Zusammenhang üben?`;
    $('lProg').style.width = '100%';
    p.classList.add('done');
    const q = L.mic ? L.micHits / L.list.length : 0;
    record(L.pkey, r => { r.runs++; if (L.mic) r.stepBest = Math.max(r.stepBest || 0, q); });
    return;
  }
  step(1);
}
function playRef() {
  const c = L.list[L.i]; if (!c) return;
  const ac = ctx(); if (ac.state === 'suspended') ac.resume();
  const r = rate; rate = 1;
  c.notes.forEach((n, k) => pluck({ ...n, d: Math.max(0.5, Math.min(1.2, n.d)) }, ac.currentTime + 0.02 + k * 0.012));
  rate = r;
  L.mute = performance.now() + 1300; // eigenen Klang nicht als Treffer werten
}
// Tonhöhe per Autokorrelation (für Einzeltöne)
function detectPitch(b, sr, minHz = 70, minCorr = 0.6) {
  let rms = 0; for (let i = 0; i < b.length; i++) rms += b[i] * b[i];
  rms = Math.sqrt(rms / b.length);
  if (rms < 0.008) return { rms, f: 0 };
  const n = 2048, minL = Math.floor(sr / 1300), maxL = Math.floor(sr / minHz);
  let best = 0, bestL = 0;
  const c = new Float32Array(maxL + 2);
  for (let l = minL; l <= maxL + 1; l++) {
    let s = 0, e1 = 0, e2 = 0;
    for (let i = 0; i < n; i++) { const a = b[i], d = b[i + l]; s += a * d; e1 += a * a; e2 += d * d; }
    c[l] = s / Math.sqrt(e1 * e2 + 1e-9);
  }
  for (let l = minL + 1; l <= maxL; l++) if (c[l] > c[l - 1] && c[l] >= c[l + 1] && c[l] > best) { best = c[l]; bestL = l; }
  // erstes Maximum nahe am besten nehmen (vermeidet Oktave zu tief)
  for (let l = minL + 1; l <= maxL; l++) if (c[l] > c[l - 1] && c[l] >= c[l + 1] && c[l] > best * 0.9) { bestL = l; break; }
  if (best < minCorr || !bestL) return { rms, f: 0 };
  const y0 = c[bestL - 1], y1 = c[bestL], y2 = c[bestL + 1];
  const sh = (y0 - y2) / (2 * (y0 - 2 * y1 + y2) || 1);
  return { rms, f: sr / (bestL + sh) };
}
function chromaFromSpectrum(sr) {
  L.an.getFloatFrequencyData(L.fbuf);
  const binHz = sr / L.an.fftSize, ch = new Float32Array(12);
  for (let m = 40; m <= 88; m++) {
    const k = Math.round(M.midiToHz(m) / binHz);
    let v = -200; for (let j = k - 1; j <= k + 1; j++) v = Math.max(v, L.fbuf[j] ?? -200);
    ch[m % 12] += 10 ** (v / 20);
  }
  return ch;
}
// Zuhören im Lernmodus: erst einen Anschlag erkennen, dann prüfen, ob der richtige Ton/Griff klingt.
// So muss man nicht warten, bis die (verzerrte) Gitarre ganz still ist.
function listen() {
  L.raf = requestAnimationFrame(listen);
  if (!L.on || !L.an) return;
  const c = ctx(), sr = c.sampleRate, nowMs = performance.now();
  L.an.getFloatTimeDomainData(L.buf);
  let e = 0; for (let i = L.buf.length - 2048; i < L.buf.length; i++) e += L.buf[i] * L.buf[i];
  const rms = Math.sqrt(e / 2048);
  // Grundrauschen lernen (Interface-Brummen, verzerrter Verstärker)
  L.floor = L.floor ? (rms < L.floor ? rms : Math.min(0.05, L.floor * 1.003)) : Math.max(0.001, rms);
  $('lLevel').style.width = Math.min(100, rms * 900) + '%';
  if (rms > L.floor * 3 && rms > 0.004) L.lastSig = nowMs;
  // Anschläge in 256er-Schritten über die Ableitung (betont den Pick)
  const ct = c.currentTime, nNew = Math.min(L.buf.length - 1, Math.max(0, Math.round((ct - (L.lastCT || ct)) * sr)));
  L.lastCT = ct;
  const H = 256, hops = Math.floor(nNew / H);
  L.hopE = L.hopE || [];
  for (let j = 0; j < hops; j++) {
    const end = L.buf.length - (hops - 1 - j) * H; let he = 0;
    for (let i = end - H; i < end; i++) { const d = L.buf[i] - L.buf[i - 1]; he += d * d; }
    he = Math.sqrt(he / H);
    const hist = L.hopE, ref = hist.length ? Math.min(...hist.slice(-3)) : 0, mean = hist.length ? hist.reduce((x, y) => x + y, 0) / hist.length : 0;
    hist.push(he); if (hist.length > 8) hist.shift();
    if (he > 0.0012 && he > ref * 1.8 && he > mean * 1.25 && nowMs - (L.onAt || 0) > 90) L.onAt = nowMs;
  }
  // Ohne Signal seit 6 s: Hinweis
  if (L.mic && nowMs - (L.lastSig || L.micAt) > 6000 && !$('lpanel').classList.contains('done')) micState('quiet');
  else if (L.mic && L.micShown === 'quiet') micState('ok');
  if (nowMs < L.mute || $('lpanel').classList.contains('done')) return;
  const cur = L.list[L.i]; if (!cur) return;
  const ns = cur.notes.filter(n => n.s >= 0);
  if (rms < Math.max(0.004, L.floor * 2.5)) { L.okFrames = 0; return; }
  const { f } = detectPitch(L.buf, sr, 70, 0.45);
  const m = f ? 12 * Math.log2(f / 440) + 69 : 0;
  // Tonwechsel (Hammer-on, Pull-off, Slide) zählt wie ein neuer Anschlag
  if (m && L.lastM && Math.abs(m - L.lastM) >= 0.8) { L.mChg = (L.mChg || 0) + 1; if (L.mChg >= 2) { L.onAt = nowMs; L.mChg = 0; } } else L.mChg = 0;
  if (m) L.lastM = m;
  // nur Klang nach einem frischen Anschlag in diesem Schritt zählt
  const fresh = L.onAt && L.onAt > L.stepAt && nowMs - L.onAt < 900;
  let ok = false;
  if (ns.length === 1) {
    const tg = [ns[0].p, ns[0].p + (ns[0].bend || 0) * 2];
    if (m) {
      $('lHeard').textContent = 'Gehört: ' + M.noteName(Math.round(m));
      ok = tg.some(x => [0, 12, -12, 24].some(k => Math.abs(m - x - k) < 0.6));
    }
    if (!ok) {
      // verzerrt: Grundton oft schwach, dann über das Spektrum prüfen
      const ch = chromaFromSpectrum(sr), tot = ch.reduce((x, y) => x + y, 0) || 1, pc = ((tg[0] % 12) + 12) % 12;
      const top = ch.indexOf(Math.max(...ch));
      ok = top === pc && ch[pc] / tot > 0.2;
    }
  } else {
    const ch = chromaFromSpectrum(sr), tot = ch.reduce((x, y) => x + y, 0) || 1;
    const pcs = [...new Set(ns.map(n => n.p % 12))];
    const present = pcs.filter(pc => ch[pc] / tot > 0.08).length;
    $('lHeard').textContent = `Gehört: ${present} von ${pcs.length} Tönen`;
    ok = present >= Math.ceil(pcs.length * 0.7);
  }
  L.okFrames = ok && fresh ? (L.okFrames || 0) + 1 : 0;
  if (L.okFrames >= 3) { L.okFrames = 0; L.mute = nowMs + 150; L.micHits++; hit(); }
}
function micState(k, err) {
  const el = $('lMic'); if (!el) return;
  L.micShown = k;
  const nx = $('lNext');
  const auto = k === 'ok' || k === 'quiet';
  nx.classList.toggle('small', auto); nx.classList.toggle('pri', !auto);
  nx.textContent = auto ? 'Überspringen' : 'Weiter ▶';
  el.className = 'lmic ' + (k === 'ok' ? 'ok' : 'bad');
  const name = L.mic?.getAudioTracks()[0]?.label;
  el.innerHTML = k === 'ok' ? `🎙 Ich höre zu${name ? ' (' + esc(name) + ')' : ''}. Sobald du richtig spielst, geht es von selbst weiter.`
    : k === 'quiet' ? `🎙 Ich höre gerade nichts. Ist der richtige Eingang gewählt und der Pegel hoch genug?`
    : k === 'artifact' ? 'Hier in claude.ai ist kein Mikrofon erlaubt. Öffne die App vom Homescreen, dann geht es automatisch weiter.'
    : k === 'denied' ? `Mikrofon nicht erlaubt. iPhone: Einstellungen › Apps › Safari › Mikrofon › Fragen oder Erlauben, dann <button id="micRetry">Nochmal versuchen</button>`
    : `Mikrofon ließ sich nicht starten${err ? ' (' + esc(err) + ')' : ''}. <button id="micRetry">Nochmal versuchen</button>`;
  $('micRetry')?.addEventListener('click', openLearnMic);
}
async function openLearnMic() {
  if (!navigator.mediaDevices?.getUserMedia) { micState(window.claude ? 'artifact' : 'error', 'Browser gibt kein Mikrofon frei'); return; }
  if (window.claude) { micState('artifact'); return; }
  try {
    const c = ctx(); if (c.state === 'suspended') await c.resume();
    const st = await getInput();
    L.mic = st; L.an = c.createAnalyser(); L.an.fftSize = 4096; L.an.smoothingTimeConstant = 0;
    c.createMediaStreamSource(st).connect(L.an);
    L.buf = new Float32Array(L.an.fftSize); L.fbuf = new Float32Array(L.an.frequencyBinCount);
    L.floor = 0; L.hopE = []; L.lastCT = 0; L.micAt = performance.now(); L.lastSig = 0;
    micState('ok');
    if (!L.raf) listen();
  } catch (e) {
    L.mic = null;
    micState(e && (e.name === 'NotAllowedError' || e.name === 'SecurityError') ? 'denied' : 'error', e?.message);
  }
  showStep();
}
// Tempo-Trainer: Abschnitt in Schleife, jede Runde 10 % schneller
function startTrainer() {
  if (L.on) stopLearn(); if (P.on) stopPlay();
  L.trainer = true; L.round = 1;
  $('loop').checked = true;
  setRate(0.6);
  $('tStart').textContent = 'Trainer stoppen';
  enterFocus();
  $('lSub').textContent = 'Runde 1 · Tempo 60 %';
  seek(loopStart()); play();
}
function stopTrainer() {
  L.trainer = false; if (!L.on) exitFocus(); $('tStart').textContent = 'Tempo-Trainer';
  $('lSub').textContent = 'Übt den gewählten Abschnitt oder den ganzen Song.';
  stopPlayback();
}
function trainerLap() {
  if (!L.trainer) return;
  L.round++;
  const done = rate;
  record(partKey(), r => { if (L.round === 2) r.runs++; r.tempoRun = Math.max(r.tempoRun || 0, done); });
  const nr = Math.min(1, Math.round((rate + 0.1) * 10) / 10);
  setRate(nr);
  $('lSub').textContent = nr >= 1 ? `Runde ${L.round} · Originaltempo erreicht` : `Runde ${L.round} · Tempo ${Math.round(nr * 100)} %`;
}
function setRate(r) {
  const t = now(); rate = r; $('speed').value = String(r);
  if (hasAudio()) audio.playbackRate = r; else { posStart = t; clockStart = actx ? actx.currentTime : 0; }
  resetPtr(t);
}
$('lStart').addEventListener('click', () => startLearn());
$('gStart').addEventListener('click', startGrips);
$('lStop').addEventListener('click', stopLearn);
$('focusExit').addEventListener('click', () => { if (L.on) stopLearn(); if (L.trainer) stopTrainer(); if (P.on || !$('ppanel').hidden) stopPlay(); exitFocus(); });
document.addEventListener('keydown', e => { if (e.key === 'Escape' && document.body.classList.contains('focus')) $('focusExit').click(); });
$('lPrev').addEventListener('click', () => step(-1));
$('lNext').addEventListener('click', () => (L.i >= L.list.length - 1 ? hit() : step(1)));
$('lPlay').addEventListener('click', playRef);
$('tStart').addEventListener('click', () => (L.trainer ? stopTrainer() : startTrainer()));


// ---------- Auswahl: Riff, Solo, Akkordfolge oder einzelner Akkord ----------
function renderParts() {
  S.parts = M.segmentParts(S.clusters, S.chords);
  $('pick').hidden = !S.parts.length;
  $('parts').innerHTML = `<button class="pchip" data-all="1"><b>Ganzer Song</b><small>${M.fmtTime(0)}–${M.fmtTime(S.duration)}</small></button>` +
    S.parts.map((p, i) => `<button class="pchip ${p.type}" data-p="${i}"><b>${esc(p.label)}</b><small>${M.fmtTime(p.t)}–${M.fmtTime(p.end)}${p.names.length ? ' · ' + esc(p.names.slice(0, 4).join(' ')) : ''}</small></button>`).join('');
  const uniq = [...new Map(S.chords.map(c => [c.name, c])).values()];
  $('pchords').innerHTML = uniq.length ? uniq.map(c => `<button class="pchip cd" data-c="${esc(c.name)}"><b>${esc(c.name)}</b></button>`).join('') : '<small>Keine Akkorde erkannt.</small>';
  renderProg(); abText();
}
function selectPart(el) {
  document.querySelectorAll('#parts .pchip').forEach(b => b.classList.toggle('sel', b === el));
  if (el.dataset.all) { $('from').value = 0; $('to').value = ''; $('lSub').textContent = 'Gewählt: ganzer Song'; seek(0); return; }
  const p = S.parts[+el.dataset.p];
  $('from').value = Math.max(0, p.t - 0.1).toFixed(1); $('to').value = p.end.toFixed(1);
  $('lSub').textContent = `Gewählt: ${p.label} (${M.fmtTime(p.t)}–${M.fmtTime(p.end)}). ` + (p.type === 'chord' ? 'Tipp: „Griffe üben“.' : 'Tipp: „Schritt für Schritt üben“.');
  seek(p.t);
}
$('parts').addEventListener('click', e => { const b = e.target.closest('.pchip'); if (b) { if (L.on) stopLearn(); if (L.trainer) stopTrainer(); if (P.on) stopPlay(); selectPart(b); abText(); renderProg(); } });
$('pchords').addEventListener('click', e => { const b = e.target.closest('.pchip'); if (b) startChordDrill(b.dataset.c); });

// ---------- A/B-Schleife ----------
function abText() { const a = loopStart(), b = loopEnd(); $('abTxt').textContent = (a > 0 || b < S.duration) ? `${M.fmtTime(a)}–${M.fmtTime(b)}` : ''; }
$('setA').addEventListener('click', () => { const t = now(); $('from').value = t.toFixed(1); if (loopEnd() <= t) $('to').value = ''; $('loop').checked = true; abText(); });
$('setB').addEventListener('click', () => { const t = now(); if (t > loopStart() + 0.2) { $('to').value = t.toFixed(1); $('loop').checked = true; seek(loopStart()); } abText(); });
['from', 'to'].forEach(id => $(id).addEventListener('change', abText));

// ---------- Stimmgerät ----------
var T = { on: false, st: null, an: null, buf: null, raf: 0, hist: [], good: new Set(), okSince: 0 };
function tunerStrings() {
  const open = M.TUNINGS[tunSel.value || S.tuning || 'standard'].open;
  $('tStrings').innerHTML = open.map((m, s) => `<button data-s="${s}" aria-label="${6 - s}. Saite ${M.noteName(m)} vorspielen"><span>${M.noteName(m)}</span><small>${6 - s}. Saite</small></button>`).join('');
  return open;
}
(function ticks() {
  let h = '';
  for (let c = -50; c <= 50; c += 5) {
    const a = c / 50 * 60 * Math.PI / 180, r1 = 180, r2 = c % 25 ? 168 : 156;
    h += `<line class="tick${c ? '' : ' mid'}" x1="${200 + Math.sin(a) * r1}" y1="${210 - Math.cos(a) * r1}" x2="${200 + Math.sin(a) * r2}" y2="${210 - Math.cos(a) * r2}"/>`;
  }
  $('tTicks').innerHTML = h;
})();
async function openTuner() {
  if (L.on) stopLearn(); if (L.trainer) stopTrainer(); if (typeof P !== 'undefined' && P.on) stopPlay();
  stopPlayback();
  T.good = new Set(); T.hist = [];
  tunerStrings();
  $('tuner').hidden = false; $('tuner').classList.remove('ok');
  $('tNote').textContent = '–'; $('tNeedle').style.transform = 'rotate(0deg)';
  $('tClose').focus();
  if (!canMic) { $('tInfo').textContent = 'Hier ist kein Mikrofon erlaubt. Öffne die App vom Homescreen (GitHub-Pages-Version), dann geht das Stimmgerät.'; return; }
  $('tInfo').textContent = 'Schlag eine Saite an.';
  try {
    const c = ctx(); if (c.state === 'suspended') await c.resume();
    T.st = await getInput();
    T.an = c.createAnalyser(); T.an.fftSize = 8192;
    c.createMediaStreamSource(T.st).connect(T.an);
    T.buf = new Float32Array(T.an.fftSize);
    const tr = T.st.getAudioTracks()[0];
    $('tSrc').textContent = 'Eingang: ' + (tr?.label || 'Standard');
    T.on = true; tunerTick();
  } catch (e) { $('tInfo').textContent = 'Kein Zugriff auf das Mikrofon oder Interface. Bitte in den Einstellungen erlauben.'; }
}
function closeTuner() {
  T.on = false; cancelAnimationFrame(T.raf); T.raf = 0;
  if (T.st) T.st.getTracks().forEach(t => t.stop()); T.st = null;
  $('tuner').hidden = true; document.querySelector('.tabbar [data-tab="tune"]')?.focus();
}
function tunerTick() {
  T.raf = requestAnimationFrame(tunerTick);
  if (!T.on || (T.k = (T.k || 0) + 1) % 2) return;
  T.an.getFloatTimeDomainData(T.buf);
  const sr = ctx().sampleRate;
  const { rms, f } = detectPitch(T.buf, sr, 60);
  $('tLevel').style.width = Math.min(100, rms * 900) + '%';
  if (!f) { if (rms < 0.006) T.hist = []; return; }
  T.hist.push(f); if (T.hist.length > 5) T.hist.shift();
  const fm = [...T.hist].sort((a, b) => a - b)[T.hist.length >> 1];
  const m = 12 * Math.log2(fm / 440) + 69;
  const open = M.TUNINGS[tunSel.value || S.tuning || 'standard'].open;
  // nächste Saite der Stimmung (bei tiefem Ton nahe einer Saite), sonst nächster Halbton
  let s = 0; open.forEach((o, i) => { if (Math.abs(m - o) < Math.abs(m - open[s])) s = i; });
  const target = Math.abs(m - open[s]) <= 2.5 ? open[s] : Math.round(m);
  const cents = Math.max(-50, Math.min(50, (m - target) * 100));
  $('tNeedle').style.transform = `rotate(${cents / 50 * 60}deg)`;
  $('tNote').innerHTML = `${M.noteName(target)}<sub>${Math.floor(target / 12) - 1}</sub>`;
  const ok = Math.abs(cents) < 5;
  $('tuner').classList.toggle('ok', ok);
  $('tInfo').textContent = ok ? 'Sauber gestimmt!' : `${Math.abs(Math.round(cents))} Cent ${cents < 0 ? 'zu tief, etwas fester drehen' : 'zu hoch, etwas lockern'} · ${fm.toFixed(1)} Hz`;
  document.querySelectorAll('#tStrings button').forEach((b, i) => b.classList.toggle('near', target === open[i]));
  if (ok && target === open[s]) {
    if (!T.okSince) T.okSince = performance.now();
    if (performance.now() - T.okSince > 600) { T.good.add(s); $('tStrings').children[s]?.classList.add('good'); }
  } else T.okSince = 0;
}
$('tStrings').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  const open = M.TUNINGS[tunSel.value || S.tuning || 'standard'].open, ac = ctx();
  if (ac.state === 'suspended') ac.resume();
  const r = rate; rate = 1; pluck({ p: open[+b.dataset.s], d: 1.6, a: 0.8 }, ac.currentTime + 0.02); rate = r;
  T.hist = [];
});
$('tunerBtn').addEventListener('click', openTuner);
$('tunerBtn2').addEventListener('click', openTuner);
$('tClose').addEventListener('click', closeTuner);
document.addEventListener('keydown', e => { if (e.key === 'Escape' && T.on) closeTuner(); });

// ---------- Fortschritt ----------
const PKEY = 'riffleser.progress.v1';
let PROG = (() => { try { return JSON.parse(localStorage.getItem(PKEY) || '{}'); } catch { return {}; } })();
const saveProg = () => { try { localStorage.setItem(PKEY, JSON.stringify(PROG)); } catch {} };
const songKey = () => S.savedId || ('t:' + (S.title || 'Riff') + '|' + Math.round(S.duration || 0));
function partKey() {
  const sel = document.querySelector('#parts .pchip.sel');
  if (sel && sel.dataset.p != null) { const p = S.parts[+sel.dataset.p]; if (p) return 'p:' + p.type + ':' + p.t.toFixed(1); }
  return 'all';
}
function partLabel(k) {
  if (k === 'all') return 'Ganzer Song';
  if (k.startsWith('c:')) return 'Akkord ' + k.slice(2);
  const p = S.parts.find(p => 'p:' + p.type + ':' + p.t.toFixed(1) === k);
  return p ? p.label : 'Teil';
}
function level(r) {
  if (!r) return 0;
  const clean = (r.stepBest || 0) >= 0.9 || (r.playBest || 0) >= 0.8;
  if (clean && ((r.playBestFull || 0) >= 0.85 || (r.tempo || 0) >= 1)) return 3;
  if (clean) return 2;
  return r.runs ? 1 : 0;
}
const LVL = ['', 'Geübt', 'Sauber', 'Sitzt'];
function record(k, fn) {
  const sk = songKey();
  const song = PROG[sk] || (PROG[sk] = {});
  const r = song[k] || (song[k] = { runs: 0 });
  const before = level(r);
  fn(r); r.last = Date.now();
  song._n = S.parts.length + 1; song._name = S.title;
  saveProg();
  const after = level(r);
  if (after > before && after >= 2) celebrate(`${partLabel(k)}: ${LVL[after]} ${'★'.repeat(after)}`, after === 3 ? 'Im Originaltempo. Stark!' : 'Sauber gespielt. Weiter so!');
  renderProg();
}
function celebrate(txt, sub) {
  const d = document.createElement('div'); d.className = 'lvlup'; d.setAttribute('role', 'status');
  d.innerHTML = `${esc(txt)}<small>${esc(sub)}</small>`;
  document.body.appendChild(d); setTimeout(() => d.remove(), 2700);
}
function renderProg() {
  const song = PROG[songKey()] || {};
  // Abzeichen an den Teil-Chips
  document.querySelectorAll('#parts .pchip').forEach(b => {
    b.querySelector('.lvl')?.remove();
    const k = b.dataset.all ? 'all' : (S.parts[+b.dataset.p] ? 'p:' + S.parts[+b.dataset.p].type + ':' + S.parts[+b.dataset.p].t.toFixed(1) : '');
    const l = level(song[k]);
    if (l) { const i = document.createElement('span'); i.className = 'lvl l' + l; i.textContent = '★'.repeat(l); i.title = LVL[l]; b.appendChild(i); }
  });
  document.querySelectorAll('#pchords .pchip').forEach(b => {
    b.querySelector('.lvl')?.remove();
    const l = level(song['c:' + b.dataset.c]);
    if (l) { const i = document.createElement('span'); i.className = 'lvl l' + l; i.textContent = '★'.repeat(l); b.appendChild(i); }
  });
  const keys = Object.keys(song).filter(k => !k.startsWith('_'));
  if (!keys.length) { $('plist').innerHTML = '<small>Noch nichts geübt. Nach jedem Durchgang siehst du hier, was schon sitzt.</small>'; return; }
  $('plist').innerHTML = keys.map(k => {
    const r = song[k], l = level(r);
    const q = Math.max(r.stepBest || 0, r.playBest || 0);
    const parts = [`${r.runs}× geübt`];
    if (r.playBest != null) parts.push(`Treffer ${Math.round(r.playBest * 100)} %`);
    if (r.tempo) parts.push(`sauber bei ${Math.round(r.tempo * 100)} %`);
    if (r.tempoRun) parts.push(`Trainer bis ${Math.round(r.tempoRun * 100)} %`);
    return `<div class="prow"><b>${esc(partLabel(k))} ${l ? '<span title="' + LVL[l] + '">' + '★'.repeat(l) + '</span>' : ''}</b><span class="pbar" aria-label="${Math.round(q * 100)} Prozent sauber"><i style="width:${Math.round(q * 100)}%"></i></span><small>${esc(parts.join(' · '))}</small></div>`;
  }).join('');
}
function progSummary(id, name, dur) {
  const song = PROG[id] || PROG['t:' + name + '|' + Math.round(dur || 0)];
  if (!song) return '';
  const ks = Object.keys(song).filter(k => !k.startsWith('_'));
  const clean = ks.filter(k => level(song[k]) >= 2).length;
  return ks.length ? ` · ${clean} von ${ks.length} geübten Teilen sauber` : '';
}

// ---------- Mitspielen mit Live-Feedback ----------
var P = { on: false, st: null, an: null, buf: null, fbuf: null, raf: 0, frames: [], onsets: [], ev: [], ei: 0, lat: 0, combo: 0, best: 0, res: null, lastF: 0, fStable: 0 };
const JUDGE = { perfect: ['Perfekt!', '#5fd3b0'], good: ['Gut', '#9be37a'], early: ['Zu früh', '#ffd36b'], late: ['Zu spät', '#ffd36b'], wrong: ['Daneben', '#ff6a4a'], miss: ['Verpasst', '#9a8070'] };
async function startPlay() {
  if (L.on) stopLearn(); if (L.trainer) stopTrainer();
  stopPlayback();
  if (!canMic) { $('lSub').textContent = 'Mitspielen braucht das Mikrofon oder Interface. Das geht in der Homescreen-Version (GitHub Pages).'; return; }
  const a = loopStart(), b = loopEnd();
  P.ev = S.clusters.filter(c => c.t >= a - 0.01 && c.t < b && c.notes.some(n => n.s >= 0));
  if (!P.ev.length) return;
  S.clusters.forEach(c => delete c.judge);
  P.ei = 0; P.frames = []; P.onsets = []; P.hopE = []; P.lastCT = 0; P.lastF = 0; P.combo = 0; P.best = 0; P.pkey = partKey();
  P.res = { perfect: 0, good: 0, early: 0, late: 0, wrong: 0, miss: 0, dts: [] };
  try {
    const c = ctx(); if (c.state === 'suspended') await c.resume();
    P.st = await getInput();
    P.an = c.createAnalyser(); P.an.fftSize = 4096; P.an.smoothingTimeConstant = 0;
    c.createMediaStreamSource(P.st).connect(P.an);
    P.buf = new Float32Array(P.an.fftSize); P.fbuf = new Float32Array(P.an.frequencyBinCount);
    const set = P.st.getAudioTracks()[0]?.getSettings?.() || {};
    P.lat = (c.outputLatency || 0) + (c.baseLatency || 0) + (set.latency || 0.01);
  } catch { $('lSub').textContent = 'Kein Zugriff auf Mikrofon oder Interface.'; return; }
  P.on = true; P.started = false;
  $('ppanel').hidden = false; $('ppanel').classList.remove('done');
  enterFocus();
  if (document.body.classList.contains('focus')) $('fright').insertBefore($('ppanel'), $('fright').querySelector('.learn'));
  $('pStart').textContent = 'Mitspielen stoppen';
  pHud(null);
  $('pRes').hidden = true;
  // Einzählen: 3 Klicks im aktuellen Tempo
  seek(a);
  const ac = ctx(), beat = 0.5 / rate;
  for (let k = 0; k < 3; k++) { const o = ac.createOscillator(), g = ac.createGain(); o.frequency.value = k === 2 ? 1500 : 1000; g.gain.setValueAtTime(0.2, ac.currentTime + k * beat); g.gain.exponentialRampToValueAtTime(0.0001, ac.currentTime + k * beat + 0.08); o.connect(g); g.connect(ac.destination); o.start(ac.currentTime + k * beat); o.stop(ac.currentTime + k * beat + 0.1); }
  $('pBig').textContent = '3 · 2 · 1';
  setTimeout(async () => { if (!P.on) return; await play(); P.started = true; pTick(); }, 3 * beat * 1000);
}
function stopPlay() {
  P.on = false; cancelAnimationFrame(P.raf); P.raf = 0;
  if (P.st) P.st.getTracks().forEach(t => t.stop()); P.st = null;
  stopPlayback();
  $('pStart').textContent = 'Mitspielen';
  $('ppanel').hidden = true; $('learn').appendChild($('ppanel'));
  if (!L.on && !L.trainer) exitFocus();
  hwDirty = true;
}
function songNow() { return now() - (P.lat + 0.012) * rate; }
function pTick() {
  P.raf = requestAnimationFrame(pTick);
  if (P.on && P.started && !playing) { finishPlay(); return; }
  if (!P.on || !playing) return;
  const sr = ctx().sampleRate;
  P.an.getFloatTimeDomainData(P.buf);
  let e = 0; for (let i = P.buf.length - 1024; i < P.buf.length; i++) e += P.buf[i] * P.buf[i];
  const rms = Math.sqrt(e / 1024);
  const ts = songNow();
  const { f } = rms > 0.01 ? detectPitch(P.buf.subarray(P.buf.length - 2900), sr) : { f: 0 };
  let ch = null;
  if (rms > 0.01) {
    P.an.getFloatFrequencyData(P.fbuf);
    const binHz = sr / P.an.fftSize; ch = new Float32Array(12);
    for (let m = 40; m <= 88; m++) { const k = Math.round(M.midiToHz(m) / binHz); let v = -200; for (let j = k - 1; j <= k + 1; j++) v = Math.max(v, P.fbuf[j] ?? -200); ch[m % 12] += 10 ** (v / 20); }
  }
  const m = f ? 12 * Math.log2(f / 440) + 69 : 0;
  // Anschläge: neue Samples in 256er-Schritten, Energie der Ableitung (betont den Pick-Anschlag)
  const ct = ctx().currentTime, nNew = Math.min(P.buf.length - 1, Math.max(0, Math.round((ct - (P.lastCT || ct)) * sr)));
  P.lastCT = ct;
  let onset = false;
  const H = 256, hops = Math.floor(nNew / H);
  for (let j = 0; j < hops; j++) {
    const end = P.buf.length - (hops - 1 - j) * H; let he = 0;
    for (let i = end - H; i < end; i++) { const d = P.buf[i] - P.buf[i - 1]; he += d * d; }
    he = Math.sqrt(he / H);
    const hist = P.hopE, ref = hist.length ? Math.min(...hist.slice(-3)) : 0, mean = hist.length ? hist.reduce((a, b) => a + b, 0) / hist.length : 0;
    hist.push(he); if (hist.length > 8) hist.shift();
    const lastOn = P.onsets[P.onsets.length - 1], tt = ts - ((hops - 1 - j) * H / sr) * rate;
    if (he > 0.002 && he > ref * 1.9 && he > mean * 1.3 && (!lastOn || tt - lastOn.t > 0.07 * rate)) { P.onsets.push({ t: tt, used: false }); onset = true; }
  }
  const lastOn = P.onsets[P.onsets.length - 1];
  // Tonwechsel ohne neuen Anschlag (Hammer-on, Pull-off, Slide) zählt auch als Einsatz
  if (!onset && m && P.lastF && Math.abs(m - P.lastF) >= 0.8) { P.fStable++; if (P.fStable >= 2 && (!lastOn || ts - lastOn.t > 0.07 * rate)) { P.onsets.push({ t: ts - 0.03 * rate, used: false }); P.fStable = 0; } } else if (m) P.fStable = 0;
  if (m) P.lastF = m;
  P.frames.push({ t: ts, rms, m, ch });
  if (P.frames.length > 400) P.frames.splice(0, 100);
  if (P.onsets.length > 200) P.onsets.splice(0, 50);
  $('pLevel').style.width = Math.min(100, rms * 900) + '%';
  // fällige Ereignisse bewerten
  while (P.ei < P.ev.length) {
    const c = P.ev[P.ei], nx = P.ev[P.ei + 1], pv = P.ev[P.ei - 1];
    const wR = Math.min(0.22 * rate, nx ? (nx.t - c.t) * 0.6 : 1), wL = Math.min(0.22 * rate, pv ? (c.t - pv.t) * 0.6 : 1);
    if (ts < c.t + wR + 0.15 * rate) break;
    judge(c, wL, wR); P.ei++;
  }
}
function pitchOk(c, frames) {
  const ns = c.notes.filter(n => n.s >= 0);
  if (ns.length === 1) {
    const tg = [ns[0].p, ns[0].p + (ns[0].bend || 0) * 2];
    return frames.some(fr => fr.m && tg.some(x => [0, 12, -12].some(k => Math.abs(fr.m - x - k) < 0.6)));
  }
  const pcs = [...new Set(ns.map(n => n.p % 12))];
  return frames.some(fr => { if (!fr.ch) return false; const tot = fr.ch.reduce((a, b) => a + b, 0) || 1; return pcs.filter(pc => fr.ch[pc] / tot > 0.08).length >= Math.ceil(pcs.length * 0.7); });
}
function judge(c, wL, wR) {
  const cands = P.onsets.filter(o => !o.used && o.t >= c.t - wL && o.t <= c.t + wR);
  let k, dt = null;
  if (cands.length) {
    const o = cands.reduce((a, b) => (Math.abs(b.t - c.t) < Math.abs(a.t - c.t) ? b : a));
    const fr = P.frames.filter(x => x.t >= o.t - 0.01 && x.t <= o.t + 0.16 * rate);
    if (pitchOk(c, fr)) {
      o.used = true; dt = (o.t - c.t) / rate;
      const a = Math.abs(dt);
      k = a < 0.05 ? 'perfect' : a < 0.1 ? 'good' : dt < 0 ? 'early' : 'late';
    } else k = 'wrong';
  } else {
    // gebundene Töne ohne hörbaren Anschlag: richtige Tonhöhe im Fenster reicht
    // nur wenn der Ton vorher nicht schon klang (sonst würde ein liegender Ton alles treffen)
    const fr = P.frames.filter(x => x.t >= c.t - wL && x.t <= c.t + wR);
    const before = P.frames.filter(x => x.t >= c.t - wL - 0.15 * rate && x.t < c.t - wL);
    k = fr.some(x => x.rms > 0.01) && pitchOk(c, fr) && !pitchOk(c, before) ? 'good' : 'miss';
  }
  P.res[k]++; if (dt != null) P.res.dts.push(dt);
  c.judge = { k, at: performance.now(), dt };
  const hitK = k !== 'wrong' && k !== 'miss';
  P.combo = hitK ? P.combo + 1 : 0; P.best = Math.max(P.best, P.combo);
  pHud(k, dt);
  if (k === 'perfect') { const fb = $('fb'); fb.classList.remove('hitflash'); void fb.offsetWidth; fb.classList.add('hitflash'); }
}
function pStats() {
  const r = P.res, tot = r.perfect + r.good + r.early + r.late + r.wrong + r.miss;
  const hits = r.perfect + r.good + r.early + r.late;
  const avg = r.dts.length ? r.dts.reduce((a, b) => a + b, 0) / r.dts.length : 0;
  return { tot, hits, q: tot ? hits / tot : 0, tq: hits ? (r.perfect + r.good) / hits : 0, avg };
}
function pHud(k, dt) {
  const st = pStats();
  $('pQ').textContent = st.tot ? Math.round(st.q * 100) + ' %' : '–';
  $('pCombo').textContent = P.combo > 1 ? `${P.combo}er-Serie` : '';
  $('pCombo').classList.toggle('fire', P.combo >= 8);
  if (!k) { $('pBig').textContent = 'Los gehts'; $('pBig').style.color = ''; $('pNeedle').style.left = '50%'; return; }
  const [txt, col] = JUDGE[k];
  const b = $('pBig'); b.textContent = txt; b.style.color = col; b.classList.remove('pop'); void b.offsetWidth; b.classList.add('pop');
  if (dt != null) $('pNeedle').style.left = (50 + Math.max(-1, Math.min(1, dt / 0.2)) * 46) + '%';
  if (P.combo && P.combo % 10 === 0) { const p = $('ppanel'); p.classList.remove('hit'); void p.offsetWidth; p.classList.add('hit'); }
}
function finishPlay() {
  if (!P.on) return; P.started = false;
  // restliche Ereignisse noch bewerten
  while (P.ei < P.ev.length) { judge(P.ev[P.ei], 0.2 * rate, 0.2 * rate); P.ei++; }
  stopPlayback(); cancelAnimationFrame(P.raf); P.raf = 0;
  const st = pStats(), r = P.res;
  $('ppanel').classList.add('done');
  $('pBig').textContent = st.q >= 0.9 ? 'Stark gespielt!' : st.q >= 0.7 ? 'Gut dabei!' : 'Weiter üben!';
  $('pBig').style.color = st.q >= 0.7 ? '#5fd3b0' : '#ffd36b';
  const tend = Math.abs(st.avg) < 0.025 ? 'Dein Timing sitzt im Schnitt genau.' : `Du bist im Schnitt ${Math.round(Math.abs(st.avg) * 1000)} ms ${st.avg < 0 ? 'zu früh' : 'zu spät'}.`;
  $('pRes').hidden = false;
  $('pRes').innerHTML = `<b>${st.hits} von ${st.tot} getroffen (${Math.round(st.q * 100)} %)</b><span>Perfekt ${r.perfect} · Gut ${r.good} · Zu früh ${r.early} · Zu spät ${r.late} · Daneben ${r.wrong} · Verpasst ${r.miss}</span><span>Längste Serie: ${P.best} · Tempo ${Math.round(rate * 100)} % · ${tend}</span>`;
  const q = st.q, tmp = rate;
  record(P.pkey, rec => { rec.runs++; rec.playBest = Math.max(rec.playBest || 0, q); if (tmp >= 1) rec.playBestFull = Math.max(rec.playBestFull || 0, q); if (q >= 0.8) rec.tempo = Math.max(rec.tempo || 0, tmp); });
  if (P.st) P.st.getTracks().forEach(t => t.stop()); P.st = null;
  P.on = false; $('pStart').textContent = 'Mitspielen';
}
$('pStart').addEventListener('click', () => (P.on ? stopPlay() : startPlay()));
$('pAgain').addEventListener('click', () => { $('ppanel').hidden = true; startPlay(); });
$('pStop').addEventListener('click', stopPlay);

// ---------- Gemerkte Stellen (vom iPhone-Kurzbefehl) ----------
const MKEY = 'riffleser.marks.v1';
let marks = (() => { try { return JSON.parse(localStorage.getItem(MKEY) || '[]'); } catch { return []; } })();
const saveMarks = () => { try { localStorage.setItem(MKEY, JSON.stringify(marks)); } catch {} };
const norm = x => String(x || '').toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g, '').replace(/\(.*?\)|\[.*?\]/g, ' ').replace(/[^a-z0-9]+/g, ' ').trim();
function parsePos(x) {
  x = String(x || '').trim().replace(',', '.');
  if (!x) return null;
  const m = x.match(/^(\d+)[:.](\d{1,2})(?:[.:](\d+))?$/);
  if (m) return +m[1] * 60 + +m[2];
  const n = parseFloat(x); return isFinite(n) && n >= 0 ? n : null;
}
function addMark(m, quiet) {
  if (!m.title) return false;
  const dup = marks.find(x => norm(x.title) === norm(m.title) && norm(x.artist) === norm(m.artist) && (x.pos ?? -1) === (m.pos ?? -1));
  if (dup) return false;
  marks.unshift({ id: 'm' + Date.now().toString(36) + Math.random().toString(36).slice(2, 5), title: m.title.trim(), artist: (m.artist || '').trim(), pos: m.pos ?? null, at: m.at || Date.now(), done: false });
  saveMarks(); renderMarks();
  if (!quiet) $('markMsg').textContent = `Gemerkt: ${m.title}${m.pos != null ? ' bei ' + M.fmtTime(m.pos) : ''}`;
  return true;
}
// Zeilen der Merkliste: „Titel | Interpret | Stelle | Datum“ (Stelle und Datum dürfen fehlen)
function importMarks(text) {
  let n = 0;
  for (const line of text.split(/\r?\n/)) {
    const f = line.split(/\s*[|\t]\s*/);
    if (!f[0] || !f[0].trim()) continue;
    const at = Date.parse(f[3] || '') || undefined;
    if (addMark({ title: f[0], artist: f[1], pos: parsePos(f[2]), at }, true)) n++;
  }
  return n;
}
function renderMarks() {
  const box = $('marks');
  if (!marks.length) { box.innerHTML = '<div class="empty">Noch keine Stelle gemerkt.</div>'; return; }
  box.innerHTML = marks.map(m => `<div class="item${m.done ? ' done' : ''}"><span class="pos">${m.pos != null ? esc(M.fmtTime(m.pos)) : '–'}</span><span class="nm">${esc(m.title)}<br><small>${esc(m.artist || 'Interpret unbekannt')} · gemerkt am ${esc(new Date(m.at).toLocaleDateString('de-DE'))}</small></span>
    <button data-mload="${esc(m.id)}">Song laden</button><button data-mpos="${esc(m.id)}" aria-label="Stelle für ${esc(m.title)} ändern">Stelle</button><button data-mdel="${esc(m.id)}" aria-label="${esc(m.title)} aus der Merkliste löschen">Löschen</button></div>`).join('');
}
let pendingMark = null, offered = null;
function matchMark() {
  const t = norm(S.title); if (t.length < 2) return null;
  return marks.find(m => { const mt = norm(m.title); return mt.length >= 2 && (t.includes(mt) || mt.includes(t)); }) || null;
}
function offerMark() {
  const m = pendingMark || matchMark();
  pendingMark = null;
  if (!m) { $('markbar').hidden = true; return; }
  offered = m;
  $('markTxt').textContent = m.pos != null ? `Gemerkt: „${m.title}“ bei ${M.fmtTime(m.pos)}.` : `„${m.title}“ steht auf deiner Merkliste, aber ohne Stelle.`;
  $('markGo').textContent = m.pos != null ? 'Hinspringen' : 'Stelle setzen';
  $('markbar').hidden = false;
}
function jumpMark(m) {
  if (m.pos == null) {
    const v = parsePos(prompt(`Bei welcher Stelle in „${m.title}“? (z. B. 1:23)`, M.fmtTime(now())));
    if (v == null) return; m.pos = v; saveMarks(); renderMarks();
  }
  const a = Math.max(0, m.pos - 2), b = Math.min(S.duration, m.pos + 12);
  $('from').value = a.toFixed(1); $('to').value = b.toFixed(1); $('loop').checked = true;
  document.querySelectorAll('#parts .pchip').forEach(x => x.classList.remove('sel'));
  $('lSub').textContent = `Gewählt: gemerkte Stelle ${M.fmtTime(m.pos)} (${M.fmtTime(a)}–${M.fmtTime(b)})`;
  seek(a); abText(); renderProg();
  m.done = true; saveMarks(); renderMarks();
  $('markbar').hidden = true;
  if (m.pos > S.duration) $('markTxt').textContent = 'Die gemerkte Stelle liegt hinter dem Ende dieser Datei.';
  $('top').scrollIntoView({ behavior: 'smooth' });
}
$('markGo').addEventListener('click', () => offered && jumpMark(offered));
$('markNo').addEventListener('click', () => { $('markbar').hidden = true; });
$('markAddBtn').addEventListener('click', () => { $('markAdd').hidden = !$('markAdd').hidden; if (!$('markAdd').hidden) $('mT').focus(); });
$('markAdd').addEventListener('submit', e => {
  e.preventDefault();
  if (addMark({ title: $('mT').value, artist: $('mA').value, pos: parsePos($('mP').value) })) { $('mT').value = $('mA').value = $('mP').value = ''; $('markAdd').hidden = true; }
});
$('markFile').addEventListener('change', async e => {
  const f = e.target.files[0]; if (!f) return;
  const n = importMarks(await f.text());
  $('markMsg').textContent = n ? `${n} neue Stelle${n === 1 ? '' : 'n'} übernommen.` : 'Keine neuen Einträge in der Datei.';
  e.target.value = '';
});
$('marks').addEventListener('click', e => {
  const l = e.target.closest('[data-mload]'), p = e.target.closest('[data-mpos]'), d = e.target.closest('[data-mdel]');
  if (l) {
    const m = marks.find(x => x.id === l.dataset.mload); if (!m) return;
    // schon gespeichertes Riff zu diesem Song? Dann das öffnen, sonst Datei wählen lassen
    const r = lib.find(x => { const a = norm(x.name), b = norm(m.title); return a && b && (a.includes(b) || b.includes(a)); });
    pendingMark = m;
    if (r) document.querySelector(`[data-open="${CSS.escape(r.id)}"]`)?.click();
    else { $('markMsg').textContent = `Wähle jetzt die Datei von „${m.title}“ oder nimm den Song auf.`; $('file').click(); }
  }
  if (p) {
    const m = marks.find(x => x.id === p.dataset.mpos); if (!m) return;
    const v = parsePos(prompt(`Stelle in „${m.title}“ (z. B. 1:23):`, m.pos != null ? M.fmtTime(m.pos) : ''));
    if (v != null) { m.pos = v; saveMarks(); renderMarks(); }
  }
  if (d) { marks = marks.filter(x => x.id !== d.dataset.mdel); saveMarks(); renderMarks(); }
});
// Link vom Kurzbefehl: …/?merk=1&t=Titel&a=Interpret&pos=83
(function fromUrl() {
  const q = new URLSearchParams(location.search);
  if (!q.has('merk') && !q.has('t')) return;
  const ok = addMark({ title: q.get('t') || q.get('title') || '', artist: q.get('a') || q.get('artist') || '', pos: parsePos(q.get('pos')) });
  history.replaceState(null, '', location.pathname);
  if (q.get('t')) setTimeout(() => celebrate(ok ? 'Stelle gemerkt' : 'Schon auf der Merkliste', `${q.get('t')}${q.get('a') ? ' · ' + q.get('a') : ''}`), 600);
})();
renderMarks();


// ---------- Bereiche (Tab-Leiste unten) ----------
function moveTabInd() {
  const cur = document.querySelector('.tabbar button[aria-current="page"]'), ind = $('tabind');
  if (!cur || !ind) return;
  ind.style.left = cur.offsetLeft + 'px'; ind.style.width = cur.offsetWidth + 'px';
}
function setTab(t) {
  if (t === 'tune') { openTuner(); return; }
  if (document.body.dataset.tab === t) return;
  document.body.dataset.tab = t;
  document.querySelectorAll('.tabbar button').forEach(b => { if (b.dataset.tab === t) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current'); });
  moveTabInd();
  window.scrollTo({ top: 0 });
  if (t === 'song') setTimeout(() => { hwRO.disconnect(); hwRO.observe(hw); hwDirty = true; }, 30);
}
document.body.dataset.tab = 'song';
$('tabbar').addEventListener('click', e => { const b = e.target.closest('button[data-tab]'); if (b) setTab(b.dataset.tab); });
addEventListener('resize', moveTabInd);
requestAnimationFrame(moveTabInd);
// ---------- Datei laden ----------
async function openFile(file) {
  if (!file) return;
  stopPlayback();
  setStatus(true, 'Datei wird gelesen …', 0.01);
  try {
    const buf = await file.arrayBuffer();
    S.decoded = await decode(buf);
  } catch (e) {
    setStatus(true, 'Diese Datei konnte nicht gelesen werden. Versuch MP3, WAV oder M4A.', 0); return;
  }
  if (S.audioUrl) URL.revokeObjectURL(S.audioUrl);
  if (canIsolate) $('guitarWrap').hidden = false;
  S.audioUrl = URL.createObjectURL(file); S.guitarBlob = null; audioOffset = 0; $('guitarOnly').checked = false;
  audio.src = S.audioUrl;
  S.title = (file.name || 'Aufnahme').replace(/\.[^.]+$/, '');
  $('rname').value = S.title;
  $('from').value = 0; $('to').value = '';
  $('synth').checked = false; $('origWrap').hidden = false;
  if (S.decoded.duration > 90) $('to').value = '';
  await analyze();
}
$('file').addEventListener('change', e => openFile(e.target.files[0]));
const drop = document.body;
drop.addEventListener('dragover', e => { e.preventDefault(); $('drop').classList.add('over'); });
drop.addEventListener('dragleave', e => { if (e.target === document.body || !e.relatedTarget) $('drop').classList.remove('over'); });
drop.addEventListener('drop', e => { e.preventDefault(); $('drop').classList.remove('over'); openFile(e.dataTransfer.files[0]); });
$('rerun').addEventListener('click', () => {
  if (S.decoded) analyze();
  else if (S.notes.length) { loadResult({ notes: S.notes.map(n => ({ t: n.t, d: n.d, p: n.p, a: n.a, bend: n.bend, vib: n.vib })), duration: S.duration, tuning: tunSel.value, title: S.title }); }
});
tunSel.addEventListener('change', () => { $('rerun').disabled = !(S.decoded || S.notes.length); });

// ---------- Beispiel-Riff (synthetisch, Karplus-Strong) ----------
function demoAudio() {
  const sr = 44100, open = M.TUNINGS.standard.open;
  const ev = []; let t = 0.3;
  const q = 0.24;
  // Riff (eigene Komposition in E-Moll-Pentatonik)
  const riff = [[0, 0], [0, 3], [1, 0], [1, 2], [0, 3], [1, 0], [2, 0], [2, 2], [1, 2], [0, 3], [0, 0]];
  for (let r = 0; r < 2; r++) for (const [s, f] of riff) { ev.push({ t, p: open[s] + f, d: q * 0.95 }); t += q; }
  t += 0.3;
  // kleines Solo mit Bending
  const solo = [[3, 9], [4, 8], [4, 10], [5, 7], [5, 10], [5, 12, 1], [5, 10], [4, 10], [4, 8], [3, 9], [3, 7]];
  for (const [s, f, b] of solo) { ev.push({ t, p: open[s] + f, d: q * (b ? 3 : 1.1), bend: b }); t += b ? q * 3 : q; }
  t += 0.4;
  // Akkorde Em – C – G – D, angeschlagen
  const ch = { Em: [0, 2, 2, 0, 0, 0], C: [-1, 3, 2, 0, 1, 0], G: [3, 2, 0, 0, 0, 3], D: [-1, -1, 0, 2, 3, 2] };
  for (const name of ['Em', 'C', 'G', 'D']) {
    for (const hit of [0, 1]) {
      ch[name].forEach((f, s) => { if (f >= 0) ev.push({ t: t + s * 0.018, p: open[s] + f, d: 0.9 }); });
      t += 0.95;
    }
  }
  const N = Math.ceil((t + 1.5) * sr), out = new Float32Array(N);
  for (const e of ev) {
    const f0 = M.midiToHz(e.p), period = Math.round(sr / f0), buf = new Float32Array(period);
    for (let i = 0; i < period; i++) buf[i] = Math.random() * 2 - 1;
    const st = Math.floor(e.t * sr), len = Math.floor((e.d + 0.6) * sr);
    let idx = 0, prev = 0;
    for (let i = 0; i < len && st + i < N; i++) {
      let pos = idx;
      if (e.bend) {
        const k = Math.min(1, Math.max(0, (i / sr - 0.15) / 0.25)); // um einen Ganzton hochziehen
        pos = idx; buf.length; // Tonhöhe über Lesegeschwindigkeit
        const step = 2 ** (2 * k / 12);
        idx = (idx + step) % period;
      } else idx = (idx + 1) % period;
      const j = Math.floor(pos) % period, j2 = (j + 1) % period;
      const v = (buf[j] + buf[j2]) * 0.5 * 0.996;
      buf[j] = v;
      const damp = i > e.d * sr ? Math.exp(-(i - e.d * sr) / (0.05 * sr)) : 1;
      out[st + i] += (v * 0.6 + prev * 0.4) * 0.25 * damp; prev = v;
    }
  }
  let mx = 0; for (const v of out) mx = Math.max(mx, Math.abs(v));
  for (let i = 0; i < N; i++) out[i] = out[i] / (mx || 1) * 0.8;
  return { samples: out, sr };
}
function wavBlob(samples, sr) {
  const b = new ArrayBuffer(44 + samples.length * 2), v = new DataView(b);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, 'RIFF'); v.setUint32(4, 36 + samples.length * 2, true); w(8, 'WAVE'); w(12, 'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true);
  v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, 'data');
  v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, samples[i])) * 32767, true);
  return new Blob([b], { type: 'audio/wav' });
}
async function loadDemo() {
  try { await loadDemoInner(); } catch (e) { console.error(e); setStatus(true, 'Beispiel konnte nicht geladen werden: ' + (e.message || e), 0); $('demo').disabled = false; }
}
async function loadDemoInner() {
  stopPlayback();
  setStatus(true, 'Beispiel-Riff wird erzeugt …', 0.01);
  await new Promise(r => setTimeout(r, 30));
  const { samples, sr } = demoAudio();
  const blob = wavBlob(samples, sr);
  S.decoded = await decode(await blob.arrayBuffer());
  if (S.audioUrl) URL.revokeObjectURL(S.audioUrl);
  if (canIsolate) $('guitarWrap').hidden = false;
  S.audioUrl = URL.createObjectURL(blob); audio.src = S.audioUrl; S.guitarBlob = null; audioOffset = 0; $('guitarOnly').checked = false;
  S.title = 'Beispiel-Riff (synthetisch erzeugt)';
  $('rname').value = ''; $('from').value = 0; $('to').value = ''; tunSel.value = 'standard';
  $('origWrap').hidden = false;
  await analyze();
}
$('demo').addEventListener('click', loadDemo);


// ---------- Mikrofon-Aufnahme (nur wo der Browser es erlaubt) ----------
let recorder = null, recChunks = [], recStart = 0, recTimer = null, recStream = null;
const recBtn = $('rec');
const canRecord = !!(navigator.mediaDevices?.getUserMedia && window.MediaRecorder) && !window.claude;
if (canRecord) {
  recBtn.hidden = false; $('inWrap').hidden = false; listInputs();
  navigator.mediaDevices.addEventListener?.('devicechange', listInputs);
  $('input').addEventListener('change', async e => {
    try { localStorage.setItem(INKEY, e.target.value); } catch {}
    // läuft gerade der Lernmodus mit Mikrofon, sofort umschalten
    if (L.on && L.mic) { const i = L.i; L.mic.getTracks().forEach(t => t.stop()); L.mic = null; L.an = null; await startLearn(L.list, L.mode); L.i = i; showStep(); }
  });
}
async function startRec() {
  try {
    recStream = await getInput();
  } catch (e) { setStatus(true, 'Kein Zugriff aufs Mikrofon. Bitte in den Einstellungen erlauben.', 0); return; }
  stopPlayback();
  recChunks = [];
  recorder = new MediaRecorder(recStream);
  recorder.ondataavailable = e => { if (e.data.size) recChunks.push(e.data); };
  recorder.onstop = async () => {
    recStream.getTracks().forEach(t => t.stop());
    clearInterval(recTimer);
    recBtn.textContent = '● Aufnehmen'; recBtn.classList.remove('pri');
    const type = recorder.mimeType || recChunks[0]?.type || 'audio/mp4';
    const blob = new Blob(recChunks, { type });
    const d = new Date();
    const f = new File([blob], `Aufnahme ${d.toLocaleDateString('de-DE')} ${d.toLocaleTimeString('de-DE', { hour: '2-digit', minute: '2-digit' })}`, { type });
    recorder = null;
    await openFile(f);
  };
  recorder.start(1000);
  recStart = Date.now();
  recBtn.textContent = '■ Stopp 0:00'; recBtn.classList.add('pri');
  setStatus(true, 'Aufnahme läuft. Spiel den Song ab oder spiel selbst.', 0);
  recTimer = setInterval(() => { recBtn.textContent = '■ Stopp ' + M.fmtTime((Date.now() - recStart) / 1000); }, 500);
}
recBtn.addEventListener('click', () => (recorder ? recorder.stop() : startRec()));

// ---------- Speichern ----------
const LS = 'riffleser.saved.v1';
let db = null, uid = null, lib = [];
const packNotes = ns => ns.map(n => [n.t, n.d, n.p, n.a, n.bend || 0, n.vib || 0].join(',')).join(';');
const unpackNotes = s => (s ? s.split(';').map(r => { const [t, d, p, a, b, v] = r.split(',').map(Number); return { t, d, p, a, bend: b || 0, vib: v || 0 }; }) : []);
// lokaler Speicher: IndexedDB (groß genug für ganze Songs), sonst localStorage
function idb() {
  return new Promise((res, rej) => {
    if (!window.indexedDB) return rej(new Error('kein IndexedDB'));
    const r = indexedDB.open('riffleser', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('kv');
    r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
  });
}
async function localList() {
  try {
    const d = await idb();
    const v = await new Promise((res, rej) => { const q = d.transaction('kv').objectStore('kv').get('list'); q.onsuccess = () => res(q.result); q.onerror = () => rej(q.error); });
    if (v) return v;
  } catch {}
  try { return JSON.parse(localStorage.getItem(LS) || '[]'); } catch { return []; }
}
async function localSave(list) {
  try {
    const d = await idb();
    await new Promise((res, rej) => { const t = d.transaction('kv', 'readwrite'); t.objectStore('kv').put(list, 'list'); t.oncomplete = res; t.onerror = () => rej(t.error); });
    return true;
  } catch {}
  try { localStorage.setItem(LS, JSON.stringify(list)); return true; } catch { return false; }
}

function renderLib() {
  const box = $('lib');
  if (!lib.length) { box.innerHTML = '<div class="empty">Noch nichts gespeichert. Nach einer Analyse oben einen Namen eingeben und speichern.</div>'; return; }
  box.innerHTML = lib.map(r => `<div class="item"><span class="nm">${esc(r.name)}<br><small>${esc(new Date(r.created).toLocaleDateString('de-DE'))} · ${esc(M.fmtTime(r.duration || 0))} · ${esc((r.chordNames || '').slice(0, 60))}${esc(progSummary(r.id, r.name, r.duration))}</small></span>
    <button data-open="${esc(r.id)}">Öffnen</button><button data-del="${esc(r.id)}" aria-label="${esc(r.name)} löschen">Löschen</button></div>`).join('');
}
async function refreshLib() {
  if (db && uid) {
    try {
      const snap = await db.collection('data/users/' + uid).get();
      lib = snap.docs.map(d => ({ id: d.id, ...d.data() })).sort((a, b) => b.created - a.created);
    } catch (e) { console.error(e); lib = await localList(); }
  } else lib = await localList();
  renderLib();
}
$('save').addEventListener('click', async () => {
  if (!S.notes.length) return;
  const name = $('rname').value.trim() || S.title || 'Riff';
  const rec = {
    name, created: Date.now(), tuning: S.tuning, duration: S.duration,
    notes: packNotes(S.notes), chordNames: S.chords.map(c => c.name).join(' '),
  };
  const id = S.savedId || 'r' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
  $('save').disabled = true;
  try {
    if (db && uid) await db.doc('data/users/' + uid + '/' + id).set(rec);
    else { const l = (await localList()).filter(r => r.id !== id); l.unshift({ id, ...rec }); if (!(await localSave(l))) throw new Error('Speicher voll'); }
    const oldK = songKey(); if (oldK !== id && PROG[oldK] && !PROG[id]) { PROG[id] = PROG[oldK]; saveProg(); }
    S.savedId = id;
    $('saveMsg').textContent = db && uid ? 'Gespeichert, auf all deinen Geräten verfügbar.' : 'Gespeichert auf diesem Gerät.';
    await refreshLib();
  } catch (e) { console.error(e); $('saveMsg').textContent = 'Speichern hat nicht geklappt: ' + (e.message || e); }
  finally { $('save').disabled = false; }
});
$('lib').addEventListener('click', async e => {
  const o = e.target.closest('[data-open]'), d = e.target.closest('[data-del]');
  if (o) {
    const r = lib.find(x => x.id === o.dataset.open); if (!r) return;
    stopPlayback();
    if (S.audioUrl) URL.revokeObjectURL(S.audioUrl);
    S.audioUrl = null; audio.removeAttribute('src'); S.guitarBlob = null; audioOffset = 0; $('guitarOnly').checked = false; $('guitarWrap').hidden = true; S.decoded = null; posStart = 0;
    $('synth').checked = true; $('origWrap').hidden = true;
    $('from').value = 0; $('to').value = '';
    S.savedId = r.id; $('rname').value = r.name;
    loadResult({ notes: unpackNotes(r.notes), duration: r.duration, tuning: r.tuning, title: r.name });
    $('rerun').disabled = false;
    $('top').scrollIntoView({ behavior: 'smooth' });
  }
  if (d) {
    const btn = d;
    if (btn.dataset.sure !== '1') { btn.dataset.sure = '1'; btn.textContent = 'Wirklich löschen?'; setTimeout(() => { btn.dataset.sure = ''; btn.textContent = 'Löschen'; }, 3000); return; }
    const id = btn.dataset.del;
    try {
      if (db && uid) await db.doc('data/users/' + uid + '/' + id).delete();
      else await localSave((await localList()).filter(r => r.id !== id));
      if (S.savedId === id) S.savedId = null;
    } catch (err) { console.error(err); }
    await refreshLib();
  }
});

// Datenbank anbinden, wenn verfügbar
refreshLib();
if ('serviceWorker' in navigator && !window.claude && location.protocol === 'https:') navigator.serviceWorker.register('sw.js').catch(() => {});
(async () => {
  try {
    const [d, u] = await Promise.all([window.claude?.use?.('db'), window.claude?.use?.('user')]);
    if (d && u) {
      const id = await u.id();
      if (id) { db = d; uid = id; await refreshLib(); }
    }
  } catch (e) { console.error(e); }
})();

const io = 'IntersectionObserver' in window ? new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } }), { threshold: 0.08 }) : null;
document.querySelectorAll('.reveal').forEach(el => (io ? io.observe(el) : el.classList.add('in')));
drawFretboard();
// Beim Öffnen gleich das Beispiel zeigen
loadDemo();
}
