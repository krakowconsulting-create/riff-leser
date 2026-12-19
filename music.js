// Musik-Logik: Tabulatur, Akkorde, Griffbilder. Reine Funktionen, ohne DOM.

export const TUNINGS = {
  standard: { name: 'Standard (E A D G B E)', open: [40, 45, 50, 55, 59, 64] },
  dropd: { name: 'Drop D (D A D G B E)', open: [38, 45, 50, 55, 59, 64] },
  eb: { name: 'Halbton tiefer (Eb Ab Db Gb Bb Eb)', open: [39, 44, 49, 54, 58, 63] },
  dstd: { name: 'Ganzton tiefer (D G C F A D)', open: [38, 43, 48, 53, 57, 62] },
  dadgad: { name: 'DADGAD', open: [38, 45, 50, 55, 57, 62] },
};

export const PC = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'];
export const noteName = m => PC[((m % 12) + 12) % 12];
export const midiToHz = m => 440 * 2 ** ((m - 69) / 12);

// ---------- Noten zu Anschlägen bündeln ----------
export function clusterNotes(notes, tol = 0.05) {
  const s = [...notes].sort((a, b) => a.t - b.t);
  const out = [];
  for (const n of s) {
    const c = out[out.length - 1];
    if (c && n.t - c.t < tol) c.notes.push(n);
    else out.push({ t: n.t, notes: [n] });
  }
  for (const c of out) {
    // gleiche Tonhöhe nur einmal, höchstens 6 Töne (die lautesten)
    const byP = new Map();
    for (const n of c.notes) if (!byP.has(n.p) || byP.get(n.p).a < n.a) byP.set(n.p, n);
    c.notes = [...byP.values()].sort((a, b) => b.a - a.a).slice(0, 6).sort((a, b) => a.p - b.p);
    c.end = Math.max(...c.notes.map(n => n.t + n.d));
  }
  return out;
}

// alle Zuordnungen Ton -> (Saite, Bund), jede Saite höchstens einmal
function fingerings(pitches, open, maxFret) {
  const pos = pitches.map(p => open.map((o, s) => ({ s, f: p - o })).filter(x => x.f >= 0 && x.f <= maxFret));
  const res = [], cur = [], used = new Set();
  const rec = i => {
    if (res.length > 400) return;
    if (i === pitches.length) { res.push(cur.slice()); return; }
    for (const c of pos[i]) {
      if (used.has(c.s)) continue;
      used.add(c.s); cur.push(c); rec(i + 1); cur.pop(); used.delete(c.s);
    }
  };
  rec(0);
  return res;
}

function handPos(fg) {
  const fr = fg.filter(x => x.f > 0).map(x => x.f);
  return fr.length ? fr.reduce((a, b) => a + b, 0) / fr.length : null;
}

function localCost(fg) {
  const fr = fg.filter(x => x.f > 0).map(x => x.f);
  let c = 0;
  if (fr.length > 1) {
    const span = Math.max(...fr) - Math.min(...fr);
    c += span > 4 ? 40 + span * 5 : span * 1.2;
  }
  const h = handPos(fg);
  if (h != null) c += h * 0.3 + Math.max(0, h - 12) * 0.5;
  c -= fg.filter(x => x.f === 0).length * 0.2;
  // höhere Töne sollten auf höheren Saiten liegen
  for (let i = 1; i < fg.length; i++) if (fg[i].s < fg[i - 1].s) c += 3;
  return c;
}

// Viterbi über alle Anschläge: wenig Handbewegung, kleine Spannweite
export function assignTab(clusters, open, maxFret = 22) {
  const K = 24;
  const states = clusters.map(c => {
    let pitches = c.notes.map(n => n.p).filter(p => p >= open[0] && p <= open[5] + maxFret);
    let fgs = fingerings(pitches, open, maxFret);
    while (!fgs.length && pitches.length > 1) { pitches = pitches.slice(1); fgs = fingerings(pitches, open, maxFret); }
    return fgs.map(fg => ({ fg, lc: localCost(fg), h: handPos(fg) }))
      .sort((a, b) => a.lc - b.lc).slice(0, K);
  });
  let prev = null;
  const back = [];
  for (let i = 0; i < states.length; i++) {
    const st = states[i];
    if (!st.length) { back.push(null); continue; }
    const gap = prev ? clusters[i].t - prev.t : 99;
    const w = gap > 1.5 ? 0.15 : 0.6;
    const cur = st.map(s => {
      if (!prev) return { cost: s.lc, from: -1, hh: s.h ?? 3 };
      let best = Infinity, from = -1, hh = 0;
      prev.cur.forEach((p, j) => {
        const h = s.h ?? p.hh;
        const move = s.h == null ? 0 : Math.abs(s.h - p.hh);
        const c = p.cost + s.lc + move * w;
        if (c < best) { best = c; from = j; hh = h; }
      });
      return { cost: best, from, hh };
    });
    back.push({ cur, prevIdx: prev ? prev.i : -1 });
    prev = { cur, t: clusters[i].t, i };
  }
  // Rückverfolgung
  const pick = new Array(states.length).fill(-1);
  if (prev) {
    let j = prev.cur.reduce((b, c, k, a) => (c.cost < a[b].cost ? k : b), 0);
    let i = prev.i;
    while (i >= 0 && j >= 0) {
      pick[i] = j;
      const b = back[i];
      j = b.cur[j].from; i = b.prevIdx;
    }
  }
  clusters.forEach((c, i) => {
    const fg = pick[i] >= 0 ? states[i][pick[i]].fg : [];
    for (const n of c.notes) {
      const x = fg.find(x => open[x.s] + x.f === n.p);
      n.s = x ? x.s : -1; n.f = x ? x.f : -1;
    }
  });
  return clusters;
}

// ---------- Akkorde ----------
export const CHORD_TYPES = [
  { k: '', iv: [0, 4, 7], pen: 0 },
  { k: 'm', iv: [0, 3, 7], pen: 0 },
  { k: '5', iv: [0, 7], pen: 0.06 },
  { k: '7', iv: [0, 4, 7, 10], pen: 0.05 },
  { k: 'm7', iv: [0, 3, 7, 10], pen: 0.05 },
  { k: 'maj7', iv: [0, 4, 7, 11], pen: 0.06 },
  { k: 'sus2', iv: [0, 2, 7], pen: 0.07 },
  { k: 'sus4', iv: [0, 5, 7], pen: 0.07 },
  { k: 'dim', iv: [0, 3, 6], pen: 0.1 },
];

export function detectChords(notes, duration, hop = 0.25) {
  const n = Math.max(1, Math.ceil(duration / hop));
  const chroma = Array.from({ length: n }, () => new Float32Array(12));
  const bass = Array.from({ length: n }, () => new Float32Array(12));
  for (const no of notes) {
    const a = Math.floor(no.t / hop), b = Math.min(n - 1, Math.floor((no.t + no.d) / hop));
    for (let i = Math.max(0, a); i <= b; i++) {
      const ov = Math.min(no.t + no.d, (i + 1) * hop) - Math.max(no.t, i * hop);
      if (ov <= 0) continue;
      const w = ov * (0.4 + no.a);
      chroma[i][no.p % 12] += w;
      bass[i][no.p % 12] += w * Math.max(0, (62 - no.p) / 22);
    }
  }
  // glätten über ±3 Fenster
  const R = 3;
  const sm = chroma.map((_, i) => {
    const v = new Float32Array(12), bv = new Float32Array(12);
    for (let j = Math.max(0, i - R); j <= Math.min(n - 1, i + R); j++)
      for (let k = 0; k < 12; k++) { v[k] += chroma[j][k]; bv[k] += bass[j][k]; }
    return { v, bv };
  });
  const labels = [];
  for (let r = 0; r < 12; r++) for (const t of CHORD_TYPES) labels.push({ r, t, set: new Set(t.iv.map(x => (x + r) % 12)) });
  const em = sm.map(({ v, bv }) => {
    const tot = v.reduce((a, b) => a + b, 0);
    const sc = new Float32Array(labels.length + 1);
    sc[labels.length] = 0.25; // "kein Akkord"
    if (tot < 0.05) { sc[labels.length] = 1; return sc; }
    const nv = Array.from(v, x => x / tot);
    const significant = nv.filter(x => x > 0.08).length;
    const btot = bv.reduce((a, b) => a + b, 0) || 1;
    const bassPc = bv.indexOf(Math.max(...bv));
    labels.forEach((L, i) => {
      let inS = 0, out = 0, miss = 0;
      for (let k = 0; k < 12; k++) L.set.has(k) ? (inS += nv[k]) : (out += nv[k]);
      for (const k of L.set) if (nv[k] < 0.04) miss++;
      let s = inS - 0.7 * out - L.t.pen - miss * 0.18;
      if (bassPc === L.r && bv[bassPc] / btot > 0.25) s += 0.12;
      sc[i] = s;
    });
    if (significant < 2) sc[labels.length] = 2;
    return sc;
  });
  // Viterbi mit Wechselstrafe
  const L = labels.length + 1, SW = 0.35;
  let score = Float32Array.from(em[0]);
  const bp = [];
  for (let i = 1; i < n; i++) {
    let bi = 0; for (let k = 1; k < L; k++) if (score[k] > score[bi]) bi = k;
    const ns = new Float32Array(L), b = new Int16Array(L);
    for (let k = 0; k < L; k++) {
      const stay = score[k], jump = score[bi] - SW;
      if (stay >= jump) { ns[k] = stay + em[i][k]; b[k] = k; } else { ns[k] = jump + em[i][k]; b[k] = bi; }
    }
    bp.push(b); score = ns;
  }
  let k = 0; for (let j = 1; j < L; j++) if (score[j] > score[k]) k = j;
  const path = new Array(n); path[n - 1] = k;
  for (let i = n - 1; i > 0; i--) { k = bp[i - 1][k]; path[i - 1] = k; }
  // Segmente
  let segs = [];
  for (let i = 0; i < n; i++) {
    const lab = path[i] === labels.length ? null : labels[path[i]];
    const name = lab ? PC[lab.r] + lab.t.k : null;
    const last = segs[segs.length - 1];
    if (last && last.name === name) last.end = (i + 1) * hop;
    else segs.push({ name, root: lab?.r, type: lab?.t.k, t: i * hop, end: (i + 1) * hop });
  }
  // sehr kurze Segmente an Nachbarn anhängen
  segs = segs.filter((s, i) => {
    if (s.end - s.t >= 0.75 || segs.length === 1) return true;
    const p = segs[i - 1]; if (p) p.end = s.end; else if (segs[i + 1]) segs[i + 1].t = s.t;
    return false;
  });
  const merged = [];
  for (const s of segs) {
    const l = merged[merged.length - 1];
    if (l && l.name === s.name) l.end = s.end; else merged.push(s);
  }
  return merged.filter(s => s.name);
}

// ---------- Griffbilder ----------
// Saiten tief -> hoch, -1 = nicht spielen
const OPEN_SHAPES = {
  C: [-1, 3, 2, 0, 1, 0], D: [-1, -1, 0, 2, 3, 2], E: [0, 2, 2, 1, 0, 0], G: [3, 2, 0, 0, 0, 3], A: [-1, 0, 2, 2, 2, 0],
  Am: [-1, 0, 2, 2, 1, 0], Dm: [-1, -1, 0, 2, 3, 1], Em: [0, 2, 2, 0, 0, 0],
  A7: [-1, 0, 2, 0, 2, 0], B7: [-1, 2, 1, 2, 0, 2], C7: [-1, 3, 2, 3, 1, 0], D7: [-1, -1, 0, 2, 1, 2], E7: [0, 2, 0, 1, 0, 0], G7: [3, 2, 0, 0, 0, 1],
  Am7: [-1, 0, 2, 0, 1, 0], Em7: [0, 2, 0, 0, 0, 0], Dm7: [-1, -1, 0, 2, 1, 1],
  Amaj7: [-1, 0, 2, 1, 2, 0], Cmaj7: [-1, 3, 2, 0, 0, 0], Dmaj7: [-1, -1, 0, 2, 2, 2], Fmaj7: [-1, -1, 3, 2, 1, 0], Gmaj7: [3, 2, 0, 0, 0, 2],
  Asus2: [-1, 0, 2, 2, 0, 0], Asus4: [-1, 0, 2, 2, 3, 0], Dsus2: [-1, -1, 0, 2, 3, 0], Dsus4: [-1, -1, 0, 2, 3, 3], Esus4: [0, 2, 2, 2, 0, 0],
  F: [1, 3, 3, 2, 1, 1], Fm: [1, 3, 3, 1, 1, 1], 'F#': [2, 4, 4, 3, 2, 2], 'F#m': [2, 4, 4, 2, 2, 2], Gm: [3, 5, 5, 3, 3, 3],
  B: [-1, 2, 4, 4, 4, 2], Bm: [-1, 2, 4, 4, 3, 2], Bb: [-1, 1, 3, 3, 3, 1], Cm: [-1, 3, 5, 5, 4, 3], 'C#m': [-1, 4, 6, 6, 5, 4],
  E5: [0, 2, 2, -1, -1, -1], A5: [-1, 0, 2, 2, -1, -1], D5: [-1, -1, 0, 2, 3, -1],
};

const shapeCache = new Map();
export function chordShape(name, root, type, open) {
  const key = name + open.join(',');
  if (shapeCache.has(key)) return shapeCache.get(key);
  let res = null;
  if (open.join() === TUNINGS.standard.open.join() && OPEN_SHAPES[name]) res = OPEN_SHAPES[name].slice();
  else res = searchShape(root, CHORD_TYPES.find(t => t.k === type).iv, open, type === '5');
  const out = res ? { frets: res, fingers: fingersFor(res) } : null;
  shapeCache.set(key, out);
  return out;
}

function searchShape(root, iv, open, power) {
  const tones = new Set(iv.map(x => (x + root) % 12));
  let best = null, bestS = -Infinity;
  for (let base = 0; base <= 12; base++) {
    const opts = open.map(o => {
      const a = [-1];
      if (base === 0 && tones.has(o % 12)) a.push(0);
      for (let f = Math.max(1, base); f <= base + 3; f++) if (tones.has((o + f) % 12)) a.push(f);
      return a;
    });
    const cur = [];
    const rec = s => {
      if (s === 6) { const sc = scoreShape(cur, open, root, tones, power, base); if (sc > bestS) { bestS = sc; best = cur.slice(); } return; }
      for (const f of opts[s]) { cur.push(f); rec(s + 1); cur.pop(); }
    };
    rec(0);
  }
  return best;
}

function scoreShape(fr, open, root, tones, power, base) {
  const played = fr.map((f, s) => (f < 0 ? null : open[s] + f));
  const idx = played.map((p, s) => (p == null ? -1 : s)).filter(s => s >= 0);
  if (idx.length < 2) return -Infinity;
  if ((played[idx[0]] % 12) !== root) return -Infinity;
  // Lücken (stumme Saiten zwischen gespielten) vermeiden
  let gaps = 0; for (let s = idx[0]; s <= idx[idx.length - 1]; s++) if (fr[s] < 0) gaps++;
  const pcs = new Set(idx.map(s => played[s] % 12));
  let missing = 0; for (const t of tones) if (!pcs.has(t)) missing++;
  const fretted = fr.filter(f => f > 0);
  const minF = fretted.length ? Math.min(...fretted) : 0;
  const barreCount = fr.filter(f => f === minF && f > 0).length;
  let fingers = fretted.length;
  if (barreCount > 1 && fr[idx[0]] === minF) fingers = fingers - barreCount + 1;
  if (fingers > 4) return -Infinity;
  let s = 0;
  if (power) s += idx.length >= 2 && idx.length <= 3 ? 3 + idx.length * 0.5 : -2 * (idx.length - 3);
  else s += idx.length * 1.0;
  s -= idx[0] * 0.6;
  s -= missing * 4 + gaps * 3;
  s -= (fretted.length ? Math.max(...fretted) - minF : 0) * 0.3;
  s -= base * 0.15;
  s += fr.filter(f => f === 0).length * 0.2;
  return s;
}

export function fingersFor(fr) {
  const fretted = fr.map((f, s) => ({ f, s })).filter(x => x.f > 0);
  if (!fretted.length) return fr.map(() => 0);
  const minF = Math.min(...fretted.map(x => x.f));
  const first = fr.findIndex(f => f >= 0);
  const out = fr.map(() => 0);
  const barre = fretted.filter(x => x.f === minF).length > 1 && fr[first] === minF && minF > 0;
  const used = new Set();
  fretted.sort((a, b) => a.f - b.f || a.s - b.s);
  for (const x of fretted) {
    if (barre && x.f === minF) { out[x.s] = 1; used.add(1); continue; }
    let fi = Math.min(4, x.f - minF + 1);
    while (used.has(fi) && fi < 4) fi++;
    out[x.s] = fi; used.add(fi);
  }
  return out;
}

// ---------- Tabulatur als Text ----------
export function stringLabels(open) {
  return open.map((m, i) => (i === 5 && noteName(m) === noteName(open[0]) ? noteName(m).toLowerCase() : noteName(m)));
}

export const fmtTime = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;

// Baut Zeilen aus Spalten. Jede Spalte = ein Anschlag. Liefert Struktur für HTML und Klartext.
export function buildTab(clusters, open, width) {
  const labs = stringLabels(open);
  const lw = Math.max(...labs.map(l => l.length));
  const lines = [];
  let line = null, prevT = null;
  const newLine = t => {
    line = { t, cols: [], len: lw + 1 };
    lines.push(line);
  };
  clusters.forEach((c, i) => {
    const notes = c.notes.filter(n => n.s >= 0);
    if (!notes.length) return;
    const cells = new Array(6).fill('');
    for (const n of notes) cells[n.s] = (n.tech === 'h' || n.tech === 'p' || n.tech === '/' || n.tech === '\\' ? n.tech : '') + String(n.f) + (n.bend ? 'b' + (n.f + n.bend * 2) : '') + (n.vib ? '~' : '');
    const w = Math.max(...cells.map(x => x.length));
    let gap = prevT == null ? 2 : Math.max(1, Math.min(8, Math.round((c.t - prevT) / 0.125)));
    const bar = prevT != null && c.t - prevT > 1.6;
    if (!line || line.len + gap + w + 1 > width || bar && line.len > width * 0.6) { newLine(c.t); gap = 2; }
    else if (bar) gap = Math.max(gap, 3);
    const isBar = bar && line.cols.length > 0;
    line.cols.push({ i, gap, w, cells, bar: isBar });
    line.len += gap + w + (isBar ? 1 : 0);
    prevT = c.t;
  });
  return { lines, labs, lw };
}

export function tabToText(tab) {
  const { lines, labs, lw } = tab;
  return lines.map(l => {
    const rows = [];
    rows.push(' '.repeat(lw + 1) + fmtTime(l.t));
    for (let s = 5; s >= 0; s--) {
      let r = labs[s].padEnd(lw) + '|';
      for (const c of l.cols) {
        if (c.bar) r += '|';
        r += '-'.repeat(c.gap) + (c.cells[s] || '').padEnd(c.w, '-');
      }
      rows.push(r + '--|');
    }
    return rows.join('\n');
  }).join('\n\n');
}

// ---------- Fingersatz für Riffs und Solos ----------
// Hand-Lage (Bund unter dem Zeigefinger) wandert nur, wenn ein Ton nicht mehr in die 4-Bund-Lage passt.
export function assignFingers(clusters) {
  let pos = null;
  for (const c of clusters) {
    const ns = c.notes.filter(n => n.s >= 0);
    const fr = ns.filter(n => n.f > 0).map(n => n.f);
    if (!fr.length) { ns.forEach(n => { n.fi = 0; }); c.pos = pos; continue; }
    const mn = Math.min(...fr), mx = Math.max(...fr);
    if (ns.length >= 3) {
      const frets = [-1, -1, -1, -1, -1, -1]; ns.forEach(n => { frets[n.s] = n.f; });
      const fi = fingersFor(frets); ns.forEach(n => { n.fi = fi[n.s]; });
      pos = mn; c.pos = pos; continue;
    }
    if (pos == null || mn < pos || mx > pos + 3) {
      if (mx - mn > 3 || pos == null || mn < pos) pos = mn;
      else pos = mx - 3;
      pos = Math.max(1, pos);
    }
    c.pos = pos;
    ns.forEach(n => { n.fi = n.f === 0 ? 0 : Math.max(1, Math.min(4, n.f - pos + 1)); });
  }
  return clusters;
}

// Anschlag als "Griff" (gleiches Format wie Akkordgriffe)
export function clusterShape(c) {
  if (!c) return null;
  const frets = [-1, -1, -1, -1, -1, -1], fingers = [0, 0, 0, 0, 0, 0];
  let any = false;
  c.notes.forEach(n => { if (n.s >= 0) { frets[n.s] = n.f; fingers[n.s] = n.fi || 0; any = true; } });
  return any ? { frets, fingers, riff: true } : null;
}

// ---------- Song in Teile zerlegen: Riff, Solo, Akkorde ----------
export function segmentParts(clusters, chords) {
  const cs = clusters.filter(c => c.notes.some(n => n.s >= 0));
  if (!cs.length) return [];
  // Akkord = mindestens 3 verschiedene Tonnamen innerhalb von ~120 ms (Anschlag), Obertöne zählen so kaum.
  // Einzeltöne: hoch (ab D4 oder ab Bund 7) = Solo, sonst Riff.
  const raw = cs.map((c, i) => {
    const pcs = new Set();
    for (let j = i; j < cs.length && cs[j].t < c.t + 0.12; j++) cs[j].notes.forEach(n => n.s >= 0 && pcs.add(n.p % 12));
    if (pcs.size >= 3) return 'chord';
    const ns = c.notes.filter(n => n.s >= 0), top = ns.reduce((a, n) => (n.p > a.p ? n : a));
    return top.p >= 62 || top.f >= 7 ? 'solo' : 'riff';
  });
  // Nachklang/Obertöne direkt nach einem Akkordanschlag gehören zum Akkord
  for (let i = 1; i < cs.length; i++) if (raw[i] !== 'chord' && raw[i - 1] === 'chord' && cs[i].t - cs[i - 1].t < 0.2) raw[i] = 'chord+';
  const kind = raw.map((_, i) => {
    const cnt = { chord: 0, solo: 0, riff: 0 };
    for (let j = Math.max(0, i - 3); j <= Math.min(raw.length - 1, i + 3); j++) cnt[raw[j] === 'chord+' ? 'chord' : raw[j]] += raw[j] === 'chord' ? 1.6 : 1;
    return Object.entries(cnt).sort((x, y) => y[1] - x[1])[0][0];
  });
  let parts = [];
  cs.forEach((c, i) => {
    const last = parts[parts.length - 1];
    if (last && last.k === kind[i] && c.t - last.lastT < 1.6) { last.items.push(c); last.lastT = c.t; last.end = Math.max(last.end, c.end); }
    else parts.push({ k: kind[i], items: [c], t: c.t, lastT: c.t, end: c.end });
  });
  // kurze Stücke an den Nachbarn hängen
  for (let pass = 0; pass < 2; pass++) {
    const out = [];
    for (const s of parts) {
      const short = s.end - s.t < 1.5 || s.items.length < 3;
      const prev = out[out.length - 1];
      if ((short || (prev && prev.k === s.k && s.t - prev.lastT < 1.6)) && prev) { prev.items.push(...s.items); prev.end = Math.max(prev.end, s.end); prev.lastT = s.lastT; }
      else out.push(s);
    }
    parts = out;
  }
  const count = { riff: 0, solo: 0, chord: 0 };
  return parts.map(s => {
    const type = s.k;
    count[type]++;
    const label = { riff: 'Riff', solo: 'Solo', chord: 'Akkorde' }[type] + ' ' + count[type];
    const names = type === 'chord' ? [...new Set(chords.filter(c => c.end > s.t && c.t < s.end).map(c => c.name))] : [];
    return { type, label, t: s.t, end: s.end + 0.2, n: s.items.length, names };
  });
}

// ---------- Spieltechniken: Hammer-on, Pull-off, Slide ----------
// Zwei Einzeltöne direkt hintereinander (gebunden) auf derselben Saite: kleiner Abstand = Hammer-on/Pull-off, großer = Slide.
export function annotateTechniques(clusters) {
  let prev = null;
  for (const c of clusters) {
    const ns = c.notes.filter(n => n.s >= 0);
    ns.forEach(n => { n.tech = ''; n.from = null; });
    if (ns.length !== 1) { prev = null; continue; }
    const n = ns[0];
    if (prev && prev.s === n.s && prev.f !== n.f && n.f > 0 && prev.f > 0 && n.t - (prev.t + prev.d) < 0.04 && n.t - prev.t < 0.45) {
      const d = n.f - prev.f;
      n.tech = Math.abs(d) <= 3 ? (d > 0 ? 'h' : 'p') : (d > 0 ? '/' : '\\');
      n.from = prev.f;
    }
    prev = n;
  }
  return clusters;
}

// ---------- Anschlag: welche Saiten, welche Richtung ----------
// Richtung wird aus der Reihenfolge der Einsätze geschätzt (tiefe Saite zuerst = Abschlag).
export function strumInfo(c) {
  const ns = c.notes.filter(n => n.s >= 0);
  if (ns.length < 3) return null;
  const ss = ns.map(n => n.s).sort((a, b) => a - b);
  const mean = ns.reduce((a, n) => a + n.s, 0) / ns.length, mt = ns.reduce((a, n) => a + n.t, 0) / ns.length;
  let cov = 0, vs = 0; ns.forEach(n => { cov += (n.s - mean) * (n.t - mt); vs += (n.s - mean) ** 2; });
  const slope = vs ? cov / vs : 0; // Sekunden pro Saite
  const spread = Math.max(...ns.map(n => n.t)) - Math.min(...ns.map(n => n.t));
  const dir = spread < 0.012 || Math.abs(slope) < 0.002 ? 'down?' : slope > 0 ? 'down' : 'up';
  return { lo: ss[0], hi: ss[ss.length - 1], strings: ss, dir };
}
// Saiten, die in einem Zeitraum tatsächlich angeschlagen wurden
export function stringsIn(clusters, t0, t1) {
  const set = new Set();
  for (const c of clusters) if (c.t >= t0 - 0.02 && c.t < t1) c.notes.forEach(n => n.s >= 0 && set.add(n.s));
  return [...set].sort((a, b) => a - b);
}
