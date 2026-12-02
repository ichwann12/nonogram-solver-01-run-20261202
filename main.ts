// v2 nonogram solver: exact line-DP propagation + probing + DFS for small puzzles,
// loopy belief propagation + randomized alternating projections (targeted: only
// violated lines re-projected, noise only there) for the big ones. Deterministic:
// fixed-seed LCG, budgets count work (line solves / rounds), never the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let WORK = 0, LIMIT = 0;
let APROUNDS = 0, APLIMIT = 16000; // global AP round budget over the big puzzles
let RS = 555; // fixed-seed LCG for AP noise
function rnd() { RS = (RS * 1103515245 + 12345) & 0x7fffffff; return RS / 0x7fffffff; }

// ---------- exact line solver (v1) ----------
const MAXL = 128, MAXK = 64;
const ef = new Int32Array(MAXL + 1), ff = new Int32Array(MAXL + 1);
const fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const canE = new Uint8Array(MAXL), mark = new Int32Array(MAXL + 1);
const cnt = new Float64Array((MAXK + 1) * (MAXL + 1));
const rb = new Int8Array(MAXL), ro = new Int8Array(MAXL);
const ln = new Int8Array(MAXL);
const rd = new Uint8Array(MAXL), cd = new Uint8Array(MAXL);
const undoI = new Int32Array(8192), undoV = new Int8Array(8192);
let undoN = 0, REC = 0;
const aI = new Int32Array(8192), aV = new Int8Array(8192);
let aN = 0;
const agI = new Int32Array(8192), agV = new Int8Array(8192);
const seen = new Int32Array(10000), bVal = new Int8Array(10000);
let stamp = 0;
function restore(g) { for (let i = undoN - 1; i >= 0; i--) g[undoI[i]] = undoV[i]; undoN = 0; }
function solveLine(line, clue, out) {
  const L = line.length, k = clue.length;
  for (let i = 0; i < L; i++) { ef[i + 1] = ef[i] + (line[i] === 2 ? 1 : 0); ff[i + 1] = ff[i] + (line[i] === 1 ? 1 : 0); }
  const W1 = L + 1;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let i = 0; i <= L; i++) fwd[i] = ff[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== 1;
      const s = i - len;
      if (!ok && s >= 0 && ef[i] - ef[s] === 0) ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== 1 && fwd[(j - 1) * W1 + s - 1] === 1;
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = ff[L] - ff[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== 1 && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && ef[e] - ef[i] === 0) ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1;
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) canE[c] = 0;
  for (let c = 0; c <= L; c++) mark[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === 1) continue;
    for (let j = 0; j <= k; j++) if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (ef[s + len] - ef[s] !== 0) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== 1 && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      mark[s]++; mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? 0 : f ? 1 : 2;
  }
  return true;
}
function propagate(g, W, H, rows, cols, sr, sc) {
  rd.fill(0, 0, H); cd.fill(0, 0, W);
  if (sr < 0) rd.fill(1, 0, H); else rd[sr] = 1;
  if (sc < 0) cd.fill(1, 0, W); else cd[sc] = 1;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rd[y]) continue;
      rd[y] = 0;
      let un = 0;
      for (let x = 0; x < W; x++) { rb[x] = g[y * W + x]; if (!rb[x]) un++; }
      if (!un) continue;
      if (++WORK > LIMIT) return 2;
      if (!solveLine(rb.subarray(0, W), rows[y], ro.subarray(0, W))) return 0;
      for (let x = 0; x < W; x++) if (ro[x] !== rb[x]) { const c = y * W + x; if (REC) { undoI[undoN] = c; undoV[undoN] = g[c]; undoN++; } g[c] = ro[x]; cd[x] = 1; more = true; }
    }
    for (let x = 0; x < W; x++) {
      if (!cd[x]) continue;
      cd[x] = 0;
      let un = 0;
      for (let y = 0; y < H; y++) { rb[y] = g[y * W + x]; if (!rb[y]) un++; }
      if (!un) continue;
      if (++WORK > LIMIT) return 2;
      if (!solveLine(rb.subarray(0, H), cols[x], ro.subarray(0, H))) return 0;
      for (let y = 0; y < H; y++) if (ro[y] !== rb[y]) { const c = y * W + x; if (REC) { undoI[undoN] = c; undoV[undoN] = g[c]; undoN++; } g[c] = ro[y]; rd[y] = 1; more = true; }
    }
  }
  for (let i = 0; i < g.length; i++) if (!g[i]) return 1;
  return verify(g, W, H, rows, cols) ? 3 : 0;
}
function clueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) { if (c === 1) run++; else if (run > 0) { out.push(run); run = 0; } }
  if (run > 0) out.push(run);
  return out;
}
function verify(g, W, H, rows, cols) {
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(clueOf(g.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) { const col = new Int8Array(H); for (let y = 0; y < H; y++) col[y] = g[y * W + x]; if (!same(clueOf(col), cols[x])) return false; }
  return true;
}
function bestLine(g, W, H) {
  let bi = -1, bn = Infinity, brow = true;
  for (let y = 0; y < H; y++) { let n = 0; for (let x = 0; x < W; x++) if (!g[y * W + x]) n++; if (n > 0 && n < bn) { bn = n; bi = y; brow = true; } }
  for (let x = 0; x < W; x++) { let n = 0; for (let y = 0; y < H; y++) if (!g[y * W + x]) n++; if (n > 0 && n < bn) { bn = n; bi = x; brow = false; } }
  return bi < 0 ? null : [bi, brow, bn];
}
function probe(g, W, H, rows, cols) {
  let st = propagate(g, W, H, rows, cols, -1, -1);
  if (st !== 1) return st;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < g.length; cell++) {
      if (g[cell] !== 0) continue;
      const cy = (cell / W) | 0, cx = cell % W;
      REC = 1; undoN = 0;
      undoI[undoN] = cell; undoV[undoN] = g[cell]; undoN++;
      g[cell] = 1;
      const stA = propagate(g, W, H, rows, cols, cy, cx);
      REC = 0;
      if (stA === 3) return 3;
      if (stA === 2) { restore(g); return 2; }
      if (stA === 0) {
        restore(g);
        REC = 1; undoN = 0;
        undoI[undoN] = cell; undoV[undoN] = g[cell]; undoN++;
        g[cell] = 2;
        const stB = propagate(g, W, H, rows, cols, cy, cx);
        REC = 0;
        if (stB === 3) return 3;
        if (stB === 0) { restore(g); return 0; }
        if (stB === 2) { restore(g); return 2; }
        moved = true;
        continue;
      }
      aN = undoN;
      for (let i = 0; i < undoN; i++) { aI[i] = undoI[i]; aV[i] = g[undoI[i]]; }
      restore(g);
      REC = 1; undoN = 0;
      undoI[undoN] = cell; undoV[undoN] = g[cell]; undoN++;
      g[cell] = 2;
      const stB = propagate(g, W, H, rows, cols, cy, cx);
      REC = 0;
      if (stB === 3) return 3;
      if (stB === 2) { restore(g); return 2; }
      if (stB === 0) { restore(g); for (let i = 0; i < aN; i++) g[aI[i]] = aV[i]; moved = true; continue; }
      stamp++;
      for (let i = 0; i < undoN; i++) { seen[undoI[i]] = stamp; bVal[undoI[i]] = g[undoI[i]]; }
      let agN = 0;
      for (let i = 0; i < aN; i++) if (seen[aI[i]] === stamp && bVal[aI[i]] === aV[i]) { agI[agN] = aI[i]; agV[agN] = aV[i]; agN++; }
      restore(g);
      if (agN > 0) { for (let i = 0; i < agN; i++) g[agI[i]] = agV[i]; moved = true; }
    }
    if (moved) { const r = propagate(g, W, H, rows, cols, -1, -1); if (r !== 1) return r; }
  }
  return 1;
}
function countPlacements(line, clue, cap) {
  const L = line.length, k = clue.length;
  for (let i = 0; i < L; i++) { ef[i + 1] = ef[i] + (line[i] === 2 ? 1 : 0); ff[i + 1] = ff[i] + (line[i] === 1 ? 1 : 0); }
  const W1 = L + 1;
  for (let j = 1; j <= k; j++) cnt[j * W1] = 0;
  for (let i = 0; i <= L; i++) cnt[i] = ff[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let n = 0;
      if (line[i - 1] !== 1) n = Math.min(cap, n + cnt[j * W1 + i - 1]);
      const s = i - len;
      if (s >= 0 && ef[i] - ef[s] === 0) {
        if (j === 1) n = Math.min(cap, n + cnt[s]);
        else if (s >= 1 && line[s - 1] !== 1) n = Math.min(cap, n + cnt[(j - 1) * W1 + s - 1]);
      }
      cnt[j * W1 + i] = n;
    }
  }
  return cnt[k * W1 + L];
}
function placements(line, clue, cap) {
  const L = line.length, k = clue.length, out = [];
  const cur = new Int8Array(L).fill(2);
  const rec = (j, pos) => {
    if (out.length >= cap) return;
    if (j === k) { for (let i = pos; i < L; i++) if (line[i] === 1) return; out.push(cur.slice()); return; }
    let minRem = 0;
    for (let t = j; t < k; t++) minRem += clue[t] + (t > j ? 1 : 0);
    const len = clue[j];
    for (let s = pos; s + minRem <= L; s++) {
      let bad = false;
      for (let i = pos; i < s; i++) if (line[i] === 1) { bad = true; break; }
      if (bad) break;
      for (let i = s; i < s + len; i++) if (line[i] === 2) { bad = true; break; }
      if (bad) continue;
      if (s > 0 && line[s - 1] === 1) continue;
      const after = s + len;
      if (after < L && line[after] === 1) continue;
      for (let i = s; i < s + len; i++) cur[i] = 1;
      rec(j + 1, after + 1);
      for (let i = s; i < s + len; i++) cur[i] = 2;
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}
function search(g, W, H, rows, cols) {
  const st = probe(g, W, H, rows, cols);
  if (st === 3) return true;
  if (st !== 1) return false;
  const bl = bestLine(g, W, H);
  if (!bl) return false;
  const [bi, brow] = bl;
  if (brow) { for (let x = 0; x < W; x++) ln[x] = g[bi * W + x]; }
  else { for (let y = 0; y < H; y++) ln[y] = g[y * W + bi]; }
  const line = brow ? ln.subarray(0, W) : ln.subarray(0, H);
  const clue = brow ? rows[bi] : cols[bi];
  const n = countPlacements(line, clue, 65);
  if (n === 0) return false;
  if (n >= 2 && n <= 64) {
    const pl = placements(line, clue, n);
    for (const p of pl) {
      const g2 = g.slice();
      if (brow) { for (let x = 0; x < W; x++) g2[bi * W + x] = p[x]; }
      else { for (let y = 0; y < H; y++) g2[y * W + bi] = p[y]; }
      if (search(g2, W, H, rows, cols)) { g.set(g2); return true; }
      if (WORK > LIMIT) return false;
    }
    return false;
  }
  let cell = -1;
  if (brow) { for (let x = 0; x < W; x++) if (!g[bi * W + x]) { cell = bi * W + x; break; } }
  else { for (let y = 0; y < H; y++) if (!g[y * W + bi]) { cell = y * W + bi; break; } }
  for (const v of [1, 2]) {
    const g2 = g.slice();
    g2[cell] = v;
    if (search(g2, W, H, rows, cols)) { g.set(g2); return true; }
    if (WORK > LIMIT) return false;
  }
  return false;
}

// ---------- loopy belief propagation (log-space weighted line DP) ----------
function lse(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}
function lineMarginals(lam, clue) {
  const L = lam.length, k = clue.length;
  const bp = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) bp[i + 1] = bp[i] + lam[i];
  const blockLog = (s, e) => bp[e] - bp[s];
  const NEG = -Infinity;
  const F = new Float64Array((k + 1) * (L + 1)).fill(NEG);
  const B = new Float64Array((k + 1) * (L + 1)).fill(NEG);
  const fi = (j, i) => j * (L + 1) + i;
  for (let i = 0; i <= L; i++) F[fi(0, i)] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = F[fi(j, i - 1)];
      if (i - len >= 0) {
        const s = i - len;
        const pre = s === 0 ? (j === 1 ? 0 : NEG) : F[fi(j - 1, s - 1)];
        if (pre !== NEG) v = lse(v, pre + blockLog(s, i));
      }
      F[fi(j, i)] = v;
    }
  }
  const Z = F[fi(k, L)];
  if (Z === NEG) return null;
  for (let i = 0; i <= L; i++) B[fi(k, i)] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = B[fi(j, i + 1)];
      if (i + len <= L) {
        const e = i + len;
        const suf = j === k - 1 ? 0 : (e + 1 <= L ? B[fi(j + 1, e + 1)] : NEG);
        if (suf !== NEG) v = lse(v, blockLog(i, e) + suf);
      }
      B[fi(j, i)] = v;
    }
  }
  const out = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    let le = NEG;
    for (let j = 0; j <= k; j++) { const a = F[fi(j, c)], b = B[fi(j, c + 1)]; if (a !== NEG && b !== NEG) le = lse(le, a + b); }
    let lf = NEG;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = Math.max(0, c - len + 1); s <= c && s + len <= L; s++) {
        const e = s + len;
        const pre = s === 0 ? (j === 0 ? 0 : NEG) : F[fi(j, s - 1)];
        const suf = j === k - 1 ? 0 : (e + 1 <= L ? B[fi(j + 1, e + 1)] : NEG);
        if (pre !== NEG && suf !== NEG) lf = lse(lf, pre + blockLog(s, e) + suf);
      }
    }
    let v = lf - le;
    if (v > 700) v = 700; if (v < -700) v = -700;
    out[c] = v;
  }
  return out;
}
let BP_W = 0, BP_H = 0, BP_ROWS = null, BP_COLS = null, BP_LAM0 = 0;
let msgR = null, msgC = null, lamR = null, lamC = null;
function runBP(iters, damp) {
  const W = BP_W, H = BP_H;
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) lamR[x] = BP_LAM0 + msgC[y][x];
      const o = lineMarginals(lamR.subarray(0, W), BP_ROWS[y]);
      if (!o) return false;
      for (let x = 0; x < W; x++) msgR[y][x] += damp * (o[x] - msgR[y][x]);
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) lamC[y] = BP_LAM0 + msgR[y][x];
      const o = lineMarginals(lamC.subarray(0, H), BP_COLS[x]);
      if (!o) return false;
      for (let y = 0; y < H; y++) msgC[y][x] += damp * (o[y] - msgC[y][x]);
    }
  }
  return true;
}

// ---------- randomized alternating projections (targeted) ----------
const sF = new Float64Array((MAXK + 1) * (MAXL + 1));
const sCh = new Int8Array((MAXK + 1) * (MAXL + 1));
const sC0 = new Float64Array(MAXL), sC1 = new Float64Array(MAXL);
const sP0 = new Float64Array(MAXL + 1), sP1 = new Float64Array(MAXL + 1);
const sOut = new Int8Array(MAXL);
const colBuf = new Int8Array(MAXL);
const rowOut = new Int8Array(MAXL);
const AP_NOISE = 0.5;
function closestPlacement(cells, clue, noisy, out) {
  const L = cells.length, k = clue.length;
  const INF = 1e9;
  for (let i = 0; i < L; i++) {
    let a = cells[i] === 1 ? 1 : 0, b = cells[i] === 0 ? 1 : 0;
    if (noisy) { const u1 = rnd(), u2 = rnd(); b += (u1 * 2 - 1) * AP_NOISE; a += (u2 * 2 - 1) * AP_NOISE; }
    sC0[i] = a; sC1[i] = b;
  }
  sP1[0] = 0; sP0[0] = 0;
  for (let i = 0; i < L; i++) { sP1[i + 1] = sP1[i] + sC1[i]; sP0[i + 1] = sP0[i] + sC0[i]; }
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) sF[i] = sP0[i];
  for (let j = 1; j <= k; j++) sF[j * W1] = INF;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      const idx = base + i;
      let v = sF[idx - 1] + sC0[i - 1];
      let choice = 0;
      const s = i - len;
      if (s >= 0) {
        const pre = s === 0 ? (j === 1 ? 0 : INF) : sF[prev + s - 1] + sC0[s - 1];
        if (pre < INF) { const bc = sP1[i] - sP1[s]; if (pre + bc < v) { v = pre + bc; choice = 1; } }
      }
      sF[idx] = v;
      sCh[idx] = choice;
    }
  }
  let j = k, i = L;
  for (let c = 0; c < L; c++) out[c] = 0;
  while (j > 0 && i >= 0) {
    const idx = j * W1 + i;
    if (sCh[idx] === 1) {
      const len = clue[j - 1];
      const s = i - len;
      for (let c = s; c < i; c++) out[c] = 1;
      i = s - 1; j--;
    } else i--;
  }
  return sF[k * W1 + L];
}
function lineValid(cells, clue) {
  let bi = 0, run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === 1) run++;
    else if (run > 0) { if (bi >= clue.length || clue[bi] !== run) return false; bi++; run = 0; }
  }
  if (run > 0) { if (bi >= clue.length || clue[bi] !== run) return false; bi++; }
  return bi === clue.length;
}
function totalCost(grid, W, H, rows, cols) {
  let c = 0;
  for (let y = 0; y < H; y++) c += closestPlacement(grid.subarray(y * W, (y + 1) * W), rows[y], false, rowOut);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    c += closestPlacement(colBuf.subarray(0, H), cols[x], false, rowOut);
  }
  return Math.round(c);
}
// Targeted AP on grid (0/1) in place; returns true if solved within the global round budget.
function runAP(grid, W, H, rows, cols) {
  let best = totalCost(grid, W, H, rows, cols);
  if (best === 0) return true;
  const bestGrid = grid.slice();
  while (APROUNDS < APLIMIT) {
    APROUNDS++;
    for (let y = 0; y < H; y++) {
      if (lineValid(grid.subarray(y * W, (y + 1) * W), rows[y])) continue;
      closestPlacement(grid.subarray(y * W, (y + 1) * W), rows[y], true, sOut);
      for (let x = 0; x < W; x++) grid[y * W + x] = sOut[x];
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      if (lineValid(colBuf.subarray(0, H), cols[x])) continue;
      closestPlacement(colBuf.subarray(0, H), cols[x], true, sOut);
      for (let y = 0; y < H; y++) grid[y * W + x] = sOut[y];
    }
    if (APROUNDS % 500 === 0 || APROUNDS >= APLIMIT) {
      const cost = totalCost(grid, W, H, rows, cols);
      if (cost < best) { best = cost; bestGrid.set(grid); }
      if (cost === 0) return true;
    }
  }
  grid.set(bestGrid);
  return best === 0;
}

// ---------- main ----------
for (const id of readdirSync(IN).sort()) {
  const lines = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8').trimEnd().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const parse = (s) => (s === '0' ? [] : s.split(' ').map(Number));
  const rows = lines.slice(1, 1 + H).map(parse);
  const cols = lines.slice(1 + H, 1 + H + W).map(parse);
  const g = new Int8Array(W * H);
  let solved = false;
  if (W * H <= 2500) {
    const startWork = WORK;
    LIMIT = startWork + 200000;
    solved = search(g, W, H, rows, cols) && verify(g, W, H, rows, cols);
  }
  if (!solved) {
    // BP start, then targeted AP (big puzzles; also any small one the exact solver missed).
    const tot = rows.reduce((a, r) => a + r.reduce((x, y) => x + y, 0), 0);
    const p0 = tot / (W * H);
    BP_W = W; BP_H = H; BP_ROWS = rows; BP_COLS = cols;
    BP_LAM0 = Math.log(p0 / (1 - p0));
    msgR = Array.from({ length: H }, () => new Float64Array(W));
    msgC = Array.from({ length: H }, () => new Float64Array(W));
    lamR = new Float64Array(Math.max(W, H));
    lamC = new Float64Array(Math.max(W, H));
    runBP(40, 0.5);
    const grid = new Int8Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) grid[y * W + x] = (BP_LAM0 + msgR[y][x] + msgC[y][x]) >= 0 ? 1 : 0;
    RS = 555;
    if (runAP(grid, W, H, rows, cols)) solved = true;
    // copy AP grid (0/1) into g (1 filled / 2 empty) for output
    for (let i = 0; i < grid.length; i++) g[i] = grid[i] === 1 ? 1 : 2;
    if (verify(g, W, H, rows, cols)) solved = true;
  }
  const out = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += g[y * W + x] === 1 ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), out.join('\n') + '\n');
}
