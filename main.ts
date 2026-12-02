// Nonogram solver: exact line DP + worklist propagation + loopy belief
// propagation guiding a deterministic DFS. No clock, no randomness, no network.
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
const IN = process.env.MAKEFUN_INPUT_DIR || "/input", OUT = process.env.MAKEFUN_OUTPUT_DIR || "/output";
type P = { w: number; h: number; r: number[][]; c: number[][] };
function parse(t: string): P {
  const l = t.trim().split("\n");
  const [w, h] = l[0].trim().split(/\s+/).map(Number);
  const q = (s: string): number[] => s.trim() === "0" ? [] : s.trim().split(/\s+/).map(Number);
  return { w, h, r: l.slice(1, 1 + h).map(q), c: l.slice(1 + h, 1 + h + w).map(q) };
}
// Per-puzzle state. Cells only go -1 -> 0/1, so a trail of [index, old] undoes.
let W = 0, H = 0, RS: number[][] = [], CS: number[][] = [];
let G: Int8Array = new Int8Array(0), U = 0;
const TR: number[] = [];
function set(i: number, v: number): void {
  const o = G[i];
  if (o === v) return;
  TR.push(i, o); G[i] = v;
  if (o === -1) U--;
}
function undo(m: number): void {
  while (TR.length > m) {
    const o = TR.pop() as number, i = TR.pop() as number;
    G[i] = o;
    if (o === -1) U++;
  }
}
// Scratch buffers, reused.
const N = 128;
const PF = new Uint8Array(64 * (N + 1)), SF = new Uint8Array(64 * (N + 1));
const ZP = new Int32Array(N + 1), DF = new Int32Array(N + 2), CF = new Uint8Array(N);
const RB = new Int8Array(N), CB = new Int8Array(N);
// Solve one line in place (-1 unknown, 0 empty, 1 filled). False = contradiction.
function line(a: Int8Array, cl: number[], ch: { v: boolean }): boolean {
  const n = a.length, k = cl.length, s = n + 1;
  for (let i = 0; i < n; i++) ZP[i + 1] = ZP[i] + (a[i] === 0 ? 1 : 0);
  const fl = (x: number, y: number): boolean => ZP[y] - ZP[x] === 0;
  for (let b = 0; b <= k; b++) PF[b * s] = b === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) PF[i] = a[i - 1] !== 1 && PF[i - 1] ? 1 : 0;
  for (let b = 1; b <= k; b++) {
    const L = cl[b - 1], B = b * s, Q = (b - 1) * s;
    for (let i = 1; i <= n; i++) {
      let ok = a[i - 1] !== 1 && PF[B + i - 1] ? 1 : 0;
      if (i >= L && fl(i - L, i)) {
        if (i - L === 0) { if (b === 1) ok = 1; }
        else if (a[i - L - 1] !== 1 && PF[Q + i - L - 1]) ok = 1;
      }
      PF[B + i] = ok;
    }
  }
  if (!PF[k * s + n]) return false;
  for (let b = 0; b <= k; b++) SF[b * s + n] = b === k ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) SF[k * s + i] = a[i] !== 1 && SF[k * s + i + 1] ? 1 : 0;
  for (let b = k - 1; b >= 0; b--) {
    const L = cl[b], B = b * s, Q = (b + 1) * s;
    for (let i = n - 1; i >= 0; i--) {
      let ok = a[i] !== 1 && SF[B + i + 1] ? 1 : 0;
      if (i + L <= n && fl(i, i + L)) {
        if (i + L === n) { if (b === k - 1) ok = 1; }
        else if (a[i + L] !== 1 && SF[Q + i + L + 1]) ok = 1;
      }
      SF[B + i] = ok;
    }
  }
  DF.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const L = cl[b], B = b * s, Q = (b + 1) * s;
    for (let x = 0; x + L <= n; x++) {
      if (!fl(x, x + L)) continue;
      if (!(x === 0 ? b === 0 : a[x - 1] !== 1 && PF[B + x - 1])) continue;
      if (!(x + L === n ? b + 1 === k : a[x + L] !== 1 && SF[Q + x + L + 1])) continue;
      DF[x]++; DF[x + L]--;
    }
  }
  let r = 0;
  for (let c = 0; c < n; c++) { r += DF[c]; CF[c] = r > 0 ? 1 : 0; }
  for (let c = 0; c < n; c++) {
    if (a[c] !== -1) continue;
    let e = false;
    for (let b = 0; b <= k; b++) if (PF[b * s + c] && SF[b * s + c + 1]) { e = true; break; }
    if (!CF[c] && !e) return false;
    if (CF[c] && !e) { a[c] = 1; ch.v = true; }
    else if (e && !CF[c]) { a[c] = 0; ch.v = true; }
  }
  return true;
}
// All placements of a line consistent with known cells (at most lim).
function enu(a: Int8Array, cl: number[], o: number[][], lim: number): void {
  const n = a.length, k = cl.length, st: number[] = [];
  const rec = (b: number, p: number): void => {
    if (o.length >= lim) return;
    if (b === k) {
      for (let c = p; c < n; c++) if (a[c] === 1) return;
      o.push(st.slice());
      return;
    }
    const L = cl[b];
    let rest = 0;
    for (let j = b + 1; j < k; j++) rest += cl[j] + 1;
    for (let s = p; s + L + rest <= n; s++) {
      let g = true;
      for (let c = p; c < s; c++) if (a[c] === 1) { g = false; break; }
      if (!g) break;
      let f = true;
      for (let c = s; c < s + L; c++) if (a[c] === 0) { f = false; break; }
      if (!f) continue;
      if (s + L < n && a[s + L] === 1) continue;
      st.push(s); rec(b + 1, s + L + 1); st.pop();
      if (o.length >= lim) return;
    }
  };
  rec(0, 0);
}
// Worklist propagation. Seeds list lines to process; null = all.
function prop(sR: number[] | null, sC: number[] | null): boolean {
  const qR: number[] = sR === null ? Array.from({ length: H }, (_, i) => i) : sR.slice();
  const qC: number[] = sC === null ? Array.from({ length: W }, (_, i) => i) : sC.slice();
  const iR = new Uint8Array(H), iC = new Uint8Array(W);
  for (const y of qR) iR[y] = 1;
  for (const x of qC) iC[x] = 1;
  const ch = { v: false };
  while (qR.length > 0 || qC.length > 0) {
    while (qR.length > 0) {
      const y = qR.pop() as number;
      iR[y] = 0;
      for (let x = 0; x < W; x++) RB[x] = G[y * W + x];
      const sub = RB.subarray(0, W);
      ch.v = false;
      if (!line(sub, RS[y], ch)) return false;
      if (ch.v) for (let x = 0; x < W; x++) if (G[y * W + x] !== sub[x]) {
        set(y * W + x, sub[x]);
        if (!iC[x]) { iC[x] = 1; qC.push(x); }
      }
    }
    while (qC.length > 0) {
      const x = qC.pop() as number;
      iC[x] = 0;
      for (let y = 0; y < H; y++) CB[y] = G[y * W + x];
      const sub = CB.subarray(0, H);
      ch.v = false;
      if (!line(sub, CS[x], ch)) return false;
      if (ch.v) for (let y = 0; y < H; y++) if (G[y * W + x] !== sub[y]) {
        set(y * W + x, sub[y]);
        if (!iR[y]) { iR[y] = 1; qR.push(y); }
      }
    }
  }
  return true;
}
function touch(m: number): { r: number[]; c: number[] } {
  const r: number[] = [], c: number[] = [];
  const sR = new Uint8Array(H), sC = new Uint8Array(W);
  for (let t = m; t < TR.length; t += 2) {
    const i = TR[t], y = Math.floor(i / W), x = i % W;
    if (!sR[y]) { sR[y] = 1; r.push(y); }
    if (!sC[x]) { sC[x] = 1; c.push(x); }
  }
  return { r, c };
}
// Line with the fewest unknown cells.
function pick(): { r: boolean; i: number } {
  let bu = 1e9;
  const best = { r: true, i: 0 };
  for (let y = 0; y < H; y++) {
    let u = 0;
    for (let x = 0; x < W; x++) if (G[y * W + x] === -1) u++;
    if (u > 0 && u < bu) { bu = u; best.r = true; best.i = y; if (u === 1) return best; }
  }
  for (let x = 0; x < W; x++) {
    let u = 0;
    for (let y = 0; y < H; y++) if (G[y * W + x] === -1) u++;
    if (u > 0 && u < bu) { bu = u; best.r = false; best.i = x; if (u === 1) return best; }
  }
  return best;
}
// ---- loopy belief propagation ----
let RM = new Float64Array(0), CM = new Float64Array(0);
const BF = new Float64Array(64 * (N + 1)), BB = new Float64Array(64 * (N + 1));
const BQ = new Float64Array(N), BA = new Float64Array(N + 1), BW = new Float64Array(N + 1);
const cl = (v: number): number => v < 0.001 ? 0.001 : v > 0.999 ? 0.999 : v;
// Sliding-window products of q over length L into BW (0 where a zero sits).
function win(L: number, q: Float64Array, n: number): void {
  let pr = 1, z = 0;
  for (let c = 0; c < L; c++) { if (q[c] === 0) z++; else pr *= q[c]; }
  for (let x = 0; x + L <= n; x++) {
    if (x > 0) {
      if (q[x - 1] === 0) z--; else pr /= q[x - 1];
      if (q[x + L - 1] === 0) z++; else pr *= q[x + L - 1];
    }
    BW[x] = z > 0 ? 0 : pr;
  }
}
// Soft forward-backward for one line. q[c] = incoming belief P(filled) from
// the other factor (exact 0/1 if known). Writes the factor's outgoing
// message P(filled) for unknown cells into o.
function soft(a: Int8Array, clu: number[], q: Float64Array, o: Float64Array): void {
  const n = a.length, k = clu.length, s = n + 1;
  for (let b = 0; b <= k; b++) BF[b * s] = b === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) BF[i] = BF[i - 1] * (1 - q[i - 1]);
  for (let b = 1; b <= k; b++) {
    const L = clu[b - 1], B = b * s, Q = (b - 1) * s;
    win(L, q, n);
    for (let i = 1; i <= n; i++) {
      let v = BF[B + i - 1] * (1 - q[i - 1]);
      if (i >= L) {
        const x = i - L, w = BW[x];
        if (w > 0) {
          if (x === 0) { if (b === 1) v += w; }
          else v += BF[Q + x - 1] * (1 - q[x - 1]) * w;
        }
      }
      BF[B + i] = v;
    }
  }
  const Z = BF[k * s + n];
  if (Z <= 0) { for (let c = 0; c < n; c++) if (a[c] === -1) o[c] = 0.5; return; }
  for (let b = 0; b <= k; b++) BB[b * s + n] = b === k ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) BB[k * s + i] = BB[k * s + i + 1] * (1 - q[i]);
  for (let b = k - 1; b >= 0; b--) {
    const L = clu[b], B = b * s, Q = (b + 1) * s;
    win(L, q, n);
    for (let i = n - 1; i >= 0; i--) {
      let v = BB[B + i + 1] * (1 - q[i]);
      if (i + L <= n) {
        const w = BW[i];
        if (w > 0) {
          if (i + L === n) { if (b === k - 1) v += w; }
          else v += (1 - q[i + L]) * BB[Q + i + L + 1] * w;
        }
      }
      BB[B + i] = v;
    }
  }
  BA.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const L = clu[b], B = b * s, Q = (b + 1) * s;
    win(L, q, n);
    for (let x = 0; x + L <= n; x++) {
      const w = BW[x];
      if (w === 0) continue;
      let be: number;
      if (x === 0) { if (b !== 0) continue; be = 1; }
      else be = BF[B + x - 1] * (1 - q[x - 1]);
      if (be === 0) continue;
      let af: number;
      if (x + L === n) { if (b + 1 !== k) continue; af = 1; }
      else af = (1 - q[x + L]) * BB[Q + x + L + 1];
      if (af === 0) continue;
      const t = be * w * af;
      BA[x] += t; BA[x + L] -= t;
    }
  }
  let r = 0;
  for (let c = 0; c < n; c++) {
    r += BA[c];
    if (a[c] !== -1) continue;
    const m1 = r / Z, A = m1 / q[c], B2 = (1 - m1) / (1 - q[c]), S = A + B2;
    o[c] = S > 0 ? cl(A / S) : 0.5;
  }
}
function bp(it: number): void {
  const nm = new Float64Array(N);
  for (let k = 0; k < it; k++) {
    for (let y = 0; y < H; y++) {
      let u = false;
      for (let x = 0; x < W; x++) {
        const v = G[y * W + x];
        RB[x] = v; BQ[x] = v === 1 ? 1 : v === 0 ? 0 : cl(CM[y * W + x]);
        if (v === -1) u = true;
      }
      if (!u) continue;
      soft(RB.subarray(0, W), RS[y], BQ, nm);
      for (let x = 0; x < W; x++) if (G[y * W + x] === -1) {
        const i = y * W + x;
        RM[i] = 0.5 * RM[i] + 0.5 * nm[x];
      }
    }
    for (let x = 0; x < W; x++) {
      let u = false;
      for (let y = 0; y < H; y++) {
        const v = G[y * W + x];
        CB[y] = v; BQ[y] = v === 1 ? 1 : v === 0 ? 0 : cl(RM[y * W + x]);
        if (v === -1) u = true;
      }
      if (!u) continue;
      soft(CB.subarray(0, H), CS[x], BQ, nm);
      for (let y = 0; y < H; y++) if (G[y * W + x] === -1) {
        const i = y * W + x;
        CM[i] = 0.5 * CM[i] + 0.5 * nm[y];
      }
    }
  }
}
function bel(i: number): number {
  const r = RM[i], c = CM[i], a = r * c, b = (1 - r) * (1 - c);
  return a + b > 0 ? a / (a + b) : 0.5;
}
type S = { n: number; b: number; s: boolean; m: number; f: number; w: number };
function dfs(p: P, st: S, d: number): boolean {
  if (st.s) return false;
  if (++st.n > st.b) { st.s = true; return false; }
  if (U === 0) return true;
  // Endgame: branch on the most constrained line's placements.
  if (U <= 400) {
    const pl = pick(), ln = new Int8Array(pl.r ? W : H);
    const pc = pl.r ? RS[pl.i] : CS[pl.i];
    if (pl.r) for (let x = 0; x < W; x++) ln[x] = G[pl.i * W + x];
    else for (let y = 0; y < H; y++) ln[y] = G[y * W + pl.i];
    const ps: number[][] = [];
    enu(ln, pc, ps, 13);
    if (ps.length >= 2 && ps.length <= 12) {
      for (const st2 of ps) {
        const mk = TR.length;
        if (pl.r) {
          const y = pl.i;
          for (let x = 0; x < W; x++) set(y * W + x, 0);
          for (let b = 0; b < st2.length; b++) for (let c = 0; c < pc[b]; c++) set(y * W + st2[b] + c, 1);
        } else {
          const x = pl.i;
          for (let y = 0; y < H; y++) set(y * W + x, 0);
          for (let b = 0; b < st2.length; b++) for (let c = 0; c < pc[b]; c++) set((st2[b] + c) * W + x, 1);
        }
        const t = touch(mk);
        if (prop(t.r, t.c) && dfs(p, st, d + 1)) return true;
        undo(mk);
        if (st.s) return false;
      }
      return false;
    }
  }
  bp(d === 0 ? st.f : st.w);
  let bc = -1, bcell = -1, bb = 0.5, wc = 2, wcell = -1;
  for (let i = 0; i < G.length; i++) {
    if (G[i] !== -1) continue;
    const b = bel(i), ce = Math.abs(b - 0.5);
    if (ce > bc) { bc = ce; bcell = i; bb = b; }
    if (ce < wc) { wc = ce; wcell = i; }
  }
  if (bcell === -1) return true;
  // Batch-fix every very certain cell as one decision; fall back to singles.
  if (bc >= 0.45) {
    const fx: number[] = [];
    for (let i = 0; i < G.length && fx.length < st.m; i++) {
      if (G[i] !== -1) continue;
      if (Math.abs(bel(i) - 0.5) >= 0.45) fx.push(i);
    }
    if (fx.length > 1) {
      const mk = TR.length;
      for (const i of fx) set(i, bel(i) >= 0.5 ? 1 : 0);
      const t = touch(mk);
      if (prop(t.r, t.c) && dfs(p, st, d + 1)) return true;
      undo(mk);
      if (st.s) return false;
    }
  }
  const cell = bc >= 0.05 ? bcell : wcell, b = bel(cell);
  for (const v of b >= 0.5 ? [1, 0] : [0, 1]) {
    const mk = TR.length;
    set(cell, v);
    if (prop([Math.floor(cell / W)], [cell % W]) && dfs(p, st, d + 1)) return true;
    undo(mk);
    if (st.s) return false;
  }
  return false;
}
function solve(p: P): boolean {
  // Portfolio: fast batch decimation first, then single-cell decimation
  // (robust when BP is confidently wrong on a few cells). Deterministic.
  const at = [
    { m: 8, b: 250, f: 12, w: 3 },
    { m: 1, b: 600, f: 10, w: 2 },
  ];
  for (const a of at) {
    W = p.w; H = p.h; RS = p.r; CS = p.c;
    G = new Int8Array(W * H).fill(-1); U = W * H; TR.length = 0;
    RM = new Float64Array(W * H).fill(0.5); CM = new Float64Array(W * H).fill(0.5);
    const st: S = { n: 0, b: a.b, s: false, m: a.m, f: a.f, w: a.w };
    if (prop(null, null) && dfs(p, st, 0) && U === 0) return true;
  }
  for (let i = 0; i < G.length; i++) if (G[i] === -1) G[i] = 0;
  return false;
}
function main(): void {
  const ids = readdirSync(IN).filter((d) => /^i\d+$/.test(d)).sort();
  for (const id of ids) {
    const p = parse(readFileSync(`${IN}/${id}/puzzle.txt`, "utf8"));
    solve(p);
    const L: string[] = [];
    for (let y = 0; y < p.h; y++) {
      let r = "";
      for (let x = 0; x < p.w; x++) r += G[y * p.w + x] === 1 ? "#" : ".";
      L.push(r);
    }
    mkdirSync(`${OUT}/${id}`, { recursive: true });
    writeFileSync(`${OUT}/${id}/solution.txt`, L.join("\n") + "\n", "utf8");
  }
}
main();
