// Nonogram solver: exact line DP + worklist propagation + loopy belief
// propagation guiding a deterministic DFS. Reads /input/<id>/puzzle.txt,
// writes /output/<id>/solution.txt for every set. No clock, no randomness:
// the search is budgeted by node count, so two runs write identical bytes.
// Node 22, no dependencies, no network.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";

const INPUT = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR || "/output";
const DEBUG = process.env.NONO_DEBUG === "1";

// Deterministic work budget per puzzle (DFS nodes). Never the clock.
const NODE_BUDGET = Number(process.env.NONO_BUDGET || 3000);
const BP_FIRST = Number(process.env.NONO_BP_FIRST || 20);
const BP_WARM = Number(process.env.NONO_BP_WARM || 6);
const BATCH_MAX = Number(process.env.NONO_BATCH_MAX || 32);

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split("\n");
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] =>
    l.trim() === "0" ? [] : l.trim().split(/\s+/).map(Number);
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---- per-puzzle state (trail-based undo; cells only go -1 -> 0/1) ----
let PW = 0;
let PH = 0;
let PROWS: number[][] = [];
let PCOLS: number[][] = [];
let grid: Int8Array = new Int8Array(0);
let unknowns = 0;
const trail: number[] = []; // flattened pairs [index, oldValue]

function setCell(i: number, v: number): void {
  const o = grid[i];
  if (o === v) return;
  trail.push(i, o);
  grid[i] = v;
  if (o === -1) unknowns--;
}

function undo(mark: number): void {
  while (trail.length > mark) {
    const o = trail.pop() as number;
    const i = trail.pop() as number;
    grid[i] = o;
    if (o === -1) unknowns++;
  }
}

// ---- scratch buffers (reused) ----
const MAXN = 128;
const pref = new Uint8Array(64 * (MAXN + 1));
const suff = new Uint8Array(64 * (MAXN + 1));
const zeroPre = new Int32Array(MAXN + 1);
const diff = new Int32Array(MAXN + 2);
const canFillArr = new Uint8Array(MAXN);
const rowBuf = new Int8Array(MAXN);
const colBuf = new Int8Array(MAXN);

// Solve one line in place. cells: -1 unknown, 0 empty, 1 filled.
// Returns false on contradiction. Sets changed.v when a cell was fixed.
function solveLine(cells: Int8Array, clue: number[], changed: { v: boolean }): boolean {
  const n = cells.length;
  const k = clue.length;
  const stride = n + 1;
  for (let i = 0; i < n; i++) zeroPre[i + 1] = zeroPre[i] + (cells[i] === 0 ? 1 : 0);
  const fillable = (a: number, b: number): boolean => zeroPre[b] - zeroPre[a] === 0;
  for (let b = 0; b <= k; b++) pref[b * stride] = b === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) pref[i] = cells[i - 1] !== 1 && pref[i - 1] ? 1 : 0;
  for (let b = 1; b <= k; b++) {
    const L = clue[b - 1];
    const base = b * stride;
    const prevBase = (b - 1) * stride;
    for (let i = 1; i <= n; i++) {
      let ok = cells[i - 1] !== 1 && pref[base + i - 1] ? 1 : 0;
      if (i >= L && fillable(i - L, i)) {
        if (i - L === 0) {
          if (b === 1) ok = 1;
        } else if (cells[i - L - 1] !== 1 && pref[prevBase + i - L - 1]) {
          ok = 1;
        }
      }
      pref[base + i] = ok;
    }
  }
  if (!pref[k * stride + n]) return false;
  for (let b = 0; b <= k; b++) suff[b * stride + n] = b === k ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) suff[k * stride + i] = cells[i] !== 1 && suff[k * stride + i + 1] ? 1 : 0;
  for (let b = k - 1; b >= 0; b--) {
    const L = clue[b];
    const base = b * stride;
    const nextBase = (b + 1) * stride;
    for (let i = n - 1; i >= 0; i--) {
      let ok = cells[i] !== 1 && suff[base + i + 1] ? 1 : 0;
      if (i + L <= n && fillable(i, i + L)) {
        if (i + L === n) {
          if (b === k - 1) ok = 1;
        } else if (cells[i + L] !== 1 && suff[nextBase + i + L + 1]) {
          ok = 1;
        }
      }
      suff[base + i] = ok;
    }
  }
  diff.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const L = clue[b];
    const base = b * stride;
    const nextBase = (b + 1) * stride;
    for (let s = 0; s + L <= n; s++) {
      if (!fillable(s, s + L)) continue;
      const startOk = s === 0 ? b === 0 : cells[s - 1] !== 1 && pref[base + s - 1];
      if (!startOk) continue;
      const endOk = s + L === n ? b + 1 === k : cells[s + L] !== 1 && suff[nextBase + s + L + 1];
      if (!endOk) continue;
      diff[s]++;
      diff[s + L]--;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += diff[c];
    canFillArr[c] = run > 0 ? 1 : 0;
  }
  for (let c = 0; c < n; c++) {
    if (cells[c] !== -1) continue;
    let canEmpty = false;
    for (let b = 0; b <= k; b++) {
      if (pref[b * stride + c] && suff[b * stride + c + 1]) {
        canEmpty = true;
        break;
      }
    }
    if (!canFillArr[c] && !canEmpty) return false;
    if (canFillArr[c] && !canEmpty) {
      cells[c] = 1;
      changed.v = true;
    } else if (canEmpty && !canFillArr[c]) {
      cells[c] = 0;
      changed.v = true;
    }
  }
  return true;
}

// Enumerate all placements of a line consistent with known cells (at most limit).
function enumPlacements(
  cells: Int8Array,
  clue: number[],
  out: number[][],
  limit: number
): void {
  const n = cells.length;
  const k = clue.length;
  const starts: number[] = [];
  const rec = (b: number, pos: number): void => {
    if (out.length >= limit) return;
    if (b === k) {
      for (let c = pos; c < n; c++) if (cells[c] === 1) return;
      out.push(starts.slice());
      return;
    }
    const L = clue[b];
    let rest = 0;
    for (let j = b + 1; j < k; j++) rest += clue[j] + 1;
    for (let s = pos; s + L + rest <= n; s++) {
      let gapOk = true;
      for (let c = pos; c < s; c++) if (cells[c] === 1) { gapOk = false; break; }
      if (!gapOk) break;
      let fill = true;
      for (let c = s; c < s + L; c++) if (cells[c] === 0) { fill = false; break; }
      if (!fill) continue;
      if (s + L < n && cells[s + L] === 1) continue;
      starts.push(s);
      rec(b + 1, s + L + 1);
      starts.pop();
      if (out.length >= limit) return;
    }
  };
  rec(0, 0);
}

// Worklist propagation. seedR/seedC list the lines to (re)process; null = all.
function propagate(seedR: number[] | null, seedC: number[] | null): boolean {
  const W = PW;
  const H = PH;
  const qR: number[] = seedR === null ? Array.from({ length: H }, (_, i) => i) : seedR.slice();
  const qC: number[] = seedC === null ? Array.from({ length: W }, (_, i) => i) : seedC.slice();
  const inR = new Uint8Array(H);
  const inC = new Uint8Array(W);
  for (const y of qR) inR[y] = 1;
  for (const x of qC) inC[x] = 1;
  const changed = { v: false };
  while (qR.length > 0 || qC.length > 0) {
    while (qR.length > 0) {
      const y = qR.pop() as number;
      inR[y] = 0;
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
      const sub = rowBuf.subarray(0, W);
      changed.v = false;
      if (!solveLine(sub, PROWS[y], changed)) return false;
      if (changed.v) {
        for (let x = 0; x < W; x++) {
          if (grid[y * W + x] !== sub[x]) {
            setCell(y * W + x, sub[x]);
            if (!inC[x]) { inC[x] = 1; qC.push(x); }
          }
        }
      }
    }
    while (qC.length > 0) {
      const x = qC.pop() as number;
      inC[x] = 0;
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      const sub = colBuf.subarray(0, H);
      changed.v = false;
      if (!solveLine(sub, PCOLS[x], changed)) return false;
      if (changed.v) {
        for (let y = 0; y < H; y++) {
          if (grid[y * W + x] !== sub[y]) {
            setCell(y * W + x, sub[y]);
            if (!inR[y]) { inR[y] = 1; qR.push(y); }
          }
        }
      }
    }
  }
  return true;
}

// Rows/cols touched by trail entries since mark.
function touchedLines(mark: number): { rows: number[]; cols: number[] } {
  const rows: number[] = [];
  const cols: number[] = [];
  const rowSeen = new Uint8Array(PH);
  const colSeen = new Uint8Array(PW);
  for (let t = mark; t < trail.length; t += 2) {
    const i = trail[t];
    const y = Math.floor(i / PW);
    const x = i % PW;
    if (!rowSeen[y]) { rowSeen[y] = 1; rows.push(y); }
    if (!colSeen[x]) { colSeen[x] = 1; cols.push(x); }
  }
  return { rows, cols };
}

// ---------- loopy belief propagation ----------
// Rmsg[y][x]: row factor's message = P(cell filled) as the row factor sees it.
// Cmsg[y][x]: same from the column factor. Belief = normalized product.
let Rmsg = new Float64Array(0);
let Cmsg = new Float64Array(0);
const bpF = new Float64Array(64 * (MAXN + 1));
const bpB = new Float64Array(64 * (MAXN + 1));
const bpQ = new Float64Array(MAXN);
const bpAcc = new Float64Array(MAXN + 1);
const bpWin = new Float64Array(MAXN + 1);

function clampBelief(v: number): number {
  return v < 0.001 ? 0.001 : v > 0.999 ? 0.999 : v;
}

// Soft forward-backward for one line. cells: current known values (-1/0/1).
// q[c]: incoming belief P(filled) from the other factor (exact 0/1 if known).
// Writes the factor's outgoing message (P(filled)) for unknown cells into out.
function softLine(cells: Int8Array, clue: number[], q: Float64Array, out: Float64Array): void {
  const n = cells.length;
  const k = clue.length;
  const stride = n + 1;
  // Forward: F[b][i] = weight of first b blocks in cells [0, i).
  for (let b = 0; b <= k; b++) bpF[b * stride] = b === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) bpF[i] = bpF[i - 1] * (1 - q[i - 1]);
  for (let b = 1; b <= k; b++) {
    const L = clue[b - 1];
    const base = b * stride;
    const prevBase = (b - 1) * stride;
    // Sliding window products of q over length L.
    let prod = 1;
    let zeros = 0;
    for (let c = 0; c < L; c++) {
      if (q[c] === 0) zeros++;
      else prod *= q[c];
    }
    for (let s = 0; s + L <= n; s++) {
      if (s > 0) {
        const outC = s - 1;
        const inC = s + L - 1;
        if (q[outC] === 0) zeros--;
        else prod /= q[outC];
        if (q[inC] === 0) zeros++;
        else prod *= q[inC];
      }
      bpWin[s] = zeros > 0 ? 0 : prod;
    }
    for (let i = 1; i <= n; i++) {
      let v = bpF[base + i - 1] * (1 - q[i - 1]);
      if (i >= L) {
        const s = i - L;
        const w = bpWin[s];
        if (w > 0) {
          if (s === 0) {
            if (b === 1) v += w;
          } else {
            v += bpF[prevBase + s - 1] * (1 - q[s - 1]) * w;
          }
        }
      }
      bpF[base + i] = v;
    }
  }
  const Z = bpF[k * stride + n];
  if (Z <= 0) {
    for (let c = 0; c < n; c++) if (cells[c] === -1) out[c] = 0.5;
    return;
  }
  // Backward: B[b][i] = weight of blocks b..k-1 in cells [i, n).
  for (let b = 0; b <= k; b++) bpB[b * stride + n] = b === k ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) bpB[k * stride + i] = bpB[k * stride + i + 1] * (1 - q[i]);
  for (let b = k - 1; b >= 0; b--) {
    const L = clue[b];
    const base = b * stride;
    const nextBase = (b + 1) * stride;
    let prod = 1;
    let zeros = 0;
    for (let c = 0; c < L; c++) {
      if (q[c] === 0) zeros++;
      else prod *= q[c];
    }
    for (let s = 0; s + L <= n; s++) {
      if (s > 0) {
        const outC = s - 1;
        const inC = s + L - 1;
        if (q[outC] === 0) zeros--;
        else prod /= q[outC];
        if (q[inC] === 0) zeros++;
        else prod *= q[inC];
      }
      bpWin[s] = zeros > 0 ? 0 : prod;
    }
    for (let i = n - 1; i >= 0; i--) {
      let v = bpB[base + i + 1] * (1 - q[i]);
      if (i + L <= n) {
        const w = bpWin[i];
        if (w > 0) {
          if (i + L === n) {
            if (b === k - 1) v += w;
          } else {
            v += (1 - q[i + L]) * bpB[nextBase + i + L + 1] * w;
          }
        }
      }
      bpB[base + i] = v;
    }
  }
  // Marginals: accumulate per-cell filled weight via difference array.
  bpAcc.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const L = clue[b];
    const base = b * stride;
    const nextBase = (b + 1) * stride;
    let prod = 1;
    let zeros = 0;
    for (let c = 0; c < L; c++) {
      if (q[c] === 0) zeros++;
      else prod *= q[c];
    }
    for (let s = 0; s + L <= n; s++) {
      if (s > 0) {
        const outC = s - 1;
        const inC = s + L - 1;
        if (q[outC] === 0) zeros--;
        else prod /= q[outC];
        if (q[inC] === 0) zeros++;
        else prod *= q[inC];
      }
      const w = zeros > 0 ? 0 : prod;
      if (w === 0) continue;
      let before: number;
      if (s === 0) {
        if (b !== 0) continue;
        before = 1;
      } else {
        before = bpF[base + s - 1] * (1 - q[s - 1]);
      }
      if (before === 0) continue;
      let after: number;
      if (s + L === n) {
        if (b + 1 !== k) continue;
        after = 1;
      } else {
        after = (1 - q[s + L]) * bpB[nextBase + s + L + 1];
      }
      if (after === 0) continue;
      const term = before * w * after;
      bpAcc[s] += term;
      bpAcc[s + L] -= term;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += bpAcc[c];
    if (cells[c] !== -1) continue;
    const m1 = run / Z;
    // Factor message: remove this cell's own incoming belief, then normalize.
    const a = m1 / q[c];
    const bb = (1 - m1) / (1 - q[c]);
    const sum = a + bb;
    out[c] = sum > 0 ? clampBelief(a / sum) : 0.5;
  }
}

function runBP(iterations: number): void {
  const W = PW;
  const H = PH;
  const newMsg = new Float64Array(MAXN);
  const converge = process.env.NONO_BP_CONVERGE === "1";
  const maxIt = converge ? 100 : iterations;
  for (let it = 0; it < maxIt; it++) {
    let maxDelta = 0;
    // Row pass.
    for (let y = 0; y < H; y++) {
      let hasUnknown = false;
      for (let x = 0; x < W; x++) {
        const v = grid[y * W + x];
        rowBuf[x] = v;
        bpQ[x] = v === 1 ? 1 : v === 0 ? 0 : clampBelief(Cmsg[y * W + x]);
        if (v === -1) hasUnknown = true;
      }
      if (!hasUnknown) continue;
      softLine(rowBuf.subarray(0, W), PROWS[y], bpQ, newMsg);
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== -1) continue;
        const i = y * W + x;
        const nv = 0.5 * Rmsg[i] + 0.5 * newMsg[x];
        const d = Math.abs(nv - Rmsg[i]);
        if (d > maxDelta) maxDelta = d;
        Rmsg[i] = nv;
      }
    }
    // Column pass.
    for (let x = 0; x < W; x++) {
      let hasUnknown = false;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x];
        colBuf[y] = v;
        bpQ[y] = v === 1 ? 1 : v === 0 ? 0 : clampBelief(Rmsg[y * W + x]);
        if (v === -1) hasUnknown = true;
      }
      if (!hasUnknown) continue;
      softLine(colBuf.subarray(0, H), PCOLS[x], bpQ, newMsg);
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] !== -1) continue;
        const i = y * W + x;
        const nv = 0.5 * Cmsg[i] + 0.5 * newMsg[y];
        const d = Math.abs(nv - Cmsg[i]);
        if (d > maxDelta) maxDelta = d;
        Cmsg[i] = nv;
      }
    }
    if (converge && maxDelta < 1e-4) break;
  }
}

// Belief of a cell from both factor messages, normalized.
function belief(i: number): number {
  const r = Rmsg[i];
  const c = Cmsg[i];
  const a = r * c;
  const b = (1 - r) * (1 - c);
  return a + b > 0 ? a / (a + b) : 0.5;
}

interface SearchState {
  nodes: number;
  budget: number;
  stopped: boolean;
  batchMax: number;
  bpFirst: number;
  bpWarm: number;
}

// The line (row or column) with the fewest unknown cells.
function pickBranchLine(): { isRow: boolean; index: number; cells: number[] } {
  const W = PW;
  const H = PH;
  let bestUnknown = 1e9;
  let best: { isRow: boolean; index: number; cells: number[] } = { isRow: true, index: 0, cells: [] };
  for (let y = 0; y < H; y++) {
    const cells: number[] = [];
    for (let x = 0; x < W; x++) if (grid[y * W + x] === -1) cells.push(y * W + x);
    if (cells.length > 0 && cells.length < bestUnknown) {
      bestUnknown = cells.length;
      best = { isRow: true, index: y, cells };
      if (cells.length === 1) return best;
    }
  }
  for (let x = 0; x < W; x++) {
    const cells: number[] = [];
    for (let y = 0; y < H; y++) if (grid[y * W + x] === -1) cells.push(y * W + x);
    if (cells.length > 0 && cells.length < bestUnknown) {
      bestUnknown = cells.length;
      best = { isRow: false, index: x, cells };
      if (cells.length === 1) return best;
    }
  }
  return best;
}

function dfs(p: Puzzle, st: SearchState, depth: number): boolean {
  if (st.stopped) return false;
  if (++st.nodes > st.budget) {
    st.stopped = true;
    return false;
  }
  if (unknowns === 0) return true;
  // Placement branching on the most constrained line, endgame only: there
  // its lines hold few unknowns, so this is exact and cheap, and needs no BP.
  // (In the early game BP's batch fixes move far faster than one line a node.)
  if (unknowns <= 400) {
    const pl = pickBranchLine();
    const LW = PW;
    const LH = PH;
    const pline = new Int8Array(pl.isRow ? LW : LH);
    const pclue = pl.isRow ? PROWS[pl.index] : PCOLS[pl.index];
    if (pl.isRow) {
      for (let x = 0; x < LW; x++) pline[x] = grid[pl.index * LW + x];
    } else {
      for (let y = 0; y < LH; y++) pline[y] = grid[y * LW + pl.index];
    }
    const placements: number[][] = [];
    enumPlacements(pline, pclue, placements, 13);
    if (placements.length >= 2 && placements.length <= 12) {
      for (const starts of placements) {
        const mark = trail.length;
        if (pl.isRow) {
          const y = pl.index;
          for (let x = 0; x < LW; x++) setCell(y * LW + x, 0);
          for (let b = 0; b < starts.length; b++) {
            for (let c = 0; c < pclue[b]; c++) setCell(y * LW + starts[b] + c, 1);
          }
        } else {
          const x = pl.index;
          for (let y = 0; y < LH; y++) setCell(y * LW + x, 0);
          for (let b = 0; b < starts.length; b++) {
            for (let c = 0; c < pclue[b]; c++) setCell((starts[b] + c) * LW + x, 1);
          }
        }
        const t = touchedLines(mark);
        if (propagate(t.rows, t.cols) && dfs(p, st, depth + 1)) return true;
        undo(mark);
        if (st.stopped) return false;
      }
      return false;
    }
  }
  runBP(depth === 0 ? st.bpFirst : st.bpWarm);
  // Most certain unknown cell, and most uncertain one.
  let bestCert = -1;
  let bestCell = -1;
  let bestBelief = 0.5;
  let worstCert = 2;
  let worstCell = -1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== -1) continue;
    const b = belief(i);
    const cert = Math.abs(b - 0.5);
    if (cert > bestCert) {
      bestCert = cert;
      bestCell = i;
      bestBelief = b;
    }
    if (cert < worstCert) {
      worstCert = cert;
      worstCell = i;
    }
  }
  if (bestCell === -1) return true;
  if (DEBUG && st.nodes <= 80) {
    console.error(`  node=${st.nodes} depth=${depth} unk=${unknowns} bestCert=${bestCert.toFixed(3)}`);
  }
  // Batch-fix every very certain cell as one decision; fall back to singles.
  if (bestCert >= 0.45) {
    const fixes: number[] = [];
    for (let i = 0; i < grid.length && fixes.length < st.batchMax; i++) {
      if (grid[i] !== -1) continue;
      const b = belief(i);
      if (Math.abs(b - 0.5) >= 0.45) fixes.push(i);
    }
    if (fixes.length > 1) {
      if (DEBUG) {
        console.error(`  batch node=${st.nodes} n=${fixes.length} ${fixes.slice(0, 8).map((i) => `${i}:${belief(i) >= 0.5 ? 1 : 0}`).join(",")}`);
      }
      const mark = trail.length;
      for (const i of fixes) setCell(i, belief(i) >= 0.5 ? 1 : 0);
      const t = touchedLines(mark);
      if (propagate(t.rows, t.cols) && dfs(p, st, depth + 1)) return true;
      undo(mark);
      if (st.stopped) return false;
    }
  }
  // Single-cell decision: most certain cell if any certainty, else most uncertain.
  // NONO_BRANCH=uncertain flips the choice (split on the least-known cell).
  const cell =
    process.env.NONO_BRANCH === "uncertain"
      ? worstCell
      : bestCert >= 0.05
        ? bestCell
        : worstCell;
  const b = belief(cell);
  const order = b >= 0.5 ? [1, 0] : [0, 1];
  for (const value of order) {
    const mark = trail.length;
    setCell(cell, value);
    const y = Math.floor(cell / PW);
    const x = cell % PW;
    if (propagate([y], [x]) && dfs(p, st, depth + 1)) return true;
    undo(mark);
    if (st.stopped) return false;
  }
  return false;
}

function solvePuzzle(p: Puzzle): { nodes: number; stopped: boolean; solved: boolean } {
  // Portfolio, deterministic: fast batch decimation first (most puzzles fall
  // in tens of nodes), then single-cell decimation (robust when BP is
  // confidently wrong on a few cells). Each attempt restarts from scratch.
  const attempts = [
    { batchMax: 8, budget: 250, bpFirst: 12, bpWarm: 3 },
    { batchMax: 1, budget: 600, bpFirst: 10, bpWarm: 2 },
  ];
  let totalNodes = 0;
  for (const att of attempts) {
    PW = p.width;
    PH = p.height;
    PROWS = p.rows;
    PCOLS = p.cols;
    grid = new Int8Array(PW * PH).fill(-1);
    unknowns = PW * PH;
    trail.length = 0;
    Rmsg = new Float64Array(PW * PH).fill(0.5);
    Cmsg = new Float64Array(PW * PH).fill(0.5);
    const st: SearchState = { nodes: 0, budget: att.budget, stopped: false, batchMax: att.batchMax, bpFirst: att.bpFirst, bpWarm: att.bpWarm };
    let ok = false;
    if (propagate(null, null)) {
      if (DEBUG) console.error(`  root unknowns=${unknowns}`);
      ok = dfs(p, st, 0);
    }
    totalNodes += st.nodes;
    if (DEBUG) {
      console.error(`  attempt batch=${att.batchMax} nodes=${st.nodes} stopped=${st.stopped} solved=${ok}`);
    }
    if (ok && unknowns === 0) {
      return { nodes: totalNodes, stopped: false, solved: true };
    }
    // Keep the grid as-is (unknowns become '.' below) and try the next attempt.
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) grid[i] = 0;
  return { nodes: totalNodes, stopped: true, solved: false };
}

function main(): void {
  const ids = readdirSync(INPUT)
    .filter((d) => /^i\d+$/.test(d))
    .sort();
  for (const id of ids) {
    const text = readFileSync(`${INPUT}/${id}/puzzle.txt`, "utf8");
    const puzzle = parsePuzzle(text);
    const t0 = DEBUG ? Date.now() : 0;
    const { nodes, stopped } = solvePuzzle(puzzle);
    if (DEBUG) {
      console.error(`${id}: ${puzzle.width}x${puzzle.height} nodes=${nodes} stopped=${stopped} ms=${Date.now() - t0}`);
    }
    const lines: string[] = [];
    for (let y = 0; y < puzzle.height; y++) {
      let row = "";
      for (let x = 0; x < puzzle.width; x++) {
        row += grid[y * puzzle.width + x] === 1 ? "#" : ".";
      }
      lines.push(row);
    }
    mkdirSync(`${OUTPUT}/${id}`, { recursive: true });
    writeFileSync(`${OUTPUT}/${id}/solution.txt`, lines.join("\n") + "\n", "utf8");
  }
}

main();
