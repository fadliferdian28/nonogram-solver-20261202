// Nonogram solver — original work, written for make.fun nonogram-solver-01-run-20261202.
//
// Method: exact line-DP propagation to a fixed point, then depth-first search that
// branches on a WHOLE line (the line with the fewest consistent placements), not on
// single cells. Deterministic: budgets are counted in work (search nodes), never in
// wall-clock time, and every iteration order is fixed, so two runs write the same bytes.
//
// Input:  /input/<id>/puzzle.txt — "W H", then H row clues, then W column clues;
//         a clue line is space-separated block lengths, an empty clue is "0".
// Output: /output/<id>/solution.txt — H lines of W '#' / '.' cells.
// Node 22, standard library only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0; // unknown
const F = 1; // filled
const E = 2; // empty

// ---- per-puzzle scratch (reused; a solve never interleaves two line solves) ----
let fwd, bwd, preF, preE, fillMark, canEmpty, cntA;
let rowBuf, rowOut, colBuf, colOut;
let nodes = 0; // search nodes spent on this puzzle
let nodeLimit = 0;
// Belief-propagation scratch.
let FW, BW, PWF, fillAcc; // weighted line-DP tables (Float64)
let R, C, B; // row / column messages and combined beliefs per cell
let wF, wE, marg, bpLine; // per-line weights, marginals, line buffer

function allocScratch(W, H, maxK) {
  const maxN = Math.max(W, H);
  const cells = (maxK + 1) * (maxN + 1);
  fwd = new Uint8Array(cells);
  bwd = new Uint8Array(cells);
  cntA = new Int32Array(cells);
  preF = new Int32Array(maxN + 1);
  preE = new Int32Array(maxN + 1);
  fillMark = new Int32Array(maxN + 1);
  canEmpty = new Uint8Array(maxN);
  rowBuf = new Int8Array(maxN);
  rowOut = new Int8Array(maxN);
  colBuf = new Int8Array(maxN);
  colOut = new Int8Array(maxN);
  FW = new Float64Array(cells);
  BW = new Float64Array(cells);
  PWF = new Float64Array(maxN + 1);
  fillAcc = new Float64Array(maxN + 1);
  R = new Float64Array(W * H);
  C = new Float64Array(W * H);
  B = new Float64Array(W * H);
  wF = new Float64Array(maxN);
  wE = new Float64Array(maxN);
  marg = new Float64Array(maxN);
  bpLine = new Int8Array(maxN);
}

function prefix(line) {
  const n = line.length;
  preF[0] = 0;
  preE[0] = 0;
  for (let i = 0; i < n; i++) {
    preF[i + 1] = preF[i] + (line[i] === F ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === E ? 1 : 0);
  }
}
const noF = (a, b) => preF[b] - preF[a] === 0;
const noE = (a, b) => preE[b] - preE[a] === 0;

// One line solved exactly: every placement of the blocks consistent with the known
// cells is weighed; cells all placements agree on are forced into `out`.
// Returns false on contradiction (no placement fits, or a known cell fits none).
function solveLine(line, clue, out) {
  const n = line.length;
  const k = clue.length;
  const W = n + 1;
  prefix(line);
  // fwd[j*W+i]: blocks 0..j-1 fit in cells [0,i).
  for (let i = 0; i <= n; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W] = 0; // no block fits in zero cells
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      if (line[i - 1] !== F && fwd[base + i - 1]) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        if (j === 1) ok = fwd[s] ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== F && fwd[prev + s - 1]) ok = 1;
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W + n]) return false;
  // bwd[j*W+i]: blocks j..k-1 fit in cells [i,n).
  for (let i = 0; i <= n; i++) bwd[k * W + i] = noF(i, n) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W + n] = 0; // no block fits in zero cells
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== F && bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= n && noE(i, e)) {
        if (j === k - 1) ok = bwd[k * W + e] ? 1 : 0;
        else if (e < n && line[e] !== F && bwd[next + e + 1]) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }
  // A cell can be empty when some split of the blocks leaves it out.
  for (let c = 0; c < n; c++) {
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] && bwd[j * W + c + 1]) { e = 1; break; }
    }
    canEmpty[c] = e;
  }
  // A cell can be filled when some block covers it; difference array over placements.
  for (let i = 0; i <= n; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    for (let s = 0; s + len <= n; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== F && fwd[base + s - 1];
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W + e] : e < n && line[e] !== F && bwd[next + e + 1];
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (line[c] === F) {
      if (!f) return false;
      out[c] = F;
    } else if (line[c] === E) {
      if (!e) return false;
      out[c] = E;
    } else {
      if (!f && !e) return false;
      out[c] = f && e ? U : f ? F : E;
    }
  }
  return true;
}

// Whether a full grid satisfies every clue.
function verify(puz, grid) {
  const { W, H, rows, cols } = puz;
  for (let y = 0; y < H; y++) {
    if (!lineMatches(grid, y * W, 1, W, rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!lineMatches(grid, x, W, H, cols[x])) return false;
  }
  return true;
}
function lineMatches(grid, start, step, len, clue) {
  let run = 0;
  let b = 0;
  for (let i = 0; i < len; i++) {
    if (grid[start + i * step] === F) run++;
    else if (run > 0) {
      if (b >= clue.length || clue[b] !== run) return false;
      b++;
      run = 0;
    }
  }
  if (run > 0) {
    if (b >= clue.length || clue[b] !== run) return false;
    b++;
  }
  return b === clue.length;
}

// Line solving to a fixed point on `grid` (changed in place). `dr`/`dc` are the
// initially dirty rows/columns (null = all of them: the first call on a puzzle).
// Only lines holding a changed cell can gain new forced cells, so a child node
// re-propagates from just the lines its branch touched. Returns as before.
function propagate(puz, grid, dr, dc) {
  const { W, H, rows, cols } = puz;
  const rowDirty = dr ?? new Uint8Array(H).fill(1);
  const colDirty = dc ?? new Uint8Array(W).fill(1);
  for (;;) {
    let more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
      if (!solveLine(rowBuf.subarray(0, W), rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      if (!solveLine(colBuf.subarray(0, H), cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
    if (!more) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  return verify(puz, grid) ? 'solved' : 'contradiction';
}

// Number of placements of `clue` consistent with `line`, capped at cap+1.
function countPlacements(line, clue, cap) {
  const n = line.length;
  const k = clue.length;
  const W = n + 1;
  prefix(line);
  for (let i = 0; i <= n; i++) cntA[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) cntA[j * W] = 0; // no block fits in zero cells
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (line[i - 1] !== F) {
        v = cntA[base + i - 1];
        if (v > cap) v = cap + 1;
      }
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        let add = 0;
        if (j === 1) add = cntA[s];
        else if (s >= 1 && line[s - 1] !== F) add = cntA[prev + s - 1];
        v += add;
        if (v > cap) v = cap + 1;
      }
      cntA[base + i] = v;
    }
  }
  return cntA[k * W + n];
}

// The line (row or column) with the fewest consistent placements.
// Returns {row: boolean, idx: number, count: number}.
function pickLine(puz, grid) {
  const { W, H, rows, cols } = puz;
  let best = null;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) {
      rowBuf[x] = grid[y * W + x];
      if (rowBuf[x] === U) unk++;
    }
    if (unk === 0) continue;
    const c = countPlacements(rowBuf.subarray(0, W), rows[y], 64);
    if (c < bestCount) {
      bestCount = c;
      best = { row: true, idx: y, count: c };
      if (c <= 2) return best;
    }
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) {
      colBuf[y] = grid[y * W + x];
      if (colBuf[y] === U) unk++;
    }
    if (unk === 0) continue;
    const c = countPlacements(colBuf.subarray(0, H), cols[x], 64);
    if (c < bestCount) {
      bestCount = c;
      best = { row: false, idx: x, count: c };
      if (c <= 2) return best;
    }
  }
  return best;
}

// Enumerate the placements of a line (block starts), at most `cap` of them.
// Caller guarantees the true count is small (see pickLine).
function enumPlacements(line, clue, cap, out) {
  const n = line.length;
  const k = clue.length;
  prefix(line);
  // remMin[j]: cells the blocks j..k-1 need at minimum (blocks + separators).
  const remMin = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) remMin[j] = remMin[j + 1] + clue[j] + 1;
  remMin[k] = 0;
  const starts = new Int32Array(k);
  const place = (j, pos) => {
    if (out.length >= cap) return;
    // The separator cell after the previous block (pos-1) must not be filled;
    // otherwise that filled cell would belong to no block.
    if (j > 0 && pos - 1 < n && line[pos - 1] === F) return;
    if (j === k) {
      // Tail after the last block (pos can exceed n when it ends exactly at n).
      if (pos <= n && !noF(pos, n)) return;
      out.push(Array.from(starts));
      return;
    }
    const len = clue[j];
    for (let s = pos; s + remMin[j] - 1 <= n; s++) {
      if (!noF(pos, s)) break; // gap cells before the block must be empty-able
      if (!noE(s, s + len)) continue;
      starts[j] = s;
      place(j + 1, s + len + 1);
      if (out.length >= cap) return;
    }
  };
  place(0, 0);
}

// Apply one placement (block starts) to a whole line of a grid copy, and mark
// every perpendicular line whose cell changed in `dirty` (Uint8Array, set to 1).
// Returns the number of changed cells.
function applyPlacement(puz, grid, br, starts, dirty) {
  const { W, H, rows, cols } = puz;
  let changed = 0;
  if (br.row) {
    const y = br.idx;
    const clue = rows[y];
    let p = 0;
    for (let x = 0; x < W; x++) {
      let filled = false;
      if (p < clue.length) {
        const s = starts[p];
        if (x >= s && x < s + clue[p]) filled = true;
        if (x === s + clue[p]) p++;
      }
      const v = filled ? F : E;
      if (grid[y * W + x] !== v) {
        grid[y * W + x] = v;
        dirty[x] = 1;
        changed++;
      }
    }
  } else {
    const x = br.idx;
    const clue = cols[x];
    let p = 0;
    for (let y = 0; y < H; y++) {
      let filled = false;
      if (p < clue.length) {
        const s = starts[p];
        if (y >= s && y < s + clue[p]) filled = true;
        if (y === s + clue[p]) p++;
      }
      const v = filled ? F : E;
      if (grid[y * W + x] !== v) {
        grid[y * W + x] = v;
        dirty[y] = 1;
        changed++;
      }
    }
  }
  return changed;
}

// Depth-first search for one solution. `dr`/`dc` are the dirty lines to start
// propagation from (null = all, at the root). Returns the solved grid or null
// (null also when the node budget runs out — the caller writes a fallback grid).
function dfs(puz, grid, dr, dc) {
  nodes++;
  if (nodes > nodeLimit) return null;
  const st = propagate(puz, grid, dr, dc);
  if (st === 'contradiction') return null;
  if (st === 'solved') return grid;
  const br = pickLine(puz, grid);
  if (br === null) return null;
  if (br.count <= 64) {
    const { W, H, rows, cols } = puz;
    const line = br.row ? rows[br.idx] : cols[br.idx];
    const len = br.row ? W : H;
    const buf = br.row ? rowBuf : colBuf;
    if (br.row) for (let x = 0; x < W; x++) buf[x] = grid[br.idx * W + x];
    else for (let y = 0; y < H; y++) buf[y] = grid[y * W + br.idx];
    const placements = [];
    enumPlacements(buf.subarray(0, len), line, 64, placements);
    for (const pl of placements) {
      const g2 = grid.slice();
      const dirty = new Uint8Array(len);
      applyPlacement(puz, g2, br, pl, dirty);
      // The placed line is now fully known; only its perpendiculars can move.
      const r = br.row
        ? dfs(puz, g2, new Uint8Array(puz.H), dirty)
        : dfs(puz, g2, dirty, new Uint8Array(puz.W));
      if (r) return r;
      if (nodes > nodeLimit) return null;
    }
    return null;
  }
  // Too many placements to enumerate: branch on the first unknown cell of the line.
  const { W } = puz;
  let cell = -1;
  if (br.row) {
    for (let x = 0; x < W; x++) if (grid[br.idx * W + x] === U) { cell = br.idx * W + x; break; }
  } else {
    for (let y = 0; y < puz.H; y++) if (grid[y * W + br.idx] === U) { cell = y * W + br.idx; break; }
  }
  if (cell < 0) return null;
  for (const v of [F, E]) {
    const g2 = grid.slice();
    g2[cell] = v;
    const dr = new Uint8Array(puz.H);
    const dc = new Uint8Array(puz.W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    const r = dfs(puz, g2, dr, dc);
    if (r) return r;
    if (nodes > nodeLimit) return null;
  }
  return null;
}

// ---- Belief propagation (loopy BP with exact-DP line marginals) ----
// A line's cavity message: P(cell filled) from this line alone, excluding the
// cell's own incoming weight. Weights come from the other direction's messages
// (clamped to [0.01, 0.99]); known cells are enforced structurally (never by a
// zero weight, so no product underflows: weights stay in [0.01, 1]).
// Returns false when no placement fits (contradiction).
function lineMarginals(line, clue, wF_, wE_, out) {
  const n = line.length, k = clue.length, W = n + 1;
  prefix(line);
  PWF[0] = 1;
  for (let i = 0; i < n; i++) PWF[i + 1] = PWF[i] * wF_[i];
  FW[0] = 1;
  for (let i = 1; i <= n; i++) FW[i] = line[i - 1] !== F ? FW[i - 1] * wE_[i - 1] : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W, prev = (j - 1) * W;
    FW[base] = 0;
    for (let i = 1; i <= n; i++) {
      let v = line[i - 1] !== F ? FW[base + i - 1] * wE_[i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        let left = 0;
        if (j === 1) left = FW[s];
        else if (s >= 1 && line[s - 1] !== F) left = FW[prev + s - 1] * wE_[s - 1];
        if (left !== 0) v += left * (PWF[i] / PWF[s]);
      }
      FW[base + i] = v;
    }
  }
  if (FW[k * W + n] === 0) return false;
  for (let i = 0; i <= n; i++) BW[k * W + i] = 0;
  BW[k * W + n] = 1;
  for (let i = n - 1; i >= 0; i--) BW[k * W + i] = line[i] !== F ? BW[k * W + i + 1] * wE_[i] : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W, next = (j + 1) * W;
    BW[base + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let v = line[i] !== F ? BW[base + i + 1] * wE_[i] : 0;
      const e = i + len;
      if (e <= n && noE(i, e)) {
        let right = 0;
        if (j === k - 1) right = BW[k * W + e];
        else if (e < n && line[e] !== F) right = BW[next + e + 1] * wE_[e];
        if (right !== 0) v += (PWF[e] / PWF[i]) * right;
      }
      BW[base + i] = v;
    }
  }
  // Filled terms, accumulated over block placements with a difference array;
  // each term is divided by the cell's own filled weight below (cavity).
  for (let i = 0; i <= n; i++) fillAcc[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j], base = j * W, next = (j + 1) * W;
    for (let s = 0; s + len <= n; s++) {
      if (!noE(s, s + len)) continue;
      let left = 0;
      if (j === 0) left = FW[s];
      else if (s >= 1 && line[s - 1] !== F) left = FW[base + s - 1] * wE_[s - 1];
      if (left === 0) continue;
      const e = s + len;
      let right = 0;
      if (j === k - 1) right = BW[k * W + e];
      else if (e < n && line[e] !== F) right = BW[next + e + 1] * wE_[e];
      if (right === 0) continue;
      const prod = left * (PWF[e] / PWF[s]) * right;
      fillAcc[s] += prod;
      fillAcc[e] -= prod;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += fillAcc[c];
    const filled = run / wF_[c];
    let empty = 0;
    for (let j = 0; j <= k; j++) empty += FW[j * W + c] * BW[j * W + c + 1];
    const tot = filled + empty;
    out[c] = tot > 0 ? filled / tot : 0.5;
  }
  return true;
}

// One BP round: refresh row messages from column messages, then column
// messages from row messages (damped 50/50). Returns the largest message
// change, or -1 on contradiction.
function bpRound(puz, grid) {
  const { W, H, rows, cols } = puz;
  let maxDelta = 0;
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) {
      bpLine[x] = grid[y * W + x];
      if (bpLine[x] === U) unk++;
      const b = C[y * W + x];
      wF[x] = grid[y * W + x] === U ? Math.min(0.99, Math.max(0.01, b)) : 1;
      wE[x] = grid[y * W + x] === U ? Math.min(0.99, Math.max(0.01, 1 - b)) : 1;
    }
    if (unk === 0) continue; // fully known: no message to update
    if (!lineMarginals(bpLine.subarray(0, W), rows[y], wF, wE, marg)) return -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] !== U) continue;
      const nv = 0.5 * R[y * W + x] + 0.5 * marg[x];
      const d = Math.abs(nv - R[y * W + x]);
      if (d > maxDelta) maxDelta = d;
      R[y * W + x] = nv;
    }
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) {
      bpLine[y] = grid[y * W + x];
      if (bpLine[y] === U) unk++;
      const b = R[y * W + x];
      wF[y] = grid[y * W + x] === U ? Math.min(0.99, Math.max(0.01, b)) : 1;
      wE[y] = grid[y * W + x] === U ? Math.min(0.99, Math.max(0.01, 1 - b)) : 1;
    }
    if (unk === 0) continue; // fully known: no message to update
    if (!lineMarginals(bpLine.subarray(0, H), cols[x], wF, wE, marg)) return -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] !== U) continue;
      const nv = 0.5 * C[y * W + x] + 0.5 * marg[y];
      const d = Math.abs(nv - C[y * W + x]);
      if (d > maxDelta) maxDelta = d;
      C[y * W + x] = nv;
    }
  }
  return maxDelta;
}

// Combined beliefs from the two messages (known cells stay fixed).
function computeBeliefs(puz, grid) {
  const N = puz.W * puz.H;
  for (let i = 0; i < N; i++) {
    if (grid[i] === F) B[i] = 1;
    else if (grid[i] === E) B[i] = 0;
    else {
      const r = Math.min(0.99, Math.max(0.01, R[i]));
      const c = Math.min(0.99, Math.max(0.01, C[i]));
      B[i] = (r * c) / (r * c + (1 - r) * (1 - c));
    }
  }
}

// BP-guided search: at each node, run a few BP rounds, take the cells BP is
// most certain about (up to BP_BATCH of them, most certain first), and branch
// over them in order (likely value first) with full chronological backtracking.
// When BP has nothing certain to say, or the depth budget is spent, fall back
// to the plain line-branching search. BP work is counted in `nodes` too, so
// the whole solve stays within a deterministic work budget.
const BP_ROUNDS = 10;
const BP_THRESH = 0.30; // |belief - 0.5| above this counts as certain
const BP_BATCH = 64;
const BP_MAX_DEPTH = 40;

function bpDfs(puz, grid, depth) {
  nodes++;
  if (nodes > nodeLimit) return null;
  const st = propagate(puz, grid, null, null);
  if (st === 'contradiction') return null;
  if (st === 'solved') return grid;
  if (depth >= BP_MAX_DEPTH) return dfs(puz, grid, null, null);
  let unk = 0;
  for (let i = 0; i < puz.W * puz.H; i++) if (grid[i] === U) unk++;
  const rounds = unk > 400 ? BP_ROUNDS : unk > 120 ? 6 : 2;
  for (let r = 0; r < rounds; r++) {
    if (bpRound(puz, grid) < 0) return null;
    // A BP round costs roughly 20 plain search nodes; charge it to the budget
    // so the work budget still bounds the wall time.
    nodes += 20;
    if (nodes > nodeLimit) return null;
  }
  computeBeliefs(puz, grid);
  const N = puz.W * puz.H;
  const certain = [];
  for (let i = 0; i < N; i++) {
    if (grid[i] === U && Math.abs(B[i] - 0.5) > BP_THRESH) certain.push(i);
  }
  if (certain.length === 0) return dfs(puz, grid, null, null);
  certain.sort((a, b) => Math.abs(B[b] - 0.5) - Math.abs(B[a] - 0.5));
  if (certain.length > BP_BATCH) certain.length = BP_BATCH;
  return branchSeq(puz, grid, certain, 0, depth);
}

// Branch over a precomputed list of cells (most certain first). Each level
// tries the BP-likely value first, then the other; propagation runs after
// every fix. When the list is exhausted, re-evaluate BP from the new grid.
function branchSeq(puz, grid, list, i, depth) {
  nodes++;
  if (nodes > nodeLimit) return null;
  while (i < list.length && grid[list[i]] !== U) i++;
  if (i >= list.length) return bpDfs(puz, grid, depth + 1);
  const cell = list[i];
  const { W, H } = puz;
  const y = (cell / W) | 0;
  const x = cell % W;
  const likely = B[cell] > 0.5 ? F : E;
  for (const v of [likely, likely === F ? E : F]) {
    const g2 = grid.slice();
    g2[cell] = v;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[y] = 1;
    dc[x] = 1;
    const st = propagate(puz, g2, dr, dc);
    if (st === 'contradiction') continue;
    if (st === 'solved') return g2;
    const r = branchSeq(puz, g2, list, i + 1, depth);
    if (r) return r;
    if (nodes > nodeLimit) return null;
  }
  return null;
}

// Solve one puzzle. Returns {grid, nodes} — grid null when the budget ran out.
function solvePuzzle(puz, limit) {
  let maxK = 0;
  for (const c of [...puz.rows, ...puz.cols]) if (c.length > maxK) maxK = c.length;
  allocScratch(puz.W, puz.H, maxK);
  nodeLimit = limit;
  nodes = 0;
  const N = puz.W * puz.H;
  for (let i = 0; i < N; i++) { R[i] = 0.5; C[i] = 0.5; }
  const grid = new Int8Array(N);
  // bpDfs is complete within the budget (it falls back to the plain search
  // whenever BP has nothing certain to say), so its result is final.
  const sol = bpDfs(puz, grid, 0);
  return { grid: sol, nodes };
}

// Node budget by puzzle size: the big four get the lion's share, the small six
// are cheap. Work-counted, never clock-based, so runs are deterministic.
// GLOBAL_NODES caps the whole set: a pathological puzzle cannot eat the shared
// 60 s wall and take the other nine down with it — once the global budget is
// spent, later puzzles fall back to a well-formed (zero-scoring) grid instead
// of risking a timeout that would void the entire run.
const GLOBAL_NODES = 80000;
let globalUsed = 0;

function nodeLimitFor(W, H) {
  const m = Math.max(W, H);
  const sizeCap = m <= 30 ? 5000 : m <= 50 ? 10000 : 25000;
  return Math.max(0, Math.min(sizeCap, GLOBAL_NODES - globalUsed));
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const parse = (s) => {
    const t = (s ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < H; y++) rows.push(parse(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(parse(lines[1 + H + x]));
  return { W, H, rows, cols };
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const puz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const { grid, nodes: used } = solvePuzzle(puz, nodeLimitFor(puz.W, puz.H));
    globalUsed += used;
    if (process.env.NONO_DEBUG) {
      console.error(id, puz.W + 'x' + puz.H, 'nodes=' + used, 'solved=' + (grid !== null));
    }
    const out = [];
    for (let y = 0; y < puz.H; y++) {
      let row = '';
      for (let x = 0; x < puz.W; x++) {
        row += grid !== null && grid[y * puz.W + x] === F ? '#' : '.';
      }
      out.push(row);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
  }
}

main();
