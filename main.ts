// Nonogram solver: line solving to a fixed point, single-cell probing, then
// depth-first search over the cells that remain. Deterministic: every limit
// is a count of work units, never the clock, and every choice follows a
// fixed order, so two runs write identical bytes.
//
// A grid is an Int8Array, row-major: 0 unknown, 1 filled, 2 empty.
// puzzle.txt: "<width> <height>", then one clue line per row, then one per
// column; an empty line's clue is "0". solution.txt: one line per row of
// '#' and '.', exactly width cells each.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------- line solving (one line, exact, by forward/backward DP) ----------
// States for a clue of k blocks: (block b, run s) with s = 0 in the gap
// before block b, s = 1..len[b] inside block b, plus a terminal state.
// fwd[j][i]: blocks 0..j-1 fit in the prefix [0, i).
// bwd[j][i]: blocks j..k-1 fit in the suffix [i, L).
// A cell can be filled exactly when some block covers it in a fitting
// arrangement; it can be empty exactly when some fitting arrangement
// leaves it empty. Cells every arrangement agrees on are settled.

class LineSolver {
  constructor(maxLen, maxBlocks) {
    this.maxLen = maxLen;
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 2));
    this.emptyBefore = new Int32Array(maxLen + 1);
    this.filledBefore = new Int32Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
    this.buf = new Int8Array(maxLen);
    this.out = new Int8Array(maxLen);
  }

  // Solve one line in place: cells are the line's current values, clue the
  // block lengths. Writes the settled values into out and returns true,
  // or returns false on contradiction. work counts the call.
  solveLine(cells, clue, out) {
    const L = cells.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;
    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (cells[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (cells[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
    // forward (boundary: no blocks fit in an empty prefix)
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const row = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[row + i - 1] === 1 && cells[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[row + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    // backward (boundary: no blocks fit in an empty suffix)
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const row = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = cells[i] !== FILLED && bwd[row + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && cells[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[row + i] = ok ? 1 : 0;
      }
    }
    // cells that can be empty
    const canEmpty = this.canEmpty;
    for (let c = 0; c < L; c++) canEmpty[c] = 0;
    for (let c = 0; c < L; c++) {
      if (cells[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    // cells that can be filled, via a difference array over block starts
    const fillMark = this.fillMark;
    for (let c = 0; c <= L; c++) fillMark[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left =
          j === 0
            ? fwd[s] === 1
            : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W2 + e] === 1
            : e < L && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const canFill = run > 0;
      const canE = canEmpty[c] === 1;
      if (!canFill && !canE) return false;
      if (cells[c] === FILLED && !canFill) return false;
      if (cells[c] === EMPTY && !canE) return false;
      out[c] = canFill && canE ? UNKNOWN : canFill ? FILLED : EMPTY;
    }
    return true;
  }
}

// ---------- puzzle ----------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].split(' ');
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function verifyGrid(p, grid) {
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.height; y++) {
    if (!same(clueOf(grid.subarray(y * p.width, (y + 1) * p.width)), p.rows[y])) return false;
  }
  const col = new Int8Array(p.height);
  for (let x = 0; x < p.width; x++) {
    for (let y = 0; y < p.height; y++) col[y] = grid[y * p.width + x];
    if (!same(clueOf(col), p.cols[x])) return false;
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------- propagation ----------

class Solver {
  constructor(p) {
    this.p = p;
    const maxLen = Math.max(p.width, p.height);
    let maxBlocks = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > maxBlocks) maxBlocks = c.length;
    this.ls = new LineSolver(maxLen, maxBlocks);
    this.work = 0; // line solves spent
  }

  // Propagate to a fixed point, starting from the dirty rows/cols.
  // Returns 'solved' | 'stuck' | 'contradiction'. Stops as 'stuck' when
  // the work budget is spent.
  propagate(grid, dirtyRows, dirtyCols, budget) {
    const { width: W, height: H, rows, cols } = this.p;
    const ls = this.ls;
    const rowBuf = ls.buf;
    const rowOut = ls.out;
    // Reuse one buffer pair for rows and columns (max length covers both).
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!dirtyRows[y]) continue;
        dirtyRows[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[y * W + x];
          if (rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > budget) return 'stuck';
        if (!ls.solveLine(rowBuf.subarray(0, W), rows[y], rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            grid[y * W + x] = rowOut[x];
            dirtyCols[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!dirtyCols[x]) continue;
        dirtyCols[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          rowBuf[y] = grid[y * W + x];
          if (rowBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > budget) return 'stuck';
        if (!ls.solveLine(rowBuf.subarray(0, H), cols[x], rowOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (rowOut[y] !== rowBuf[y]) {
            grid[y * W + x] = rowOut[y];
            dirtyRows[y] = 1;
            more = true;
          }
        }
      }
    }
    if (countUnknown(grid) === 0) return verifyGrid(this.p, grid) ? 'solved' : 'contradiction';
    return 'stuck';
  }

  allDirty() {
    return [
      new Uint8Array(this.p.height).fill(1),
      new Uint8Array(this.p.width).fill(1),
    ];
  }

  // Single-cell probing: for each unknown cell, try it both ways with
  // propagation from that cell's row and column. A value that contradicts
  // is ruled out; cells both trials agree on are settled. Repeats while
  // a pass moves anything. Returns the same statuses as propagate.
  probe(grid, budget) {
    const { width: W, height: H } = this.p;
    const [dr0, dc0] = this.allDirty();
    let status = this.propagate(grid, dr0, dc0, budget);
    if (status !== 'stuck') return status;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work > budget) return 'stuck';
        const y = Math.floor(cell / W);
        const x = cell % W;
        let solvedTrial = null;
        let contradCount = 0;
        const trials = [];
        for (const value of [FILLED, EMPTY]) {
          const g = grid.slice();
          g[cell] = value;
          const dr = new Uint8Array(H);
          const dc = new Uint8Array(W);
          dr[y] = 1;
          dc[x] = 1;
          const s = this.propagate(g, dr, dc, budget);
          if (this.work > budget) return 'stuck';
          trials.push({ grid: g, status: s });
          if (s === 'contradiction') contradCount++;
          else if (s === 'solved') solvedTrial = g;
        }
        if (solvedTrial) {
          grid.set(solvedTrial);
          return 'solved';
        }
        if (contradCount === 2) return 'contradiction';
        if (contradCount === 1) {
          // The value that did not contradict is forced.
          const good = trials[0].status === 'contradiction' ? EMPTY : FILLED;
          grid[cell] = good;
          const dr = new Uint8Array(H);
          const dc = new Uint8Array(W);
          dr[y] = 1;
          dc[x] = 1;
          const s = this.propagate(grid, dr, dc, budget);
          if (s === 'contradiction') return 'contradiction';
          if (s === 'solved') return 'solved';
          moved = true;
          continue;
        }
        // Both trials stuck: settle the cells they agree on.
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && trials[0].grid[i] !== UNKNOWN && trials[0].grid[i] === trials[1].grid[i]) {
            grid[i] = trials[0].grid[i];
            changed = true;
          }
        }
        if (changed) {
          const dr = new Uint8Array(H).fill(1);
          const dc = new Uint8Array(W).fill(1);
          const s = this.propagate(grid, dr, dc, budget);
          if (s === 'contradiction') return 'contradiction';
          if (s === 'solved') return 'solved';
          moved = true;
        }
      }
    }
    return 'stuck';
  }

  // Depth-first search over single cells. The branch cell is the first
  // unknown cell of the line (row or column) with the fewest unknowns.
  // Tries filled, then empty. nodes counts the search nodes spent.
  search(grid, nodes) {
    if (nodes.left <= 0) return null;
    nodes.left--;
    const [dr, dc] = this.allDirty();
    const status = this.propagate(grid, dr, dc, nodes.budget);
    if (status === 'solved') return grid;
    if (status === 'contradiction') return null;
    if (this.work > nodes.budget) return null; // no propagation left to guide the search
    if (nodes.left <= 0) return null;
    const { width: W, height: H } = this.p;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (const value of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[best] = value;
      const found = this.search(g, nodes);
      if (found) return found;
      if (nodes.left <= 0) return null;
    }
    return null;
  }

  solve() {
    const { width: W, height: H } = this.p;
    const cells = W * H;
    // Work budgets are counts, never the clock. Small and medium puzzles
    // are where probing pays: it collapses them to a searchable core.
    // The largest tier resists probing (a full pass settles almost
    // nothing), so it gets only a token search; spending the wall there
    // would risk the whole set timing out on a slower machine.
    const probeBudget = cells <= 2600 ? 250000 : 0;
    const searchNodes = cells <= 2600 ? 20000 : 100;
    const grid = new Int8Array(cells);
    const status = this.probe(grid, probeBudget);
    if (status === 'solved') return grid;
    if (status === 'contradiction') return grid;
    const nodes = { left: searchNodes, budget: probeBudget + 500000 };
    const found = this.search(grid, nodes);
    return found || grid;
  }
}

// ---------- main ----------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle);
  const grid = solver.solve();
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
