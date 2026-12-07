// Rubik's Cube solver — make.fun bounty rubiks-cube-solver-01-run-20261206.
// One program, Node 22, no dependencies, no network, no clock reads.
// Method: Herbert Kociemba's two-phase algorithm, implemented from scratch in
// this file: a cubie model, phase-1 coordinates (corner twist, edge flip,
// UD-slice edges) with BFS pruning tables, phase-2 coordinates (corner
// permutation, UD-edge permutation, slice permutation) with BFS pruning
// tables, IDA* search with deterministic node budgets, six whole-cube
// orientations, and iterative tightening toward par. Determinism comes from
// node budgets only: two runs on the same input write the same bytes.
//
// Usage: node main.ts  (reads $MAKEFUN_INPUT_DIR or /input, writes
// $MAKEFUN_OUTPUT_DIR or /output, one solution.txt per instance id.)

/* eslint-disable no-unused-vars */
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

// ---------------------------------------------------------------------------
// 1. Geometry: facelets in 3D, face turns derived from rotations.
// ---------------------------------------------------------------------------
// Faces in Kociemba order U, R, F, D, L, B. A facelet index is face*9+row*3+col
// (row/col as the face is seen from outside, U up for the side faces, F at
// the bottom of U's picture and at the top of D's). Doubled 3D coordinates
// are used so every value is an integer: the cube spans -3..3 on each axis.
export const FACES = 'URFDLB';
const FACE_NORMAL = [
  [0, 3, 0], [3, 0, 0], [0, 0, 3], [0, -3, 0], [-3, 0, 0], [0, 0, -3],
];
// For each face: the doubled 3D direction of +col (right) and +row (down)
// as the face is seen from outside.
const FACE_RIGHT = [
  [3, 0, 0], [0, 0, -3], [3, 0, 0], [3, 0, 0], [0, 0, 3], [-3, 0, 0],
];
const FACE_DOWN = [
  [0, 0, 3], [0, -3, 0], [0, -3, 0], [0, 0, -3], [0, -3, 0], [0, -3, 0],
];

// Doubled position and normal of every facelet.
const FLET_POS = new Int8Array(54 * 3);
const FLET_NRM = new Int8Array(54 * 3);
for (let f = 0; f < 6; f++) {
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const i = f * 9 + r * 3 + c;
      for (let k = 0; k < 3; k++) {
        FLET_POS[i * 3 + k] =
          FACE_NORMAL[f][k] + (c - 1) * FACE_RIGHT[f][k] + (r - 1) * FACE_DOWN[f][k];
        FLET_NRM[i * 3 + k] = FACE_NORMAL[f][k];
      }
    }
  }
}

function findFacelet(px, py, pz, nx, ny, nz) {
  for (let i = 0; i < 54; i++) {
    if (
      FLET_POS[i * 3] === px && FLET_POS[i * 3 + 1] === py && FLET_POS[i * 3 + 2] === pz &&
      FLET_NRM[i * 3] === nx && FLET_NRM[i * 3 + 1] === ny && FLET_NRM[i * 3 + 2] === nz
    ) return i;
  }
  throw new Error('no facelet at that position');
}

// Axis rotations by +-90 degrees (right-hand rule). Each takes [x,y,z] and
// returns the rotated triple. rotX90: y->z, z->-y, etc.
const ROT = {
  x90: (x, y, z) => [x, -z, y],
  x270: (x, y, z) => [x, z, -y],
  y90: (x, y, z) => [z, y, -x],
  y270: (x, y, z) => [-z, y, x],
  z90: (x, y, z) => [-y, x, z],
  z270: (x, y, z) => [y, -x, z],
};

// A clockwise quarter turn of face f, seen from outside that face, is a
// -90 degree rotation about the face's outward normal: R -> x270, L -> x90,
// U -> y270, D -> y90, F -> z270, B -> z90. The turn moves only the layer
// whose doubled coordinate along the normal is >= 2 (the face itself at 3
// and the adjacent ring at 2); the rest of the cube stays put.
const FACE_TURN_ROT = ['y270', 'x270', 'z270', 'y90', 'x90', 'z90'];

function faceletPermutation(rotFn, onlyLayerNormal) {
  const perm = new Int16Array(54); // perm[newIndex] = oldIndex
  for (let i = 0; i < 54; i++) {
    const px = FLET_POS[i * 3], py = FLET_POS[i * 3 + 1], pz = FLET_POS[i * 3 + 2];
    const nx = FLET_NRM[i * 3], ny = FLET_NRM[i * 3 + 1], nz = FLET_NRM[i * 3 + 2];
    let qx = px, qy = py, qz = pz, mx = nx, my = ny, mz = nz;
    if (!onlyLayerNormal || px * onlyLayerNormal[0] + py * onlyLayerNormal[1] + pz * onlyLayerNormal[2] >= 6) {
      [qx, qy, qz] = rotFn(px, py, pz);
      [mx, my, mz] = rotFn(nx, ny, nz);
    }
    perm[findFacelet(qx, qy, qz, mx, my, mz)] = i;
  }
  return perm;
}

// ---------------------------------------------------------------------------
// 2. Cubie model and facelet conversion.
// ---------------------------------------------------------------------------
// Corners URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB; edges UR, UF, UL, UB, DR,
// DF, DL, DB, FR, FL, BL, BR. Each corner's facelets are listed with the
// U/D face first; each edge's with its U/D face (or F/B face for the four
// slice edges) first. These lists are the definition of the facelet order.
export const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
export const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46],
  [32, 16], [28, 25], [30, 43], [34, 52],
  [23, 12], [21, 41], [50, 39], [48, 14],
];
export const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
export const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function faceletIndexOf(pieceColors, colorList) {
  for (let p = 0; p < colorList.length; p++) {
    const want = colorList[p];
    if (want.length !== pieceColors.length) continue;
    let ok = true;
    for (let k = 0; k < want.length; k++) {
      if (!pieceColors.includes(want[k])) { ok = false; break; }
    }
    if (ok) return p;
  }
  return -1;
}

// A cube state: cp/co (8 corners), ep/eo (12 edges). Solved = identity.
export function solvedState() {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

export function cloneState(s) {
  return { cp: s.cp.slice(), co: s.co.slice(), ep: s.ep.slice(), eo: s.eo.slice() };
}

export function stateFromFacelets(str) {
  const s = str.trim();
  if (s.length !== 54) throw new Error('facelet string is not 54 letters');
  const st = solvedState();
  for (let i = 0; i < 8; i++) {
    const fl = CORNER_FACELET[i];
    const cols = [s[fl[0]], s[fl[1]], s[fl[2]]];
    const p = faceletIndexOf(cols, CORNER_COLOR);
    if (p < 0) throw new Error('no such corner piece: ' + cols.join(''));
    st.cp[i] = p;
    // Orientation: index of the piece's U/D colour among the facelets.
    const ud = CORNER_COLOR[p][0];
    st.co[i] = cols.indexOf(ud);
  }
  for (let i = 0; i < 12; i++) {
    const fl = EDGE_FACELET[i];
    const cols = [s[fl[0]], s[fl[1]]];
    const p = faceletIndexOf(cols, EDGE_COLOR);
    if (p < 0) throw new Error('no such edge piece: ' + cols.join(''));
    st.ep[i] = p;
    // Orientation: 0 when the piece's primary colour (U/D, or F/B for the
    // four slice edges) sits on the first-listed facelet.
    const primary = EDGE_COLOR[p][0];
    st.eo[i] = cols[0] === primary ? 0 : 1;
  }
  return st;
}

export function stateToFacelets(st) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i]; // centres never move
  for (let i = 0; i < 8; i++) {
    const p = st.cp[i], co = st.co[i], cols = CORNER_COLOR[p];
    const fl = CORNER_FACELET[i];
    for (let j = 0; j < 3; j++) out[fl[j]] = cols[(j - co + 3) % 3];
  }
  for (let i = 0; i < 12; i++) {
    const p = st.ep[i], eo = st.eo[i], cols = EDGE_COLOR[p];
    const fl = EDGE_FACELET[i];
    out[fl[0]] = cols[eo];
    out[fl[1]] = cols[1 - eo];
  }
  return out.join('');
}

export function isSolved(st) {
  for (let i = 0; i < 8; i++) if (st.cp[i] !== i || st.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (st.ep[i] !== i || st.eo[i] !== 0) return false;
  return true;
}

// Apply a facelet permutation to a facelet string: perm[new] = old.
function applyFaceletPerm(str, perm) {
  const out = new Array(54);
  for (let n = 0; n < 54; n++) out[n] = str[perm[n]];
  return out.join('');
}

// The six basic quarter turns, derived from the geometry above: turn the
// solved cube's facelets by the face's rotation and read off the cubie
// deltas. A move is stored as {cp, co, ep, eo} with the convention
// newcp[i] = cp[m.cp[i]], newco[i] = (co[m.cp[i]] + m.co[i]) % 3 (same for
// edges), so applying the move to the solved state yields the move itself.
export const BASIC = [];
for (let f = 0; f < 6; f++) {
  const perm = faceletPermutation(ROT[FACE_TURN_ROT[f]], FACE_NORMAL[f]);
  const moved = stateFromFacelets(applyFaceletPerm('UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB', perm));
  BASIC.push({ cp: moved.cp, co: moved.co, ep: moved.ep, eo: moved.eo });
}

// Compose moves: apply a then b. Returns a move in the same convention.
function composeMove(a, b) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    cp[i] = a.cp[b.cp[i]];
    co[i] = (a.co[b.cp[i]] + b.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[i] = a.ep[b.ep[i]];
    eo[i] = (a.eo[b.ep[i]] + b.eo[i]) % 2;
  }
  return { cp, co, ep, eo };
}

// The 18 moves: face order U R F D L B, powers 1, 2, 3 (quarter, half,
// counter-quarter). Index m = face*3 + (power-1).
export const MOVE_NAMES = [];
export const MOVES = [];
export const MOVE_FACE = new Int8Array(18);
export const MOVE_INVERSE = new Int8Array(18);
for (let f = 0; f < 6; f++) {
  const name = FACES[f];
  let m = BASIC[f];
  for (let p = 0; p < 3; p++) {
    const idx = f * 3 + p;
    MOVES.push(m);
    MOVE_NAMES.push(name + (p === 0 ? '' : p === 1 ? '2' : "'"));
    MOVE_FACE[idx] = f;
    m = composeMove(m, BASIC[f]);
  }
}
for (let f = 0; f < 6; f++) {
  // power 1 <-> power 3, power 2 is its own inverse.
  MOVE_INVERSE[f * 3 + 0] = f * 3 + 2;
  MOVE_INVERSE[f * 3 + 1] = f * 3 + 1;
  MOVE_INVERSE[f * 3 + 2] = f * 3 + 0;
}

// The 10 phase-2 moves: U, U2, U', D, D2, D', R2, L2, F2, B2.
export const PHASE2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

// Apply move m to state st in place (scratch arrays, no allocation).
const _scp = new Array(8), _sco = new Array(8), _sep = new Array(12), _seo = new Array(12);
export function applyMove(st, m) {
  const mv = MOVES[m];
  const cp = st.cp, co = st.co, ep = st.ep, eo = st.eo;
  for (let i = 0; i < 8; i++) {
    _scp[i] = cp[mv.cp[i]];
    _sco[i] = (co[mv.cp[i]] + mv.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    _sep[i] = ep[mv.ep[i]];
    _seo[i] = (eo[mv.ep[i]] + mv.eo[i]) % 2;
  }
  for (let i = 0; i < 8; i++) { cp[i] = _scp[i]; co[i] = _sco[i]; }
  for (let i = 0; i < 12; i++) { ep[i] = _sep[i]; eo[i] = _seo[i]; }
}

export function applyMoveName(st, name) {
  const m = MOVE_NAMES.indexOf(name);
  if (m < 0) throw new Error('bad move ' + name);
  applyMove(st, m);
}

// ---------------------------------------------------------------------------
// 3. Coordinates, their move tables, and BFS pruning tables.
// ---------------------------------------------------------------------------
// twist: corner orientation, 3^7 = 2187 (co[7] is forced by the sum).
// flip: edge orientation, 2^11 = 2048 (eo[11] is forced by the parity).
// slice: which 4 of the 12 edge positions hold the UD-slice edges (FR, FL,
// BL, BR) and in what order: C(12,4)*4! = 11880. slicePos: only the
// positions, C(12,4) = 495; the phase-1 goal is slicePos 494 (positions
// 8,9,10,11) with twist 0 and flip 0.
// cornerPerm: permutation of the 8 corners, 8! = 40320.
// edgePermUD: permutation of the 8 non-slice edges in the 8 UD positions.
// slicePerm: permutation of the 4 slice edges in the slice, 4! = 24.
// All move tables are built by brute force from the cubie moves above, so
// any indexing convention stays consistent by construction.

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const POW3 = [1, 3, 9, 27, 81, 243, 729];
const BINOM = [];
for (let n = 0; n <= 12; n++) {
  BINOM.push(new Array(13).fill(0));
  BINOM[n][0] = 1;
  for (let k = 1; k <= n; k++) BINOM[n][k] = BINOM[n - 1][k - 1] + BINOM[n - 1][k];
}
const Cnk = (n, k) => (k < 0 || k > n ? 0 : BINOM[n][k]);

function lehmerEncode(arr) {
  let idx = 0;
  const n = arr.length;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (arr[j] < arr[i]) smaller++;
    idx += smaller * FACT[n - 1 - i];
  }
  return idx;
}
function lehmerDecode(idx, n, out) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = Math.floor(idx / f);
    idx -= q * f;
    out[i] = avail.splice(q, 1)[0];
  }
  return out;
}
function combIndexOfPositions(pos) {
  // Co-lex order: sum C(p_i, i+1) for sorted positions. Solved slice
  // positions {8,9,10,11} index to 494.
  return Cnk(pos[0], 1) + Cnk(pos[1], 2) + Cnk(pos[2], 3) + Cnk(pos[3], 4);
}
function combPositionsOfIndex(idx, out) {
  let rest = idx;
  let prev = 12;
  for (let k = 4; k >= 1; k--) {
    let p = prev - 1;
    while (Cnk(p, k) > rest) p--;
    out[k - 1] = p;
    rest -= Cnk(p, k);
    prev = p;
  }
  return out;
}

export function twistOf(st) {
  let t = 0;
  for (let i = 0; i < 7; i++) t += st.co[i] * POW3[i];
  return t;
}
export function flipOf(st) {
  let f = 0;
  for (let i = 0; i < 11; i++) f += st.eo[i] * (1 << i);
  return f;
}
export function sliceOf(st) {
  const pos = [];
  const perm = [];
  for (let p = 0; p < 12; p++) {
    if (st.ep[p] >= 8) { pos.push(p); perm.push(st.ep[p] - 8); }
  }
  return combIndexOfPositions(pos) * 24 + lehmerEncode(perm);
}
export function slicePosOf(st) {
  const pos = [];
  for (let p = 0; p < 12; p++) if (st.ep[p] >= 8) pos.push(p);
  return combIndexOfPositions(pos);
}
export const SLICE_POS_GOAL = 494;
export function cornerPermOf(st) { return lehmerEncode(st.cp); }
export function edgePermUDOf(st) { return lehmerEncode(st.ep.slice(0, 8)); }
export function slicePermOf(st) { return lehmerEncode(st.ep.slice(8, 12).map((e) => e - 8)); }

function decodeTwist(t, co) {
  let sum = 0;
  for (let i = 0; i < 7; i++) { co[i] = t % 3; t = Math.floor(t / 3); sum += co[i]; }
  co[7] = (3 - (sum % 3)) % 3;
  return co;
}
function decodeFlip(f, eo) {
  let parity = 0;
  for (let i = 0; i < 11; i++) { eo[i] = (f >> i) & 1; parity ^= eo[i]; }
  eo[11] = parity;
  return eo;
}
function decodeSlice(s, pos, perm) {
  combPositionsOfIndex(Math.floor(s / 24), pos);
  lehmerDecode(s % 24, 4, perm);
  return [pos, perm];
}

// Move tables, built once at startup.
const TWIST_N = 2187, FLIP_N = 2048, SLICE_N = 11880, SLICEPOS_N = 495;
const CP_N = 40320, EP_N = 40320, SP_N = 24;
const twistMove = new Uint16Array(TWIST_N * 18);
const flipMove = new Uint16Array(FLIP_N * 18);
const sliceMove = new Uint16Array(SLICE_N * 18);
const slicePosMove = new Uint16Array(SLICEPOS_N * 18);
const cpMove = new Uint16Array(CP_N * 10);
const epMove = new Uint16Array(EP_N * 10);
const spMove = new Uint16Array(SP_N * 10);

function buildMoveTables() {
  const co = new Array(8), nco = new Array(8);
  for (let t = 0; t < TWIST_N; t++) {
    decodeTwist(t, co);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let i = 0; i < 8; i++) nco[i] = (co[mv.cp[i]] + mv.co[i]) % 3;
      let nt = 0;
      for (let i = 0; i < 7; i++) nt += nco[i] * POW3[i];
      twistMove[t * 18 + m] = nt;
    }
  }
  const eo = new Array(12), neo = new Array(12);
  for (let f = 0; f < FLIP_N; f++) {
    decodeFlip(f, eo);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let i = 0; i < 12; i++) neo[i] = (eo[mv.ep[i]] + mv.eo[i]) % 2;
      let nf = 0;
      for (let i = 0; i < 11; i++) nf += neo[i] * (1 << i);
      flipMove[f * 18 + m] = nf;
    }
  }
  // Slice tables: track only the four slice edges. oldAt[p] = slice edge id
  // (0..3) at position p, or -1 for a non-slice edge.
  const pos = new Array(4), perm = new Array(4);
  const oldAt = new Array(12), newPos = [], newPerm = [];
  for (let s = 0; s < SLICE_N; s++) {
    decodeSlice(s, pos, perm);
    oldAt.fill(-1);
    for (let k = 0; k < 4; k++) oldAt[pos[k]] = perm[k];
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      newPos.length = 0; newPerm.length = 0;
      for (let i = 0; i < 12; i++) {
        const e = oldAt[mv.ep[i]];
        if (e >= 0) { newPos.push(i); newPerm.push(e); }
      }
      sliceMove[s * 18 + m] = combIndexOfPositions(newPos) * 24 + lehmerEncode(newPerm);
    }
  }
  for (let p = 0; p < SLICEPOS_N; p++) {
    combPositionsOfIndex(p, pos);
    const inSlice = new Array(12).fill(false);
    for (let k = 0; k < 4; k++) inSlice[pos[k]] = true;
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      newPos.length = 0;
      for (let i = 0; i < 12; i++) if (inSlice[mv.ep[i]]) newPos.push(i);
      slicePosMove[p * 18 + m] = combIndexOfPositions(newPos);
    }
  }
  // Phase-2 tables (10 moves). Phase-2 moves never move an edge between
  // the UD positions (0..7) and the slice positions (8..11).
  const cp = new Array(8), ncp = new Array(8);
  for (let c = 0; c < CP_N; c++) {
    lehmerDecode(c, 8, cp);
    for (let k = 0; k < 10; k++) {
      const mv = MOVES[PHASE2_MOVES[k]];
      for (let i = 0; i < 8; i++) ncp[i] = cp[mv.cp[i]];
      cpMove[c * 10 + k] = lehmerEncode(ncp);
    }
  }
  const ep = new Array(12), nep = new Array(12);
  for (let e = 0; e < EP_N; e++) {
    lehmerDecode(e, 8, ep);
    for (let i = 8; i < 12; i++) ep[i] = i;
    for (let k = 0; k < 10; k++) {
      const mv = MOVES[PHASE2_MOVES[k]];
      for (let i = 0; i < 12; i++) nep[i] = ep[mv.ep[i]];
      epMove[e * 10 + k] = lehmerEncode(nep.slice(0, 8));
    }
  }
  const sp = new Array(4), nsp = new Array(4);
  for (let s = 0; s < SP_N; s++) {
    lehmerDecode(s, 4, sp);
    for (let i = 0; i < 8; i++) ep[i] = i;
    for (let i = 0; i < 4; i++) ep[8 + i] = 8 + sp[i];
    for (let k = 0; k < 10; k++) {
      const mv = MOVES[PHASE2_MOVES[k]];
      for (let i = 0; i < 12; i++) nep[i] = ep[mv.ep[i]];
      for (let i = 0; i < 4; i++) nsp[i] = nep[8 + i] - 8;
      spMove[s * 10 + k] = lehmerEncode(nsp);
    }
  }
}

// BFS pruning table over one coordinate, starting at `start` (default 0).
function bfsPrune(moveTable, nMoves, size, start = 0) {
  const dist = new Int8Array(size).fill(-1);
  dist[start] = 0;
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  queue[tail++] = start;
  while (head < tail) {
    const v = queue[head++];
    const d = dist[v] + 1;
    const base = v * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const w = moveTable[base + m];
      if (dist[w] < 0) { dist[w] = d; queue[tail++] = w; }
    }
  }
  return dist;
}
// BFS pruning table over a pair of coordinates (state = a*sizeB + b).
function bfsPrune2(tableA, sizeA, tableB, sizeB, nMoves) {
  const size = sizeA * sizeB;
  const dist = new Int8Array(size).fill(-1);
  dist[0] = 0;
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const v = queue[head++];
    const d = dist[v] + 1;
    const a = Math.floor(v / sizeB), b = v % sizeB;
    const baseA = a * nMoves, baseB = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const w = tableA[baseA + m] * sizeB + tableB[baseB + m];
      if (dist[w] < 0) { dist[w] = d; queue[tail++] = w; }
    }
  }
  return dist;
}

let TABLES = null;
export function initTables() {
  if (TABLES) return TABLES;
  buildMoveTables();
  const twistPrune = bfsPrune(twistMove, 18, TWIST_N);
  const flipPrune = bfsPrune(flipMove, 18, FLIP_N);
  // Slice goal is index 494*24 (positions 8..11, identity order), not 0.
  const slicePrune = bfsPrune(sliceMove, 18, SLICE_N, SLICE_POS_GOAL * 24);
  // Combined phase-1 tables: slice positions x twist / flip. The BFS starts
  // at the goal (slicePos 494, twist/flip 0).
  const sliceTwistPrune = bfsPrune2Shifted(slicePosMove, SLICEPOS_N, twistMove, TWIST_N, 18, SLICE_POS_GOAL * TWIST_N);
  const sliceFlipPrune = bfsPrune2Shifted(slicePosMove, SLICEPOS_N, flipMove, FLIP_N, 18, SLICE_POS_GOAL * FLIP_N);
  const cpPrune = bfsPrune(cpMove, 10, CP_N);
  const epPrune = bfsPrune(epMove, 10, EP_N);
  const cpSlicePrune = bfsPrune2(cpMove, CP_N, spMove, SP_N, 10);
  const epSlicePrune = bfsPrune2(epMove, EP_N, spMove, SP_N, 10);
  TABLES = {
    twistPrune, flipPrune, slicePrune, sliceTwistPrune, sliceFlipPrune,
    cpPrune, epPrune, cpSlicePrune, epSlicePrune,
  };
  return TABLES;
}

// Like bfsPrune2, but the BFS starts at `start` instead of 0 (the goal
// state of the pair need not be index 0: slicePos goal is 494).
function bfsPrune2Shifted(tableA, sizeA, tableB, sizeB, nMoves, start) {
  const size = sizeA * sizeB;
  const dist = new Int8Array(size).fill(-1);
  dist[start] = 0;
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  queue[tail++] = start;
  while (head < tail) {
    const v = queue[head++];
    const d = dist[v] + 1;
    const a = Math.floor(v / sizeB), b = v % sizeB;
    const baseA = a * nMoves, baseB = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const w = tableA[baseA + m] * sizeB + tableB[baseB + m];
      if (dist[w] < 0) { dist[w] = d; queue[tail++] = w; }
    }
  }
  return dist;
}

// ---------------------------------------------------------------------------
// 4. Two-phase IDA* search with deterministic node budgets.
// ---------------------------------------------------------------------------
// Search state, reset per solveOrientation call. `nodes` counts every move
// tried; `nodeLimit` aborts the search cleanly when exceeded, so the result
// depends only on node counts, never on the clock.

const OPPOSITE_FACE = [3, 4, 5, 0, 1, 2];
let S = null;
let nodes = 0;
let nodeLimit = 0;
let aborted = false;
let solPath = [];

// Phase 2: from a phase-1 goal state, search with the 10 phase-2 moves.
function dfs2(depth, maxD2, lastFace, prevFace, cp, ep, sp) {
  if (aborted) return false;
  if (cp === 0 && ep === 0 && sp === 0) return true;
  if (depth === maxD2) return false;
  const T = TABLES;
  let p = T.cpSlicePrune[cp * 24 + sp];
  const q = T.epSlicePrune[ep * 24 + sp];
  if (q > p) p = q;
  if (depth + p > maxD2) return false;
  for (let k = 0; k < 10; k++) {
    const m = PHASE2_MOVES[k];
    const f = MOVE_FACE[m];
    if (f === lastFace) continue;
    if (f === OPPOSITE_FACE[lastFace] && prevFace === f) continue;
    applyMove(S, m);
    const ncp = cpMove[cp * 10 + k];
    const nep = epMove[ep * 10 + k];
    const nsp = spMove[sp * 10 + k];
    solPath.push(m);
    nodes++;
    if (nodes > nodeLimit) {
      aborted = true;
      solPath.pop();
      applyMove(S, MOVE_INVERSE[m]);
      return false;
    }
    if (dfs2(depth + 1, maxD2, f, lastFace, ncp, nep, nsp)) return true;
    solPath.pop();
    applyMove(S, MOVE_INVERSE[m]);
    if (aborted) return false;
  }
  return false;
}

// Branch-and-bound state for one solveOrientation call: the best solution
// found so far and its length. Phase-2 attempts only look for strictly
// shorter totals, so the bound tightens as better solutions appear.
let bbBest = null;
let bbBestLen = Infinity;

// Phase 1: depth-first to exactly d1 moves (phase 1 never needs more than
// 12). At depth d1, if the state is a phase-1 goal, phase 2 is tried by
// iterative deepening, but only up to a total strictly shorter than the
// best so far. The search keeps enumerating goal states while the node
// budget lasts, so the returned solution is the best found in budget, not
// just the first. `slPos` is the slice-positions coordinate (goal 494).
function dfs1(depth, d1, maxTotal, lastFace, prevFace, tw, fl, slPos) {
  if (aborted) return false;
  const T = TABLES;
  if (depth === d1) {
    if (tw === 0 && fl === 0 && slPos === SLICE_POS_GOAL) {
      const cp = cornerPermOf(S);
      const ep = edgePermUDOf(S);
      const sp = slicePermOf(S);
      const p2 = Math.max(T.cpSlicePrune[cp * 24 + sp], T.epSlicePrune[ep * 24 + sp]);
      const d2max = Math.min(maxTotal - d1, bbBestLen - 1 - d1);
      const p1len = solPath.length;
      for (let d2 = p2; d2 <= d2max; d2++) {
        if (dfs2(0, d2, -1, -1, cp, ep, sp)) {
          // Shortest phase-2 for this goal state; record and keep looking
          // for a shorter total elsewhere. Undo the phase-2 moves first:
          // the search continues from this goal state, so S must be the
          // phase-1 goal state again, not the solved one.
          bbBest = solPath.slice();
          bbBestLen = solPath.length;
          for (let i = solPath.length - 1; i >= p1len; i--) {
            applyMove(S, MOVE_INVERSE[solPath[i]]);
          }
          solPath.length = p1len;
          break;
        }
        if (aborted) return false;
      }
      solPath.length = p1len;
    }
    return false;
  }
  let p = T.twistPrune[tw];
  let q = T.flipPrune[fl];
  if (q > p) p = q;
  q = T.sliceTwistPrune[slPos * TWIST_N + tw];
  if (q > p) p = q;
  q = T.sliceFlipPrune[slPos * FLIP_N + fl];
  if (q > p) p = q;
  if (depth + p > d1) return false;
  // No total shorter than the best can pass through here.
  if (depth + p >= bbBestLen) return false;
  for (let m = 0; m < 18; m++) {
    const f = MOVE_FACE[m];
    if (f === lastFace) continue;
    if (f === OPPOSITE_FACE[lastFace] && prevFace === f) continue;
    applyMove(S, m);
    const ntw = twistMove[tw * 18 + m];
    const nfl = flipMove[fl * 18 + m];
    const nslPos = slicePosMove[slPos * 18 + m];
    solPath.push(m);
    nodes++;
    if (nodes > nodeLimit) {
      aborted = true;
      solPath.pop();
      applyMove(S, MOVE_INVERSE[m]);
      return false;
    }
    if (dfs1(depth + 1, d1, maxTotal, f, lastFace, ntw, nfl, nslPos)) return true;
    solPath.pop();
    applyMove(S, MOVE_INVERSE[m]);
    if (aborted) return false;
  }
  return false;
}

// Solve one cube (in the caller's orientation) with at most maxDepth moves
// and nodeLimit nodes, branch-and-bound over phase-1 depths. Returns the
// best solution found within the budget, { moves, length, nodes }, or
// { moves: null, nodes } when nothing was found.
export function solveOrientation(startState, maxDepth, limit) {
  initTables();
  S = cloneState(startState);
  const tw0 = twistOf(S);
  const fl0 = flipOf(S);
  const slPos0 = slicePosOf(S);
  const T = TABLES;
  let p1lb = T.twistPrune[tw0];
  p1lb = Math.max(p1lb, T.flipPrune[fl0]);
  p1lb = Math.max(p1lb, T.sliceTwistPrune[slPos0 * TWIST_N + tw0]);
  p1lb = Math.max(p1lb, T.sliceFlipPrune[slPos0 * FLIP_N + fl0]);
  nodes = 0;
  nodeLimit = limit;
  aborted = false;
  bbBest = null;
  bbBestLen = maxDepth + 1;
  for (let d1 = p1lb; d1 <= Math.min(12, maxDepth); d1++) {
    solPath = [];
    dfs1(0, d1, maxDepth, -1, -1, tw0, fl0, slPos0);
    if (aborted) break;
  }
  if (bbBest) return { moves: bbBest, length: bbBestLen, nodes };
  return { moves: null, nodes };
}

// Apply a whole move list (array of move indices) to a state.
export function applyMoves(st, moves) {
  for (const m of moves) applyMove(st, m);
}

// ---------------------------------------------------------------------------
// 5. Whole-cube orientations.
// ---------------------------------------------------------------------------
// Six rotations that put each face on top in turn: identity (U), x90 (B),
// x180 (D), x270 (F), z90 (R), z270 (L). Conjugation by a rotation keeps
// the centres fixed and re-expresses the scramble with a different pair of
// faces on the U/D axis of the two-phase split. Only three axes are
// distinct: identity and x180 share the UD axis, x90 and x270 the FB axis,
// z90 and z270 the RL axis, so the driver only uses one rotation per axis
// (0, 1, 4); the other three would search an isomorphic space.
const USED_ORIENTATIONS = [0, 1, 4];
const ROT_X180 = (x, y, z) => [x, -y, -z];
const ORIENTATION_ROTS = [
  (x, y, z) => [x, y, z],
  ROT.x90,
  ROT_X180,
  ROT.x270,
  ROT.z90,
  ROT.z270,
];

// For one rotation: the facelet permutation and the face relabelling that
// maps a move on the rotated cube back to a move on the original cube.
function orientationData(rotFn) {
  const perm = faceletPermutation(rotFn, null);
  // faceMap[f] = the face that f's cubies move to: normal rotFn(n_f).
  const faceMap = new Array(6);
  for (let f = 0; f < 6; f++) {
    const n = FACE_NORMAL[f];
    const [rx, ry, rz] = rotFn(n[0], n[1], n[2]);
    for (let g = 0; g < 6; g++) {
      if (FACE_NORMAL[g][0] === rx && FACE_NORMAL[g][1] === ry && FACE_NORMAL[g][2] === rz) {
        faceMap[f] = g;
        break;
      }
    }
  }
  // A move on face f of the rotated cube is a move on face faceMap^-1(f)
  // of the original cube.
  const invFace = new Array(6);
  for (let f = 0; f < 6; f++) invFace[faceMap[f]] = f;
  return { perm, invFace };
}
const ORIENTATIONS = ORIENTATION_ROTS.map(orientationData);

export function rotateState(st, ori) {
  return stateFromFacelets(applyFaceletPerm(stateToFacelets(st), ORIENTATIONS[ori].perm));
}

// Conjugate a state by another: "a followed by b" (same convention as
// applyMove: newcp[i] = a.cp[b.cp[i]], etc.).
export function composeState(a, b) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    cp[i] = a.cp[b.cp[i]];
    co[i] = (a.co[b.cp[i]] + b.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[i] = a.ep[b.ep[i]];
    eo[i] = (a.eo[b.ep[i]] + b.eo[i]) % 2;
  }
  return { cp, co, ep, eo };
}

// Inverse orientations: x90 <-> x270, x180 <-> x180, z90 <-> z270.
const INV_ORI = [0, 3, 2, 1, 5, 4];

// Re-express a cube in a rotated frame: the conjugate R C R^-1, where R is
// the orientation's rotation as a state (rotating the solved cube). Unlike
// a physical rotation, conjugation keeps the centres fixed, so the result
// is the same scramble seen with a different pair of faces on the U/D axis
// of the two-phase split. Solving the conjugated cube and relabelling the
// moves back (relabelMoves) solves the original cube.
export function conjugateState(st, ori) {
  if (ori === 0) return cloneState(st);
  const rot = rotateState(solvedState(), ori);
  const rotInv = rotateState(solvedState(), INV_ORI[ori]);
  return composeState(composeState(rotInv, st), rot);
}

export function relabelMoves(moves, ori) {
  const invFace = ORIENTATIONS[ori].invFace;
  return moves.map((m) => invFace[MOVE_FACE[m]] * 3 + (m % 3));
}

// ---------------------------------------------------------------------------
// 6. Driver: solve every instance in /input, write /output.
// ---------------------------------------------------------------------------
// Budgets are node counts only, so the program is deterministic and never
// reads the clock. Totals are tuned so a run stays well inside the 60 s
// wall on one CPU: table build is a few seconds, the rest is search.
const TOTAL_NODES = 50000000;
const PASS_A_CAP = 3000000; // per orientation, first pass (maxDepth 22)
const TIGHTEN_CAP = 6000000; // per orientation, each tightening attempt
const TIGHTEN_FLOOR = 14; // never look for solutions shorter than this

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  initTables();
  const ids = readdirSync(I).sort();
  let nodesLeft = TOTAL_NODES;
  for (let ci = 0; ci < ids.length; ci++) {
    const id = ids[ci];
    const st = stateFromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8'));
    const cubesLeft = ids.length - ci;
    let cubeBudget = Math.floor(nodesLeft / cubesLeft);
    let used = 0;
    let best = null;
    let bestLen = Infinity;
    const attempt = (ori, maxDepth, cap) => {
      if (used >= cubeBudget) return null;
      const allow = Math.min(cap, cubeBudget - used);
      const rotated = conjugateState(st, ori);
      const r = solveOrientation(rotated, maxDepth, allow);
      used += r.nodes;
      if (r.moves) {
        const moves = relabelMoves(r.moves, ori);
        // Sanity: the relabelled moves must solve the original cube.
        const check = cloneState(st);
        applyMoves(check, moves);
        if (!isSolved(check)) throw new Error(id + ': relabelled solution does not solve the cube');
        return { moves, length: moves.length };
      }
      return null;
    };
    // Pass A: first solution of at most 22 moves, best over orientations;
    // each later orientation only looks for something strictly shorter.
    for (const ori of USED_ORIENTATIONS) {
      const cap = bestLen === Infinity ? 22 : bestLen - 1;
      if (cap < 14) break;
      const r = attempt(ori, cap, PASS_A_CAP);
      if (r && r.length < bestLen) { best = r.moves; bestLen = r.length; }
    }
    // Pass B: tighten toward par while this cube's budget lasts.
    while (bestLen > TIGHTEN_FLOOR && used < cubeBudget) {
      const target = bestLen - 1;
      let improved = false;
      for (const ori of USED_ORIENTATIONS) {
        if (used >= cubeBudget) break;
        const r = attempt(ori, target, TIGHTEN_CAP);
        if (r && r.length < bestLen) {
          best = r.moves;
          bestLen = r.length;
          improved = true;
          break;
        }
      }
      if (!improved) break;
    }
    // Safety net: if no solution at all (not expected for 16-18 scrambles),
    // spend the rest of this cube's budget on one deep attempt.
    if (!best) {
      const r = attempt(0, 24, cubeBudget - used);
      if (r) { best = r.moves; bestLen = r.length; }
    }
    nodesLeft -= used;
    mkdirSync(join(O, id), { recursive: true });
    const text = best ? best.map((m) => MOVE_NAMES[m]).join(' ') : '';
    writeFileSync(join(O, id, 'solution.txt'), text + '\n');
  }
}

// Run the driver only when executed directly (importing this file for tests
// must not solve anything).
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
