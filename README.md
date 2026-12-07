# Rubik's Cube solver

A Rubik's Cube solver for make.fun's "Build the best Rubik's Cube solver,
6 December 2026" bounty. One program, `main.ts`, answers 10 scrambled 3x3
cubes with short move strings in the half-turn metric.

Method: Herbert Kociemba's two-phase algorithm, implemented from scratch:
a cubie model with move tables derived from the cube's 3D geometry,
phase-1 coordinates (corner twist, edge flip, UD-slice edges) and phase-2
coordinates (corner permutation, UD-edge permutation, slice permutation)
with BFS pruning tables, IDA* search under deterministic node budgets,
six whole-cube orientations, and iterative tightening toward par.

Run locally on the practice set:

```
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `$MAKEFUN_INPUT_DIR` (default `/input`) for `<id>/cube.txt` and writes
`<id>/solution.txt` under `$MAKEFUN_OUTPUT_DIR` (default `/output`).
Deterministic: the search is budgeted by node counts, never by the clock,
so two runs write the same bytes.
