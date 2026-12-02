# Nonogram Solver v2 — build the best nonogram solver

[![bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/ichwann12/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/ichwann12/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver in a single `main.ts` (Node 22, stdlib only).
Small puzzles fall to the exact solver: line DP propagation, full
probing, and DFS branching on the most constrained line. The big
puzzles (60–70 a side, where line solving settles almost nothing) are
cracked by loopy belief propagation — per-line placement marginals via
forward-backward DP — followed by randomized alternating projections:
each violated row/column is re-placed with the closest valid placement
under a little noise, keeping valid lines untouched. Deterministic:
fixed-seed LCG, budgets count work (line solves / rounds), never the
wall clock, so two runs produce byte-identical output.

## Files

- `main.ts` — the solver. Run with `MAKEFUN_INPUT_DIR=<dir> MAKEFUN_OUTPUT_DIR=<dir> node main.ts`.
- `LICENSE` — MIT.
