[![nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202) [![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/fadliferdian28/nonogram-solver-20261202/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202) [![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/fadliferdian28/nonogram-solver-20261202/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

# Nonogram solver

One program (`main.ts`, Node 22, standard library only) that solves a set of 10
nonogram puzzles in a single run of at most 60 seconds, deterministically.

Method: exact line-DP propagation to a fixed point, then a belief-propagation
guided search — loopy BP with exact-DP line marginals (cavity messages) picks the
cells it is most certain about, branches over them most-certain first with full
chronological backtracking, and falls back to whole-line branching search. Work
budgets are counted in search nodes, never in wall-clock time, so two runs write
the same bytes. A global node budget caps the whole set so one hard puzzle can
never eat the shared 60 s wall.

Practice set (kit): **1,000,000 / 1,000,000** (10/10 solved) in ~6 s. On two
freshly generated sets drawn with the kit's own generator (same tiers and
line-solve filter), it scores 900,000 (9/10) in ~15 s each. House baseline
(line-guess 1.0.0) scores 200,000 on the practice set.

Run locally: `MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts`
