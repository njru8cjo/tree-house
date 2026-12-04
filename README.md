# A tree-based model compiler based on MLIR
## How to build
```bash
git clone https://github.com/njru8cjo/tree-house
mkdir build && cd build
cmake ..
cmake --build .
```

If MLIR was installed without `MLIR_INSTALL_AGGREGATE_OBJECTS` (e.g. a packaged
install), configure with `-DTREE_ENABLE_CAPI_TEST=OFF`.

## Test
```bash
# Pass unit tests (lit + FileCheck, one file per pass in test/Tree)
cmake --build build --target check-tree

# End-to-end: compile each model under every pass configuration, run it on
# the test set and compare with the reference answers. Exits non-zero on any
# mismatch. Filters: --verify=xgboost|sklearn,
# --configs=none,swap,flint,swap-flint,inline,inline-ra,inline-ra-flint,
#           dedupe,flint-dedupe,full,reorder-feature,reorder-threshold
# --out=<dir> dumps raw predictions, to diff two builds bit-for-bit.
./build/bin/frontend --verify
```
`--correctness` is kept for compatibility, but it relies on `assert` and
checks nothing in release (`NDEBUG`) builds; use `--verify`.

## Models and benchmarks
`data/` holds a small regression set (XGBoost: abalone, covtype, higgs, and
LightGBM / CatBoost models converted to XGBoost JSON; sklearn: adult, satlog)
that every frontend mode uses by default.

The benchmark suite (the larger original models such as letters, airline and
epsilon, plus newer XGBoost, RandomForest, LightGBM, CatBoost and
HistGradientBoosting models) lives in the separate `tree-bench` repo. Every
mode (`--verify`, `--xgboostBench`, `--sklearnBench`, `--correctness`,
`--dump`) accepts:
- `--data-dir=<dir>`: use every model in `<dir>/xgb_models` and
  `<dir>/sklearn_models` instead of `data/`;
- `--models=a,b`: only these models.

`--reorder-strategy=path|dominant-feature|random` (with `--reorder-seed=N`)
switches the tree-reorder ordering wherever reordering is enabled, e.g. to
benchmark the baselines.

```bash
./build/bin/frontend --verify --data-dir=../tree-bench --models=letters,jannis
./build/bin/frontend --xgboostBench --data-dir=../tree-bench
./build/bin/frontend --xgboostBench --reorder-strategy=random --reorder-seed=1
```

## Passes
| Pass | Option(s) | What it does |
|---|---|---|
| `tree-reorder` | `use-feature`, `use-threshold`, `is-flint-enabled`, `lkh-path`, `lkh-time-limit`, `strategy`, `seed` | Orders trees so similar trees run back to back (LKH-2 if available, otherwise built-in NN + 2-opt). `strategy=dominant-feature` / `random` are baselines |
| `tree-inline` | `pinning-amount` | After `inline`: loads the hottest features once at the top of `predict` |
| `tree-swap` | | Makes the likely successor the fall-through |
| `tree-flint` | | Float comparisons as integer comparisons |
| `load-hoisting` | `threshold` | Hoists the likely child's feature load above its parent (not in the default pipeline) |
| `tree-lowering` | `ordering` | Lowers to arith/memref/LLVM; `ordering` dedupes thresholds into a global table |

## Dump LLVM IR code
```bash
./build/bin/frontend --dump
```

## Pre-request
MLIR build with llvm-project 22.0.0git
https://github.com/llvm/llvm-project/tree/3d38a92c8a835f5f4296c6581f6c13f60d38ba3a

## Paper
https://dl.acm.org/doi/abs/10.1145/3704727
