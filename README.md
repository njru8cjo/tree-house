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

# End-to-end: compile every model under every pass configuration, run it on
# the test set and compare with the reference answers. Exits non-zero on any
# mismatch. Optional filters: --verify=xgboost|sklearn, --models=a,b,
# --configs=none,swap,flint,swap-flint,inline,inline-ra,inline-ra-flint,
#           dedupe,flint-dedupe,full,reorder-feature,reorder-threshold
# --out=<dir> dumps raw predictions, to diff two builds bit-for-bit.
# --data-dir=<dir> verifies every model in <dir>/xgb_models and
#   <dir>/sklearn_models instead (e.g. --data-dir=../tree-bench).
./build/bin/frontend --verify
```
`--correctness` is kept for compatibility, but it relies on `assert` and
checks nothing in release (`NDEBUG`) builds; use `--verify`.

## Passes
| Pass | Option(s) | What it does |
|---|---|---|
| `tree-reorder` | `use-feature`, `use-threshold`, `is-flint-enabled`, `lkh-path` | Orders trees so similar trees run back to back (LKH-2 if available, otherwise built-in NN + 2-opt) |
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
