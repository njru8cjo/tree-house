//===- TreePasses.td - Tree dialect passes -----------------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Pipeline used by the frontend (see src/frontend/jsonparser.h):
//
//   tree-reorder -> inline -> tree-inline -> symbol-dce -> tree-swap
//     -> tree-flint -> tree-lowering
//
// Every pass in this file preserves the numerical result of `predict`, except
// `tree-reorder`, which changes the floating point summation order of the
// trees (results are equal up to rounding).
//
//===----------------------------------------------------------------------===//

#ifndef TREE_PASS
#define TREE_PASS

include "mlir/Pass/PassBase.td"

def TreeReorder : Pass<"tree-reorder", "::mlir::ModuleOp"> {
  let summary = "Reorder tree evaluation so that similar trees run back to back";
  let description = [{
    Builds a sparse "access profile" for every `tree_<N>` function (expected
    number of visits per feature and/or per threshold, L2-normalized), then
    orders the trees of every accumulation chain in `predict` along a short
    Hamiltonian path w.r.t. the Euclidean distance of their profiles, so that
    consecutively evaluated trees touch similar features/thresholds.

    Accumulation chains are:
      * XGBoost: the `arith.addf` chain of each class (trees of different
        classes are never mixed).
      * sklearn: all result-less `func.call @tree_*` in `predict`.

    The path is computed by the external, customized LKH-2 solver given by
    `lkh-path` when that executable exists; otherwise (or if LKH fails) a
    built-in nearest-neighbour + 2-opt heuristic is used. Function definitions
    are finally moved to follow the new call order.

    `strategy` selects the ordering:
      * `path` (default): the similarity path above. A no-op unless at least
        one of `use-feature` or `use-threshold` is set.
      * `dominant-feature`: baseline that sorts the trees of each chain by
        the feature they access most (ties keep the original order).
      * `random`: baseline that shuffles each chain with a fixed `seed`.
  }];
  let options = [
    Option<"isFLIntEnabled", "is-flint-enabled", "bool", /*default=*/"false",
           "Set when tree-flint runs later, so that thresholds that only "
           "differ in sign are considered equal.">,
    Option<"useFeature", "use-feature", "bool", /*default=*/"false",
           "Include per-feature access counts in the tree profile.">,
    Option<"useThreshold", "use-threshold", "bool", /*default=*/"false",
           "Include per-threshold access counts in the tree profile (assumes "
           "tree-lowering runs with threshold ordering).">,
    Option<"lkhPath", "lkh-path", "std::string", /*default=*/"\"./LKH\"",
           "Path of the customized LKH-2 executable. If it is not an "
           "executable file the built-in heuristic is used.">,
    Option<"lkhTimeLimit", "lkh-time-limit", "unsigned", /*default=*/"1",
           "LKH search time limit in seconds (0: 10 + #trees / 10).">,
    Option<"strategy", "strategy", "std::string", /*default=*/"\"path\"",
           "Ordering: path, dominant-feature or random.">,
    Option<"seed", "seed", "unsigned", /*default=*/"0",
           "Random seed for strategy=random.">
  ];
}

def TreeInline : Pass<"tree-inline", "::mlir::ModuleOp"> {
  let summary = "Pin the hottest feature loads of the inlined `predict`";
  let description = [{
    Runs after `tree_*` functions have been inlined into `predict` (by the
    upstream `inline` pass). Picks the `pinning-amount` features with the
    highest accumulated visit probability and loads each of them once at the
    top of `predict`; every tree node that reads one of these features is
    rewired to that single load. This keeps the hottest features in registers
    across all trees ("register allocation" in the paper).

    Only feature loads from the first argument of `predict` (the feature
    vector) are pinned. `pinning-amount = 0` disables the pass.
  }];
  let options = [
    Option<"pinningAmount", "pinning-amount", "size_t", /*default=*/"0",
           "Number of most used features to hoist to the top of predict "
           "(0 - 32, 0 disables).">
  ];
}

def TreeSwap : Pass<"tree-swap", "::mlir::ModuleOp"> {
  let summary = "Make the likely successor of every tree node the true successor";
  let description = [{
    For every `tree.floatNode` / `tree.intNode` whose false successor is more
    likely than its true successor, inverts the predicate and swaps the
    successors (and their probabilities). The predicate is logically negated
    (e.g. `olt` becomes `uge`), so the transformation is exact even for NaN
    features.

    Afterwards the blocks of every function are laid out in depth-first
    (true successor first) order, so that the likely path is the fall-through
    path.
  }];
}

def TreeFLInt : Pass<"tree-flint", "::mlir::ModuleOp"> {
  let summary = "Compare floating point features as integers (FLInt)";
  let description = [{
    Rewrites `tree.floatNode` comparisons into equivalent `tree.intNode`
    comparisons on the IEEE-754 bit pattern of the feature:

      * threshold >= 0: `x < t` becomes `bits(x) <s bits(t)`
      * threshold <  0: `x < t` becomes `bits(x) ^ 0x80000000 >s bits(-t)`

    (and accordingly for `<=`, `>`, `>=`). Feature loads are converted to
    `tree.intFeature` loads of the same address.

    ```mlir
    %f = "tree.floatFeature"(%arg0) <{featureIndex = 7 : index}> : (!llvm.ptr) -> f32
    "tree.floatNode"(%f)[^bb1, ^bb2] <{predicate = 4, threshold = 0.25 : f32, ...}>
    // becomes
    %i = "tree.intFeature"(%arg0) <{featureIndex = 7 : index}> : (!llvm.ptr) -> i32
    "tree.intNode"(%i)[^bb1, ^bb2] <{predicate = 2, threshold = 1048576000 : i32, ...}>
    ```

    The integer comparison orders NaN features like large magnitude numbers
    and treats -0.0 as smaller than +0.0; NaN thresholds and unsupported
    predicates are left as floating point comparisons.
  }];
  let dependentDialects = ["::mlir::arith::ArithDialect"];
}

def TreeLoadHoisting : Pass<"load-hoisting", "::mlir::ModuleOp"> {
  let summary = "Hoist feature loads of a likely child into its parent node";
  let description = [{
    If one successor of a tree node is taken with probability at least
    `threshold`, the first feature load of that successor block is moved
    above the node, so the load overlaps with the comparison. If the child
    loads the same feature as its parent the load is reused instead.
  }];
  let options = [
    Option<"probabilityThreshold", "threshold", "float", /*default=*/"0.8",
           "Probability threshold (0.5 - 1).">
  ];
}

def TreeLowering : Pass<"tree-lowering", "::mlir::ModuleOp"> {
  let summary = "Lower the Tree dialect to arith, memref, and LLVM";
  let description = [{
    Lowers feature loads to `llvm.getelementptr` + `llvm.load` and tree nodes
    to `arith.cmpf`/`arith.cmpi` + `llvm.cond_br`.

    With `ordering`, all distinct thresholds are deduplicated into a
    `memref.global` table (one for f32 and one for i32 thresholds) in order of
    first use, and nodes load their threshold from the table instead of
    materializing a constant.
  }];
  let options = [
    Option<"thresholdOrdering", "ordering", "bool", /*default=*/"false",
           "Deduplicate thresholds into a global table.">
  ];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::LLVM::LLVMDialect",
    "::mlir::memref::MemRefDialect"
  ];
}

#endif // TREE_PASS
