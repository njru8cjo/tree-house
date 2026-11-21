// RUN: tree-opt %s --tree-reorder="use-feature=true lkh-path=" | FileCheck %s
// RUN: tree-opt %s --tree-reorder | FileCheck %s --check-prefix=NOOP
// RUN: tree-opt %s --tree-reorder="strategy=dominant-feature" | FileCheck %s --check-prefix=DOMINANT
// RUN: tree-opt %s --tree-reorder="strategy=random seed=1" | FileCheck %s --check-prefix=RANDOM
// RUN: not tree-opt %s --tree-reorder="strategy=bogus" 2>&1 | FileCheck %s --check-prefix=BAD

// tree_0 and tree_2 read feature 0, tree_1 and tree_3 read feature 1, so the
// built-in solver groups them pairwise. The call sites are re-targeted (the
// accumulation chain itself is untouched) and the definitions follow.
// CHECK: func.func private @tree_0
// CHECK-NEXT: tree.floatFeature
// CHECK: func.func private @tree_2
// CHECK: func.func private @tree_1
// CHECK: func.func private @tree_3
// CHECK-LABEL: func.func @predict
// CHECK: %[[R0:.*]] = call @tree_0
// CHECK-NEXT: %[[S0:.*]] = arith.addf %{{.*}}, %[[R0]]
// CHECK-NEXT: %[[R1:.*]] = call @tree_2
// CHECK-NEXT: %[[S1:.*]] = arith.addf %[[S0]], %[[R1]]
// CHECK-NEXT: %[[R2:.*]] = call @tree_1
// CHECK-NEXT: %[[S2:.*]] = arith.addf %[[S1]], %[[R2]]
// CHECK-NEXT: %[[R3:.*]] = call @tree_3
// CHECK-NEXT: arith.addf %[[S2]], %[[R3]]

// dominant-feature needs no use-* option: trees are stably sorted by the
// feature they read most (0, 0, 1, 1).
// DOMINANT-LABEL: func.func @predict
// DOMINANT: call @tree_0
// DOMINANT: call @tree_2
// DOMINANT: call @tree_1
// DOMINANT: call @tree_3

// random permutes the calls (the exact order depends on the standard library).
// RANDOM-LABEL: func.func @predict
// RANDOM-COUNT-4: call @tree_

// BAD: error: tree-reorder: unknown strategy 'bogus'

// Without use-feature/use-threshold the pass is a no-op.
// NOOP: call @tree_0
// NOOP: call @tree_1
// NOOP: call @tree_2
// NOOP: call @tree_3

func.func private @tree_0(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.floatFeature"(%arg0) <{featureIndex = 0 : index}> : (!llvm.ptr) -> f32
  "tree.floatNode"(%0)[^bb1, ^bb1] <{falseProbability = 5.000000e-01 : f64, predicate = 4 : i64, threshold = 5.000000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 5.000000e-01 : f64}> : (f32) -> ()
^bb1:
  %c = arith.constant 1.0 : f32
  return %c : f32
}
func.func private @tree_1(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.floatFeature"(%arg0) <{featureIndex = 1 : index}> : (!llvm.ptr) -> f32
  "tree.floatNode"(%0)[^bb1, ^bb1] <{falseProbability = 5.000000e-01 : f64, predicate = 4 : i64, threshold = 5.000000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 5.000000e-01 : f64}> : (f32) -> ()
^bb1:
  %c = arith.constant 2.0 : f32
  return %c : f32
}
func.func private @tree_2(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.floatFeature"(%arg0) <{featureIndex = 0 : index}> : (!llvm.ptr) -> f32
  "tree.floatNode"(%0)[^bb1, ^bb1] <{falseProbability = 5.000000e-01 : f64, predicate = 4 : i64, threshold = 5.000000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 5.000000e-01 : f64}> : (f32) -> ()
^bb1:
  %c = arith.constant 3.0 : f32
  return %c : f32
}
func.func private @tree_3(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.floatFeature"(%arg0) <{featureIndex = 1 : index}> : (!llvm.ptr) -> f32
  "tree.floatNode"(%0)[^bb1, ^bb1] <{falseProbability = 5.000000e-01 : f64, predicate = 4 : i64, threshold = 5.000000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 5.000000e-01 : f64}> : (f32) -> ()
^bb1:
  %c = arith.constant 4.0 : f32
  return %c : f32
}
func.func @predict(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %init = arith.constant 0.0 : f32
  %0 = call @tree_0(%arg0, %arg1) : (!llvm.ptr, !llvm.ptr) -> f32
  %1 = arith.addf %init, %0 : f32
  %2 = call @tree_1(%arg0, %arg1) : (!llvm.ptr, !llvm.ptr) -> f32
  %3 = arith.addf %1, %2 : f32
  %4 = call @tree_2(%arg0, %arg1) : (!llvm.ptr, !llvm.ptr) -> f32
  %5 = arith.addf %3, %4 : f32
  %6 = call @tree_3(%arg0, %arg1) : (!llvm.ptr, !llvm.ptr) -> f32
  %7 = arith.addf %5, %6 : f32
  return %7 : f32
}
