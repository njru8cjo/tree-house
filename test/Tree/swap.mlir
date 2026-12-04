// RUN: tree-opt %s --tree-swap | FileCheck %s

// The false edge is likelier: the predicate is logically negated (olt -> uge,
// exact for NaN), successors and probabilities are swapped, and the likely
// block is laid out right after the node.
// CHECK-LABEL: func.func private @tree_0
// CHECK: "tree.floatNode"(%{{.*}})[^[[LIKELY:bb[0-9]+]], ^[[UNLIKELY:bb[0-9]+]]]
// CHECK-SAME: falseProbability = 2.000000e-01 : f64
// CHECK-SAME: predicate = 10 : i64
// CHECK-SAME: trueProbability = 8.000000e-01 : f64
// CHECK: ^[[LIKELY]]:
// CHECK-NEXT: arith.constant 2.0
// CHECK: ^[[UNLIKELY]]:
// CHECK-NEXT: arith.constant 1.0
func.func private @tree_0(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.floatFeature"(%arg0) <{featureIndex = 3 : index}> : (!llvm.ptr) -> f32
  "tree.floatNode"(%0)[^bb1, ^bb2] <{falseProbability = 8.000000e-01 : f64, predicate = 4 : i64, threshold = 5.000000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 2.000000e-01 : f64}> : (f32) -> ()
^bb1:
  %c1 = arith.constant 1.0 : f32
  return %c1 : f32
^bb2:
  %c2 = arith.constant 2.0 : f32
  return %c2 : f32
}

// The true edge is already likelier: nothing changes.
// CHECK-LABEL: func.func private @tree_1
// CHECK: "tree.intNode"(%{{.*}})[^bb1, ^bb2]
// CHECK-SAME: predicate = 2 : i64
func.func private @tree_1(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.intFeature"(%arg0) <{featureIndex = 1 : index}> : (!llvm.ptr) -> i32
  "tree.intNode"(%0)[^bb1, ^bb2] <{falseProbability = 4.000000e-01 : f64, predicate = 2 : i64, threshold = 7 : i32, thresholdIndex = -1 : index, trueProbability = 6.000000e-01 : f64}> : (i32) -> ()
^bb1:
  %c1 = arith.constant 1.0 : f32
  return %c1 : f32
^bb2:
  %c2 = arith.constant 2.0 : f32
  return %c2 : f32
}

// Integer predicates are inverted too (slt -> sge).
// CHECK-LABEL: func.func private @tree_2
// CHECK: "tree.intNode"
// CHECK-SAME: predicate = 5 : i64
func.func private @tree_2(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.intFeature"(%arg0) <{featureIndex = 1 : index}> : (!llvm.ptr) -> i32
  "tree.intNode"(%0)[^bb1, ^bb2] <{falseProbability = 9.000000e-01 : f64, predicate = 2 : i64, threshold = 7 : i32, thresholdIndex = -1 : index, trueProbability = 1.000000e-01 : f64}> : (i32) -> ()
^bb1:
  %c1 = arith.constant 1.0 : f32
  return %c1 : f32
^bb2:
  %c2 = arith.constant 2.0 : f32
  return %c2 : f32
}
