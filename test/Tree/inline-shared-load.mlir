// RUN: tree-opt %s --tree-inline=pinning-amount=1 | FileCheck %s

// A load shared by several nodes is redirected (and erased) exactly once.
// CHECK-LABEL: func.func @predict
// CHECK-NEXT: %[[PIN:.*]] = "tree.intFeature"(%arg0) <{featureIndex = 1 : index}>
// CHECK-NOT: "tree.intFeature"
// CHECK: "tree.intNode"(%[[PIN]])
// CHECK: "tree.intNode"(%[[PIN]])
func.func @predict(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.intFeature"(%arg0) <{featureIndex = 1 : index}> : (!llvm.ptr) -> i32
  "tree.intNode"(%0)[^bb1, ^bb2] <{falseProbability = 5.000000e-01 : f64, predicate = 2 : i64, threshold = 3 : i32, thresholdIndex = -1 : index, trueProbability = 5.000000e-01 : f64}> : (i32) -> ()
^bb1:
  "tree.intNode"(%0)[^bb2, ^bb2] <{falseProbability = 2.500000e-01 : f64, predicate = 2 : i64, threshold = 1 : i32, thresholdIndex = -1 : index, trueProbability = 2.500000e-01 : f64}> : (i32) -> ()
^bb2:
  %c = arith.constant 1.0 : f32
  return %c : f32
}
