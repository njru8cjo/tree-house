// RUN: tree-opt %s --tree-inline=pinning-amount=1 | FileCheck %s
// RUN: tree-opt %s --tree-inline=pinning-amount=0 | FileCheck %s --check-prefix=OFF
// RUN: not tree-opt %s --tree-inline=pinning-amount=33 2>&1 | FileCheck %s --check-prefix=ERR

// Feature 5 is visited with probability 1.0 + 0.6, feature 2 with 0.4, so
// feature 5 is loaded once at the entry of predict and shared.
// CHECK-LABEL: func.func @predict
// CHECK-NEXT: %[[PIN:.*]] = "tree.floatFeature"(%arg0) <{featureIndex = 5 : index}>
// CHECK: "tree.floatNode"(%[[PIN]])
// CHECK: "tree.floatFeature"(%arg0) <{featureIndex = 2 : index}>
// CHECK: "tree.floatNode"
// CHECK-NOT: featureIndex = 5
// CHECK: "tree.floatNode"(%[[PIN]])

// OFF-COUNT-3: "tree.floatFeature"
// ERR: pinning-amount must be in [0, 32], got 33
func.func @predict(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.floatFeature"(%arg0) <{featureIndex = 5 : index}> : (!llvm.ptr) -> f32
  "tree.floatNode"(%0)[^bb1, ^bb2] <{falseProbability = 6.000000e-01 : f64, predicate = 4 : i64, threshold = 5.000000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 4.000000e-01 : f64}> : (f32) -> ()
^bb1:
  %1 = "tree.floatFeature"(%arg0) <{featureIndex = 2 : index}> : (!llvm.ptr) -> f32
  "tree.floatNode"(%1)[^bb3, ^bb3] <{falseProbability = 2.000000e-01 : f64, predicate = 4 : i64, threshold = 5.000000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 2.000000e-01 : f64}> : (f32) -> ()
^bb2:
  %2 = "tree.floatFeature"(%arg0) <{featureIndex = 5 : index}> : (!llvm.ptr) -> f32
  "tree.floatNode"(%2)[^bb3, ^bb3] <{falseProbability = 3.000000e-01 : f64, predicate = 4 : i64, threshold = 1.500000e+00 : f32, thresholdIndex = -1 : index, trueProbability = 3.000000e-01 : f64}> : (f32) -> ()
^bb3:
  %c = arith.constant 1.0 : f32
  return %c : f32
}

