// RUN: tree-opt %s --tree-flint | FileCheck %s

// One int feature replaces the float feature for all of its users.
// CHECK-LABEL: func.func private @tree_0
// CHECK: %[[F:.*]] = "tree.intFeature"(%arg0) <{featureIndex = 3 : index}> : (!llvm.ptr) -> i32
// CHECK-NOT: tree.floatFeature
// Positive threshold: x < 0.25  ->  bits(x) <s 0x3E800000.
// CHECK: "tree.intNode"(%[[F]])
// CHECK-SAME: predicate = 2 : i64, threshold = 1048576000 : i32
// Negative threshold: x <= -0.25  ->  bits(x) ^ 0x80000000 >=s bits(0.25).
// CHECK: %[[MASK:.*]] = arith.constant -2147483648 : i32
// CHECK: %[[X:.*]] = arith.xori %[[F]], %[[MASK]] : i32
// CHECK: "tree.intNode"(%[[X]])
// CHECK-SAME: predicate = 5 : i64, threshold = 1048576000 : i32
// -0.0 is compared like +0.0: x < -0.0  ->  bits(x) <s 0.
// CHECK: "tree.intNode"(%[[F]])
// CHECK-SAME: predicate = 2 : i64, threshold = 0 : i32
func.func private @tree_0(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.floatFeature"(%arg0) <{featureIndex = 3 : index}> : (!llvm.ptr) -> f32
  "tree.floatNode"(%0)[^bb1, ^bb2] <{falseProbability = 5.000000e-01 : f64, predicate = 4 : i64, threshold = 2.500000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 5.000000e-01 : f64}> : (f32) -> ()
^bb1:
  "tree.floatNode"(%0)[^bb3, ^bb4] <{falseProbability = 2.500000e-01 : f64, predicate = 5 : i64, threshold = -2.500000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 2.500000e-01 : f64}> : (f32) -> ()
^bb2:
  "tree.floatNode"(%0)[^bb3, ^bb4] <{falseProbability = 2.500000e-01 : f64, predicate = 4 : i64, threshold = -0.000000e+00 : f32, thresholdIndex = -1 : index, trueProbability = 2.500000e-01 : f64}> : (f32) -> ()
^bb3:
  %c1 = arith.constant 1.0 : f32
  return %c1 : f32
^bb4:
  %c2 = arith.constant 2.0 : f32
  return %c2 : f32
}

// Unordered predicates (produced by tree-swap) map like ordered ones:
// uge with threshold 0.5 -> sge.
// CHECK-LABEL: func.func private @tree_1
// CHECK: "tree.intNode"
// CHECK-SAME: predicate = 5 : i64, threshold = 1056964608 : i32
func.func private @tree_1(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.floatFeature"(%arg0) <{featureIndex = 0 : index}> : (!llvm.ptr) -> f32
  "tree.floatNode"(%0)[^bb1, ^bb2] <{falseProbability = 5.000000e-01 : f64, predicate = 10 : i64, threshold = 5.000000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 5.000000e-01 : f64}> : (f32) -> ()
^bb1:
  %c1 = arith.constant 1.0 : f32
  return %c1 : f32
^bb2:
  %c2 = arith.constant 2.0 : f32
  return %c2 : f32
}

// Predicates without an integer equivalent (oeq) stay floating point.
// CHECK-LABEL: func.func private @tree_2
// CHECK: "tree.floatFeature"
// CHECK: "tree.floatNode"
func.func private @tree_2(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.floatFeature"(%arg0) <{featureIndex = 0 : index}> : (!llvm.ptr) -> f32
  "tree.floatNode"(%0)[^bb1, ^bb2] <{falseProbability = 5.000000e-01 : f64, predicate = 1 : i64, threshold = 5.000000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 5.000000e-01 : f64}> : (f32) -> ()
^bb1:
  %c1 = arith.constant 1.0 : f32
  return %c1 : f32
^bb2:
  %c2 = arith.constant 2.0 : f32
  return %c2 : f32
}
