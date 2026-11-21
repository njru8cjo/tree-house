// RUN: tree-opt %s --load-hoisting=threshold=0.8 | FileCheck %s
// RUN: not tree-opt %s --load-hoisting=threshold=0.3 2>&1 | FileCheck %s --check-prefix=ERR

// The true edge is taken with probability 0.9 >= 0.8: the child's load of
// feature 2 is hoisted above the parent node. The false child loads the same
// feature as the parent, but it is unlikely, so it is left alone.
// CHECK-LABEL: func.func private @tree_0
// CHECK: %[[P:.*]] = "tree.floatFeature"(%arg0) <{featureIndex = 5 : index}>
// CHECK-NEXT: %[[C:.*]] = "tree.floatFeature"(%arg0) <{featureIndex = 2 : index}>
// CHECK-NEXT: "tree.floatNode"(%[[P]])
// CHECK: ^bb1:
// CHECK-NEXT: "tree.floatNode"(%[[C]])
// CHECK: ^bb2:
// CHECK-NEXT: "tree.floatFeature"(%arg0) <{featureIndex = 5 : index}>
func.func private @tree_0(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.floatFeature"(%arg0) <{featureIndex = 5 : index}> : (!llvm.ptr) -> f32
  "tree.floatNode"(%0)[^bb1, ^bb2] <{falseProbability = 1.000000e-01 : f64, predicate = 4 : i64, threshold = 5.000000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 9.000000e-01 : f64}> : (f32) -> ()
^bb1:
  %1 = "tree.floatFeature"(%arg0) <{featureIndex = 2 : index}> : (!llvm.ptr) -> f32
  "tree.floatNode"(%1)[^bb3, ^bb4] <{falseProbability = 4.500000e-01 : f64, predicate = 4 : i64, threshold = 5.000000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 4.500000e-01 : f64}> : (f32) -> ()
^bb2:
  %2 = "tree.floatFeature"(%arg0) <{featureIndex = 5 : index}> : (!llvm.ptr) -> f32
  "tree.floatNode"(%2)[^bb3, ^bb4] <{falseProbability = 5.000000e-02 : f64, predicate = 4 : i64, threshold = 1.500000e+00 : f32, thresholdIndex = -1 : index, trueProbability = 5.000000e-02 : f64}> : (f32) -> ()
^bb3:
  %c1 = arith.constant 1.0 : f32
  return %c1 : f32
^bb4:
  %c2 = arith.constant 2.0 : f32
  return %c2 : f32
}

// Same feature in the likely child: the child's load is replaced by the parent's.
// CHECK-LABEL: func.func private @tree_1
// CHECK: %[[P:.*]] = "tree.intFeature"(%arg0) <{featureIndex = 4 : index}>
// CHECK-NOT: "tree.intFeature"
// CHECK: "tree.intNode"(%[[P]])
// CHECK: "tree.intNode"(%[[P]])
func.func private @tree_1(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.intFeature"(%arg0) <{featureIndex = 4 : index}> : (!llvm.ptr) -> i32
  "tree.intNode"(%0)[^bb2, ^bb1] <{falseProbability = 9.500000e-01 : f64, predicate = 2 : i64, threshold = 3 : i32, thresholdIndex = -1 : index, trueProbability = 5.000000e-02 : f64}> : (i32) -> ()
^bb1:
  %1 = "tree.intFeature"(%arg0) <{featureIndex = 4 : index}> : (!llvm.ptr) -> i32
  "tree.intNode"(%1)[^bb2, ^bb2] <{falseProbability = 4.750000e-01 : f64, predicate = 2 : i64, threshold = 9 : i32, thresholdIndex = -1 : index, trueProbability = 4.750000e-01 : f64}> : (i32) -> ()
^bb2:
  %c1 = arith.constant 1.0 : f32
  return %c1 : f32
}

// ERR: threshold must be in [0.5, 1]
