// RUN: tree-opt %s --tree-lowering | FileCheck %s --check-prefix=PLAIN
// RUN: tree-opt %s --tree-lowering=ordering=true | FileCheck %s --check-prefix=TABLE

// PLAIN-NOT: memref.global
// PLAIN-LABEL: func.func private @tree_0
// PLAIN: %[[IDX:.*]] = arith.constant 3 : i32
// PLAIN: %[[PTR:.*]] = llvm.getelementptr %arg0[%[[IDX]]] : (!llvm.ptr, i32) -> !llvm.ptr, f32
// PLAIN: %[[X:.*]] = llvm.load %[[PTR]] : !llvm.ptr -> f32
// PLAIN: %[[T:.*]] = arith.constant 5.000000e-01 : f32
// PLAIN: %[[C:.*]] = arith.cmpf olt, %[[X]], %[[T]] : f32
// PLAIN: llvm.cond_br %[[C]], ^bb1, ^bb2

// Each distinct threshold is stored once, per element type, in order of first use.
// TABLE-DAG: memref.global "private" constant @global_float_thresholds : memref<2xf32> = dense<[5.000000e-01, 2.500000e-01]> {alignment = 64 : i64}
// TABLE-DAG: memref.global "private" constant @global_int_thresholds : memref<1xi32> = dense<7> {alignment = 64 : i64}
// TABLE-LABEL: func.func private @tree_0
// TABLE: %[[G:.*]] = memref.get_global @global_float_thresholds : memref<2xf32>
// TABLE-NOT: memref.get_global
// TABLE: %[[I0:.*]] = arith.constant 0 : index
// TABLE: memref.load %[[G]][%[[I0]]] : memref<2xf32>
// TABLE: %[[I1:.*]] = arith.constant 1 : index
// TABLE: memref.load %[[G]][%[[I1]]] : memref<2xf32>
// TABLE: %[[I0B:.*]] = arith.constant 0 : index
// TABLE: memref.load %[[G]][%[[I0B]]] : memref<2xf32>
// TABLE-LABEL: func.func private @tree_1
// TABLE: memref.get_global @global_int_thresholds : memref<1xi32>
// TABLE: arith.cmpi slt
func.func private @tree_0(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.floatFeature"(%arg0) <{featureIndex = 3 : index}> : (!llvm.ptr) -> f32
  "tree.floatNode"(%0)[^bb1, ^bb2] <{falseProbability = 5.000000e-01 : f64, predicate = 4 : i64, threshold = 5.000000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 5.000000e-01 : f64}> : (f32) -> ()
^bb1:
  "tree.floatNode"(%0)[^bb3, ^bb4] <{falseProbability = 2.500000e-01 : f64, predicate = 4 : i64, threshold = 2.500000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 2.500000e-01 : f64}> : (f32) -> ()
^bb2:
  "tree.floatNode"(%0)[^bb3, ^bb4] <{falseProbability = 2.500000e-01 : f64, predicate = 4 : i64, threshold = 5.000000e-01 : f32, thresholdIndex = -1 : index, trueProbability = 2.500000e-01 : f64}> : (f32) -> ()
^bb3:
  %c1 = arith.constant 1.0 : f32
  return %c1 : f32
^bb4:
  %c2 = arith.constant 2.0 : f32
  return %c2 : f32
}

// A module can mix float and int nodes (e.g. FLInt skipped some nodes).
func.func private @tree_1(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = "tree.intFeature"(%arg0) <{featureIndex = 1 : index}> : (!llvm.ptr) -> i32
  "tree.intNode"(%0)[^bb1, ^bb2] <{falseProbability = 5.000000e-01 : f64, predicate = 2 : i64, threshold = 7 : i32, thresholdIndex = -1 : index, trueProbability = 5.000000e-01 : f64}> : (i32) -> ()
^bb1:
  %c1 = arith.constant 1.0 : f32
  return %c1 : f32
^bb2:
  %c2 = arith.constant 2.0 : f32
  return %c2 : f32
}

// Functions without tree nodes get no table access.
// TABLE-LABEL: func.func @predict
// TABLE-NOT: memref.get_global
// TABLE: return
func.func @predict(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> f32 {
  %0 = call @tree_0(%arg0, %arg1) : (!llvm.ptr, !llvm.ptr) -> f32
  return %0 : f32
}
