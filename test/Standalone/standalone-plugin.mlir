// RUN: mlir-opt %s --load-dialect-plugin=%tree_libs/TreePlugin%shlibext --pass-pipeline="builtin.module(tree-swap)" | FileCheck %s

module {
  // CHECK-LABEL: func @bar()
  func.func @bar() {
    return
  }

  //func.func @tree_types(%arg0: !tree.custom<"10">) {
  //  return
  //}
}
