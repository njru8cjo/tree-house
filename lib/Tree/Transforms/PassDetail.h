//===- PassDetail.h - Helpers shared by the Tree passes ------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef TREE_TRANSFORMS_PASSDETAIL_H
#define TREE_TRANSFORMS_PASSDETAIL_H

#include "Tree/TreeOps.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/StringRef.h"

#include <optional>

namespace mlir::tree::detail {

/// Name prefix of the per-tree functions emitted by the frontend.
inline constexpr llvm::StringLiteral kTreeFuncPrefix = "tree_";
/// Name of the entry point emitted by the frontend.
inline constexpr llvm::StringLiteral kPredictFuncName = "predict";

/// Returns N for a symbol named `tree_<N>`, std::nullopt otherwise.
inline std::optional<int64_t> parseTreeIndex(llvm::StringRef name) {
    int64_t index;
    if (!name.consume_front(kTreeFuncPrefix) || name.getAsInteger(10, index) || index < 0)
        return std::nullopt;
    return index;
}

/// Probability that a tree node is visited at all (probability of reaching
/// either successor). Works for both FloatNodeOp and IntNodeOp.
template <typename NodeOp>
double getVisitProbability(NodeOp op) {
    return op.getTrueProbability().convertToDouble() + op.getFalseProbability().convertToDouble();
}

/// True if `feature` loads from memory through `featureAddr[featureIndex]`
/// (as opposed to a pinned global). Works for FloatFeatureOp and IntFeatureOp.
template <typename FeatureOp>
bool isIndexedLoad(FeatureOp op) {
    return op.getFeatureIndexAttr() && !op.getGlobalNameAttr();
}

/// Feature index of an indexed feature load.
template <typename FeatureOp>
int64_t getFeatureIndex(FeatureOp op) {
    return op.getFeatureIndexAttr().getInt();
}

/// Two feature ops read the same value.
template <typename FeatureOp>
bool readSameFeature(FeatureOp lhs, FeatureOp rhs) {
    return lhs.getFeatureAddr() == rhs.getFeatureAddr() &&
           lhs.getFeatureIndexAttr() == rhs.getFeatureIndexAttr() &&
           lhs.getGlobalNameAttr() == rhs.getGlobalNameAttr();
}

} // namespace mlir::tree::detail

#endif // TREE_TRANSFORMS_PASSDETAIL_H
