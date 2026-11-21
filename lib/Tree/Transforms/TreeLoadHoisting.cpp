//===- TreeLoadHoisting.cpp - Hoist likely feature loads ------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "PassDetail.h"
#include "Tree/TreePasses.h"

namespace mlir::tree {
#define GEN_PASS_DEF_TREELOADHOISTING
#include "Tree/TreePasses.h.inc"

namespace {

/// The successor of `op` that is taken with probability >= `threshold`, if any.
template <typename NodeOp>
Block *getLikelySuccessor(NodeOp op, float threshold) {
    const double trueProbability = op.getTrueProbability().convertToDouble();
    const double falseProbability = op.getFalseProbability().convertToDouble();
    // p_true / (p_true + p_false) >= threshold, without dividing.
    if (trueProbability * (1.0f - threshold) >= falseProbability * threshold)
        return op.getTrueDest();
    if (trueProbability * threshold <= falseProbability * (1.0f - threshold))
        return op.getFalseDest();
    return nullptr;
}

template <typename NodeOp, typename FeatureOp>
void hoistLikelyChildLoad(NodeOp op, float threshold) {
    Block *child = getLikelySuccessor(op, threshold);
    // The hoisted load must still dominate its users: only hoist into the
    // unique predecessor.
    if (!child || child->getSinglePredecessor() != op->getBlock())
        return;
    auto parentFeature = op.getFeature().template getDefiningOp<FeatureOp>();
    if (!parentFeature)
        return;
    auto childFeatures = child->template getOps<FeatureOp>();
    if (childFeatures.empty())
        return;
    FeatureOp childFeature = *childFeatures.begin();
    if (detail::readSameFeature(childFeature, parentFeature)) {
        childFeature.replaceAllUsesWith(parentFeature.getResult());
        childFeature.erase();
    } else {
        childFeature->moveBefore(op);
    }
}

class TreeLoadHoisting : public impl::TreeLoadHoistingBase<TreeLoadHoisting> {
public:
    using impl::TreeLoadHoistingBase<TreeLoadHoisting>::TreeLoadHoistingBase;

    void runOnOperation() final {
        if (probabilityThreshold < 0.5f || probabilityThreshold > 1.0f) {
            getOperation().emitError("load-hoisting: threshold must be in [0.5, 1], got ")
                << probabilityThreshold.getValue();
            return signalPassFailure();
        }
        SmallVector<Operation *> nodes;
        getOperation().walk([&](Operation *op) {
            if (isa<FloatNodeOp, IntNodeOp>(op))
                nodes.push_back(op);
        });
        for (Operation *op : nodes) {
            if (auto node = dyn_cast<FloatNodeOp>(op))
                hoistLikelyChildLoad<FloatNodeOp, FloatFeatureOp>(node, probabilityThreshold);
            else
                hoistLikelyChildLoad<IntNodeOp, IntFeatureOp>(cast<IntNodeOp>(op), probabilityThreshold);
        }
    }
};

} // namespace
} // namespace mlir::tree
