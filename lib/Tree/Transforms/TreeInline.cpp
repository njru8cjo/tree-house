//===- TreeInline.cpp - Pin hot feature loads of predict ------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The actual inlining is done by the upstream `inline` pass; this pass runs on
// the inlined `predict` function and implements the paper's "register
// allocation": the most frequently visited features are loaded once at the
// entry of `predict` and shared by all trees.
//
//===----------------------------------------------------------------------===//
#include "PassDetail.h"
#include "Tree/TreePasses.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/SetVector.h"

#include <algorithm>
#include <map>

namespace mlir::tree {
#define GEN_PASS_DEF_TREEINLINE
#include "Tree/TreePasses.h.inc"

namespace {

constexpr size_t kMaxPinningAmount = 32;

/// All tree-node uses of indexed feature loads of one feature index.
struct FeatureUses {
    double probability = 0;
    // A load may feed several nodes; keep each load once.
    SetVector<FloatFeatureOp> floatLoads;
    SetVector<IntFeatureOp> intLoads;
};

template <typename NodeOp, typename FeatureOp>
void collect(NodeOp node, Value featureAddr, std::map<int64_t, FeatureUses> &uses,
             SetVector<FeatureOp> FeatureUses::*loads) {
    auto feature = node.getFeature().template getDefiningOp<FeatureOp>();
    if (!feature || !detail::isIndexedLoad(feature) || feature.getFeatureAddr() != featureAddr)
        return;
    FeatureUses &entry = uses[detail::getFeatureIndex(feature)];
    entry.probability += detail::getVisitProbability(node);
    (entry.*loads).insert(feature);
}

/// Replaces every load in `loads` by `pinned` (erasing the dead loads).
template <typename FeatureOp>
void redirect(ArrayRef<FeatureOp> loads, FeatureOp pinned) {
    for (FeatureOp load : loads) {
        if (load == pinned)
            continue;
        load.replaceAllUsesWith(pinned.getResult());
        if (load->use_empty())
            load->erase();
    }
}

class TreeInline : public impl::TreeInlineBase<TreeInline> {
public:
    using impl::TreeInlineBase<TreeInline>::TreeInlineBase;

    void runOnOperation() final {
        if (pinningAmount == 0)
            return;
        if (pinningAmount > kMaxPinningAmount) {
            getOperation().emitError("tree-inline: pinning-amount must be in [0, ")
                << kMaxPinningAmount << "], got " << pinningAmount.getValue();
            return signalPassFailure();
        }
        auto predict = getOperation().lookupSymbol<func::FuncOp>(detail::kPredictFuncName);
        if (!predict || predict.isExternal() || predict.getNumArguments() == 0)
            return;
        Value featureAddr = predict.getArgument(0);

        // Feature index -> accumulated visit probability and its loads.
        std::map<int64_t, FeatureUses> uses;
        predict.walk([&](Operation *op) {
            if (auto node = dyn_cast<FloatNodeOp>(op))
                collect(node, featureAddr, uses, &FeatureUses::floatLoads);
            else if (auto node = dyn_cast<IntNodeOp>(op))
                collect(node, featureAddr, uses, &FeatureUses::intLoads);
        });

        SmallVector<std::pair<int64_t, FeatureUses *>> ranked;
        for (auto &[index, entry] : uses)
            ranked.push_back({index, &entry});
        // Hottest first; ties are broken by the lower feature index.
        std::stable_sort(ranked.begin(), ranked.end(), [](const auto &lhs, const auto &rhs) {
            return lhs.second->probability > rhs.second->probability;
        });
        ranked.resize(std::min<size_t>(pinningAmount, ranked.size()));

        OpBuilder builder = OpBuilder::atBlockBegin(&predict.front());
        Location loc = predict.getLoc();
        for (auto [index, entry] : ranked) {
            if (!entry->floatLoads.empty())
                redirect<FloatFeatureOp>(entry->floatLoads.getArrayRef(), builder.create<FloatFeatureOp>(loc, featureAddr, index));
            if (!entry->intLoads.empty())
                redirect<IntFeatureOp>(entry->intLoads.getArrayRef(), builder.create<IntFeatureOp>(loc, featureAddr, index));
        }
    }
};

} // namespace
} // namespace mlir::tree
