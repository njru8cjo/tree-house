//===- TreeFLInt.cpp - Floating point comparison as integer ---*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "PassDetail.h"
#include "Tree/TreePasses.h"

#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/bit.h"

#include <cmath>
#include <optional>

namespace mlir::tree {
#define GEN_PASS_DEF_TREEFLINT
#include "Tree/TreePasses.h.inc"

namespace {

/// Integer predicate equivalent to `pred` on the IEEE-754 bit patterns, given
/// the sign of the threshold. For a negative threshold the feature's sign bit
/// is flipped and the threshold negated, which reverses the order.
/// Ordered and unordered predicates map to the same integer predicate (FLInt
/// does not distinguish NaN).
std::optional<arith::CmpIPredicate> getIntPredicate(arith::CmpFPredicate pred, bool negativeThreshold) {
    using F = arith::CmpFPredicate;
    using I = arith::CmpIPredicate;
    switch (pred) {
    case F::OLT:
    case F::ULT:
        return negativeThreshold ? I::sgt : I::slt;
    case F::OLE:
    case F::ULE:
        return negativeThreshold ? I::sge : I::sle;
    case F::OGT:
    case F::UGT:
        return negativeThreshold ? I::slt : I::sgt;
    case F::OGE:
    case F::UGE:
        return negativeThreshold ? I::sle : I::sge;
    default:
        return std::nullopt;
    }
}

class TreeFLInt : public impl::TreeFLIntBase<TreeFLInt> {
public:
    using impl::TreeFLIntBase<TreeFLInt>::TreeFLIntBase;

    void runOnOperation() final {
        SmallVector<FloatNodeOp> nodes;
        getOperation().walk([&](FloatNodeOp node) { nodes.push_back(node); });

        IRRewriter rewriter(&getContext());
        // FloatFeatureOp -> its IntFeatureOp replacement (shared by all users).
        llvm::MapVector<Operation *, Value> intFeatures;
        for (FloatNodeOp node : nodes) {
            auto floatFeature = node.getFeature().getDefiningOp<FloatFeatureOp>();
            if (!floatFeature)
                continue;
            float threshold = node.getThreshold().convertToFloat();
            if (std::isnan(threshold))
                continue;
            if (threshold == 0.0f)
                threshold = 0.0f; // x < -0.0 is x < +0.0; avoid comparing against INT_MIN.
            const bool negative = threshold < 0.0f;
            std::optional<arith::CmpIPredicate> predicate = getIntPredicate(node.getPredicate(), negative);
            if (!predicate)
                continue;

            Value &intFeature = intFeatures[floatFeature];
            if (!intFeature) {
                rewriter.setInsertionPoint(floatFeature);
                intFeature = rewriter.create<IntFeatureOp>(
                    floatFeature.getLoc(), rewriter.getI32Type(), floatFeature.getFeatureAddr(),
                    floatFeature.getFeatureIndexAttr(), floatFeature.getGlobalNameAttr());
            }

            rewriter.setInsertionPoint(node);
            Value operand = intFeature;
            if (negative) {
                Value signMask = rewriter.create<arith::ConstantIntOp>(floatFeature.getLoc(), 0x80000000, 32);
                operand = rewriter.create<arith::XOrIOp>(floatFeature.getLoc(), operand, signMask);
                threshold = -threshold;
            }
            rewriter.replaceOpWithNewOp<IntNodeOp>(
                node, operand, rewriter.getI32IntegerAttr(llvm::bit_cast<int32_t>(threshold)),
                rewriter.getIndexAttr(-1), arith::CmpIPredicateAttr::get(&getContext(), *predicate),
                node.getTrueProbabilityAttr(), node.getFalseProbabilityAttr(), node.getTrueDest(),
                node.getFalseDest());
        }

        for (auto &[floatFeature, intFeature] : intFeatures)
            if (floatFeature->use_empty())
                floatFeature->erase();
    }
};

} // namespace
} // namespace mlir::tree
