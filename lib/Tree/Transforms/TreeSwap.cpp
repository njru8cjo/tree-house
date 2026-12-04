//===- TreeSwap.cpp - Make the likely successor the fall-through -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "PassDetail.h"
#include "Tree/TreePasses.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir::tree {
#define GEN_PASS_DEF_TREESWAP
#include "Tree/TreePasses.h.inc"

namespace {

/// Logical negation of a floating point predicate: !(a P b) == (a negate(P) b)
/// for all inputs including NaN, e.g. olt <-> uge.
arith::CmpFPredicate negatePredicate(arith::CmpFPredicate pred) {
    using P = arith::CmpFPredicate;
    switch (pred) {
    case P::AlwaysFalse: return P::AlwaysTrue;
    case P::AlwaysTrue: return P::AlwaysFalse;
    case P::OEQ: return P::UNE;
    case P::UNE: return P::OEQ;
    case P::OGT: return P::ULE;
    case P::ULE: return P::OGT;
    case P::OGE: return P::ULT;
    case P::ULT: return P::OGE;
    case P::OLT: return P::UGE;
    case P::UGE: return P::OLT;
    case P::OLE: return P::UGT;
    case P::UGT: return P::OLE;
    case P::ONE: return P::UEQ;
    case P::UEQ: return P::ONE;
    case P::ORD: return P::UNO;
    case P::UNO: return P::ORD;
    }
    llvm_unreachable("unknown CmpFPredicate");
}

arith::CmpIPredicate negatePredicate(arith::CmpIPredicate pred) { return arith::invertPredicate(pred); }

/// Swaps the successors of `op` if its false successor is more likely, and
/// negates the predicate so the node still computes the same branch.
template <typename NodeOp>
void swapIfFalseIsLikelier(NodeOp op) {
    if (op.getTrueProbability().convertToDouble() >= op.getFalseProbability().convertToDouble())
        return;
    FloatAttr trueProbability = op.getTrueProbabilityAttr();
    op.setTrueProbabilityAttr(op.getFalseProbabilityAttr());
    op.setFalseProbabilityAttr(trueProbability);
    // Logical negation, e.g. olt <-> uge, so that NaN still takes the same edge.
    op.setPredicate(negatePredicate(op.getPredicate()));
    Block *trueDest = op.getTrueDest();
    op->setSuccessor(op.getFalseDest(), 0);
    op->setSuccessor(trueDest, 1);
}

/// Depth-first (true successor first) order of the blocks of `region`,
/// following tree nodes only. Blocks that are not reachable through tree nodes
/// start a new traversal in their original order, so the entry block stays
/// first and every block appears exactly once.
SmallVector<Block *> computeDepthFirstLayout(Region &region) {
    SmallPtrSet<Block *, 32> visited;
    SmallVector<Block *> order;
    SmallVector<Block *> worklist;
    for (Block &root : region) {
        worklist.push_back(&root);
        while (!worklist.empty()) {
            Block *block = worklist.pop_back_val();
            if (!visited.insert(block).second)
                continue;
            order.push_back(block);
            if (block->empty())
                continue;
            Operation *terminator = &block->back();
            if (isa<FloatNodeOp, IntNodeOp>(terminator)) {
                worklist.push_back(terminator->getSuccessor(1));
                worklist.push_back(terminator->getSuccessor(0));
            }
        }
    }
    return order;
}

void applyLayout(Region &region, ArrayRef<Block *> order) {
    auto &blocks = region.getBlocks();
    for (Block *block : llvm::reverse(order))
        blocks.splice(blocks.begin(), blocks, Region::iterator(block));
}

class TreeSwap : public impl::TreeSwapBase<TreeSwap> {
public:
    using impl::TreeSwapBase<TreeSwap>::TreeSwapBase;

    void runOnOperation() final {
        getOperation().walk([](Operation *op) {
            if (auto node = dyn_cast<FloatNodeOp>(op))
                swapIfFalseIsLikelier(node);
            else if (auto node = dyn_cast<IntNodeOp>(op))
                swapIfFalseIsLikelier(node);
        });
        getOperation().walk([](func::FuncOp funcOp) {
            Region &body = funcOp.getBody();
            applyLayout(body, computeDepthFirstLayout(body));
        });
    }
};

} // namespace
} // namespace mlir::tree
