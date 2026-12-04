//===- TreeLowering.cpp - Lower Tree to arith/memref/LLVM -----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "PassDetail.h"
#include "Tree/TreePasses.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/bit.h"

namespace mlir::tree {
#define GEN_PASS_DEF_TREELOWERING
#include "Tree/TreePasses.h.inc"

namespace {

constexpr llvm::StringLiteral kFloatThresholdTable = "global_float_thresholds";
constexpr llvm::StringLiteral kIntThresholdTable = "global_int_thresholds";

//===----------------------------------------------------------------------===//
// Threshold deduplication
//===----------------------------------------------------------------------===//

/// Distinct thresholds of one element type, in order of first use.
template <typename T>
struct ThresholdTable {
    SmallVector<T> values;
    DenseMap<uint32_t, int64_t> indexOfBits; // Keyed by bit pattern (NaN/-0.0 safe).
    /// `memref.get_global` of this table in every function that uses it.
    DenseMap<Operation *, Value> getGlobalInFunc;

    int64_t getOrInsert(T value) {
        auto [it, inserted] = indexOfBits.try_emplace(llvm::bit_cast<uint32_t>(value), values.size());
        if (inserted)
            values.push_back(value);
        return it->second;
    }
};

struct ThresholdTables {
    ThresholdTable<float> floats;
    ThresholdTable<int32_t> ints;
};

MemRefType getTableType(Type elementType, size_t size) {
    return MemRefType::get({static_cast<int64_t>(size)}, elementType);
}

template <typename T>
void materializeTable(ModuleOp module, ThresholdTable<T> &table, StringRef name, Type elementType,
                      ArrayRef<func::FuncOp> users) {
    if (table.values.empty())
        return;
    MemRefType type = getTableType(elementType, table.values.size());
    auto tensorType = RankedTensorType::get(type.getShape(), elementType);
    OpBuilder builder = OpBuilder::atBlockBegin(module.getBody());
    builder.create<memref::GlobalOp>(module.getLoc(), builder.getStringAttr(name), builder.getStringAttr("private"),
                                     type, DenseElementsAttr::get(tensorType, ArrayRef<T>(table.values)),
                                     /*constant=*/true, builder.getI64IntegerAttr(64));
    for (func::FuncOp funcOp : users) {
        OpBuilder funcBuilder = OpBuilder::atBlockBegin(&funcOp.front());
        table.getGlobalInFunc[funcOp] = funcBuilder.create<memref::GetGlobalOp>(funcOp.getLoc(), type, name);
    }
}

/// Assigns every node a `thresholdIndex` into a per-type table of distinct
/// thresholds and emits the tables plus their `memref.get_global` ops.
void buildThresholdTables(ModuleOp module, ThresholdTables &tables) {
    SetVector<func::FuncOp> floatUsers, intUsers;
    module.walk([&](Operation *op) {
        if (auto node = dyn_cast<FloatNodeOp>(op)) {
            node.setThresholdIndex(APInt(64, tables.floats.getOrInsert(node.getThreshold().convertToFloat())));
            floatUsers.insert(op->getParentOfType<func::FuncOp>());
        } else if (auto node = dyn_cast<IntNodeOp>(op)) {
            node.setThresholdIndex(APInt(64, tables.ints.getOrInsert(static_cast<int32_t>(node.getThreshold()))));
            intUsers.insert(op->getParentOfType<func::FuncOp>());
        }
    });
    floatUsers.remove(nullptr);
    intUsers.remove(nullptr);
    Builder builder(module.getContext());
    materializeTable(module, tables.floats, kFloatThresholdTable, builder.getF32Type(), floatUsers.getArrayRef());
    materializeTable(module, tables.ints, kIntThresholdTable, builder.getI32Type(), intUsers.getArrayRef());
}

//===----------------------------------------------------------------------===//
// Patterns
//===----------------------------------------------------------------------===//

template <typename FeatureOp>
class FeatureLowering : public OpRewritePattern<FeatureOp> {
public:
    FeatureLowering(MLIRContext *context, Type elementType)
        : OpRewritePattern<FeatureOp>(context), elementType(elementType) {}

    LogicalResult matchAndRewrite(FeatureOp op, PatternRewriter &rewriter) const final {
        Location loc = op.getLoc();
        Value address;
        if (FlatSymbolRefAttr globalName = op.getGlobalNameAttr()) {
            auto global = SymbolTable::lookupNearestSymbolFrom<LLVM::GlobalOp>(op, globalName);
            if (!global)
                return rewriter.notifyMatchFailure(op, "unknown global");
            address = rewriter.create<LLVM::AddressOfOp>(loc, global);
        } else if (op.getFeatureIndexAttr()) {
            Value index = rewriter.create<arith::ConstantIntOp>(loc, detail::getFeatureIndex(op), 32);
            address = rewriter.create<LLVM::GEPOp>(loc, LLVM::LLVMPointerType::get(rewriter.getContext()),
                                                   elementType, op.getFeatureAddr(), index);
        } else {
            return rewriter.notifyMatchFailure(op, "feature has neither featureIndex nor globalName");
        }
        rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, elementType, address);
        return success();
    }

private:
    Type elementType;
};

template <typename NodeOp, typename CmpOp, typename T>
class NodeLowering : public OpRewritePattern<NodeOp> {
public:
    NodeLowering(MLIRContext *context, const ThresholdTable<T> &table)
        : OpRewritePattern<NodeOp>(context), table(table) {}

    LogicalResult matchAndRewrite(NodeOp op, PatternRewriter &rewriter) const final {
        Location loc = op.getLoc();
        Value threshold = loadFromTable(op, rewriter);
        if (!threshold)
            threshold = materializeConstant(op, rewriter);
        Value condition = rewriter.create<CmpOp>(loc, op.getPredicate(), op.getFeature(), threshold);
        rewriter.replaceOpWithNewOp<LLVM::CondBrOp>(op, condition, op.getTrueDest(), ValueRange(),
                                                    op.getFalseDest(), ValueRange());
        return success();
    }

private:
    Value loadFromTable(NodeOp op, PatternRewriter &rewriter) const {
        const int64_t index = op.getThresholdIndex().getSExtValue();
        if (index < 0 || index >= static_cast<int64_t>(table.values.size()))
            return {};
        Value table = this->table.getGlobalInFunc.lookup(op->template getParentOfType<func::FuncOp>());
        if (!table)
            return {};
        Value indexValue = rewriter.create<arith::ConstantIndexOp>(op.getLoc(), index);
        return rewriter.create<memref::LoadOp>(op.getLoc(), table, indexValue);
    }

    static Value materializeConstant(FloatNodeOp op, PatternRewriter &rewriter) {
        return rewriter.create<arith::ConstantOp>(op.getLoc(), rewriter.getF32Type(), op.getThresholdAttr());
    }
    static Value materializeConstant(IntNodeOp op, PatternRewriter &rewriter) {
        return rewriter.create<arith::ConstantIntOp>(op.getLoc(), op.getThreshold(), 32);
    }

    const ThresholdTable<T> &table;
};

class TreeLowering : public impl::TreeLoweringBase<TreeLowering> {
public:
    using impl::TreeLoweringBase<TreeLowering>::TreeLoweringBase;

    void runOnOperation() final {
        MLIRContext *context = &getContext();
        ThresholdTables tables;
        if (thresholdOrdering)
            buildThresholdTables(getOperation(), tables);

        ConversionTarget target(*context);
        target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
        target.addIllegalDialect<TreeDialect>();

        RewritePatternSet patterns(context);
        Builder builder(context);
        patterns.add<FeatureLowering<FloatFeatureOp>>(context, builder.getF32Type());
        patterns.add<FeatureLowering<IntFeatureOp>>(context, builder.getI32Type());
        patterns.add<NodeLowering<FloatNodeOp, arith::CmpFOp, float>>(context, tables.floats);
        patterns.add<NodeLowering<IntNodeOp, arith::CmpIOp, int32_t>>(context, tables.ints);
        if (failed(applyFullConversion(getOperation(), target, std::move(patterns))))
            signalPassFailure();
    }
};

} // namespace
} // namespace mlir::tree
