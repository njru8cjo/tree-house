#ifndef JSON_PARSER_H
#define JSON_PARSER_H

#include <fstream>
#include "json.hpp"

#include "Tree/TreeDialect.h"
#include "Tree/TreeOps.h"
#include "Tree/TreePasses.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
/*
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
*/
#include "decisiontree.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
//#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
//#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"

#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"

using json = nlohmann::json;
using namespace mlir;

namespace Treehierarchy
{
    class BuildOptions
    {
    public:
        bool enable_reorder = false;
        //bool enable_reorderAccumulation = false;
        bool enable_reorder_feature = false;
        bool enable_reorder_threshold = false;
        // tree-reorder ordering (path, dominant-feature, random) and its seed.
        // The defaults can be changed for a whole run (frontend
        // --reorder-strategy / --reorder-seed).
        inline static std::string default_reorder_strategy = "path";
        inline static unsigned default_reorder_seed = 0;
        std::string reorder_strategy = default_reorder_strategy;
        unsigned reorder_seed = default_reorder_seed;
        bool enable_inline = false;
        bool enable_swap = false;
        bool enable_flint = false;
        bool enable_ra = false;
        size_t regNum = 32;
        bool enable_hoisting = false;
        bool enable_threshold_dedupe = false;
    };

    class JsonParser
    {
    public:
        JsonParser(const std::string &forestJSONPath, BuildOptions option) : m_option(option), m_forest(new DecisionForest()),
                                                                             m_context(), m_builder(&m_context),
                                                                             m_module(ModuleOp::create(m_builder.getUnknownLoc(), llvm::StringRef("ForestModule")))
        {
            std::ifstream fin(forestJSONPath);
            assert(fin);
            fin >> m_json;
            initMLIRContext(m_context);
        }

        // Provide a virtual destructor definition
        virtual ~JsonParser()
        {
            delete m_forest;
        }

        virtual void ConstructForest() = 0;

        LLVM::GlobalOp pin_reg[32];
        LLVM::AddressOfOp pin_addr[32];

        ModuleOp buildHIRModule()
        {
            for (size_t i = 0; i < m_forest->GetTreeSize(); i++)
            {
                OpBuilder::InsertPoint insertPoint = m_builder.saveInsertionPoint();

                func::FuncOp function(getFunctionPrototype("tree_" + std::to_string(i)));

                Block *entryBlock = function.addEntryBlock();
                DecisionTree *tree = m_forest->GetTree(i);
                m_builder.setInsertionPointToStart(entryBlock);
                buildNodeOp(entryBlock, tree, 0);
                m_module.push_back(function);

                m_builder.restoreInsertionPoint(insertPoint);
            }

            CreatePredictFunction();

            return m_module;
        }

        ModuleOp lowerToLLVMModule()
        {
            /*llvm::cl::opt<bool> disableMultithreading(
                "disable-multithreading",
                llvm::cl::desc("Disable multi-threading in MLIR"),
                llvm::cl::init(true)
            );
            m_context.disableMultithreading();*/
            PassManager pm(&m_context);
            //m_context.getOrLoadDialect<vector::VectorDialect>();
            m_context.getOrLoadDialect<memref::MemRefDialect>();
            m_context.getOrLoadDialect<cf::ControlFlowDialect>();
            DialectRegistry registry;
            registry.insert<LLVM::LLVMDialect>();
            LLVM::registerInlinerInterface(registry);
            func::registerInlinerExtension(registry);
            m_context.appendDialectRegistry(registry);

            if (m_option.enable_reorder)
            {
                pm.addPass(tree::createTreeReorder(tree::TreeReorderOptions({.isFLIntEnabled = m_option.enable_flint,
                                                                             .useFeature = m_option.enable_reorder_feature,
                                                                             .useThreshold = m_option.enable_reorder_threshold,
                                                                             .strategy = m_option.reorder_strategy,
                                                                             .seed = m_option.reorder_seed})));
            }
            //pm.enableIRPrinting();
            //llvm::DebugFlag = true;
            //llvm::setCurrentDebugType("inliner-pass");
            if (m_option.enable_inline)
            {
                //OpPassManager &funcPM = pm.nest<func::FuncOp>();
                //funcPM.addPass(mlir::createInlinerPass());
                pm.addPass(createInlinerPass());
                //pm.addPass(createInlinerPass(InlinerOptions({.maxInliningIterations = 9487})));
                pm.addPass(tree::createTreeInline(tree::TreeInlineOptions({.pinningAmount = m_option.regNum})));
            }
            pm.addPass(createSymbolDCEPass());
            if (m_option.enable_swap)
            {
                pm.addPass(tree::createTreeSwap());
            }
            if (m_option.enable_flint)
            {
                pm.addPass(tree::createTreeFLInt());
            }
            /*if (m_option.enable_hoisting) {
                pm.addPass(tree::createTreeLoadHoisting(tree::TreeLoadHoistingOptions({.probabilityThreshold = 0.8})));
            }*/
            //pm.addPass(createSymbolDCEPass());
            // Eliminate every downstream feature node with the same feature index
            // Equivalent to LLVM default register allocation
            //pm.addPass(createCSEPass());
            pm.addPass(tree::createTreeLowering(tree::TreeLoweringOptions({.thresholdOrdering = m_option.enable_threshold_dedupe})));
            //pm.addPass(createCanonicalizerPass());
            
            //llvm::errs() << "Swap: " << (m_option.enable_swap ? "true" : "false") << '\n';
            //llvm::errs() << "FLInt: " << (m_option.enable_flint ? "true" : "false") << '\n';
            //llvm::errs() << "Hoisting: " << (m_option.enable_hoisting ? "true" : "false") << '\n';
            //llvm::DebugFlag = true;
            //llvm::setCurrentDebugType("greedy-rewriter");
            if (failed(pm.run(m_module)))
            {
                llvm::errs() << "Failed to execute pass manager\n";
                m_loweringFailed = true;
            }//return m_module; // Temp: for testing
            /*std::error_code ec;
            llvm::raw_fd_ostream filestream("/home/ywshao/hello2.mlir", ec);
            filestream << *m_module;
            filestream.flush();
            llvm::errs() << "TEST: Dump to hello.mlir\n";
            exit(0);*/

            LLVMTypeConverter converter(&m_context);

            ConversionTarget target(m_context);
            RewritePatternSet patterns(&m_context);

            target.addLegalDialect<LLVM::LLVMDialect>();
            target.addIllegalDialect<arith::ArithDialect, func::FuncDialect, memref::MemRefDialect>();

            //populateVectorToLLVMConversionPatterns(converter, patterns);
            cf::populateControlFlowToLLVMConversionPatterns(converter, patterns);
            populateFinalizeMemRefToLLVMConversionPatterns(converter, patterns);
            arith::populateArithToLLVMConversionPatterns(converter, patterns);
            populateFuncToLLVMConversionPatterns(converter, patterns);
            populateMathToLLVMConversionPatterns(converter, patterns);

            if (failed(applyPartialConversion(m_module, target, std::move(patterns))))
            {
                llvm::errs() << "Decision forest lowering pass failed\n";
                m_loweringFailed = true;
            }

            return m_module;
        }

        size_t getForestClassNum() { return m_forest->GetClassNum(); }
        bool loweringFailed() const { return m_loweringFailed; }

    protected:
        BuildOptions m_option;
        json m_json;
        DecisionForest *m_forest;
        DecisionTree *m_decisionTree;
        MLIRContext m_context;
        OpBuilder m_builder;
        ModuleOp m_module;
        bool m_loweringFailed = false;

        virtual void CreatePredictFunction() = 0;
        virtual void CreateLeafNode(Value result, DecisionTree::Node node) = 0;
        virtual arith::CmpFPredicate getComparePredicate() = 0;
        virtual FunctionType getTreeFunctionType() = 0;

        void initMLIRContext(MLIRContext &context)
        {
            context.getOrLoadDialect<arith::ArithDialect>();
            context.getOrLoadDialect<func::FuncDialect>();
            context.getOrLoadDialect<LLVM::LLVMDialect>();
            context.getOrLoadDialect<math::MathDialect>();
            context.getOrLoadDialect<tree::TreeDialect>();
        }

        Type getPointerType()
        {
            return LLVM::LLVMPointerType::get(m_builder.getContext());
        }

        Type getFeatureType()
        {
            return m_option.enable_flint ? getI32() : getF32();
        }

        Type getI32()
        {
            return m_builder.getI32Type();
        }

        Type getF32()
        {
            return m_builder.getF32Type();
        }

        func::FuncOp getFunctionPrototype(std::string funName)
        {
            auto loc = m_builder.getUnknownLoc();
            auto functionType = getTreeFunctionType();
            auto function = m_builder.create<func::FuncOp>(loc, funName, functionType);
            function.setPrivate();

            return function;
        }

        void buildNodeOp(Block *entryBlock, DecisionTree *tree, int idx)
        {
            DecisionTree::Node node = tree->GetNode(idx);
            auto loc = m_builder.getUnknownLoc();

            if (!node.IsLeaf())
            {
                Value feature = m_builder.create<tree::FloatFeatureOp>(loc, entryBlock->getArgument(0), node.featureIndex);
              
                OpBuilder::InsertPoint insertPoint = m_builder.saveInsertionPoint();

                int64_t leftIdx = node.leftChild;
                int64_t rightIdx = node.rightChild;

                Region *funcBody = entryBlock->getParent();
                Block *tBlock = m_builder.createBlock(funcBody);
                m_builder.setInsertionPointToStart(tBlock);
                buildNodeOp(entryBlock, tree, leftIdx);

                Block *fBlock = m_builder.createBlock(funcBody);
                m_builder.setInsertionPointToStart(fBlock);
                buildNodeOp(entryBlock, tree, rightIdx);

                m_builder.restoreInsertionPoint(insertPoint);
                ValueRange nullList = {};
                m_builder.create<tree::FloatNodeOp>(loc, feature, node.threshold,
                                                    getComparePredicate(),
                                                    tree->GetNode(leftIdx).probability, tree->GetNode(rightIdx).probability,
                                                    tBlock, fBlock);
            }
            else
            {
                Value result = entryBlock->getArgument(1);
                CreateLeafNode(result, node);
            }
        }
    };
}
#endif