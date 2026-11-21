add_mlir_dialect_library(MLIRTree
        TreeTypes.cpp
        TreeDialect.cpp
        TreeOps.cpp
        Transforms/TreeReorder.cpp
        Transforms/TreeInline.cpp
        Transforms/TreeSwap.cpp
        Transforms/TreeFLInt.cpp
        Transforms/TreeLoadHoisting.cpp
        Transforms/TreeLowering.cpp

        ADDITIONAL_HEADER_DIRS
        ${PROJECT_SOURCE_DIR}/include/Tree

        DEPENDS
        MLIRTreeOpsIncGen
        MLIRTreePassesIncGen

        LINK_LIBS PUBLIC
        MLIRIR
        MLIRInferTypeOpInterface
        MLIRFuncDialect
        MLIRArithDialect
        MLIRVectorDialect
        MLIRControlFlowDialect
        MLIRLLVMDialect
        MLIRMemRefDialect
        MLIRAnalysis
        MLIRTransforms
        )
