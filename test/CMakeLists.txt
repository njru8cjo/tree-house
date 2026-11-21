# The C API test links an aggregate library, which requires an MLIR build
# configured with MLIR_INSTALL_AGGREGATE_OBJECTS. Packaged MLIR installs
# usually are not, so allow turning it off.
option(TREE_ENABLE_CAPI_TEST "Build and run the C API test" ON)

llvm_canonicalize_cmake_booleans(
        MLIR_ENABLE_BINDINGS_PYTHON
        TREE_ENABLE_CAPI_TEST
)

configure_lit_site_cfg(
        ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
        ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
        MAIN_CONFIG
        ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

set(TREE_TEST_DEPENDS
        FileCheck count not
        tree-opt
        tree-translate
        TreePlugin
        )
if(TREE_ENABLE_CAPI_TEST)
  list(APPEND TREE_TEST_DEPENDS tree-capi-test)
endif()
if(MLIR_ENABLE_BINDINGS_PYTHON)
  list(APPEND TREE_TEST_DEPENDS TreePythonModules)
endif()

add_lit_testsuite(check-tree "Running the tree regression tests"
        ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${TREE_TEST_DEPENDS}
        )
set_target_properties(check-tree PROPERTIES FOLDER "Tests")

add_lit_testsuites(TREE ${CMAKE_CURRENT_SOURCE_DIR} DEPENDS ${TREE_TEST_DEPENDS})

if(TREE_ENABLE_CAPI_TEST)
  add_subdirectory(CAPI)
endif()
