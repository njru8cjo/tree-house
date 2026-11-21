
#include <string>
#include "test/maintest.h"
#include "test/verify.h"

using namespace Treehierarchy;

bool RunXGBoostBenchmarksIfNeeded(int argc, char *argv[]) {
    for (int32_t i = 0; i < argc; i++)
        if (std::string(argv[i]).find(std::string("--xgboostBench")) != std::string::npos) {
            test::RunXGBoostNonOptimizeTests();
            test::RunXGBoostHoistingOptimizeTests();
            test::RunXGBoostOrderingOptimizeTests();
            test::RunXGBoostNoHostingOptimizeTests();
            test::RunXGBoostNoOrderingOptimizeTests();
            test::RunXGBoostThreeOptimizeTests();
            test::RunXGBoostOptimizeTests();

            test::RunXGBoostNonOptimizeTests();
            test::RunXGBoostHoistingOptimizeTests();
            test::RunXGBoostOrderingOptimizeTests();
            test::RunXGBoostNoHostingOptimizeTests();
            test::RunXGBoostNoOrderingOptimizeTests();
            test::RunXGBoostThreeOptimizeTests();
            test::RunXGBoostOptimizeTests();
            //test::RunXGBoostHoistingOptimizeTests();
            //test::RunXGBoostSwapOptimizeTests();
            //test::RunXGBoostFlintOptimizeTests();
            //test::RunXGBoostOptimizeTests();
            return true;
        }
    return false;
}

bool RunSklearnBenchmarksIfNeeded(int argc, char *argv[]) {
    for (int32_t i = 0; i < argc; i++)
        if (std::string(argv[i]).find(std::string("--sklearnBench")) != std::string::npos) {
            test::RunSKlearnNonOptimizeTests();
            test::RunSKlearnSwapOptimizeTests();
            test::RunSKlearnFlintOptimizeTests();
            test::RunSKlearnOptimizeTests();
            return true;
        }
    return false;
}

bool RunCorrectnessTestIfNeeded(int argc, char *argv[]) {
    for (int32_t i = 0; i < argc; i++)
        if (std::string(argv[i]).find(std::string("--correctness")) != std::string::npos) {
            test::RunXGBoostCorrectnessTests();
            test::RunSKlearnCorrectnessTests();
            return true;
        }
    return false;
}

bool DumpLLVMIRIfNeeded(int argc, char *argv[]) {
    for (int32_t i = 0; i < argc; i++)
        if (std::string(argv[i]).find(std::string("--dump")) != std::string::npos) {
            test::DumpXGBoostLLVMIR();
            test::DumpSKlearnLLVMIR();
            return true;
        }
    return false;
}

// --verify[=xgboost|sklearn] [--configs=x,y] [--out=dir]  (plus the model selection flags)
// Returns the number of failing (model, config) pairs, so it can gate CI.
bool RunVerifyIfNeeded(int argc, char *argv[], int &failures) {
    std::string suite;
    bool requested = false;
    test::VerifyFilter filter;
    for (int32_t i = 1; i < argc; i++) {
        std::string arg(argv[i]);
        auto value = [&](const std::string &prefix) { return arg.substr(prefix.size()); };
        if (arg == "--verify")
            requested = true;
        else if (arg.rfind("--verify=", 0) == 0)
            requested = true, suite = value("--verify=");
        else if (arg.rfind("--configs=", 0) == 0)
            filter.configs = value("--configs=");
        else if (arg.rfind("--out=", 0) == 0)
            filter.outDir = value("--out=");
    }
    if (!requested)
        return false;
    failures = 0;
    if (suite.empty() || suite == "xgboost")
        failures += test::VerifyXGBoost(filter);
    if (suite.empty() || suite == "sklearn")
        failures += test::VerifySklearn(filter);
    std::printf("verify: %d failing (model, config) pair(s)\n", failures);
    return true;
}

// Options shared by every mode below:
//   --data-dir=<dir> [--models=a,b]  which models to run (see test/models.h);
//                                    default: the regression set in data/.
//   --reorder-strategy=path|dominant-feature|random [--reorder-seed=N]
//                                    tree-reorder ordering wherever reordering
//                                    is enabled (default: path).
void ParseGlobalOptions(int argc, char *argv[]) {
    auto &sel = test::GetModelSelection();
    for (int32_t i = 1; i < argc; i++) {
        std::string arg(argv[i]);
        auto value = [&](const std::string &prefix) { return arg.substr(prefix.size()); };
        if (arg.rfind("--data-dir=", 0) == 0)
            sel.dataDir = value("--data-dir=");
        else if (arg.rfind("--models=", 0) == 0)
            sel.models = value("--models=");
        else if (arg.rfind("--reorder-strategy=", 0) == 0)
            BuildOptions::default_reorder_strategy = value("--reorder-strategy=");
        else if (arg.rfind("--reorder-seed=", 0) == 0)
            BuildOptions::default_reorder_seed = std::stoul(value("--reorder-seed="));
    }
}

int main(int argc, char *argv[])
{
    ParseGlobalOptions(argc, argv);
    if (int failures; RunVerifyIfNeeded(argc, argv, failures))
        return failures ? 1 : 0;
    if (RunCorrectnessTestIfNeeded(argc, argv))
        return 0;
    else if (RunXGBoostBenchmarksIfNeeded(argc, argv))
        return 0;
    else if (RunSklearnBenchmarksIfNeeded(argc, argv))
        return 0;
    else if (DumpLLVMIRIfNeeded(argc, argv))
        return 0;

    return -1;
}

