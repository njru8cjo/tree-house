#include <libgen.h>
#include <unistd.h>
#include <filesystem>

#include "maintest.h"
#include "verify.h"
#include "modulerunner.h"
#include "xgboostparser.h"

using namespace mlir;

namespace Treehierarchy
{
    namespace test
    {    
        // Regression set in data/; the full benchmark suite is the separate tree-bench
        // repo (run it with --data-dir=../tree-bench).
        const std::string modelNames[] = {"abalone", "covtype", "higgs", "lgbm_electricity", "catboost_gas_drift_small"};
        const int32_t NUM_RUNS = 500;

        static std::string GetRepoPath()
        {
            char exePath[PATH_MAX];
            memset(exePath, 0, sizeof(exePath));
            if (readlink("/proc/self/exe", exePath, PATH_MAX) == -1)
                return std::string("");
            char *execDir = dirname(exePath);
            char *buildDir = dirname(execDir);
            char *repoPath = dirname(buildDir);
            return repoPath;
        }

        static void verifyXGBoostResult(JsonParser &parser, std::string testCsvPath, std::string answerCsvPath)
        {
            parser.ConstructForest();

            ModuleOp module = parser.buildHIRModule();
            module = parser.lowerToLLVMModule();

            // module->dump();

            Execute::ModuleRunner runner(module);

            utils::CSVReader testCaseReader(testCsvPath);
            std::vector<std::vector<float>> inputData;

            for (size_t i = 0; i < testCaseReader.GetRowNum(); i++)
            {
                auto row = testCaseReader.GetRowOfType<float>(i);
                inputData.push_back(row);
            }

            utils::CSVReader answerReader(answerCsvPath);
            auto epsilon = answerReader.GetRowOfType<float>(0)[0];
            auto answers = answerReader.GetRowOfType<float>(1);

            int i = 0;
            auto classNum = parser.getForestClassNum();
            std::vector<float> result(classNum, -1);

            for (auto &input : inputData) 
            {
                runner.runInference(input.data(), result.data());
                if(classNum > 1) {
                    auto a = std::distance(result.begin(), std::max_element(result.begin(), result.end()));
                    assert(answers[i] == a);
                } else {
                    assert(FPEqual(answers[i], result[0], epsilon));
                }
                i++;
            }
        }

        static double RunXGBoostTest(JsonParser &parser, std::string testCsvPath)
        {
            parser.ConstructForest();

            ModuleOp module = parser.buildHIRModule();
            module = parser.lowerToLLVMModule();

            // module->dump();

            Execute::ModuleRunner runner(module);

            utils::CSVReader reader(testCsvPath);
            std::vector<std::vector<float>> inputData;

            for (size_t i = 0; i < reader.GetRowNum(); i++)
            {
                auto row = reader.GetRowOfType<float>(i);
                inputData.push_back(row);
            }

            std::vector<float> result(parser.getForestClassNum(), -1);

            std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
            for (int32_t trial = 0; trial < NUM_RUNS; trial++) // 500
            {
                for (auto &input : inputData) // 2000
                {
                    runner.runInference(input.data(), result.data());
                }
            }
            std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();

            int64_t timeTaken = std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count();
            int64_t numSamples = NUM_RUNS * inputData.size();
            auto timePerSample = (double)timeTaken / (double)numSamples;

            return timePerSample;
        }

        void RunXGBoostNonOptimizeTests()
        {
            std::puts("Running Without Optimize...");
            int counter = 0;
            auto [testModelsDir, models] = SelectedModels("xgb_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {if (++counter > 5) break;
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";

                BuildOptions option;
                XGBoostParser parser(modelJsonPath, option);

                std::cout << modelName << " time consuming: " << RunXGBoostTest(parser, testCsvPath) << "\n";
            }
        }

        void RunXGBoostSwapOptimizeTests()
        {
            std::puts("Running Swap Optimize...");
            auto [testModelsDir, models] = SelectedModels("xgb_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto stateCsvPath = testModelsDir + "/" + modelName + ".prob.csv";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";

                BuildOptions option;
                option.enable_swap = true;
                XGBoostParser parser(modelJsonPath, option, stateCsvPath);
                std::cout << modelName << " time consuming: " << RunXGBoostTest(parser, testCsvPath) << "\n";
            }
        }

        void RunXGBoostFlintOptimizeTests()
        {
            std::puts("Running Flint Optimize...");
            auto [testModelsDir, models] = SelectedModels("xgb_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";

                BuildOptions option;
                option.enable_flint = true;
                XGBoostParser parser(modelJsonPath, option);

                std::cout << modelName << " time consuming: " << RunXGBoostTest(parser, testCsvPath) << "\n";
            }
        }

        void RunXGBoostHoistingOptimizeTests()
        {
            std::puts("Running Hoisting Optimize...");
            int counter = 0;
            auto [testModelsDir, models] = SelectedModels("xgb_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {if (++counter > 5) break;
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto stateCsvPath = testModelsDir + "/" + modelName + ".prob.csv";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";

                BuildOptions option;
                option.enable_hoisting = true;
                XGBoostParser parser(modelJsonPath, option, stateCsvPath);

                std::cout << modelName << " time consuming: " << RunXGBoostTest(parser, testCsvPath) << "\n";
            }
        }

        void RunXGBoostOrderingOptimizeTests()
        {
            std::puts("Running Ordering Optimize...");
            int counter = 0;
            auto [testModelsDir, models] = SelectedModels("xgb_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {if (++counter > 5) break;
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto stateCsvPath = testModelsDir + "/" + modelName + ".prob.csv";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";

                BuildOptions option;
                option.enable_threshold_dedupe = true;
                XGBoostParser parser(modelJsonPath, option, stateCsvPath);

                std::cout << modelName << " time consuming: " << RunXGBoostTest(parser, testCsvPath) << "\n";
            }
        }

        void RunXGBoostThreeOptimizeTests()
        {
            std::puts("Running Three Optimize...");
            int counter = 0;
            auto [testModelsDir, models] = SelectedModels("xgb_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {if (++counter > 5) break;
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto stateCsvPath = testModelsDir + "/" + modelName + ".prob.csv";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";

                BuildOptions option;
                option.enable_swap = true;
                option.enable_flint = true;
                option.enable_ra = true;
                XGBoostParser parser(modelJsonPath, option, stateCsvPath);

                std::cout << modelName << " time consuming: " << RunXGBoostTest(parser, testCsvPath) << "\n";
            }
        }

        void RunXGBoostNoHostingOptimizeTests()
        {
            std::puts("Running No Hosting Optimize...");
            int counter = 0;
            auto [testModelsDir, models] = SelectedModels("xgb_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {if (++counter > 5) break;
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto stateCsvPath = testModelsDir + "/" + modelName + ".prob.csv";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";

                BuildOptions option;
                option.enable_swap = true;
                option.enable_flint = true;
                option.enable_ra = true;
                option.enable_threshold_dedupe = true;
                XGBoostParser parser(modelJsonPath, option, stateCsvPath);

                std::cout << modelName << " time consuming: " << RunXGBoostTest(parser, testCsvPath) << "\n";
            }
        }

        void RunXGBoostNoOrderingOptimizeTests()
        {
            std::puts("Running No Ordering Optimize...");
            int counter = 0;
            auto [testModelsDir, models] = SelectedModels("xgb_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {if (++counter > 5) break;
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto stateCsvPath = testModelsDir + "/" + modelName + ".prob.csv";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";

                BuildOptions option;
                option.enable_swap = true;
                option.enable_flint = true;
                option.enable_ra = true;
                option.enable_hoisting = true;
                XGBoostParser parser(modelJsonPath, option, stateCsvPath);

                std::cout << modelName << " time consuming: " << RunXGBoostTest(parser, testCsvPath) << "\n";
            }
        }

        void RunXGBoostOptimizeTests()
        {
            std::puts("Running Optimize...");
            int counter = 0;
            auto [testModelsDir, models] = SelectedModels("xgb_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {if (++counter > 5) break;
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto stateCsvPath = testModelsDir + "/" + modelName + ".prob.csv";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";

                BuildOptions option;
                option.enable_swap = true;
                option.enable_flint = true;
                option.enable_ra = true;
                option.enable_hoisting = true;
                option.enable_threshold_dedupe = true;
                XGBoostParser parser(modelJsonPath, option, stateCsvPath);

                std::cout << modelName << " time consuming: " << RunXGBoostTest(parser, testCsvPath) << "\n";
            }
        }

        void RunXGBoostCorrectnessTests()
        {
            std::puts("XGBoost Correctness Test...");
            auto [testModelsDir, models] = SelectedModels("xgb_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto stateCsvPath = testModelsDir + "/" + modelName + ".prob.csv";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";
                auto answerCsvPath = testModelsDir + "/" + modelName + ".answer.csv";

                BuildOptions option;
                option.enable_swap = true;
                option.enable_flint = true;
                option.regNum = 32;
                option.enable_threshold_dedupe = true;
                option.enable_inline = true;
                option.enable_reorder = true;
                XGBoostParser parser(modelJsonPath, option, stateCsvPath);

                verifyXGBoostResult(parser, testCsvPath, answerCsvPath);
                std::cout << "Testing model: " << modelName << " success\n";
            }
        }

        int VerifyXGBoost(const VerifyFilter &filter)
        {
            int failures = 0;
            auto [testModelsDir, models] = SelectedModels("xgb_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto stateCsvPath = testModelsDir + "/" + modelName + ".prob.csv";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";
                auto answerCsvPath = testModelsDir + "/" + modelName + ".answer.csv";

                utils::CSVReader testCaseReader(testCsvPath);
                std::vector<std::vector<float>> inputData;
                for (size_t i = 0; i < testCaseReader.GetRowNum(); i++)
                    inputData.push_back(testCaseReader.GetRowOfType<float>(i));
                utils::CSVReader answerReader(answerCsvPath);
                auto epsilon = answerReader.GetRowOfType<float>(0)[0];
                auto answers = answerReader.GetRowOfType<float>(1);

                for (auto &config : GetVerifyConfigs())
                {
                    if (!InCsvList(filter.configs, config.name))
                        continue;
                    auto begin = std::chrono::steady_clock::now();
                    XGBoostParser parser(modelJsonPath, config.option, config.needsProfile ? stateCsvPath : "");
                    parser.ConstructForest();
                    ModuleOp module = parser.buildHIRModule();
                    module = parser.lowerToLLVMModule();
                    if (parser.loweringFailed())
                    {
                        ReportVerify("xgboost", modelName, config.name, inputData.size(), inputData.size(), 0);
                        ++failures;
                        continue;
                    }
                    Execute::ModuleRunner runner(module);

                    auto classNum = parser.getForestClassNum();
                    std::vector<float> predictions;
                    predictions.reserve(inputData.size() * classNum);
                    size_t mismatches = 0;
                    for (size_t i = 0; i < inputData.size(); i++)
                    {
                        std::vector<float> result(classNum, -1);
                        runner.runInference(inputData[i].data(), result.data());
                        predictions.insert(predictions.end(), result.begin(), result.end());
                        bool ok;
                        if (classNum > 1)
                            ok = answers[i] == std::distance(result.begin(), std::max_element(result.begin(), result.end()));
                        else
                            ok = std::abs(answers[i] - result[0]) < epsilon;
                        mismatches += !ok;
                    }
                    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
                    ReportVerify("xgboost", modelName, config.name, mismatches, inputData.size(), seconds);
                    DumpPredictions(filter, "xgboost", modelName, config.name, predictions);
                    failures += mismatches != 0;
                }
            }
            return failures;
        }

        void DumpXGBoostLLVMIR()
        {
            std::puts("Dumping XGBoost LLVMIR...");
            auto [testModelsDir, models] = SelectedModels("xgb_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto stateCsvPath = testModelsDir + "/" + modelName + ".prob.csv";
                auto dumpFileName =  GetRepoPath() + "/xgll/" + modelName + ".ll";

                std::filesystem::create_directory(GetRepoPath() + "/xgll");

                BuildOptions option;
                option.enable_swap = true;
                option.enable_flint = true;
                //option.enable_hoisting = true;
                option.regNum = 32;
                //option.enable_threshold_dedupe = true;
                option.enable_inline = true;
                option.enable_reorder = true;
                option.enable_reorder_feature = true;
                //option.enable_reorder_threshold = true;

                XGBoostParser parser(modelJsonPath, option, stateCsvPath);
                parser.ConstructForest();
                ModuleOp module = parser.buildHIRModule();
                module = parser.lowerToLLVMModule();

                /*llvm::outs() << "File output\n";
                std::error_code ec;
                llvm::raw_fd_ostream filestream(dumpFileName, ec);

                filestream << *module;
                filestream.flush();
                exit(0);*/
                // Tree op error
                DumpLLVMIRToFile(module, dumpFileName);
            }
        }
    }
}