#include <libgen.h>
#include <unistd.h>
#include <iomanip>

#include "csvreader.h"
#include "maintest.h"
#include "verify.h"
#include "modulerunner.h"
#include "sklearnparser.h"

namespace Treehierarchy
{
    namespace test
    {
        // Regression set in data/; the full benchmark suite is the separate tree-bench
        // repo (run it with --data-dir=../tree-bench).
        const std::string modelNames[] = {"adult", "satlog"};
        const int32_t NUM_RUNS = 10000;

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

        static double RunSklearnTest(JsonParser &parser, std::string testCsvPath) {
            
            parser.ConstructForest();
            ModuleOp module = parser.buildHIRModule();
            module = parser.lowerToLLVMModule();

            Execute::ModuleRunner runner(module);

            utils::CSVReader reader(testCsvPath);
            std::vector<std::vector<float>> inputData;

            for (size_t i = 0; i < reader.GetRowNum(); i++)
            {
                auto row = reader.GetRowOfType<float>(i);
                row.erase(row.begin());
                inputData.push_back(row);
            }
            
            std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
            for (int32_t trial = 0; trial < NUM_RUNS; trial++)
            {
                for (auto &input : inputData)
                {
                    std::vector<float> result(parser.getForestClassNum(), 0);
                    runner.runInference(input.data(), result.data());
                }
            }
            std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();

            int64_t timeTaken = std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count();
            int64_t numSamples = NUM_RUNS * inputData.size();
            auto timePerSample = (double)timeTaken / (double)numSamples;
            return timePerSample;
        }

        static void verifySKlearnResult(JsonParser &parser, std::string testCsvPath, std::string answerCsvPath)
        {
            parser.ConstructForest();
            ModuleOp module = parser.buildHIRModule();
            // module->dump();
            module = parser.lowerToLLVMModule();

            Execute::ModuleRunner runner(module);

            utils::CSVReader testCaseReader(testCsvPath);
            std::vector<std::vector<float>> inputData;

            for (size_t i = 0; i < testCaseReader.GetRowNum(); i++)
            {
                auto row = testCaseReader.GetRowOfType<float>(i);
                row.erase(row.begin());
                inputData.push_back(row);
            }

            utils::CSVReader answerReader(answerCsvPath);
            auto epsilon = answerReader.GetRowOfType<float>(0)[0];
            auto classNum = parser.getForestClassNum();

            for(size_t i = 0; i < inputData.size(); i++) {
                std::vector<float> input = inputData[i];
                std::vector<float> result(classNum, 0);
                std::vector<float> answer = answerReader.GetRowOfType<float>(i+1);
                runner.runInference(input.data(), result.data());
                for(size_t x = 0; x < classNum; x++) {
                   assert(FPEqual(answer[x], result[x], epsilon));
                }
            }
        }

        void RunSKlearnNonOptimizeTests()
        {
            std::puts("Running Without Optimize...");
            auto [testModelsDir, models] = SelectedModels("sklearn_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";

                BuildOptions option;
                SklearnParser parser(modelJsonPath, option);

                auto time = RunSklearnTest(parser, testCsvPath);
                std::cout << modelName << " time consuming: " << time << "\n";
            }
        }

        void RunSKlearnSwapOptimizeTests()
        {
            std::puts("Running Swap Optimize...");
            auto [testModelsDir, models] = SelectedModels("sklearn_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";

                BuildOptions option;
                option.enable_swap = true;
                SklearnParser parser(modelJsonPath, option);

                auto time = RunSklearnTest(parser, testCsvPath);
                std::cout << modelName << " time consuming: " << time << "\n";
            }
        }

        void RunSKlearnFlintOptimizeTests()
        {
            std::puts("Running Flint Optimize...");
            auto [testModelsDir, models] = SelectedModels("sklearn_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";

                BuildOptions option;
                option.enable_flint = true;
                SklearnParser parser(modelJsonPath, option);

                auto time = RunSklearnTest(parser, testCsvPath);
                std::cout << modelName << " time consuming: " << time << "\n";
            }
        }

        void RunSKlearnOptimizeTests()
        {
            std::puts("Running Optimize...");
            auto [testModelsDir, models] = SelectedModels("sklearn_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";

                BuildOptions option;
                option.enable_swap = true;
                option.enable_flint = true;
                SklearnParser parser(modelJsonPath, option);

                auto time = RunSklearnTest(parser, testCsvPath);
                std::cout << modelName << " time consuming: " << time << "\n";
            }
            std::cout << std::endl;
        }

        void RunSKlearnCorrectnessTests()
        {
            std::puts("SKlearn Correctness Test...");
            auto [testModelsDir, models] = SelectedModels("sklearn_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";
                auto answerCsvPath = testModelsDir + "/" + modelName + ".answer.csv";

                BuildOptions option;
                option.enable_swap = true;
                option.enable_flint = true;
                option.regNum = 32;
                option.enable_threshold_dedupe = true;
                option.enable_inline = true;
                option.enable_reorder = true;
                SklearnParser parser(modelJsonPath, option);

                verifySKlearnResult(parser, testCsvPath, answerCsvPath);
                std::cout << "Testing model: " << modelName << " success\n";
            }
        }

        int VerifySklearn(const VerifyFilter &filter)
        {
            int failures = 0;
            auto [testModelsDir, models] = SelectedModels("sklearn_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto testCsvPath = testModelsDir + "/" + modelName + ".test.csv";
                auto answerCsvPath = testModelsDir + "/" + modelName + ".answer.csv";

                utils::CSVReader testCaseReader(testCsvPath);
                std::vector<std::vector<float>> inputData;
                for (size_t i = 0; i < testCaseReader.GetRowNum(); i++)
                {
                    auto row = testCaseReader.GetRowOfType<float>(i);
                    row.erase(row.begin());
                    inputData.push_back(row);
                }
                utils::CSVReader answerReader(answerCsvPath);
                auto epsilon = answerReader.GetRowOfType<float>(0)[0];

                for (auto &config : GetVerifyConfigs())
                {
                    if (!InCsvList(filter.configs, config.name))
                        continue;
                    auto begin = std::chrono::steady_clock::now();
                    SklearnParser parser(modelJsonPath, config.option);
                    parser.ConstructForest();
                    ModuleOp module = parser.buildHIRModule();
                    module = parser.lowerToLLVMModule();
                    if (parser.loweringFailed())
                    {
                        ReportVerify("sklearn", modelName, config.name, inputData.size(), inputData.size(), 0);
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
                        std::vector<float> result(classNum, 0);
                        std::vector<float> answer = answerReader.GetRowOfType<float>(i + 1);
                        runner.runInference(inputData[i].data(), result.data());
                        predictions.insert(predictions.end(), result.begin(), result.end());
                        bool ok = true;
                        for (size_t x = 0; x < classNum; x++)
                            ok &= std::abs(answer[x] - result[x]) < epsilon;
                        mismatches += !ok;
                    }
                    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
                    ReportVerify("sklearn", modelName, config.name, mismatches, inputData.size(), seconds);
                    DumpPredictions(filter, "sklearn", modelName, config.name, predictions);
                    failures += mismatches != 0;
                }
            }
            return failures;
        }

        void DumpSKlearnLLVMIR()
        {
            std::puts("Dumping SKlearn LLVMIR...");
            auto [testModelsDir, models] = SelectedModels("sklearn_models", modelNames, GetRepoPath());
            for (auto &modelName : models)
            {
                auto modelJsonPath = testModelsDir + "/" + modelName + ".json";
                auto dumpFileName =  GetRepoPath() + "/skll/" + modelName + ".ll";

                std::filesystem::create_directory(GetRepoPath() + "/skll");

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

                SklearnParser parser(modelJsonPath, option);
                parser.ConstructForest();
                ModuleOp module = parser.buildHIRModule();
                module = parser.lowerToLLVMModule();

                /*llvm::outs() << "File output\n";
                std::error_code ec;
                llvm::raw_fd_ostream filestream(dumpFileName, ec);
                filestream << *module;
                filestream.flush();*/
                //exit(0);

                DumpLLVMIRToFile(module, dumpFileName);
            }
        }
    }
}