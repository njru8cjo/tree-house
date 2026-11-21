#ifndef TREE_TEST_VERIFY_H
#define TREE_TEST_VERIFY_H

// Shared helpers for the `--verify` mode of the frontend driver.
//
// Unlike the legacy `--correctness` mode (which relies on `assert` and is
// therefore a no-op in NDEBUG builds), `--verify` counts mismatches against the
// reference answers explicitly, and can dump the raw prediction vectors so two
// builds (e.g. before/after a refactor) can be compared bit-for-bit.

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "jsonparser.h"

namespace Treehierarchy
{
    namespace test
    {
        struct VerifyFilter
        {
            std::string outDir;  // Where to dump raw predictions ("" = don't dump).
            std::string models;  // Comma separated list of model names ("" = all).
            std::string configs; // Comma separated list of config names ("" = all).
            std::string dataDir; // Root with xgb_models/ and sklearn_models/ ("" = repo data/).
        };

        // The models to verify and the directory holding them. With the default
        // data directory this is the built-in model list; with --data-dir it is
        // every <name>.json in <dataDir>/<subdir> (e.g. models from tree-bench).
        template <size_t N>
        inline std::pair<std::string, std::vector<std::string>>
        VerifyModels(const VerifyFilter &filter, const std::string &subdir, const std::string (&builtin)[N],
                     const std::string &repoPath)
        {
            std::vector<std::string> names;
            if (filter.dataDir.empty())
            {
                names.assign(builtin, builtin + N);
                return {repoPath + "/data/" + subdir, names};
            }
            std::string dir = filter.dataDir + "/" + subdir;
            std::error_code ec;
            for (auto &entry : std::filesystem::directory_iterator(dir, ec))
                if (entry.path().extension() == ".json")
                    names.push_back(entry.path().stem().string());
            std::sort(names.begin(), names.end());
            return {dir, names};
        }

        struct VerifyConfig
        {
            std::string name;
            BuildOptions option;
            bool needsProfile; // Configs that use probabilities need the .prob.csv (XGBoost).
        };

        inline bool InCsvList(const std::string &list, const std::string &name)
        {
            if (list.empty())
                return true;
            std::stringstream ss(list);
            for (std::string item; std::getline(ss, item, ',');)
                if (item == name)
                    return true;
            return false;
        }

        inline std::vector<VerifyConfig> GetVerifyConfigs()
        {
            std::vector<VerifyConfig> configs;
            auto add = [&](std::string name, auto setup) {
                BuildOptions option;
                setup(option);
                configs.push_back({std::move(name), option, true});
            };
            add("none", [](BuildOptions &) {});
            add("swap", [](BuildOptions &o) { o.enable_swap = true; });
            add("flint", [](BuildOptions &o) { o.enable_flint = true; });
            add("swap-flint", [](BuildOptions &o) { o.enable_swap = o.enable_flint = true; });
            add("inline", [](BuildOptions &o) { o.enable_inline = true; o.regNum = 0; });
            add("inline-ra", [](BuildOptions &o) { o.enable_inline = true; o.regNum = 32; });
            add("inline-ra-flint", [](BuildOptions &o) { o.enable_inline = o.enable_flint = true; o.regNum = 32; });
            add("dedupe", [](BuildOptions &o) { o.enable_threshold_dedupe = true; });
            add("flint-dedupe", [](BuildOptions &o) { o.enable_flint = o.enable_threshold_dedupe = true; });
            add("full", [](BuildOptions &o) {
                o.enable_swap = o.enable_flint = o.enable_inline = o.enable_threshold_dedupe = true;
                o.regNum = 32;
            });
            // Reordering changes the floating point summation order, so these are
            // only checked against the reference answers (with epsilon), not bit-exact.
            add("reorder-feature", [](BuildOptions &o) {
                o.enable_swap = o.enable_flint = o.enable_inline = o.enable_threshold_dedupe = true;
                o.regNum = 32;
                o.enable_reorder = o.enable_reorder_feature = true;
            });
            add("reorder-threshold", [](BuildOptions &o) {
                o.enable_swap = o.enable_flint = o.enable_inline = o.enable_threshold_dedupe = true;
                o.regNum = 32;
                o.enable_reorder = o.enable_reorder_threshold = true;
            });
            configs.front().needsProfile = false;
            return configs;
        }

        inline void DumpPredictions(const VerifyFilter &filter, const std::string &suite,
                                    const std::string &model, const std::string &config,
                                    const std::vector<float> &predictions)
        {
            if (filter.outDir.empty())
                return;
            std::ofstream out(filter.outDir + "/" + suite + "-" + model + "-" + config + ".bin", std::ios::binary);
            out.write(reinterpret_cast<const char *>(predictions.data()), predictions.size() * sizeof(float));
        }

        inline void ReportVerify(const std::string &suite, const std::string &model, const std::string &config,
                                 size_t mismatches, size_t total, double seconds)
        {
            std::printf("%-8s %-20s %-18s %s  %zu/%zu mismatches  (%.1fs)\n", suite.c_str(), model.c_str(),
                        config.c_str(), mismatches ? "FAIL" : "PASS", mismatches, total, seconds);
            std::fflush(stdout);
        }
    }
}

#endif
