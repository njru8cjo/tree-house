#ifndef TREE_TEST_MODELS_H
#define TREE_TEST_MODELS_H

// Which models the frontend's test/benchmark modes run, and where they live.
//
// By default every mode runs the built-in regression set in the repo's data/
// directory. `--data-dir=<dir>` switches to <dir>/xgb_models and
// <dir>/sklearn_models (e.g. the separate tree-bench repo) and runs every
// <name>.json found there; `--models=a,b` narrows either set (or names models
// in data/ that are not in the built-in list).

#include <algorithm>
#include <filesystem>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace Treehierarchy
{
    namespace test
    {
        struct ModelSelection
        {
            std::string dataDir; // "" = repo data/ with the built-in model list.
            std::string models;  // Comma separated model names ("" = all).
        };

        inline ModelSelection &GetModelSelection()
        {
            static ModelSelection selection;
            return selection;
        }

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

        inline std::vector<std::string> SplitCsv(const std::string &list)
        {
            std::vector<std::string> items;
            std::stringstream ss(list);
            for (std::string item; std::getline(ss, item, ',');)
                if (!item.empty())
                    items.push_back(item);
            return items;
        }

        // Returns {models directory, model names} for `subdir` (xgb_models or
        // sklearn_models) under the current selection.
        template <size_t N>
        inline std::pair<std::string, std::vector<std::string>>
        SelectedModels(const std::string &subdir, const std::string (&builtin)[N], const std::string &repoPath)
        {
            const ModelSelection &sel = GetModelSelection();
            std::vector<std::string> names;
            if (sel.dataDir.empty())
            {
                std::string dir = repoPath + "/data/" + subdir;
                if (!sel.models.empty())
                {
                    // Explicit names: run those that exist in data/<subdir>.
                    for (auto &name : SplitCsv(sel.models))
                        if (std::filesystem::exists(dir + "/" + name + ".json"))
                            names.push_back(name);
                }
                else
                    names.assign(builtin, builtin + N);
                return {dir, names};
            }
            std::string dir = sel.dataDir + "/" + subdir;
            std::error_code ec;
            for (auto &entry : std::filesystem::directory_iterator(dir, ec))
                if (entry.path().extension() == ".json" && InCsvList(sel.models, entry.path().stem().string()))
                    names.push_back(entry.path().stem().string());
            std::sort(names.begin(), names.end());
            return {dir, names};
        }
    }
}

#endif
