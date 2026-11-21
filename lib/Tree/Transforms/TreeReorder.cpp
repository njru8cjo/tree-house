//===- TreeReorder.cpp - Reorder trees by access similarity ---*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "PassDetail.h"
#include "Tree/TreePasses.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <numeric>
#include <optional>
#include <random>

namespace mlir::tree {
#define GEN_PASS_DEF_TREEREORDER
#include "Tree/TreePasses.h.inc"

namespace {

/// Sparse, L2-normalized access profile of one tree. Keys below
/// kFeatureKeyBase are threshold ids, keys from kFeatureKeyBase on are
/// kFeatureKeyBase + feature index (this is also the encoding the customized
/// LKH distance function expects).
using Profile = std::map<uint64_t, double>;
constexpr uint64_t kFeatureKeyBase = 0x40000000;

//===----------------------------------------------------------------------===//
// Profiling
//===----------------------------------------------------------------------===//

class Profiler {
public:
    Profiler(bool useFeature, bool useThreshold, bool isFLIntEnabled)
        : useFeature(useFeature), useThreshold(useThreshold), isFLIntEnabled(isFLIntEnabled) {}

    Profile profile(func::FuncOp tree) {
        Profile profile;
        // Float nodes first, then int nodes, to keep threshold ids stable.
        tree.walk([&](FloatNodeOp node) {
            float threshold = node.getThreshold().convertToFloat();
            if (isFLIntEnabled && threshold < 0)
                threshold = -threshold; // FLInt compares |threshold|.
            add(profile, node, llvm::bit_cast<int32_t>(threshold), node.getFeature().getDefiningOp<FloatFeatureOp>());
        });
        tree.walk([&](IntNodeOp node) {
            add(profile, node, static_cast<int32_t>(node.getThreshold()),
                node.getFeature().getDefiningOp<IntFeatureOp>());
        });
        normalize(profile);
        return profile;
    }

private:
    template <typename NodeOp, typename FeatureOp>
    void add(Profile &profile, NodeOp node, int32_t thresholdKey, FeatureOp feature) {
        const double probability = detail::getVisitProbability(node);
        if (useThreshold) {
            auto [it, inserted] = thresholdIds.try_emplace(thresholdKey, thresholdIds.size());
            profile[it->second] += probability;
        }
        if (useFeature && feature && feature.getFeatureIndexAttr())
            profile[kFeatureKeyBase + detail::getFeatureIndex(feature)] += probability;
    }

    static void normalize(Profile &profile) {
        double squareSum = 0;
        for (auto &[key, value] : profile)
            squareSum += value * value;
        if (const double length = std::sqrt(squareSum))
            for (auto &[key, value] : profile)
                value /= length;
    }

    bool useFeature, useThreshold, isFLIntEnabled;
    /// Threshold bit pattern -> threshold id, shared by all trees.
    DenseMap<int32_t, uint64_t> thresholdIds;
};

//===----------------------------------------------------------------------===//
// Accumulation chains
//===----------------------------------------------------------------------===//

/// Calls to `tree_<N>` whose order can be permuted freely (up to floating
/// point rounding): the trees all feed the same accumulator.
struct Chain {
    SmallVector<func::CallOp> calls;
    SmallVector<int64_t> treeIndices;

    void add(func::CallOp call, int64_t treeIndex) {
        calls.push_back(call);
        treeIndices.push_back(treeIndex);
    }
};

std::optional<int64_t> getCalleeTreeIndex(func::CallOp call) {
    return detail::parseTreeIndex(call.getCallee());
}

/// XGBoost: one `arith.addf` chain per class, rooted at `root`.
Chain collectAddChain(func::CallOp root, DenseSet<int64_t> &visited) {
    Chain chain;
    SetVector<Operation *> slice;
    getForwardSlice(root.getOperation(), &slice);
    for (Operation *op : slice) {
        auto addOp = dyn_cast<arith::AddFOp>(op);
        if (!addOp)
            continue;
        for (Value operand : {addOp.getLhs(), addOp.getRhs()}) {
            auto call = operand.getDefiningOp<func::CallOp>();
            if (!call)
                continue;
            std::optional<int64_t> index = getCalleeTreeIndex(call);
            if (index && visited.insert(*index).second)
                chain.add(call, *index);
        }
    }
    return chain;
}

/// sklearn: every result-less tree call accumulates into the output buffer.
Chain collectVoidCalls(func::FuncOp predict, DenseSet<int64_t> &visited) {
    Chain chain;
    predict.walk([&](func::CallOp call) {
        std::optional<int64_t> index = getCalleeTreeIndex(call);
        if (call.getNumResults() == 0 && index && visited.insert(*index).second)
            chain.add(call, *index);
    });
    return chain;
}

SmallVector<Chain> collectChains(func::FuncOp predict) {
    SmallVector<Chain> chains;
    DenseSet<int64_t> visited;
    predict.walk([&](func::CallOp call) {
        std::optional<int64_t> index = getCalleeTreeIndex(call);
        if (!index || visited.contains(*index))
            return;
        Chain chain = call.getNumResults() == 0 ? collectVoidCalls(predict, visited) : collectAddChain(call, visited);
        if (!chain.calls.empty())
            chains.push_back(std::move(chain));
    });
    return chains;
}

//===----------------------------------------------------------------------===//
// Path solvers. Both return a permutation of [0, profiles.size()).
//===----------------------------------------------------------------------===//

double euclideanDistance(const Profile &lhs, const Profile &rhs) {
    double sum = 0;
    auto l = lhs.begin(), r = rhs.begin();
    while (l != lhs.end() || r != rhs.end()) {
        if (r == rhs.end() || (l != lhs.end() && l->first < r->first)) {
            sum += l->second * l->second;
            ++l;
        } else if (l == lhs.end() || r->first < l->first) {
            sum += r->second * r->second;
            ++r;
        } else {
            const double diff = l->second - r->second;
            sum += diff * diff;
            ++l, ++r;
        }
    }
    return std::sqrt(sum);
}

/// Nearest-neighbour construction followed by 2-opt on the open path.
std::vector<size_t> solveWithHeuristic(ArrayRef<const Profile *> profiles) {
    const size_t n = profiles.size();
    std::vector<double> dist(n * n);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j)
            dist[i * n + j] = dist[j * n + i] = euclideanDistance(*profiles[i], *profiles[j]);
    auto d = [&](size_t a, size_t b) { return dist[a * n + b]; };

    std::vector<size_t> path{0};
    std::vector<bool> used(n, false);
    used[0] = true;
    for (size_t step = 1; step < n; ++step) {
        size_t best = n;
        for (size_t candidate = 0; candidate < n; ++candidate)
            if (!used[candidate] && (best == n || d(path.back(), candidate) < d(path.back(), best)))
                best = candidate;
        used[best] = true;
        path.push_back(best);
    }

    constexpr int kMaxPasses = 100;
    constexpr double kEpsilon = 1e-12;
    for (int pass = 0; pass < kMaxPasses; ++pass) {
        bool improved = false;
        for (size_t i = 0; i + 1 < n; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                // Reverse path[i..j]: only the edges entering i and leaving j change.
                double delta = 0;
                if (i > 0)
                    delta += d(path[i - 1], path[j]) - d(path[i - 1], path[i]);
                if (j + 1 < n)
                    delta += d(path[i], path[j + 1]) - d(path[j], path[j + 1]);
                if (delta < -kEpsilon) {
                    std::reverse(path.begin() + i, path.begin() + j + 1);
                    improved = true;
                }
            }
        }
        if (!improved)
            break;
    }
    return path;
}

std::string shellQuote(StringRef text) {
    std::string quoted = "'";
    for (char c : text) {
        if (c == '\'')
            quoted += "'\\''";
        else
            quoted += c;
    }
    return quoted + "'";
}

/// Runs the customized LKH-2 (Distance_SPECIAL reads distribution.txt) in a
/// private temporary directory. `timeLimit` is in seconds (0: 10 + n / 10).
/// Returns std::nullopt on any failure.
std::optional<std::vector<size_t>> solveWithLKH(StringRef lkhPath, unsigned timeLimit,
                                                ArrayRef<const Profile *> profiles) {
    const size_t n = profiles.size();
    SmallString<128> lkh(lkhPath);
    if (llvm::sys::fs::make_absolute(lkh) || !llvm::sys::fs::can_execute(lkh))
        return std::nullopt;
    SmallString<128> workDir;
    if (llvm::sys::fs::createUniqueDirectory("tree-reorder", workDir))
        return std::nullopt;
    auto path = [&](StringRef name) {
        SmallString<128> file(workDir);
        llvm::sys::path::append(file, name);
        return std::string(file);
    };
    llvm::scope_exit cleanup([&] {
        for (StringRef name : {"reorder.par", "reorder.tsp", "reorder.tour", "distribution.txt"})
            llvm::sys::fs::remove(path(name));
        llvm::sys::fs::remove(workDir);
    });

    {
        std::ofstream par(path("reorder.par"));
        par << "PROBLEM_FILE = reorder.tsp\n"
            << "TOUR_FILE = reorder.tour\n"
            << "MAX_TRIALS = 1000\n"
            << "POPULATION_SIZE = 3\n"
            << "RECOMBINATION = CLARIST\n"
            << "RUNS = 1\n"
            << "TIME_LIMIT = " << (timeLimit ? timeLimit : 10 + n / 10) << '\n';
    }
    {
        // A dummy node at distance 0 to everything turns the TSP tour into a
        // Hamiltonian path.
        std::ofstream tsp(path("reorder.tsp"));
        tsp << "NAME: reorder.tsp\nTYPE: TSP\nDIMENSION: " << n + 1 << '\n'
            << "EDGE_WEIGHT_TYPE: SPECIAL\nNODE_COORD_TYPE: TWOD_COORDS\nNODE_COORD_SECTION\n";
        for (size_t node = 1; node <= n + 1; ++node)
            tsp << node << " 0 0\n";
        tsp << "EOF\n";
    }
    {
        std::ofstream distribution(path("distribution.txt"));
        distribution << n << '\n';
        for (const Profile *profile : profiles) {
            distribution << profile->size();
            for (auto &[key, value] : *profile)
                distribution << ' ' << key << ' ' << value;
            distribution << " -1 -1 \n";
        }
    }

    const std::string command =
        "cd " + shellQuote(workDir) + " && " + shellQuote(lkh) + " reorder.par > /dev/null 2>&1";
    if (std::system(command.c_str()) != 0)
        return std::nullopt;

    std::ifstream tour(path("reorder.tour"));
    std::string token;
    while (tour >> token && token != "TOUR_SECTION") {
    }
    if (!tour)
        return std::nullopt;
    std::vector<size_t> cycle;
    std::vector<bool> seen(n + 1, false);
    for (long node; tour >> node && node != -1;) {
        if (node < 1 || static_cast<size_t>(node) > n + 1 || seen[node - 1])
            return std::nullopt;
        seen[node - 1] = true;
        cycle.push_back(node - 1);
    }
    if (cycle.size() != n + 1)
        return std::nullopt;
    // Start right after the dummy node (index n) and drop it.
    auto dummy = std::find(cycle.begin(), cycle.end(), n);
    std::rotate(cycle.begin(), dummy + 1, cycle.end());
    cycle.pop_back();
    // The path is undirected; keep the historical direction.
    std::reverse(cycle.begin(), cycle.end());
    return cycle;
}

//===----------------------------------------------------------------------===//
// Baseline orderings
//===----------------------------------------------------------------------===//

/// Feature with the largest share of the tree's accesses (lowest index on
/// ties, 0 for a tree without feature accesses).
uint64_t dominantFeature(const Profile &profile) {
    uint64_t feature = 0;
    double best = 0;
    for (auto it = profile.lower_bound(kFeatureKeyBase); it != profile.end(); ++it)
        if (it->second > best) {
            best = it->second;
            feature = it->first - kFeatureKeyBase;
        }
    return feature;
}

/// Sorts by dominant feature; trees with the same one keep their order.
std::vector<size_t> orderByDominantFeature(ArrayRef<const Profile *> profiles) {
    std::vector<size_t> order(profiles.size());
    std::iota(order.begin(), order.end(), 0);
    std::vector<uint64_t> features;
    for (const Profile *profile : profiles)
        features.push_back(dominantFeature(*profile));
    std::stable_sort(order.begin(), order.end(), [&](size_t lhs, size_t rhs) { return features[lhs] < features[rhs]; });
    return order;
}

std::vector<size_t> orderRandomly(size_t n, std::mt19937 &rng) {
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    return order;
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

enum class Strategy { Path, DominantFeature, Random };

std::optional<Strategy> parseStrategy(StringRef name) {
    if (name == "path")
        return Strategy::Path;
    if (name == "dominant-feature")
        return Strategy::DominantFeature;
    if (name == "random")
        return Strategy::Random;
    return std::nullopt;
}

class TreeReorder : public impl::TreeReorderBase<TreeReorder> {
public:
    using impl::TreeReorderBase<TreeReorder>::TreeReorderBase;

    void runOnOperation() final {
        ModuleOp module = getOperation();
        std::optional<Strategy> kind = parseStrategy(strategy);
        if (!kind) {
            module.emitError("tree-reorder: unknown strategy '")
                << strategy << "' (expected path, dominant-feature or random)";
            return signalPassFailure();
        }
        if (*kind == Strategy::Path && !useFeature && !useThreshold)
            return;
        auto predict = module.lookupSymbol<func::FuncOp>(detail::kPredictFuncName);
        if (!predict || predict.isExternal())
            return;

        // Profile every tree function. dominant-feature only needs the
        // feature part, whatever use-feature/use-threshold say.
        const bool dominant = *kind == Strategy::DominantFeature;
        Profiler profiler(dominant || useFeature, !dominant && useThreshold, isFLIntEnabled);
        DenseMap<int64_t, func::FuncOp> trees;
        DenseMap<int64_t, Profile> profiles;
        module.walk([&](func::FuncOp funcOp) {
            if (std::optional<int64_t> index = detail::parseTreeIndex(funcOp.getSymName())) {
                trees[*index] = funcOp;
                profiles[*index] = profiler.profile(funcOp);
            }
        });

        bool warnedFallback = false;
        std::mt19937 rng(seed);
        for (Chain &chain : collectChains(predict)) {
            if (chain.calls.size() < 2 || (*kind == Strategy::Path && chain.calls.size() < 3))
                continue; // Every order of <= 2 trees is the same path.
            SmallVector<const Profile *> chainProfiles;
            for (int64_t index : chain.treeIndices)
                chainProfiles.push_back(&profiles[index]); // Empty profile if the callee is external.

            std::optional<std::vector<size_t>> order;
            switch (*kind) {
            case Strategy::DominantFeature:
                order = orderByDominantFeature(chainProfiles);
                break;
            case Strategy::Random:
                order = orderRandomly(chain.calls.size(), rng);
                break;
            case Strategy::Path:
                order = solveWithLKH(lkhPath, lkhTimeLimit, chainProfiles);
                if (!order) {
                    if (!warnedFallback && !lkhPath.empty() && llvm::sys::fs::exists(lkhPath))
                        module.emitWarning("tree-reorder: LKH at '") << lkhPath << "' failed, using built-in heuristic";
                    warnedFallback = true;
                    order = solveWithHeuristic(chainProfiles);
                }
                break;
            }
            // Position i of the chain now evaluates tree chain[order[i]].
            for (auto [call, position] : llvm::zip_equal(chain.calls, *order))
                call.setCalleeAttr(FlatSymbolRefAttr::get(&getContext(),
                                                          (detail::kTreeFuncPrefix + Twine(chain.treeIndices[position])).str()));
        }

        // Lay out the tree functions in call order.
        func::FuncOp previous;
        predict.walk([&](func::CallOp call) {
            std::optional<int64_t> index = getCalleeTreeIndex(call);
            func::FuncOp current = index ? trees.lookup(*index) : func::FuncOp();
            if (!current)
                return;
            if (previous && current != previous)
                current->moveAfter(previous);
            previous = current;
        });
    }
};

} // namespace
} // namespace mlir::tree
