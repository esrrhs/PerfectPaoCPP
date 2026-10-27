// Standalone evaluation: loads a trained actor checkpoint and plays it against
// built-in opponents:
//   pimc (default) — the PIMC + Max^N MCTS AI (DouZero-style external anchor)
//   rule           — the strengthened Oracle-planning rule agent
//
// --guidance W > 0 switches the policy seat from greedy argmax to a learning-
// guided PIMC search (same strength tier, actor softmax as root prior with
// PUCT weight W) — the learning + search combination.
//
// Examples:
//   perfectpao_eval --ckpt ckpt --decks 100 --opponent pimc --worlds 16 --iters 400
//   perfectpao_eval --ckpt ckpt --decks 300 --opponent rule
//   perfectpao_eval --ckpt ckpt --decks 100 --guidance 2.0 --worlds 8 --iters 100
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>

#include "algo/eval_common.h"
#include "algo/eval_pimc.h"
#include "algo/eval_rule.h"
#include "pdk/game.h"
#include "torch_nn/models.h"
#include "torch_nn/policy_eval.h"

namespace {

const char* argValue(int argc, char** argv, const char* key, const char* def) {
    std::string k = key;
    for (int i = 1; i + 1 < argc; ++i)
        if (k == argv[i]) return argv[i + 1];
    return def;
}

bool hasFlag(int argc, char** argv, const char* key) {
    for (int i = 1; i < argc; ++i)
        if (key == std::string(argv[i])) return true;
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    std::string ckpt = argValue(argc, argv, "--ckpt", "ckpt_long");
    std::string opponent = argValue(argc, argv, "--opponent", "pimc");  // pimc | rule
    int decks = std::atoi(argValue(argc, argv, "--decks", "300"));
    int hidden = std::atoi(argValue(argc, argv, "--hidden", "256"));
    int lstmHidden = std::atoi(argValue(argc, argv, "--lstm-hidden", "128"));
    uint64_t seed = std::atoll(argValue(argc, argv, "--seed", "2026"));
    int worlds = std::atoi(argValue(argc, argv, "--worlds", "16"));
    int iters = std::atoi(argValue(argc, argv, "--iters", "400"));
    int threads = std::atoi(argValue(argc, argv, "--threads", "6"));
    float guidance = float(std::atof(argValue(argc, argv, "--guidance", "0")));
    bool policyPimc = hasFlag(argc, argv, "--policy-pimc");
    int policyWorlds = std::atoi(argValue(argc, argv, "--policy-worlds", "0"));
    int policyIters = std::atoi(argValue(argc, argv, "--policy-iters", "0"));

    std::string actPath = ckpt + "/actor.pt";
    if (!std::filesystem::exists(actPath)) {
        std::fprintf(stderr, "checkpoint not found: %s\n", actPath.c_str());
        return 1;
    }

    torch_nn::ModelConfig cfg;
    cfg.hidden = hidden;
    cfg.lstmHidden = lstmHidden;
    torch_nn::Actor actor(cfg);
    actor->load(actPath);
    actor->eval();

    if (opponent == "rule") {
        algo::RuleEvalConfig ecfg;
        ecfg.decks = decks;
        ecfg.seed = seed;
        auto res = algo::evaluateAgainstRule(actor, ecfg);
        if (!res.ok) {
            std::fprintf(stderr, "eval failed: %s\n", res.error.c_str());
            return 1;
        }
        std::printf("vs PlanAgent | decks %d games %d | WP %.4f ADP %+.4f (random-chance WP = 0.333)\n",
                    res.decks, res.games, res.wp, res.adp);
        return 0;
    }

    algo::PimcEvalConfig pcfg;
    pcfg.decks = decks;
    pcfg.seed = seed;
    pcfg.pimc.worlds = worlds;
    pcfg.pimc.iterations = iters;
    pcfg.threads = threads;
    std::mutex actorMu;
    torch_nn::ActorPriorProvider provider(actor, &actorMu);
    if (guidance > 0) {
        pcfg.policyPrior = &provider;
        pcfg.priorWeight = guidance;
    }
    if (policyPimc) pcfg.policyPlainSearch = true;
    if (policyWorlds > 0) {
        pcfg.policyTier.worlds = policyWorlds;
        pcfg.policyTier.iterations = policyIters;
    }
    auto res = algo::evaluateAgainstPimc(actor, pcfg);
    if (!res.ok) {
        std::fprintf(stderr, "eval failed: %s\n", res.error.c_str());
        return 1;
    }
    const char* mode = guidance > 0 ? " +policy-prior"
                                    : (policyPimc ? " +policy-search" : "");
    std::printf("vs PIMC(%dx%d%s) | decks %d games %d | WP %.4f ADP %+.4f (random-chance WP = 0.333)\n",
                worlds, iters, mode, res.decks, res.games, res.wp, res.adp);
    return 0;
}
