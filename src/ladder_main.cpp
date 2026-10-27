// Anchor calibration: measures the internal ladder matchup between the two
// strongest built-in agents — the PIMC + Max^N MCTS AI vs the Oracle-planning
// PlanAgent. Each deck is played 3 times with the PIMC seat rotating, so the
// result is seat-symmetric. Re-run this after any search change: the README
// ladder numbers are only comparable within one engine build.
//
// Example:
//   perfectpao_ladder --worlds 16 --iters 400 --decks 100 --threads 6
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

#include "pdk/game.h"
#include "pdk/pimc_ai.h"
#include "pdk/rule_agent.h"

namespace {

const char* argValue(int argc, char** argv, const char* key, const char* def) {
    std::string k = key;
    for (int i = 1; i + 1 < argc; ++i)
        if (k == argv[i]) return argv[i + 1];
    return def;
}

// One game: `pimcSeat` runs PIMC, the other two seats run PlanAgent.
int playGame(const pdk::PimcConfig& cfg, int pimcSeat, const pdk::Game& proto,
             uint64_t seed) {
    pdk::Game g = proto;
    pdk::PimcAi ai(cfg);
    ai.reseed(seed);
    int guard = 0;
    while (!g.over && guard < 10000) {
        ++guard;
        std::vector<pdk::CardSet> legal = g.legal();
        if (legal.empty()) break;
        if (g.turn == pimcSeat) {
            g.step(ai.selectMove(g, g.turn));
        } else {
            g.step(pdk::PlanAgent::selectMove(g, g.turn, legal));
        }
    }
    return g.winner == pimcSeat ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    int worlds = std::atoi(argValue(argc, argv, "--worlds", "16"));
    int iters = std::atoi(argValue(argc, argv, "--iters", "400"));
    int decks = std::atoi(argValue(argc, argv, "--decks", "100"));
    int threads = std::atoi(argValue(argc, argv, "--threads", "6"));
    uint64_t seed = std::atoll(argValue(argc, argv, "--seed", "77"));

    pdk::PimcConfig cfg;
    cfg.worlds = worlds;
    cfg.iterations = iters;

    pdk::Rng rng(seed);
    std::vector<pdk::Game> protos;
    for (int d = 0; d < decks; ++d) {
        pdk::Game g;
        g.deal(rng);
        protos.push_back(g);
    }

    const int totalGames = decks * 3;
    std::atomic<int> nextGame{0};
    std::atomic<int> wins{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < std::max(1, threads); ++t) {
        workers.emplace_back([&] {
            pdk::clearOracleCache();
            for (;;) {
                int gi = nextGame.fetch_add(1);
                if (gi >= totalGames) break;
                int deckIdx = gi / 3;
                int pimcSeat = gi % 3;
                uint64_t gameSeed = seed + uint64_t(gi) * 7919ULL + 13ULL;
                if (playGame(cfg, pimcSeat, protos[static_cast<size_t>(deckIdx)],
                             gameSeed)) {
                    wins.fetch_add(1);
                }
            }
            pdk::clearOracleCache();
        });
    }
    for (auto& w : workers) w.join();

    std::printf("PIMC(%dx%d) vs two PlanAgent | decks %d games %d | PIMC WP %.4f (random-chance 0.333)\n",
                worlds, iters, decks, totalGames,
                double(wins.load()) / totalGames);
    return 0;
}
