// PIMC (Perfect Information Monte Carlo) + Max^N MCTS Paodekuai AI.
//
// C++ port of the paodekuai_ai (Java) decision scheme, operating strictly on
// OUR rule engine:
//   1. Candidates always come from the real engine's legal set (must-beat,
//      first-move-3, report-single topping are enforced by the Game).
//   2. Determinization: sample full worlds consistent with the acting
//      player's view (own hand + opponents' card COUNTS + played history).
//   3. Per world, a Max^N UCB MCTS tree with greedy fast rollouts.
//   4. Aggregate root statistics across worlds; pick the candidate with the
//      best average win rate (ties broken by visits).
//
// Strength scales with `worlds` x `iterations` (deterministic given `seed`).
#pragma once

#include <vector>

#include "pdk/cards.h"
#include "pdk/game.h"
#include "pdk/moves.h"

namespace pdk {

class RootPriorProvider;

struct PimcConfig {
    int worlds = 16;          // determinized worlds per decision
    int iterations = 400;     // MCTS iterations per world
    double exploration = 1.4; // UCB1 constant
    int rolloutDepth = 90;    // rollout ply cap (eval by fewest cards left)
    uint64_t seed = 1;        // deterministic sampling
    // Optional learning-guided root prior: ranked candidates at the REAL game
    // state (full features available) before determinization, e.g. from a
    // trained policy network. Non-null switches the root node from UCB1 to
    // PUCT with the normalized prior and expands root children best-first;
    // inner nodes are unaffected (pure search, no features there).
    RootPriorProvider* rootPrior = nullptr;
    float priorWeight = 2.0f;  // PUCT coefficient on the root prior
};

// Provides unnormalized prior scores for the legal candidates at the real
// game state. Implementations live above the engine layer (e.g. a policy
// network adapter in torch_nn) to keep pdk dependency-free.
class RootPriorProvider {
public:
    virtual ~RootPriorProvider() = default;
    virtual void priors(const Game& g, int seat,
                        const std::vector<CardSet>& candidates,
                        std::vector<float>& out) = 0;
};

// Public-inference constraints ("shown out" bounds) for one seat, derived
// from the forced passes the seat has made (see kInfBuckets in moves.h).
// A determinized hand for this seat that violates them is impossible — the
// true hand can never contain what a pass already ruled out.
//
// Precision matters: passing on a triple+two (三带二) table only rules out
// another triple+two above it (trio PLUS two kickers), not a bare trio; a
// plane pass rules out a trio chain that also has enough wing cards. The
// checks below mirror exactly what `beats()` accepts as a counter.
struct PimcConstraints {
    bool noBomb = false;
    int solo = kRanks;       // holds no card of a rank above this
    int pair = kRanks;       // at most one copy of any rank above this
    int trio = kRanks;       // at most two copies of any rank above this
                             // (from BARE trio passes only)
    int trioTwo = kRanks;    // no trio of a rank above this that still has
                             // two kickers outside that rank
    int bombAbove = kRanks;  // no bomb (4 copies) of a rank above this
    struct Chain {
        int need;  // copies required per rank (1 straight / 2 pair / 3 trio)
        int len;   // chain length
        int th;    // no run of `len` ranks each >= need starting above th
    };
    std::vector<Chain> chains;  // bare chains only (straight / pair chain /
                                // bare trio chain)
    struct Plane {
        int len;        // trio count
        int th;         // no trio chain of this length starting above th
        bool pairWings; // plane+pair instead of plane+solo
    };
    std::vector<Plane> planes;
};

// Constraints for `seat` as revealed by its passes so far.
PimcConstraints shownOutConstraints(const Game& g, int seat);

// Whether `hand` cannot be the true hidden hand of a seat with these
// constraints (used to reject determinized worlds in PimcAi).
bool handViolates(const CardSet& hand, const PimcConstraints& c);

// Named strength presets (planning-rollout MCTS, see README):
//   light ~7 ms/decision, standard ~50 ms, heavy ~180 ms (single core).
inline PimcConfig PimcLight()   { return PimcConfig{8, 100, 1.4, 90, 1}; }
inline PimcConfig PimcStandard(){ return PimcConfig{16, 400, 1.4, 90, 1}; }
inline PimcConfig PimcHeavy()   { return PimcConfig{48, 800, 1.4, 90, 1}; }

class PimcAi {
public:
    struct MoveStat {
        CardSet move;
        long long visits = 0;
        double avgWinRate = 0.0;
        int samples = 0;  // worlds in which the move was visited at the root
    };

    explicit PimcAi(const PimcConfig& cfg) : cfg_(cfg), rng_(cfg.seed ? cfg.seed : 0x5deece66dULL) {}

    // Restarts the determinization stream (e.g. one stream per game).
    void reseed(uint64_t seed) { rng_ = Rng(seed ? seed : 0x9e3779b97f4a7c15ULL); }

    // Returns the ranked candidate list (best first). Falls back to the
    // cheap greedy policy when the search budget is exhausted without any
    // visit, or trivially on forced/finishing moves.
    std::vector<MoveStat> decide(const Game& g, int seat);

    CardSet selectMove(const Game& g, int seat);

    const PimcConfig& config() const { return cfg_; }

private:
    PimcConfig cfg_;
    Rng rng_;
};

}  // namespace pdk
