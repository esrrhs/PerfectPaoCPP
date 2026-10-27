// Adapter that exposes a trained actor as a PIMC root prior: the "learning
// guides search" combination. The actor sees the real game state (full
// imperfect-information features); its softmax over legal candidates becomes
// the PUCT prior at the search root.
#pragma once

#include <mutex>
#include <vector>

#include "pdk/pimc_ai.h"
#include "torch_nn/models.h"

namespace torch_nn {

class ActorPriorProvider : public pdk::RootPriorProvider {
public:
    // `mu` serializes forward passes when the provider is called from
    // parallel evaluation workers (may be null for single-threaded use).
    ActorPriorProvider(const Actor& actor, std::mutex* mu) : actor_(actor), mu_(mu) {}

    void priors(const pdk::Game& g, int seat,
                const std::vector<pdk::CardSet>& candidates,
                std::vector<float>& out) override;

private:
    const Actor& actor_;
    std::mutex* mu_;
};

}  // namespace torch_nn
