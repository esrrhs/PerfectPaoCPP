#include "pdk/pimc_ai.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "pdk/oracle.h"
#include "pdk/rule_agent.h"

namespace pdk {

namespace {

// ---------------------------------------------------------------------------
// Fully observable simulation state used inside one determinized world.
// ---------------------------------------------------------------------------
struct SimState {
    std::array<CardSet, 3> hand;
    CardSet table;    // move to beat; empty = free lead
    int lastPlayer = 0;
    int turn = 0;
    int passes = 0;   // consecutive passes since the last non-pass move
};

// Same legality semantics as Game::legal() minus the first-move-3 rule
// (the search never sits at the very first decision of a game): free lead has
// no pass; must-beat when following; report-single solo topping on lead.
std::vector<CardSet> simLegal(const SimState& s) {
    if (s.table.empty()) {
        std::vector<CardSet> ms = genAllMoves(s.hand[s.turn]);
        int nxt = (s.turn + 1) % 3;
        if (s.hand[nxt].total() == 1) {
            int largest = -1;
            for (int r = 0; r < kRanks; ++r)
                if (s.hand[s.turn].c[r] >= 1) largest = r;
            size_t w = 0;
            for (auto& m : ms) {
                MoveInfo info = detectMove(m);
                if (info.type != MT_SINGLE || info.rank == largest)
                    ms[w++] = std::move(m);
            }
            ms.resize(w);
        }
        return ms;
    }
    return legalMoves(s.hand[s.turn], s.table);
}

void simApply(SimState& s, const CardSet& m) {
    if (!m.empty()) {
        s.hand[s.turn].sub(m);
        s.table = m;
        s.lastPlayer = s.turn;
        s.passes = 0;
    } else {
        if (++s.passes >= 2) {
            s.table.clear();  // everyone passed: the last player leads again
            s.passes = 0;
        }
    }
    s.turn = (s.turn + 1) % 3;
}

int simWinner(const SimState& s) {
    for (int p = 0; p < 3; ++p)
        if (s.hand[p].empty()) return p;
    return -1;
}

// Terminal utilities in [0, 1]: winner 0.6 + share of the loot, losers scaled
// by how few cards they are holding.
std::array<double, 3> simUtilities(const SimState& s, int winner, Rng& rng) {
    std::array<double, 3> u{};
    double loot = 0.0;
    for (int p = 0; p < 3; ++p)
        if (p != winner) loot += double(s.hand[p].total()) / kHandSize;
    for (int p = 0; p < 3; ++p)
        u[p] = (p == winner) ? (0.6 + 0.4 * loot / 2.0)
                             : (0.4 * (1.0 - double(s.hand[p].total()) / kHandSize));
    (void)rng;
    return u;
}

// Depth-capped evaluation when a rollout drags on: fewest cards wins, ties by
// a second criterion, still deterministic.
std::array<double, 3> simEvalCapped(const SimState& s) {
    int best = 0;
    for (int p = 1; p < 3; ++p)
        if (s.hand[p].total() < s.hand[best].total()) best = p;
    std::array<double, 3> u{};
    for (int p = 0; p < 3; ++p)
        u[p] = (p == best) ? 0.7 : 0.15;
    return u;
}

// Rollout policy: a lightweight Oracle-planning chooser (min-steps on the
// resulting hand with cheap tactical guards). Memoized oracle makes this
// affordable and much stronger than pure greedy rollouts.
CardSet rolloutChoose(const SimState& s, const std::vector<CardSet>& legal) {
    if (legal.size() == 1) return legal.front();
    int seat = s.turn;
    int handTotal = s.hand[static_cast<size_t>(seat)].total();
    for (const CardSet& m : legal) {
        if (!m.empty() && m.total() == handTotal) return m;
    }
    bool leading = s.table.empty();
    CardSet best = legal.front();
    double bestScore = -1e18;
    for (const CardSet& m : legal) {
        if (m.empty()) continue;
        MoveInfo info = detectMove(m);
        CardSet after = s.hand[static_cast<size_t>(seat)];
        after.sub(m);
        double score = -double(minSteps(after)) * 10.0 - double(info.rank);
        if (leading) {
            score += 0.5 * double(m.total());
            if (info.type == MT_BOMB) score -= 6.0;
        } else {
            for (int rr = 0; rr < kRanks; ++rr) {
                if (s.hand[static_cast<size_t>(seat)].c[rr] == 4 &&
                    m.c[rr] > 0 && m.c[rr] < 4)
                    score -= 8.0;  // never break a bomb for a kicker
            }
            if (info.type == MT_BOMB) {
                int rivalHand = s.hand[static_cast<size_t>(s.lastPlayer)].total();
                if (rivalHand > 2 && minSteps(after) > 1) score -= 15.0;
            }
        }
        if (score > bestScore) {
            bestScore = score;
            best = m;
        }
    }
    return best;
}

// Planning rollout over sim legality.
std::array<double, 3> fastRollout(SimState s, int depthCap) {
    int winner = simWinner(s);
    int guard = 0;
    while (winner < 0 && guard < depthCap) {
        std::vector<CardSet> legal = simLegal(s);
        if (legal.empty()) break;  // defensive; engine guarantees a pass
        CardSet m = rolloutChoose(s, legal);
        simApply(s, m);
        winner = simWinner(s);
        ++guard;
    }
    Rng dummy(1);
    if (winner >= 0) return simUtilities(s, winner, dummy);
    return simEvalCapped(s);
}

// ---------------------------------------------------------------------------
// Max^N UCB MCTS over one determinized world.
// ---------------------------------------------------------------------------
struct Node {
    SimState st;
    std::vector<CardSet> moves;
    std::vector<int> child;      // arena index or -1
    int untried = 0;             // next move index to expand
    std::array<double, 3> util{};
    int visits = 0;
    int winner = -1;             // >= 0 when terminal
};

class Arena {
public:
    int newNode(SimState st) {
        nodes_.emplace_back();
        Node& n = nodes_.back();
        n.st = std::move(st);
        n.winner = simWinner(n.st);
        if (n.winner < 0) {
            n.moves = simLegal(n.st);
            n.child.assign(n.moves.size(), -1);
            n.untried = 0;
        }
        return static_cast<int>(nodes_.size()) - 1;
    }
    Node& operator[](int i) { return nodes_[static_cast<size_t>(i)]; }

private:
    std::vector<Node> nodes_;
};

void runMcts(Arena& arena, int rootIdx, const PimcConfig& cfg, Rng& rng,
             const std::vector<float>* rootPrior) {
    // With a root prior, expand root children best-first so early iterations
    // spend their budget on the policy's favorites, and keep a prior vector
    // aligned with the reordered moves for PUCT selection below.
    std::vector<float> sortedPrior;
    if (rootPrior != nullptr && !rootPrior->empty()) {
        Node& r = arena[rootIdx];
        std::vector<int> order(r.moves.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return (*rootPrior)[static_cast<size_t>(a)] >
                   (*rootPrior)[static_cast<size_t>(b)];
        });
        std::vector<CardSet> mv(r.moves.size());
        std::vector<int> ch(r.moves.size(), -1);
        sortedPrior.resize(r.moves.size());
        for (size_t i = 0; i < order.size(); ++i) {
            size_t src = static_cast<size_t>(order[i]);
            mv[i] = std::move(r.moves[src]);
            ch[i] = r.child[src];
            sortedPrior[i] = (*rootPrior)[src];
        }
        r.moves = std::move(mv);
        r.child = std::move(ch);
    }

    std::vector<int> path;
    for (int it = 0; it < cfg.iterations; ++it) {
        path.clear();
        int cur = rootIdx;
        // Selection: descend while fully expanded and non-terminal.
        while (true) {
            Node& node = arena[cur];
            path.push_back(cur);
            if (node.winner >= 0 || node.moves.empty()) break;
            bool atRoot = (cur == rootIdx);
            const std::vector<float>* prior =
                (atRoot && rootPrior != nullptr && !sortedPrior.empty())
                    ? &sortedPrior : nullptr;
            if (node.untried < static_cast<int>(node.moves.size())) {
                // Expansion: one new child per iteration. Copy what we need
                // first: Arena::newNode may reallocate and invalidate the
                // `node` reference above.
                int idx = node.untried;
                SimState ns = node.st;
                node.untried = idx + 1;
                simApply(ns, node.moves[static_cast<size_t>(idx)]);
                int childIdx = arena.newNode(std::move(ns));
                arena[cur].child[static_cast<size_t>(idx)] = childIdx;
                path.push_back(childIdx);
                cur = childIdx;
                break;
            }
            // UCB1 over children for the player to move at this node; the
            // root uses PUCT with the policy prior when one is provided.
            int player = node.st.turn;
            int bestChild = -1;
            double bestValue = -1e18;
            double logN = std::log(double(node.visits + 1));
            for (size_t c = 0; c < node.moves.size(); ++c) {
                int ci = node.child[c];
                if (ci < 0) continue;
                Node& ch = arena[ci];
                double mean = ch.visits > 0 ? ch.util[static_cast<size_t>(player)] / ch.visits : 0.0;
                double v;
                if (prior != nullptr) {
                    v = mean + cfg.priorWeight *
                                  double((*prior)[c]) *
                                  std::sqrt(double(node.visits + 1)) /
                                  double(ch.visits + 1);
                } else {
                    double explore = ch.visits > 0
                                         ? cfg.exploration * std::sqrt(logN / ch.visits)
                                         : 1e6;
                    v = mean + explore;
                }
                if (v > bestValue) {
                    bestValue = v;
                    bestChild = ci;
                }
            }
            if (bestChild < 0) break;
            cur = bestChild;
        }

        // Simulation from the reached node.
        std::array<double, 3> u;
        Node& leaf = arena[cur];
        if (leaf.winner >= 0) {
            u = simUtilities(leaf.st, leaf.winner, rng);
        } else {
            u = fastRollout(leaf.st, cfg.rolloutDepth);
        }

        // Backpropagation along the path.
        for (int ni : path) {
            Node& n = arena[ni];
            for (int p = 0; p < 3; ++p) n.util[static_cast<size_t>(p)] += u[static_cast<size_t>(p)];
            n.visits += 1;
        }
    }
}

CardSet fullDeckSet() {
    CardSet d;
    for (int r = 0; r <= 10; ++r) d.add(r, 4);
    d.add(11, 3);
    d.add(12, 1);
    return d;
}

}  // namespace

PimcConstraints shownOutConstraints(const Game& g, int seat) {
    PimcConstraints c;
    c.noBomb = g.shownNoBomb[static_cast<size_t>(seat)];
    auto th = [&](int b) {
        return g.shownBeat[static_cast<size_t>(seat)][static_cast<size_t>(b)];
    };
    if (th(0) < kRanks) c.solo = th(0);
    if (th(1) < kRanks) c.pair = th(1);
    if (th(2) < kRanks) c.trio = th(2);    // bare trio passes only
    if (th(3) < kRanks) c.trioTwo = th(3); // triple+two needs kickers too
    if (th(kInfBuckets - 1) < kRanks) c.bombAbove = th(kInfBuckets - 1);
    for (int b = 4; b <= 11; ++b)   // straight, len 5..12
        if (th(b) < kRanks) c.chains.push_back({1, 5 + (b - 4), th(b)});
    for (int b = 12; b <= 18; ++b)  // pair chain, len 2..8
        if (th(b) < kRanks) c.chains.push_back({2, 2 + (b - 12), th(b)});
    for (int b = 19; b <= 22; ++b)  // bare trio chain, len 2..5
        if (th(b) < kRanks) c.chains.push_back({3, 2 + (b - 19), th(b)});
    for (int b = 23; b <= 25; ++b)  // plane + solo wings, len 2..4
        if (th(b) < kRanks) c.planes.push_back({2 + (b - 23), th(b), false});
    for (int b = 26; b <= 27; ++b)  // plane + pair wings, len 2..3
        if (th(b) < kRanks) c.planes.push_back({2 + (b - 26), th(b), true});
    return c;
}

bool handViolates(const CardSet& hand, const PimcConstraints& c) {
    int total = hand.total();
    for (int r = 0; r < kRanks; ++r) {
        if (c.noBomb && hand.c[r] >= 4) return true;
        if (r > c.bombAbove && hand.c[r] >= 4) return true;
        if (r > c.solo && hand.c[r] >= 1) return true;
        if (r > c.pair && hand.c[r] >= 2) return true;
        if (r > c.trio && hand.c[r] >= 3) return true;
    }
    // triple+two above the bound: a trio with two kickers outside its rank
    if (c.trioTwo < kRanks) {
        for (int q = c.trioTwo + 1; q < kRanks; ++q)
            if (hand.c[q] >= 3 && total - hand.c[q] >= 2) return true;
    }
    for (const auto& ch : c.chains) {
        for (int start = ch.th + 1; start + ch.len - 1 < kChainRanks; ++start) {
            bool ok = true;
            for (int k = 0; k < ch.len; ++k)
                if (hand.c[start + k] < ch.need) { ok = false; break; }
            if (ok) return true;
        }
    }
    // planes: trio chain plus enough wing cards (wings are unconstrained
    // ranks; the minimal trio usage leaves total - 3*len cards for them)
    for (const auto& pl : c.planes) {
        if (pl.pairWings) {
            if (total < 5 * pl.len) continue;  // too few cards for pair wings
        } else {
            if (total < 4 * pl.len) continue;  // too few cards for solo wings
        }
        for (int start = pl.th + 1; start + pl.len - 1 < kChainRanks; ++start) {
            bool ok = true;
            for (int k = 0; k < pl.len; ++k)
                if (hand.c[start + k] < 3) { ok = false; break; }
            if (!ok) continue;
            if (!pl.pairWings) return true;  // solo wings: spare cards suffice
            // pair wings: pairs available outside the trio run
            int pairCap = 0;
            for (int r = 0; r < kRanks; ++r) {
                int spare = hand.c[r] - ((r >= start && r < start + pl.len) ? 3 : 0);
                pairCap += spare / 2;
            }
            if (pairCap >= pl.len) return true;
        }
    }
    return false;
}

std::vector<PimcAi::MoveStat> PimcAi::decide(const Game& g, int seat) {
    std::vector<MoveStat> out;
    std::vector<CardSet> candidates = g.legal();
    if (candidates.empty()) return out;
    if (candidates.size() == 1) {
        out.push_back({candidates.front(), 1, 1.0, 1});
        return out;
    }
    // finish-now shortcut
    for (const CardSet& m : candidates) {
        if (!m.empty() && m.total() == g.hand[seat].total()) {
            out.push_back({m, 1, 1.0, 1});
            return out;
        }
    }

    // Determinization pool: 48 cards minus my hand minus everything played.
    CardSet unseen = fullDeckSet();
    unseen.sub(g.hand[seat]);
    for (int p = 0; p < 3; ++p) unseen.sub(g.played[p]);
    std::vector<int> pool;
    for (int r = 0; r < kRanks; ++r)
        for (int k = 0; k < unseen.c[r]; ++k) pool.push_back(r);

    int o1 = (seat + 1) % 3;
    int o2 = (seat + 2) % 3;
    int n1 = g.hand[o1].total();
    int n2 = g.hand[o2].total();
    if (n1 + n2 != static_cast<int>(pool.size())) {
        // inconsistent view (defensive): fall back to greedy
        CardSet m = RuleAgent::selectMove(g, seat, candidates);
        out.push_back({m, 1, 1.0, 1});
        return out;
    }

    struct Stat {
        long long visits = 0;
        double utilSum = 0.0;
        int samples = 0;
    };
    std::unordered_map<uint64_t, Stat> stats;
    stats.reserve(candidates.size() * 2);

    // Optional learning-guided root prior: one provider call per decision at
    // the real state, softmax-normalized into a PUCT prior.
    std::vector<float> priorVec;
    if (cfg_.rootPrior != nullptr) {
        cfg_.rootPrior->priors(g, seat, candidates, priorVec);
        if (priorVec.size() != candidates.size()) {
            priorVec.clear();
        } else {
            float mx = -1e30f;
            for (float p : priorVec) mx = std::max(mx, p);
            double sum = 0.0;
            for (float& p : priorVec) {
                p = std::exp(p - mx);
                sum += p;
            }
            if (!(sum > 0.0) || !std::isfinite(sum)) {
                priorVec.clear();
            } else {
                for (float& p : priorVec) p = float(p / sum);
            }
        }
    }
    const std::vector<float>* rootPrior = priorVec.empty() ? nullptr : &priorVec;

    // Forced-pass constraints for the two hidden hands: worlds that hand a
    // rival cards their passes already ruled out are impossible and rejected
    // (bounded retries; a consistent deal always exists — the true hands).
    PimcConstraints c1 = shownOutConstraints(g, o1);
    PimcConstraints c2 = shownOutConstraints(g, o2);

    for (int w = 0; w < cfg_.worlds; ++w) {
        SimState st;
        st.hand[seat] = g.hand[seat];
        st.hand[o1].clear();
        st.hand[o2].clear();
        st.table = g.toBeat();
        st.lastPlayer = g.lastPlayer;
        st.turn = seat;
        st.passes = 0;
        if (st.table.empty()) st.lastPlayer = seat;
        int tries = 0;
        do {
            st.hand[o1].clear();
            st.hand[o2].clear();
            // shuffle the pool, deal n1 / n2 to the two opponents
            for (size_t i = pool.size(); i > 1; --i) {
                size_t j = static_cast<size_t>(rng_.below(static_cast<int>(i)));
                std::swap(pool[i - 1], pool[j]);
            }
            for (int i = 0; i < n1; ++i) st.hand[o1].add(pool[static_cast<size_t>(i)]);
            for (int i = n1; i < n1 + n2; ++i) st.hand[o2].add(pool[static_cast<size_t>(i)]);
        } while (++tries < 24 &&
                 (handViolates(st.hand[static_cast<size_t>(o1)], c1) ||
                  handViolates(st.hand[static_cast<size_t>(o2)], c2)));

        Arena arena;
        int root = arena.newNode(st);
        runMcts(arena, root, cfg_, rng_, rootPrior);

        Node& root_ = arena[root];
        for (size_t c = 0; c < root_.moves.size(); ++c) {
            int ci = root_.child[c];
            if (ci < 0) continue;
            Node& ch = arena[ci];
            if (ch.visits <= 0) continue;
            Stat& s = stats[root_.moves[c].key()];
            s.visits += ch.visits;
            s.utilSum += ch.util[static_cast<size_t>(seat)];
            s.samples += 1;
        }
    }

    for (const CardSet& m : candidates) {
        auto it = stats.find(m.key());
        if (it == stats.end() || it->second.visits == 0) {
            out.push_back({m, 0, 0.0, 0});
        } else {
            const Stat& s = it->second;
            out.push_back({m, s.visits, s.utilSum / double(s.visits), s.samples});
        }
    }
    std::sort(out.begin(), out.end(), [](const MoveStat& a, const MoveStat& b) {
        if (a.visits == 0 && b.visits == 0) return false;
        if (a.visits == 0) return false;
        if (b.visits == 0) return true;
        if (a.avgWinRate != b.avgWinRate) return a.avgWinRate > b.avgWinRate;
        return a.visits > b.visits;
    });
    if (out.empty() || out.front().visits == 0) {
        // zero-budget search: greedy ranking so the caller still gets an order
        CardSet m = RuleAgent::selectMove(g, seat, candidates);
        out.insert(out.begin(), {m, 1, 1.0, 1});
    }
    return out;
}

CardSet PimcAi::selectMove(const Game& g, int seat) {
    std::vector<MoveStat> ranked = decide(g, seat);
    if (ranked.empty()) return CardSet();
    return ranked.front().move;
}

}  // namespace pdk
