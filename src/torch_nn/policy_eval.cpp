#include "torch_nn/policy_eval.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

#include "pdk/features.h"

namespace torch_nn {

void ActorPriorProvider::priors(const pdk::Game& g, int seat,
                                const std::vector<pdk::CardSet>& candidates,
                                std::vector<float>& out) {
    out.clear();
    if (g.turn != seat || candidates.empty()) return;

    std::vector<pdk::LegalOption> opts;
    pdk::legalOptions(g, opts);
    if (opts.empty()) return;

    std::unique_lock<std::mutex> lk;
    if (mu_) lk = std::unique_lock<std::mutex>(*mu_);
    torch::NoGradGuard no_grad;

    torch::Tensor xImpT = torch::empty({1, kImpInput}, torch::kFloat32);
    torch::Tensor seqT = torch::empty({1, kLstmSteps, kLstmIn}, torch::kFloat32);
    int64_t L = static_cast<int64_t>(opts.size());
    torch::Tensor actFeatT = torch::empty({L, kActionInput}, torch::kFloat32);
    torch::Tensor actSampleT = torch::zeros({L}, torch::kLong);
    torch::Tensor actIdT = torch::empty({L}, torch::kLong);

    pdk::EncodedState e = pdk::encodeState(g);
    float* pXImp = xImpT.data_ptr<float>();
    for (int j = 0; j < pdk::kNodeBin; ++j)
        pXImp[j] = float(e.imp[static_cast<size_t>(j)]);
    std::copy(e.scalar.begin(), e.scalar.end(), pXImp + pdk::kNodeBin);
    float* pSeq = seqT.data_ptr<float>();
    for (int k = 0; k < pdk::kHistoryLen; ++k) {
        const uint8_t* src = e.imp.data() + (pdk::kStaticMatrices + k) * pdk::kCardMat;
        float* dst = pSeq + k * pdk::kCardMat;
        for (int j = 0; j < pdk::kCardMat; ++j) dst[j] = float(src[j]);
    }
    float* pActFeat = actFeatT.data_ptr<float>();
    int64_t* pActId = actIdT.data_ptr<int64_t>();
    for (size_t i = 0; i < opts.size(); ++i) {
        std::memcpy(pActFeat + static_cast<int64_t>(i) * kActionInput,
                    opts[i].feature.data(), kActionInput * sizeof(float));
        pActId[i] = opts[i].abstractId;
    }

    torch::Tensor logitsT = actor_->forward(xImpT, seqT, actFeatT, actSampleT, actIdT);
    const float* row = logitsT.data_ptr<float>();

    // Map candidates to option logits by move key: the provider's candidate
    // list and a fresh legalOptions() call are both derived from g.legal()
    // but ordering is an implementation detail we do not rely on.
    std::unordered_map<uint64_t, float> byKey;
    byKey.reserve(opts.size() * 2);
    for (const auto& o : opts) byKey[o.concrete.key()] = row[o.abstractId];
    out.reserve(candidates.size());
    for (const auto& m : candidates) {
        auto it = byKey.find(m.key());
        out.push_back(it != byKey.end() ? it->second : -1e9f);
    }
}

}  // namespace torch_nn
