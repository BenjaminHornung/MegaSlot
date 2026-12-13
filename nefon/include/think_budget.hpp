#pragma once

#include <algorithm>
#include <string>

namespace hf {

// Reasoning-token limit for one request; 0 = no limit.
//   cfg:    server default. >0 fixed budget, 0 = half of max_tokens, <0 off.
//   client: >0 the request asked for it. It can only tighten the server default,
//           and applies on its own when the default is off.
// 256 tokens of max_tokens are always left for the answer.
inline int think_limit(int cfg, int client, int max_tokens) {
    if (max_tokens <= 32) return 0;
    int limit = cfg > 0 ? cfg : max_tokens / 2;
    bool off = cfg < 0;
    if (client > 0) {
        limit = off ? client : std::min(limit, client);
        off = false;
    }
    if (off) return 0;
    const int answer_reserve = (max_tokens <= 256)
        ? std::max(64, (max_tokens * 2) / 3)
        : 256;
    const int cap = std::max(0, max_tokens - answer_reserve);
    limit = std::min(limit, cap);
    return limit > 0 ? limit : 0;
}

// Share of max_tokens that an OpenAI-style reasoning_effort stands for as a thinking budget.
// 0 = no budget: "xhigh"/"max", "off", an empty or unknown effort leave thinking uncapped by effort.
inline int effort_think_budget(const std::string& effort, int max_tokens) {
    if (effort == "minimal") return max_tokens / 8;
    if (effort == "low") return max_tokens / 4;
    if (effort == "medium") return max_tokens / 2;
    if (effort == "high") return max_tokens / 4 * 3;
    return 0;
}

} // namespace hf
