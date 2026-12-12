#pragma once

#include <quoridor/rules/state.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace quoridor::mcts
{

struct SearchConfig
{
    float c_puct = 1.5F;
    float fpu_reduction = 0.25F;

    void validate() const;
}; /* end struct SearchConfig */

struct SearchLimits
{
    // Set exactly one of visits or time. The root evaluation does not count as a visit.
    int visits = 0;
    std::chrono::milliseconds time{0};
    int batch_size = 8;
}; /* end struct SearchLimits */

struct EvaluationBatch
{
    std::span<const GameState> states;
    std::span<const float> features;
    std::span<const std::uint8_t> legal_mask;
}; /* end struct EvaluationBatch */

// Fill one row of canonical policy logits and five value probabilities per state.
using evaluator_type = std::function<void(const EvaluationBatch &, std::span<float>, std::span<float>)>;
using seat_values_type = std::array<float, 4>;

struct SearchResult
{
    std::optional<Action> best_action;
    std::vector<int> visit_counts;
    seat_values_type root_value{};
    std::vector<Action> pv;
}; /* end struct SearchResult */

SearchResult search(const GameState & state, const SearchLimits & limits, const evaluator_type & evaluate, const SearchConfig & config = {});

} /* end namespace quoridor::mcts */
