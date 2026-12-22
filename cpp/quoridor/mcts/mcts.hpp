#pragma once

#include <quoridor/rules/state.hpp>

#include <array>
#include <atomic>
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
    float c_visit = 50.0F;
    float c_scale = 1.0F;
    float virtual_loss = 1.0F;
    int collision_limit = -1; // Negative skips waiting leaves.
    int batch_visit_divisor = 0; // Positive caps the width at max(8, visits / divisor).

    void validate() const;
}; /* end struct SearchConfig */

class SearchStop
{
public:
    SearchStop() = default;
    SearchStop(const SearchStop &) = delete;
    SearchStop(SearchStop &&) = delete;
    SearchStop & operator=(const SearchStop &) = delete;
    SearchStop & operator=(SearchStop &&) = delete;
    ~SearchStop() = default;

    void set() noexcept { m_set.store(true, std::memory_order_relaxed); }
    void clear() noexcept { m_set.store(false, std::memory_order_relaxed); }
    bool is_set() const noexcept { return m_set.load(std::memory_order_relaxed); }

private:
    std::atomic<bool> m_set{false};
}; /* end class SearchStop */

struct SearchLimits
{
    // Zero disables an individual limit. The root evaluation does not count as a visit.
    int visits = 0;
    std::chrono::milliseconds time{0};
    int batch_size = 8;
    int depth = 0;
    const SearchStop * stop = nullptr;
    std::chrono::milliseconds progress_interval{100};
    // Report this many root moves. More than one gives each a minimum share of the visits.
    int lines = 0;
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

struct SearchLine
{
    std::vector<Action> pv;
    std::optional<seat_values_type> value;
    int visits;
}; /* end struct SearchLine */

struct SearchProgress
{
    int depth;
    int visits;
    seat_values_type root_value;
    std::vector<Action> pv;
    std::chrono::milliseconds time;
    std::vector<SearchLine> lines{};
}; /* end struct SearchProgress */

using progress_callback_type = std::function<void(const SearchProgress &)>;

SearchResult search(const GameState & state, const SearchLimits & limits, const evaluator_type & evaluate, const SearchConfig & config = {}, const progress_callback_type & on_progress = {});

} /* end namespace quoridor::mcts */
