#pragma once

#include <quoridor/mcts/mcts.hpp>

#include <cstdint>
#include <memory>

namespace quoridor::mcts
{

enum class RootRule : std::uint8_t
{
    PUCT,
    GUMBEL,
}; /* end enum class RootRule */

struct SelfPlayConfig
{
    GameConfig game{.max_plies = 512};
    SearchConfig search;
    int full_visits = 200;
    int fast_visits = 50;
    float full_probability = 0.25F;
    int temperature_plies = 15;
    RootRule root = RootRule::PUCT;
    int gumbel_actions = 16;
    bool solve_races = false;
    int opening_plies = 0;

    void validate() const;
}; /* end struct SelfPlayConfig */

struct SelfPlaySample
{
    std::vector<float> features;
    std::vector<std::uint8_t> legal_mask;
    std::vector<float> policy;
    std::vector<float> opponent_policy;
    std::vector<std::uint8_t> opponent_legal_mask;
    std::array<float, 5> root_value{};
    float moves_left = 0.0F;
    int value_category = -1;
    int players = 0;
    bool full_search = true;
    int game_id = 0;
    std::uint64_t ply = 0;
}; /* end struct SelfPlaySample */

struct SelfPlayResult
{
    int game_id;
    std::uint64_t plies;
    std::optional<int> winner;
    std::vector<SelfPlaySample> samples;
}; /* end struct SelfPlayResult */

class SelfPlayPool
{
public:
    SelfPlayPool(const SelfPlayConfig & config, int games, std::uint64_t seed);
    SelfPlayPool(const SelfPlayPool &) = delete;
    SelfPlayPool(SelfPlayPool &&) = delete;
    SelfPlayPool & operator=(const SelfPlayPool &) = delete;
    SelfPlayPool & operator=(SelfPlayPool &&) = delete;
    ~SelfPlayPool();

    int size() const noexcept { return m_size; }
    bool done() const;

    // Fill the first returned rows. A zero result means all games are finished.
    std::size_t collect(std::span<float> features, std::span<std::uint8_t> legal_mask);
    // Submit exactly the rows returned by the previous nonempty collection.
    void submit(std::span<const float> policy_logits, std::span<const float> value_probs);
    // Both methods drain the same completed games, in completion order.
    std::vector<SelfPlayResult> take_results();
    std::vector<SelfPlaySample> take_samples();

private:
    class Impl;
    int m_size;
    std::unique_ptr<Impl> m_impl;
}; /* end class SelfPlayPool */

} /* end namespace quoridor::mcts */
