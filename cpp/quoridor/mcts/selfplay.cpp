#include <quoridor/mcts/selfplay.hpp>

#include <quoridor/mcts/race.hpp>
#include <quoridor/mcts/tree.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace quoridor::mcts
{
namespace
{

struct RecordedPosition
{
    GameState state;
    SelfPlaySample sample;
}; /* end struct RecordedPosition */

GameState random_opening(GameState state, const SelfPlayConfig & config, std::mt19937_64 & rng)
{
    if (config.opening_plies == 0)
    {
        return state;
    }
    const int plies = std::uniform_int_distribution(0, config.opening_plies)(rng);
    for (int ply = 0; ply < plies; ++ply)
    {
        ActionList legal;
        ActionList candidates;
        state.legal_actions(legal);
        for (const auto action : legal)
        {
            auto next = state;
            next.apply(action);
            if (!next.is_terminal() && !(config.solve_races && detail::is_pawn_race(next)))
            {
                candidates.push_back(action);
            }
        }
        if (candidates.empty())
        {
            break;
        }
        state.apply(candidates[std::uniform_int_distribution<std::size_t>(0, candidates.size() - 1)(rng)]);
    }
    return state;
}

std::array<float, nn::VALUE_CATEGORIES> relative_value(const GameState & state, const mcts::seat_values_type & values)
{
    if (state.config().players == 2)
    {
        const auto value = values[state.current_player()];
        return {(1.0F + value) / 2.0F, (1.0F - value) / 2.0F, 0.0F, 0.0F, 0.0F};
    }
    std::array<float, nn::VALUE_CATEGORIES> relative{};
    for (int seat = 0; seat < state.config().players; ++seat)
    {
        relative[nn::value_index(state, seat)] = values[seat];
    }
    return relative;
}

class Game
{
public:
    Game(const SelfPlayConfig & config, int game_id, std::uint64_t seed, detail::RaceCache * races);
    Game(const Game &) = delete;
    Game(Game &&) = delete;
    Game & operator=(const Game &) = delete;
    Game & operator=(Game &&) = delete;
    ~Game() = default;

    bool start(const SelfPlayConfig & config, std::vector<SelfPlayResult> & ready);
    bool reached_budget() const { return m_tree.visits() == m_budget; }
    bool can_select() const { return m_tree.visits() + m_tree.pending_visits() < m_budget; }
    bool finish_turn(const SelfPlayConfig & config, std::vector<SelfPlayResult> & ready);
    detail::Tree & tree() { return m_tree; }

private:
    void start_turn(const SelfPlayConfig & config, const GameState & state);
    void record();
    void finish(const SelfPlayConfig & config, std::vector<SelfPlayResult> & ready, int winner, std::uint64_t end_ply);

    int m_game_id;
    std::mt19937_64 m_rng;
    detail::Tree m_tree;
    detail::RaceCache * m_races;
    int m_budget = 0;
    bool m_full = false;
    std::vector<RecordedPosition> m_history;
}; /* end class Game */

Game::Game(const SelfPlayConfig & config, int game_id, std::uint64_t seed, detail::RaceCache * races)
    : m_game_id(game_id)
    , m_rng(seed)
    , m_tree(GameState::initial(config.game), config.search, races)
    , m_races(races)
{
    m_tree.reserve(1 + config.full_visits);
}

bool Game::start(const SelfPlayConfig & config, std::vector<SelfPlayResult> & ready)
{
    const auto & initial = m_tree.state();
    if (m_races != nullptr && detail::is_pawn_race(initial))
    {
        const auto result = m_races->result(initial);
        finish(config, ready, result.winner, result.end_ply);
        return true;
    }
    start_turn(config, random_opening(initial, config, m_rng));
    return false;
}

void Game::start_turn(const SelfPlayConfig & config, const GameState & state)
{
    m_full = std::bernoulli_distribution(config.full_probability)(m_rng);
    m_budget = m_full ? config.full_visits : config.fast_visits;
    if (config.root == RootRule::GUMBEL)
    {
        m_tree.reset_gumbel(state, m_rng, m_budget, config.gumbel_actions);
    }
    else
    {
        m_tree.reset(state, m_full ? &m_rng : nullptr);
    }
}

void Game::record()
{
    const auto & state = m_tree.state();
    const int size = state.config().size;
    const int policy_length = nn::policy_size(size);
    SelfPlaySample sample{
        .features = std::vector<float>(static_cast<std::size_t>(nn::FEATURE_PLANES) * size * size),
        .legal_mask = std::vector<std::uint8_t>(policy_length),
        .policy = std::vector<float>(policy_length),
        .opponent_policy = {},
        .opponent_legal_mask = {},
        .root_value = relative_value(state, m_tree.root_value()),
        .players = state.config().players,
        .game_id = m_game_id,
        .ply = state.ply(),
    };
    nn::encode_features(state, sample.features);
    m_tree.write_mask(0, sample.legal_mask);
    m_tree.write_policy(sample.policy);
    if (!m_history.empty() && m_history.back().sample.ply + 1 == sample.ply)
    {
        auto & previous = m_history.back();
        previous.sample.opponent_policy.resize(policy_length);
        previous.sample.opponent_legal_mask.resize(policy_length);
        for (int index = 0; index < policy_length; ++index)
        {
            if (sample.legal_mask[index] != 0)
            {
                const auto action = nn::index_to_action(state, index);
                const int mapped = nn::action_to_index(previous.state, action);
                previous.sample.opponent_policy[mapped] = sample.policy[index];
                previous.sample.opponent_legal_mask[mapped] = sample.legal_mask[index];
            }
        }
    }
    m_history.push_back({.state = state, .sample = std::move(sample)});
}

bool Game::finish_turn(const SelfPlayConfig & config, std::vector<SelfPlayResult> & ready)
{
    auto state = m_tree.state();
    if (m_full)
    {
        record();
    }
    const bool sample_visits = config.root == RootRule::PUCT && state.ply() < static_cast<std::uint64_t>(config.temperature_plies);
    const auto action = sample_visits ? m_tree.sample_action(m_rng) : m_tree.best_action();
    state.apply(action);
    if (state.is_terminal())
    {
        finish(config, ready, state.winner(), state.ply());
        return true;
    }
    if (m_races != nullptr && detail::is_pawn_race(state))
    {
        const auto result = m_races->result(state);
        finish(config, ready, result.winner, result.end_ply);
        return true;
    }
    start_turn(config, state);
    return false;
}

void Game::finish(const SelfPlayConfig & config, std::vector<SelfPlayResult> & ready, int winner, std::uint64_t end_ply)
{
    auto & finished = ready.emplace_back(SelfPlayResult{
        .game_id = m_game_id,
        .plies = end_ply,
        .winner = winner == -1 ? std::nullopt : std::optional(winner),
        .samples = {},
    });
    finished.samples.reserve(m_history.size());
    const int normalizer = config.game.max_plies > 0 ? config.game.max_plies : 16 * config.game.size;
    for (auto & position : m_history)
    {
        position.sample.value_category = nn::value_index(position.state, winner);
        position.sample.moves_left = static_cast<float>(end_ply - position.sample.ply) / static_cast<float>(normalizer);
        finished.samples.push_back(std::move(position.sample));
    }
}

} /* end anonymous namespace */

class SelfPlayPool::Impl
{
public:
    Impl(const SelfPlayConfig & config, int games, std::uint64_t seed);
    Impl(const Impl &) = delete;
    Impl(Impl &&) = delete;
    Impl & operator=(const Impl &) = delete;
    Impl & operator=(Impl &&) = delete;
    ~Impl() = default;

    bool done() const;
    std::size_t collect(std::span<float> features, std::span<std::uint8_t> masks);
    void submit(std::span<const float> logits, std::span<const float> probs);
    std::vector<SelfPlayResult> take_results();

private:
    SelfPlayConfig m_config;
    std::optional<detail::RaceCache> m_races;
    std::vector<std::unique_ptr<Game>> m_active;
    std::size_t m_cursor = 0;
    detail::Batch m_batch;
    std::vector<SelfPlayResult> m_ready;
    mutable std::mutex m_mutex;
}; /* end class SelfPlayPool::Impl */

SelfPlayPool::Impl::Impl(const SelfPlayConfig & config, int games, std::uint64_t seed)
    : m_config(config)
{
    config.validate();
    if (games <= 0)
    {
        throw std::invalid_argument("games must be positive");
    }
    m_active.reserve(games);
    if (config.solve_races)
    {
        m_races.emplace();
    }
    std::mt19937_64 rng(seed);
    for (int game = 0; game < games; ++game)
    {
        auto entry = std::make_unique<Game>(config, game, rng(), m_races ? &*m_races : nullptr);
        if (!entry->start(config, m_ready))
        {
            m_active.push_back(std::move(entry));
        }
    }
}

bool SelfPlayPool::Impl::done() const
{
    const std::scoped_lock guard(m_mutex);
    return m_active.empty();
}

std::size_t SelfPlayPool::Impl::collect(std::span<float> features, std::span<std::uint8_t> masks)
{
    const std::scoped_lock guard(m_mutex);
    if (!m_batch.empty())
    {
        throw std::logic_error("submit the outstanding batch before collecting again");
    }
    const int size = m_config.game.size;
    const auto mask_stride = static_cast<std::size_t>(nn::policy_size(size));
    const auto feature_stride = static_cast<std::size_t>(nn::FEATURE_PLANES) * size * size;
    const auto capacity = masks.size() / mask_stride;
    if (capacity == 0 || masks.size() % mask_stride != 0 || features.size() % feature_stride != 0 || features.size() / feature_stride != capacity)
    {
        throw std::invalid_argument("collect requires matching feature and mask buffers with positive capacity");
    }

    m_batch.reserve(capacity);
    std::size_t stalled = 0;
    while (m_batch.size() < capacity && stalled < m_active.size())
    {
        auto & game = *m_active[m_cursor];
        const auto selection = game.can_select() ? game.tree().select() : detail::Selection{};
        if (selection.leaf)
        {
            m_batch.add(game.tree(), selection.node, *selection.leaf, features, masks);
        }
        stalled = selection.progressed ? 0 : stalled + 1;

        if (game.reached_budget() && game.finish_turn(m_config, m_ready))
        {
            std::swap(m_active[m_cursor], m_active.back());
            m_active.pop_back();
            if (m_cursor == m_active.size())
            {
                m_cursor = 0;
            }
        }
        else
        {
            m_cursor = (m_cursor + 1) % m_active.size();
        }
    }
    return m_batch.size();
}

void SelfPlayPool::Impl::submit(std::span<const float> logits, std::span<const float> probs)
{
    const std::scoped_lock guard(m_mutex);
    if (m_batch.empty())
    {
        throw std::logic_error("collect a nonempty batch before submitting");
    }
    m_batch.submit(logits, probs);
    std::erase_if(m_active, [this](const auto & game)
                  { return game->reached_budget() && game->finish_turn(m_config, m_ready); });
    if (m_cursor >= m_active.size())
    {
        m_cursor = 0;
    }
}

std::vector<SelfPlayResult> SelfPlayPool::Impl::take_results()
{
    const std::scoped_lock guard(m_mutex);
    return std::exchange(m_ready, {});
}

void SelfPlayConfig::validate() const
{
    game.validate();
    search.validate();
    if (fast_visits < 1 || full_visits < fast_visits || full_visits == std::numeric_limits<int>::max())
    {
        throw std::invalid_argument("visit budgets must satisfy 1 <= fast_visits <= full_visits < INT_MAX");
    }
    if (!std::isfinite(full_probability) || full_probability < 0.0F || full_probability > 1.0F || temperature_plies < 0)
    {
        throw std::invalid_argument("full_probability must be in [0, 1] and temperature_plies must be nonnegative");
    }
    if (gumbel_actions < 1)
    {
        throw std::invalid_argument("gumbel_actions must be positive");
    }
    if (opening_plies < 0)
    {
        throw std::invalid_argument("opening_plies must be nonnegative");
    }
}

SelfPlayPool::SelfPlayPool(const SelfPlayConfig & config, int games, std::uint64_t seed)
    : m_size(config.game.size)
    , m_impl(std::make_unique<Impl>(config, games, seed))
{
}

SelfPlayPool::~SelfPlayPool() = default;

bool SelfPlayPool::done() const
{
    return m_impl->done();
}

std::size_t SelfPlayPool::collect(std::span<float> features, std::span<std::uint8_t> legal_mask)
{
    return m_impl->collect(features, legal_mask);
}

void SelfPlayPool::submit(std::span<const float> policy_logits, std::span<const float> value_probs)
{
    m_impl->submit(policy_logits, value_probs);
}

std::vector<SelfPlaySample> SelfPlayPool::take_samples()
{
    auto results = take_results();
    std::size_t count = 0;
    for (const auto & result : results)
    {
        count += result.samples.size();
    }
    std::vector<SelfPlaySample> samples;
    samples.reserve(count);
    for (auto & result : results)
    {
        std::ranges::move(result.samples, std::back_inserter(samples));
    }
    return samples;
}

std::vector<SelfPlayResult> SelfPlayPool::take_results()
{
    return m_impl->take_results();
}

} /* end namespace quoridor::mcts */
