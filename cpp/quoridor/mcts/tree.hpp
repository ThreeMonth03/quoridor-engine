#pragma once

#include <quoridor/mcts/mcts.hpp>
#include <quoridor/nn/encoding.hpp>

#include <random>

namespace quoridor::mcts::detail
{

class RaceCache;

struct Selection
{
    std::optional<GameState> leaf;
    int node = -1;
    int depth = 0;
    bool progressed = false;
    bool collided = false;
}; /* end struct Selection */

class Tree
{
public:
    Tree(const GameState & state, SearchConfig config, RaceCache * races = nullptr);
    Tree(const Tree &) = delete;
    Tree(Tree &&) noexcept = default;
    Tree & operator=(const Tree &) = delete;
    Tree & operator=(Tree &&) noexcept = default;
    ~Tree() = default;

    const GameState & state() const { return m_state; }
    int visits() const { return m_nodes.front().visits; }
    int pending_visits() const { return m_nodes.front().pending; }
    bool can_select() const { return !m_nodes.front().blocked && !m_nodes.front().waiting; }

    // Reserve storage outside selection. A traversal creates at most one node.
    void reserve(int nodes);
    void reset(const GameState & state, std::mt19937_64 * noise_rng);
    void reset_gumbel(const GameState & state, std::mt19937_64 & rng, int budget, int action_limit);
    Selection select(bool revisit_exact = true, bool allow_collisions = false);
    void clear_collision(int node);
    void write_mask(int node, std::span<std::uint8_t> mask) const;
    void validate_logits(int node, std::span<const float> logits) const;
    void evaluate(int node, const GameState & state, std::span<const float> logits, std::span<const float> probs);
    void cancel_evaluation(int node);
    Action best_action() const;
    Action sample_action(std::mt19937_64 & rng) const;
    SearchResult result() const;
    seat_values_type root_value() const;
    std::vector<Action> principal_variation() const;
    // Give each of the likeliest root moves a minimum share of the visits.
    void widen_root(int count);
    std::vector<SearchLine> ranked_lines(int count) const;
    void write_policy(std::span<float> policy) const;

private:
    struct Edge
    {
        int index;
        int child = -1;
        float prior = 0.0F;
    }; /* end struct Edge */

    struct Node
    {
        seat_values_type value_sum{};
        std::size_t edge_begin = 0;
        int edge_count = 0;
        int parent = -1;
        int visits = 0;
        int pending = 0;
        std::optional<int> race_winner;
        bool waiting = false;
        // An exact leaf visited in a depth-only search, or a node with no selectable children.
        bool blocked = false;
    }; /* end struct Node */

    struct GumbelCandidate
    {
        int edge;
        double noisy_logit;
    }; /* end struct GumbelCandidate */

    struct GumbelRoot
    {
        std::mt19937_64 * rng;
        int budget;
        int action_limit;
        int count = 0;
        int visits_per_action = 0;
        int phase_end = 0;
        std::array<double, ActionList::CAPACITY> logits{};
        std::array<GumbelCandidate, ActionList::CAPACITY> candidates{};
    }; /* end struct GumbelRoot */

    struct GumbelValues
    {
        double mixed_value;
        double scale;
    }; /* end struct GumbelValues */

    std::span<Edge> edges(int node);
    std::span<const Edge> edges(int node) const;
    void open_edges(int node, const GameState & state);
    void add_noise(std::span<Edge> root_edges);
    void change_pending(int node, int delta);
    void backup(int node, const seat_values_type & values, bool pending);
    int select_edge(int node, int player, bool allow_collisions) const;
    int select_wide_edge(bool allow_collisions) const;
    int most_visited(int node) const;
    bool preferred_edge(const Edge & first, const Edge & second) const;
    std::vector<Action> principal_variation(int root_edge) const;
    int visits(const Edge & edge) const;
    void start_gumbel(GumbelRoot & root, std::span<const float> logits, float maximum);
    void schedule_gumbel_phase(GumbelRoot & root) const;
    void advance_gumbel_phase();
    int select_gumbel_edge(const GumbelRoot & root) const;
    int best_gumbel_edge(const GumbelRoot & root) const;
    GumbelValues gumbel_values() const;
    double scaled_completed_q(const Edge & edge, GumbelValues values) const;
    void write_gumbel_policy(const GumbelRoot & root, std::span<float> policy) const;

    GameState m_state;
    SearchConfig m_config;
    RaceCache * m_races;
    std::vector<Node> m_nodes;
    std::vector<Edge> m_edges;
    std::vector<int> m_wide_edges;
    seat_values_type m_root_evaluation{};
    std::mt19937_64 * m_noise_rng = nullptr;
    std::optional<GumbelRoot> m_gumbel;
}; /* end class Tree */

class Batch
{
public:
    Batch() = default;
    Batch(const Batch &) = delete;
    Batch(Batch &&) = delete;
    Batch & operator=(const Batch &) = delete;
    Batch & operator=(Batch &&) = delete;
    ~Batch() = default;

    bool empty() const { return m_states.empty(); }
    std::size_t size() const { return m_states.size(); }
    EvaluationBatch input(std::span<const float> features, std::span<const std::uint8_t> masks) const;
    void reserve(std::size_t capacity);
    void add(Tree & tree, int node, const GameState & state, std::span<float> features, std::span<std::uint8_t> masks);
    void submit(std::span<const float> logits, std::span<const float> probs);
    void cancel();

private:
    struct Pending
    {
        Tree * tree;
        int node;
    }; /* end struct Pending */

    std::vector<Pending> m_pending;
    std::vector<GameState> m_states;
}; /* end class Batch */

} /* end namespace quoridor::mcts::detail */
