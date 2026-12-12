#include <quoridor/mcts/tree.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace quoridor::mcts::detail
{
namespace
{

constexpr double ROOT_NOISE_CONCENTRATION = 10.0;
constexpr float ROOT_NOISE_FRACTION = 0.25F;

seat_values_type terminal_value(const GameState & state)
{
    if (state.config().players == 2)
    {
        const auto value = state.winner() == -1 ? 0.0F : state.winner() == 0 ? 1.0F
                                                                             : -1.0F;
        return {value, -value, 0.0F, 0.0F};
    }
    seat_values_type values{};
    if (state.winner() == -1)
    {
        values.fill(0.25F);
    }
    else
    {
        values[state.winner()] = 1.0F;
    }
    return values;
}

seat_values_type network_value(const GameState & state, std::span<const float> probs)
{
    if (state.config().players == 2)
    {
        const float value = probs[nn::value_index(state, 0)] - probs[nn::value_index(state, 1)];
        return {value, -value, 0.0F, 0.0F};
    }
    seat_values_type values{};
    const float draw_share = probs[nn::value_index(state, -1)] / 4.0F;
    for (int seat = 0; seat < state.config().players; ++seat)
    {
        values[seat] = probs[nn::value_index(state, seat)] + draw_share;
    }
    return values;
}

void validate_probs(std::span<const float> probs)
{
    float sum = 0.0F;
    for (const float prob : probs)
    {
        if (!std::isfinite(prob) || prob < 0.0F || prob > 1.0F)
        {
            throw std::invalid_argument("value probabilities must be finite and in [0, 1]");
        }
        sum += prob;
    }
    if (std::abs(sum - 1.0F) > 0.01F)
    {
        throw std::invalid_argument("each value probability row must sum to one");
    }
}

} /* end anonymous namespace */

Tree::Tree(const GameState & state, SearchConfig config)
    : m_state(state)
    , m_config(config)
{
    reset(state, nullptr);
}

void Tree::reserve(int nodes)
{
    const auto capacity = static_cast<std::size_t>(nodes);
    const auto anchors = static_cast<std::size_t>(m_state.config().size - 1);
    const auto max_actions = 8 + 2 * anchors * anchors;
    if (capacity > m_nodes.capacity())
    {
        const auto grown = std::max(capacity, m_nodes.capacity() + m_nodes.capacity() / 2);
        if (grown > m_edges.max_size() / max_actions)
        {
            throw std::length_error("search tree is too large");
        }
        m_edges.reserve(grown * max_actions);
        m_nodes.reserve(grown);
    }
}

void Tree::reset(const GameState & state, std::mt19937_64 * noise_rng)
{
    m_state = state;
    m_nodes.clear();
    m_nodes.emplace_back();
    m_edges.clear();
    m_noise_rng = noise_rng;
    m_root_evaluation = state.is_terminal() ? terminal_value(state) : seat_values_type{};
}

std::span<Tree::Edge> Tree::edges(int node)
{
    const auto & entry = m_nodes[node];
    return std::span(m_edges).subspan(entry.edge_begin, entry.edge_count);
}

std::span<const Tree::Edge> Tree::edges(int node) const
{
    const auto & entry = m_nodes[node];
    return std::span(m_edges).subspan(entry.edge_begin, entry.edge_count);
}

seat_values_type Tree::root_value() const
{
    const auto & entry = m_nodes.front();
    if (entry.visits == 0)
    {
        return m_root_evaluation;
    }
    auto values = entry.value_sum;
    for (auto & value : values)
    {
        value /= static_cast<float>(entry.visits);
    }
    return values;
}

void Tree::open_edges(int node, const GameState & state)
{
    ActionList actions;
    state.legal_actions(actions);
    auto & entry = m_nodes[node];
    entry.edge_begin = m_edges.size();
    entry.edge_count = static_cast<int>(actions.size());
    for (const Action action : actions)
    {
        m_edges.push_back({.index = nn::action_to_index(state, action)});
    }
}

int Tree::select_edge(int node, int player) const
{
    const auto & entry = m_nodes[node];
    const float parent_value = entry.visits == 0 ? m_root_evaluation[player] : entry.value_sum[player] / static_cast<float>(entry.visits);
    const double fpu = static_cast<double>(parent_value) - m_config.fpu_reduction;
    const double exploration = m_config.c_puct * std::sqrt(static_cast<double>(std::max(1, entry.visits + entry.pending)));
    const auto children = edges(node);
    int best = -1;
    double best_score = -std::numeric_limits<double>::infinity();
    for (int index = 0; index < entry.edge_count; ++index)
    {
        const auto & edge = children[index];
        double value = fpu;
        int visits = 0;
        if (edge.child != -1)
        {
            const auto & child = m_nodes[edge.child];
            if (child.blocked)
            {
                continue;
            }
            visits = child.visits + child.pending;
            // Apply the temporary loss from the perspective of the seat selecting this edge.
            value = (child.value_sum[player] - static_cast<float>(child.pending)) / static_cast<float>(visits);
        }
        const double score = value + exploration * edge.prior / (1.0 + visits);
        if (best == -1 || score > best_score)
        {
            best = index;
            best_score = score;
        }
    }
    return best;
}

Selection Tree::select(bool revisit_terminal)
{
    while (can_select())
    {
        GameState state = m_state;
        int node = 0;
        int depth = 0;
        while (m_nodes[node].edge_count != 0)
        {
            const int index = select_edge(node, state.current_player());
            if (index == -1)
            {
                m_nodes[node].blocked = true;
                break;
            }
            auto & edge = edges(node)[index];
            state.apply(nn::index_to_action(state, edge.index));
            if (edge.child == -1)
            {
                edge.child = static_cast<int>(m_nodes.size());
                m_nodes.push_back({.parent = node});
            }
            node = edge.child;
            ++depth;
        }
        if (m_nodes[node].blocked)
        {
            // Retry from the root with this exhausted branch excluded.
            continue;
        }
        if (state.is_terminal())
        {
            backup(node, terminal_value(state), false);
            m_nodes[node].blocked = !revisit_terminal;
            return {.leaf = std::nullopt, .depth = depth, .progressed = true};
        }
        open_edges(node, state);
        m_nodes[node].blocked = true;
        for (int ancestor = node; ancestor != -1; ancestor = m_nodes[ancestor].parent)
        {
            ++m_nodes[ancestor].pending;
        }
        return {.leaf = state, .node = node, .depth = depth, .progressed = true};
    }
    return {};
}

void Tree::write_mask(int node, std::span<std::uint8_t> mask) const
{
    std::ranges::fill(mask, std::uint8_t{0});
    for (const auto & edge : edges(node))
    {
        mask[edge.index] = 1;
    }
}

void Tree::validate_logits(int node, std::span<const float> logits) const
{
    for (const auto & edge : edges(node))
    {
        const float logit = logits[edge.index];
        if (std::isnan(logit) || logit == std::numeric_limits<float>::infinity())
        {
            throw std::invalid_argument("legal policy logits must be finite or negative infinity");
        }
    }
}

void Tree::add_noise(std::span<Edge> root_edges)
{
    std::gamma_distribution<double> draw(ROOT_NOISE_CONCENTRATION / static_cast<double>(root_edges.size()), 1.0);
    std::array<double, ActionList::CAPACITY> noise;
    double total = 0.0;
    for (std::size_t index = 0; index < root_edges.size(); ++index)
    {
        noise[index] = draw(*m_noise_rng);
        total += noise[index];
    }
    if (total > 0.0)
    {
        for (std::size_t index = 0; index < root_edges.size(); ++index)
        {
            auto & prior = root_edges[index].prior;
            prior = (1.0F - ROOT_NOISE_FRACTION) * prior + ROOT_NOISE_FRACTION * static_cast<float>(noise[index] / total);
        }
    }
}

void Tree::evaluate(int node, const GameState & state, std::span<const float> logits, std::span<const float> probs)
{
    auto children = edges(node);
    float maximum = -std::numeric_limits<float>::infinity();
    for (const auto & edge : children)
    {
        maximum = std::max(maximum, logits[edge.index]);
    }
    float total = 0.0F;
    for (auto & edge : children)
    {
        edge.prior = std::isfinite(maximum) ? std::exp(logits[edge.index] - maximum) : 1.0F;
        total += edge.prior;
    }
    for (auto & edge : children)
    {
        edge.prior /= total;
    }

    const auto values = network_value(state, probs);
    if (node == 0)
    {
        m_root_evaluation = values;
        if (m_noise_rng != nullptr)
        {
            add_noise(children);
        }
    }
    backup(node, values, true);
}

void Tree::backup(int node, const seat_values_type & values, bool pending)
{
    const bool root_evaluation = node == 0;
    for (int ancestor = node; ancestor != -1; ancestor = m_nodes[ancestor].parent)
    {
        auto & entry = m_nodes[ancestor];
        if (pending)
        {
            --entry.pending;
            entry.blocked = false;
        }
        if (!root_evaluation)
        {
            ++entry.visits;
            for (int seat = 0; seat < m_state.config().players; ++seat)
            {
                entry.value_sum[seat] += values[seat];
            }
        }
    }
}

int Tree::visits(const Edge & edge) const
{
    return edge.child == -1 ? 0 : m_nodes[edge.child].visits;
}

int Tree::most_visited(int node) const
{
    const auto children = edges(node);
    const auto best = std::ranges::max_element(children, [this](const Edge & first, const Edge & second)
                                               { return visits(first) == visits(second) ? first.prior < second.prior : visits(first) < visits(second); });
    return best == children.end() ? -1 : static_cast<int>(best - children.begin());
}

Action Tree::best_action() const
{
    return nn::index_to_action(m_state, edges(0)[most_visited(0)].index);
}

Action Tree::sample_action(std::mt19937_64 & rng) const
{
    auto choice = std::uniform_int_distribution<int>(1, visits())(rng);
    for (const auto & edge : edges(0))
    {
        choice -= visits(edge);
        if (choice <= 0)
        {
            return nn::index_to_action(m_state, edge.index);
        }
    }
    throw std::logic_error("root visits do not match child visits");
}

void Tree::write_policy(std::span<float> policy) const
{
    const auto total = static_cast<float>(visits());
    std::ranges::fill(policy, 0.0F);
    for (const auto & edge : edges(0))
    {
        policy[edge.index] = static_cast<float>(visits(edge)) / total;
    }
}

std::vector<Action> Tree::principal_variation() const
{
    std::vector<Action> pv;
    GameState state = m_state;
    for (int node = 0; node != -1;)
    {
        const int best = most_visited(node);
        if (best == -1)
        {
            break;
        }
        const auto & edge = edges(node)[best];
        if (node != 0 && visits(edge) == 0)
        {
            break;
        }
        const Action action = nn::index_to_action(state, edge.index);
        pv.push_back(action);
        state.apply(action);
        node = edge.child;
    }
    return pv;
}

SearchResult Tree::result() const
{
    SearchResult result{
        .best_action = std::nullopt,
        .visit_counts = std::vector<int>(nn::policy_size(m_state.config().size)),
        .root_value = root_value(),
        .pv = principal_variation(),
    };
    for (const auto & edge : edges(0))
    {
        result.visit_counts[edge.index] = visits(edge);
    }
    if (!result.pv.empty())
    {
        result.best_action = result.pv.front();
    }
    return result;
}

void Batch::reserve(std::size_t capacity)
{
    m_pending.reserve(capacity);
    m_states.reserve(capacity);
}

EvaluationBatch Batch::input(std::span<const float> features, std::span<const std::uint8_t> masks) const
{
    const auto size = m_states.front().config().size;
    return {
        .states = m_states,
        .features = features.first(m_states.size() * nn::FEATURE_PLANES * size * size),
        .legal_mask = masks.first(m_states.size() * nn::policy_size(size)),
    };
}

void Batch::add(Tree & tree, int node, const GameState & state, std::span<float> features, std::span<std::uint8_t> masks)
{
    const int size = state.config().size;
    const auto feature_length = static_cast<std::size_t>(nn::FEATURE_PLANES) * size * size;
    const auto policy_length = static_cast<std::size_t>(nn::policy_size(size));
    nn::encode_features(state, features.subspan(m_states.size() * feature_length, feature_length));
    tree.write_mask(node, masks.subspan(m_states.size() * policy_length, policy_length));
    m_states.push_back(state);
    m_pending.push_back({.tree = &tree, .node = node});
}

void Batch::submit(std::span<const float> logits, std::span<const float> probs)
{
    const auto policy_length = static_cast<std::size_t>(nn::policy_size(m_states.front().config().size));
    if (logits.size() != size() * policy_length || probs.size() != size() * nn::VALUE_CATEGORIES)
    {
        throw std::invalid_argument("evaluation row counts must match the collected batch");
    }
    for (std::size_t row = 0; row < size(); ++row)
    {
        const auto & pending = m_pending[row];
        pending.tree->validate_logits(pending.node, logits.subspan(row * policy_length, policy_length));
        validate_probs(probs.subspan(row * nn::VALUE_CATEGORIES, nn::VALUE_CATEGORIES));
    }
    for (std::size_t row = 0; row < size(); ++row)
    {
        const auto & pending = m_pending[row];
        pending.tree->evaluate(pending.node, m_states[row], logits.subspan(row * policy_length, policy_length), probs.subspan(row * nn::VALUE_CATEGORIES, nn::VALUE_CATEGORIES));
    }
    m_pending.clear();
    m_states.clear();
}

} /* end namespace quoridor::mcts::detail */

namespace quoridor::mcts
{

void SearchConfig::validate() const
{
    if (!std::isfinite(c_puct) || c_puct < 0.0F || !std::isfinite(fpu_reduction) || fpu_reduction < 0.0F)
    {
        throw std::invalid_argument("c_puct and fpu_reduction must be finite and nonnegative");
    }
}

namespace
{

void validate_limits(const SearchLimits & limits)
{
    if (limits.visits < 0 || limits.visits == std::numeric_limits<int>::max() || limits.time.count() < 0 || limits.depth < 0)
    {
        throw std::invalid_argument("invalid search limit: require visits in [0, INT_MAX), nonnegative time and nonnegative depth");
    }
    if (limits.visits == 0 && limits.time.count() == 0 && limits.depth == 0 && limits.stop == nullptr)
    {
        throw std::invalid_argument("search requires at least one positive limit or a stop token");
    }
    if (limits.batch_size < 1 || limits.progress_interval.count() < 1)
    {
        throw std::invalid_argument("batch_size and progress_ms must be positive");
    }
}

} /* end anonymous namespace */

SearchResult search(const GameState & state, const SearchLimits & limits, const evaluator_type & evaluate, const SearchConfig & config, const progress_callback_type & on_progress)
{
    config.validate();
    validate_limits(limits);
    const auto started = std::chrono::steady_clock::now();
    const auto millis = [](auto duration)
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(duration);
    };
    detail::Tree tree(state, config);
    int depth = 0;
    const auto report = [&](std::chrono::steady_clock::time_point now)
    {
        on_progress({
            .depth = depth,
            .visits = tree.visits(),
            .root_value = tree.root_value(),
            .pv = tree.principal_variation(),
            .time = millis(now - started),
        });
    };
    if (state.is_terminal())
    {
        if (on_progress)
        {
            report(std::chrono::steady_clock::now());
        }
        return tree.result();
    }

    const int max_visits = limits.visits == 0 ? std::numeric_limits<int>::max() - 1 : limits.visits;
    const int width = std::min(limits.batch_size, max_visits);
    const bool depth_only = limits.depth > 0 && limits.visits == 0 && limits.time.count() == 0;
    int max_depth = limits.depth;
    if (depth_only && state.config().max_plies > 0)
    {
        // A depth-only search cannot extend beyond a game-ending ply limit.
        max_depth = std::min(max_depth, state.config().max_plies - static_cast<int>(state.ply()));
    }
    const auto can_select = [&]()
    {
        return (max_depth == 0 || depth < max_depth) &&
               (limits.time.count() == 0 || millis(std::chrono::steady_clock::now() - started) < limits.time);
    };
    const auto can_start_batch = [&]()
    {
        return tree.can_select() && tree.visits() < max_visits && (limits.stop == nullptr || !limits.stop->is_set()) && can_select();
    };
    const auto feature_length = static_cast<std::size_t>(nn::FEATURE_PLANES) * state.config().size * state.config().size;
    const auto policy_length = static_cast<std::size_t>(nn::policy_size(state.config().size));
    std::vector<float> features(width * feature_length);
    std::vector<std::uint8_t> masks(width * policy_length);
    std::vector<float> logits(width * policy_length);
    std::vector<float> probs(static_cast<std::size_t>(width) * nn::VALUE_CATEGORIES);
    detail::Batch batch;
    batch.reserve(width);
    const auto evaluate_batch = [&]()
    {
        auto policy_out = std::span(logits).first(batch.size() * policy_length);
        auto value_out = std::span(probs).first(batch.size() * nn::VALUE_CATEGORIES);
        evaluate(batch.input(features, masks), policy_out, value_out);
        batch.submit(policy_out, value_out);
    };

    // Always evaluate the root so cancellation can return a policy-based fallback.
    tree.reserve(1);
    batch.add(tree, tree.select().node, state, features, masks);
    evaluate_batch();

    auto last_progress = started;
    while (can_start_batch())
    {
        if (on_progress)
        {
            const auto now = std::chrono::steady_clock::now();
            if (millis(now - last_progress) >= limits.progress_interval)
            {
                report(now);
                last_progress = std::chrono::steady_clock::now();
                if (!can_start_batch())
                {
                    break;
                }
            }
        }
        const int attempts = std::min(width, max_visits - tree.visits());
        // Only completed visits can have allocated nodes at a batch boundary.
        tree.reserve(1 + tree.visits() + attempts);
        for (int attempt = 0; attempt < attempts && can_select(); ++attempt)
        {
            // Revisiting a terminal leaf cannot advance a depth-only search.
            const auto selection = tree.select(!depth_only);
            if (!selection.progressed)
            {
                break;
            }
            depth = std::max(depth, selection.depth);
            if (selection.leaf)
            {
                batch.add(tree, selection.node, *selection.leaf, features, masks);
            }
        }
        if (!batch.empty())
        {
            evaluate_batch();
        }
    }
    if (on_progress)
    {
        report(std::chrono::steady_clock::now());
    }
    return tree.result();
}

} /* end namespace quoridor::mcts */
