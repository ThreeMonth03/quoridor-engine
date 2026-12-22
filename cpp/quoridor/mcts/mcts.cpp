#include <quoridor/mcts/race.hpp>
#include <quoridor/mcts/tree.hpp>

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace quoridor::mcts::detail
{
namespace
{

constexpr double ROOT_NOISE_CONCENTRATION = 10.0;
constexpr float ROOT_NOISE_FRACTION = 0.25F;
constexpr int MIN_VARIATION_VISITS = 4;
// Each of the likeliest root moves gets at least this fraction of a multi-line search.
constexpr int LINE_VISIT_DIVISOR = 16;

seat_values_type outcome_value(const GameState & state, int winner)
{
    if (state.config().players == 2)
    {
        const auto value = winner == -1 ? 0.0F : (winner == 0 ? 1.0F : -1.0F);
        return {value, -value, 0.0F, 0.0F};
    }
    seat_values_type values{};
    if (winner == -1)
    {
        values.fill(0.25F);
    }
    else
    {
        values[winner] = 1.0F;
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

Tree::Tree(const GameState & state, SearchConfig config, RaceCache * races)
    : m_state(state)
    , m_config(config)
    , m_races(races)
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
    m_wide_edges.clear();
    m_noise_rng = noise_rng;
    m_gumbel.reset();
    m_root_evaluation = state.is_terminal() ? outcome_value(state, state.winner()) : seat_values_type{};
}

void Tree::reset_gumbel(const GameState & state, std::mt19937_64 & rng, int budget, int action_limit)
{
    reset(state, nullptr);
    m_gumbel.emplace(GumbelRoot{.rng = &rng, .budget = budget, .action_limit = action_limit});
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

void Tree::widen_root(int count)
{
    const auto children = edges(0);
    m_wide_edges.resize(children.size());
    std::iota(m_wide_edges.begin(), m_wide_edges.end(), 0);
    std::ranges::stable_sort(m_wide_edges, std::greater{}, [&](int index)
                             { return children[index].prior; });
    m_wide_edges.resize(std::min<std::size_t>(count, m_wide_edges.size()));
}

int Tree::select_wide_edge(bool allow_collisions) const
{
    const int quota = (visits() + pending_visits()) / LINE_VISIT_DIVISOR;
    const auto children = edges(0);
    const auto lacks_visits = [&](int index)
    {
        const int child = children[index].child;
        if (child == -1)
        {
            return quota > 0;
        }
        const auto & entry = m_nodes[child];
        const bool selectable = !entry.blocked && (!entry.waiting || allow_collisions);
        return selectable && entry.visits + entry.pending < quota;
    };
    const auto found = std::ranges::find_if(m_wide_edges, lacks_visits);
    return found == m_wide_edges.end() ? -1 : *found;
}

int Tree::select_edge(int node, int player, bool allow_collisions) const
{
    if (const int wide = node == 0 ? select_wide_edge(allow_collisions) : -1; wide != -1)
    {
        return wide;
    }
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
            if (child.blocked || (child.waiting && !allow_collisions))
            {
                continue;
            }
            visits = child.visits + child.pending;
            // Pending visits count in full for exploration and as partial losses for value.
            const float loss = m_config.virtual_loss * static_cast<float>(child.pending);
            const float value_visits = m_config.virtual_loss == 1.0F ? static_cast<float>(visits) : static_cast<float>(child.visits) + loss;
            if (value_visits > 0.0F)
            {
                value = (child.value_sum[player] - loss) / value_visits;
            }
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

Selection Tree::select(bool revisit_exact, bool allow_collisions)
{
    while (can_select())
    {
        GameState state = m_state;
        int node = 0;
        int depth = 0;
        while (m_nodes[node].edge_count != 0 && !m_nodes[node].waiting)
        {
            const int index = node == 0 && m_gumbel ? select_gumbel_edge(*m_gumbel) : select_edge(node, state.current_player(), allow_collisions);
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
                m_nodes.push_back({.parent = node, .race_winner = std::nullopt});
            }
            node = edge.child;
            ++depth;
        }
        if (m_nodes[node].blocked)
        {
            // Retry from the root with this exhausted branch excluded.
            continue;
        }
        auto & entry = m_nodes[node];
        if (entry.waiting)
        {
            change_pending(node, 1);
            return {.leaf = std::nullopt, .node = node, .depth = depth, .progressed = true, .collided = true};
        }
        if (m_races != nullptr && entry.visits == 0 && is_pawn_race(state))
        {
            entry.race_winner = m_races->result(state).winner;
        }
        if (state.is_terminal() || entry.race_winner)
        {
            backup(node, outcome_value(state, entry.race_winner.value_or(state.winner())), false);
            entry.blocked = !revisit_exact;
            advance_gumbel_phase();
            return {.leaf = std::nullopt, .depth = depth, .progressed = true};
        }
        open_edges(node, state);
        entry.waiting = true;
        change_pending(node, 1);
        return {.leaf = state, .node = node, .depth = depth, .progressed = true};
    }
    return {};
}

void Tree::change_pending(int node, int delta)
{
    for (int ancestor = node; ancestor != -1; ancestor = m_nodes[ancestor].parent)
    {
        m_nodes[ancestor].pending += delta;
    }
}

void Tree::clear_collision(int node)
{
    change_pending(node, -1);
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

void Tree::start_gumbel(GumbelRoot & root, std::span<const float> logits, float maximum)
{
    const auto children = edges(0);
    const auto legal_count = static_cast<int>(children.size());
    root.count = std::min({legal_count, root.action_limit, std::max(1, root.budget)});
    std::uniform_real_distribution<double> draw;
    for (int index = 0; index < legal_count; ++index)
    {
        // Shifting logits preserves the ranking and keeps the Gumbel term representable.
        const double logit = std::isfinite(maximum) ? static_cast<double>(logits[children[index].index]) - maximum : 0.0;
        const double uniform = std::clamp(draw(*root.rng), std::numeric_limits<double>::min(), std::nextafter(1.0, 0.0));
        root.logits[index] = logit;
        root.candidates[index] = {.edge = index, .noisy_logit = logit - std::log(-std::log(uniform))};
    }
    auto candidates = std::span(root.candidates).first(legal_count);
    std::ranges::partial_sort(candidates, candidates.begin() + root.count, std::ranges::greater{}, &GumbelCandidate::noisy_logit);
    schedule_gumbel_phase(root);
}

void Tree::schedule_gumbel_phase(GumbelRoot & root) const
{
    const int remaining = root.budget - visits();
    const int phases = std::max(1, std::bit_width(static_cast<unsigned>(root.count)) - 1);
    const int affordable = remaining / root.count;
    const int rounds = std::min(affordable, std::max(1, affordable / phases));
    root.visits_per_action += rounds;
    root.phase_end = visits() + rounds * root.count;
}

void Tree::advance_gumbel_phase()
{
    if (!m_gumbel || pending_visits() != 0 || visits() != m_gumbel->phase_end || visits() == m_gumbel->budget)
    {
        return;
    }
    auto & root = *m_gumbel;
    const auto children = edges(0);
    const auto values = gumbel_values();
    const auto score = [&](const GumbelCandidate & candidate)
    {
        return candidate.noisy_logit + scaled_completed_q(children[candidate.edge], values);
    };
    auto candidates = std::span(root.candidates).first(root.count);
    // Only compare actions with equal completed visits. If a whole round will
    // not fit, halve again with the same scores until the survivors fit.
    const int remaining = root.budget - visits();
    do
    {
        root.count /= 2;
    } while (root.count > remaining);
    std::ranges::partial_sort(candidates, candidates.begin() + root.count, std::ranges::greater{}, score);
    schedule_gumbel_phase(root);
}

int Tree::select_gumbel_edge(const GumbelRoot & root) const
{
    const auto children = edges(0);
    int best = -1;
    int fewest = root.visits_per_action;
    for (const auto & candidate : std::span(root.candidates).first(root.count))
    {
        const int child_index = children[candidate.edge].child;
        const auto * child = child_index == -1 ? nullptr : &m_nodes[child_index];
        const int started = child == nullptr ? 0 : child->visits + child->pending;
        if (started < fewest && (child == nullptr || (!child->blocked && !child->waiting)))
        {
            best = candidate.edge;
            fewest = started;
        }
    }
    return best;
}

Tree::GumbelValues Tree::gumbel_values() const
{
    const int player = m_state.current_player();
    const double raw_value = std::clamp(m_root_evaluation[player], -1.0F, 1.0F);
    int max_visits = 0;
    double visited_prior = 0.0;
    double weighted_value = 0.0;
    for (const auto & edge : edges(0))
    {
        const int count = visits(edge);
        if (count != 0)
        {
            max_visits = std::max(max_visits, count);
            visited_prior += edge.prior;
            const double value = static_cast<double>(m_nodes[edge.child].value_sum[player]) / count;
            weighted_value += edge.prior * std::clamp(value, -1.0, 1.0);
        }
    }
    // Appendix D, equation 33: mix the raw value with the prior-weighted
    // mean of the visited Q values, using the total visits as the weight.
    const double mean = visited_prior > 0.0 ? weighted_value / visited_prior : std::clamp(root_value()[player], -1.0F, 1.0F);
    return {
        .mixed_value = (raw_value + visits() * mean) / (1.0 + visits()),
        .scale = (static_cast<double>(m_config.c_visit) + max_visits) * m_config.c_scale,
    };
}

double Tree::scaled_completed_q(const Edge & edge, GumbelValues values) const
{
    const int count = visits(edge);
    const double value = count == 0 ? values.mixed_value : static_cast<double>(m_nodes[edge.child].value_sum[m_state.current_player()]) / count;
    return values.scale * std::clamp(value, -1.0, 1.0);
}

int Tree::best_gumbel_edge(const GumbelRoot & root) const
{
    const auto children = edges(0);
    const auto candidates = std::span(root.candidates).first(root.count);
    const auto values = gumbel_values();
    const auto score = [&](const GumbelCandidate & candidate)
    {
        return candidate.noisy_logit + scaled_completed_q(children[candidate.edge], values);
    };
    return std::ranges::max_element(candidates, std::ranges::less{}, score)->edge;
}

void Tree::write_gumbel_policy(const GumbelRoot & root, std::span<float> policy) const
{
    const auto children = edges(0);
    if (visits() == 0)
    {
        for (const auto & edge : children)
        {
            policy[edge.index] = edge.prior;
        }
        return;
    }
    const auto values = gumbel_values();
    std::array<double, ActionList::CAPACITY> scores;
    double maximum = -std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < children.size(); ++index)
    {
        scores[index] = root.logits[index] + scaled_completed_q(children[index], values);
        maximum = std::max(maximum, scores[index]);
    }
    double total = 0.0;
    auto legal_scores = std::span(scores).first(children.size());
    for (auto & score : legal_scores)
    {
        score = std::exp(score - maximum);
        total += score;
    }
    for (std::size_t index = 0; index < children.size(); ++index)
    {
        policy[children[index].index] = static_cast<float>(scores[index] / total);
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
        if (m_gumbel)
        {
            start_gumbel(*m_gumbel, logits, maximum);
        }
    }
    m_nodes[node].waiting = false;
    backup(node, values, true);
    advance_gumbel_phase();
}

void Tree::cancel_evaluation(int node)
{
    auto & entry = m_nodes[node];
    // Cancel in reverse order so each leaf's edges are at the end.
    assert(entry.waiting && m_edges.size() == entry.edge_begin + entry.edge_count);
    m_edges.resize(entry.edge_begin);
    entry.edge_count = 0;
    entry.waiting = false;
    for (int ancestor = node; ancestor != -1; ancestor = m_nodes[ancestor].parent)
    {
        --m_nodes[ancestor].pending;
        m_nodes[ancestor].blocked = false;
    }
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
                                               { return preferred_edge(second, first); });
    return best == children.end() ? -1 : static_cast<int>(best - children.begin());
}

bool Tree::preferred_edge(const Edge & first, const Edge & second) const
{
    return visits(first) == visits(second) ? first.prior > second.prior : visits(first) > visits(second);
}

Action Tree::best_action() const
{
    const int best = m_gumbel ? best_gumbel_edge(*m_gumbel) : most_visited(0);
    return nn::index_to_action(m_state, edges(0)[best].index);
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
    std::ranges::fill(policy, 0.0F);
    if (m_gumbel)
    {
        write_gumbel_policy(*m_gumbel, policy);
        return;
    }
    const auto total = static_cast<float>(visits());
    for (const auto & edge : edges(0))
    {
        policy[edge.index] = static_cast<float>(visits(edge)) / total;
    }
}

std::vector<Action> Tree::principal_variation() const
{
    return principal_variation(m_gumbel && m_gumbel->count != 0 ? best_gumbel_edge(*m_gumbel) : most_visited(0));
}

std::vector<Action> Tree::principal_variation(int root_edge) const
{
    std::vector<Action> pv;
    GameState state = m_state;
    for (int node = 0; node != -1;)
    {
        const int best = node == 0 ? root_edge : most_visited(node);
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

std::vector<SearchLine> Tree::ranked_lines(int count) const
{
    const auto children = edges(0);
    std::vector<int> order(children.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::stable_sort(order, [&](int first, int second)
                             { return preferred_edge(children[first], children[second]); });
    std::vector<SearchLine> lines;
    for (const int index : std::span(order).first(std::min<std::size_t>(count, order.size())))
    {
        const auto & edge = children[index];
        const int samples = visits(edge);
        if (!lines.empty() && samples < MIN_VARIATION_VISITS)
        {
            break;
        }
        std::optional<seat_values_type> value;
        if (samples > 0)
        {
            value = m_nodes[edge.child].value_sum;
            for (auto & share : *value)
            {
                share /= static_cast<float>(samples);
            }
        }
        lines.push_back({.pv = principal_variation(index), .value = value, .visits = samples});
    }
    if (lines.size() > 2)
    {
        // Visits choose the alternatives, but the minimum share makes them a poor order.
        std::ranges::stable_sort(std::span(lines).subspan(1), std::greater{}, [player = m_state.current_player()](const SearchLine & line)
                                 { return (*line.value)[player]; });
    }
    return lines;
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

void Batch::cancel()
{
    while (!m_pending.empty())
    {
        const auto & pending = m_pending.back();
        pending.tree->cancel_evaluation(pending.node);
        m_pending.pop_back();
    }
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
    if (!std::isfinite(c_visit) || c_visit < 0.0F || !std::isfinite(c_scale) || c_scale < 0.0F)
    {
        throw std::invalid_argument("c_visit and c_scale must be finite and nonnegative");
    }
    if (!std::isfinite(virtual_loss) || virtual_loss < 0.0F || virtual_loss > 1.0F)
    {
        throw std::invalid_argument("virtual_loss must be finite and in [0, 1]");
    }
    if (collision_limit < -1 || batch_visit_divisor < 0)
    {
        throw std::invalid_argument("collision_limit must be at least -1 and batch_visit_divisor must be nonnegative");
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
    if (limits.lines < 0)
    {
        throw std::invalid_argument("lines must be nonnegative");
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
    thread_local detail::RaceCache races;
    if (detail::is_pawn_race(state))
    {
        const auto action = races.best_action(state);
        SearchResult result{
            .best_action = action,
            .visit_counts = std::vector<int>(nn::policy_size(state.config().size)),
            .root_value = detail::outcome_value(state, races.result(state).winner),
            .pv = {action},
        };
        if (on_progress)
        {
            SearchProgress progress{.depth = 1, .visits = 0, .root_value = result.root_value, .pv = result.pv, .time = millis(std::chrono::steady_clock::now() - started)};
            if (limits.lines > 0)
            {
                progress.lines.push_back({.pv = result.pv, .value = result.root_value, .visits = 0});
            }
            on_progress(progress);
        }
        return result;
    }
    detail::Tree tree(state, config, &races);
    int depth = 0;
    const auto report = [&](std::chrono::steady_clock::time_point now)
    {
        on_progress({
            .depth = depth,
            .visits = tree.visits(),
            .root_value = tree.root_value(),
            .pv = tree.principal_variation(),
            .time = millis(now - started),
            .lines = limits.lines > 0 ? tree.ranked_lines(limits.lines) : std::vector<SearchLine>{},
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
        return (limits.stop == nullptr || !limits.stop->is_set()) &&
               (max_depth == 0 || depth < max_depth) &&
               (limits.time.count() == 0 || millis(std::chrono::steady_clock::now() - started) < limits.time);
    };
    const auto can_start_batch = [&]()
    {
        return tree.can_select() && tree.visits() < max_visits && can_select();
    };
    const auto feature_length = static_cast<std::size_t>(nn::FEATURE_PLANES) * state.config().size * state.config().size;
    const auto policy_length = static_cast<std::size_t>(nn::policy_size(state.config().size));
    std::vector<float> features(width * feature_length);
    std::vector<std::uint8_t> masks(width * policy_length);
    std::vector<float> logits(width * policy_length);
    std::vector<float> probs(static_cast<std::size_t>(width) * nn::VALUE_CATEGORIES);
    detail::Batch batch;
    batch.reserve(width);
    const bool allow_collisions = config.collision_limit >= 0;
    std::vector<int> collisions;
    if (allow_collisions)
    {
        collisions.reserve(std::min(static_cast<std::size_t>(width), static_cast<std::size_t>(config.collision_limit) + 1));
    }
    const auto evaluate_batch = [&]()
    {
        auto policy_out = std::span(logits).first(batch.size() * policy_length);
        auto value_out = std::span(probs).first(batch.size() * nn::VALUE_CATEGORIES);
        try
        {
            evaluate(batch.input(features, masks), policy_out, value_out);
            batch.submit(policy_out, value_out);
        }
        catch (...)
        {
            batch.cancel();
            assert(tree.pending_visits() == 0);
            throw;
        }
    };

    // Always evaluate the root so a stopped search can return a policy-based fallback.
    tree.reserve(1);
    batch.add(tree, tree.select().node, state, features, masks);
    evaluate_batch();
    if (limits.lines > 1)
    {
        tree.widen_root(limits.lines);
    }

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
        const int ramp_width = config.batch_visit_divisor > 0 ? std::max(8, tree.visits() / config.batch_visit_divisor) : width;
        const int attempts = std::min({width, max_visits - tree.visits(), ramp_width});
        // Only completed visits can have allocated nodes at a batch boundary.
        tree.reserve(1 + tree.visits() + attempts);
        for (int attempt = 0; attempt < attempts && can_select(); ++attempt)
        {
            // Revisiting an exact leaf cannot advance a depth-only search.
            const auto selection = tree.select(!depth_only, allow_collisions);
            if (!selection.progressed)
            {
                break;
            }
            depth = std::max(depth, selection.depth);
            if (selection.leaf)
            {
                batch.add(tree, selection.node, *selection.leaf, features, masks);
            }
            if (selection.collided)
            {
                collisions.push_back(selection.node);
                // Finish the batch once collisions exceed the limit.
                if (std::cmp_greater(collisions.size(), config.collision_limit))
                {
                    break;
                }
            }
        }
        for (const int node : collisions)
        {
            tree.clear_collision(node);
        }
        collisions.clear();
        if (!batch.empty())
        {
            evaluate_batch();
        }
        assert(tree.pending_visits() == 0);
    }
    if (on_progress)
    {
        report(std::chrono::steady_clock::now());
    }
    return tree.result();
}

} /* end namespace quoridor::mcts */
