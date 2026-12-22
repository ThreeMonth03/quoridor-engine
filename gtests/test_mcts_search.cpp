#include <quoridor/mcts/mcts.hpp>
#include <quoridor/mcts/tree.hpp>

#include <quoridor/nn/encoding.hpp>
#include <quoridor/rules/notation.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <numeric>
#include <string_view>

namespace quoridor
{
namespace
{

class ExactEvaluator
{
public:
    ExactEvaluator() = default;
    ExactEvaluator(const ExactEvaluator &) = delete;
    ExactEvaluator(ExactEvaluator &&) = delete;
    ExactEvaluator & operator=(const ExactEvaluator &) = delete;
    ExactEvaluator & operator=(ExactEvaluator &&) = delete;
    ~ExactEvaluator() = default;

    int solve(const GameState & state);
    void evaluate(const mcts::EvaluationBatch & batch, std::span<float> logits, std::span<float> probs);

private:
    using position_key_type = std::array<int, 8>;
    std::map<position_key_type, int> m_solved;
}; /* end class ExactEvaluator */

int ExactEvaluator::solve(const GameState & state)
{
    if (state.is_terminal())
    {
        return state.winner() == -1 ? 0 : (state.winner() == state.current_player() ? 1 : -1);
    }
    // Only 3x3 boards are used. Including the ply makes the graph acyclic up to the draw limit.
    const position_key_type key{
        static_cast<int>(state.ply()),
        state.current_player(),
        state.pawn_square(0),
        state.pawn_square(1),
        state.walls_remaining(0),
        state.walls_remaining(1),
        static_cast<int>(state.placed_walls().horizontal),
        static_cast<int>(state.placed_walls().vertical),
    };
    const auto found = m_solved.find(key);
    if (found != m_solved.end())
    {
        return found->second;
    }
    ActionList actions;
    state.legal_actions(actions);
    int best = -1;
    for (const auto action : actions)
    {
        auto child = state;
        child.apply(action);
        best = std::max(best, -solve(child));
    }
    m_solved.emplace(key, best);
    return best;
}

void ExactEvaluator::evaluate(const mcts::EvaluationBatch & batch, std::span<float> logits, std::span<float> probs)
{
    std::ranges::fill(logits, 0.0F);
    std::ranges::fill(probs, 0.0F);
    for (std::size_t row = 0; row < batch.states.size(); ++row)
    {
        const auto & state = batch.states[row];
        const int value = solve(state);
        const int winner = value == 0 ? -1 : (value == 1 ? state.current_player() : 1 - state.current_player());
        probs[row * nn::VALUE_CATEGORIES + nn::value_index(state, winner)] = 1.0F;
    }
}

void expect_legal_result(GameState state, const mcts::SearchResult & result, int visits)
{
    ASSERT_TRUE(result.best_action.has_value());
    ASSERT_FALSE(result.pv.empty());
    EXPECT_EQ(*result.best_action, result.pv.front());
    EXPECT_EQ(std::accumulate(result.visit_counts.begin(), result.visit_counts.end(), 0), visits);
    std::vector<std::uint8_t> mask(result.visit_counts.size());
    nn::encode_policy_mask(state, mask);
    for (std::size_t index = 0; index < mask.size(); ++index)
    {
        if (mask[index] == 0)
        {
            EXPECT_EQ(result.visit_counts[index], 0);
        }
    }
    for (const auto action : result.pv)
    {
        ASSERT_TRUE(state.is_legal(action));
        state.apply(action);
    }
}

TEST(MctsSearch, FindsUniqueNonterminalForcedWinsWithExactValues)
{
    for (const int walls : {0, 1})
    {
        SCOPED_TRACE(walls);
        auto state = GameState::initial({.size = 3, .players = 2, .walls = walls, .max_plies = 10});
        state.apply_checked(parse_action("a1", 3));
        if (walls == 0)
        {
            state.apply_checked(parse_action("c3", 3));
        }
        ExactEvaluator exact;
        ActionList legal;
        state.legal_actions(legal);
        ActionList winning;
        for (const auto action : legal)
        {
            auto child = state;
            child.apply(action);
            if (exact.solve(child) == -1)
            {
                EXPECT_FALSE(child.is_terminal());
                winning.push_back(action);
            }
        }
        ASSERT_EQ(winning.size(), 1U);
        EXPECT_EQ(format_action(winning[0], 3), walls == 0 ? "a2" : "b2");
        const auto result = mcts::search(state, {.visits = 160}, [&exact](const auto & batch, auto logits, auto probs)
                                         { exact.evaluate(batch, logits, probs); });
        EXPECT_EQ(result.best_action, winning[0]);
        expect_legal_result(state, result, walls == 0 ? 0 : 160);
    }
}

TEST(MctsSearch, UniformBatchesAreDeterministicAndLegal)
{
    std::size_t widest_batch = 0;
    const mcts::evaluator_type uniform = [&widest_batch](const auto & batch, auto logits, auto probs)
    {
        widest_batch = std::max(widest_batch, batch.states.size());
        std::ranges::fill(logits, 0.0F);
        std::ranges::fill(probs, 0.0F);
        for (std::size_t row = 0; row < batch.states.size(); ++row)
        {
            const auto & state = batch.states[row];
            EXPECT_FALSE(state.is_terminal());
            EXPECT_FALSE(state.config().players == 2 && state.walls_remaining(0) == 0 && state.walls_remaining(1) == 0);
            const auto stride = static_cast<std::size_t>(nn::policy_size(state.config().size));
            std::vector<std::uint8_t> mask(stride);
            nn::encode_policy_mask(state, mask);
            EXPECT_TRUE(std::ranges::equal(batch.legal_mask.subspan(row * stride, stride), mask));
            probs[row * nn::VALUE_CATEGORIES + nn::value_index(state, -1)] = 1.0F;
        }
    };

    for (const int players : {2, 4})
    {
        auto state = GameState::initial({.size = 5, .players = players, .walls = 2, .max_plies = 20});
        while (!state.is_terminal())
        {
            const auto first = mcts::search(state, {.visits = 37}, uniform);
            const auto second = mcts::search(state, {.visits = 37}, uniform);
            EXPECT_EQ(first.visit_counts, second.visit_counts);
            EXPECT_EQ(first.root_value, second.root_value);
            EXPECT_EQ(first.pv, second.pv);
            const bool race = players == 2 && state.walls_remaining(0) == 0 && state.walls_remaining(1) == 0;
            expect_legal_result(state, first, race ? 0 : 37);
            ASSERT_TRUE(first.best_action);
            state.apply_checked(*first.best_action);
        }
    }
    EXPECT_GT(widest_batch, 1U);
}

TEST(MctsSearch, MapsRelativeValuesAndTerminalDraws)
{
    for (const int players : {2, 4})
    {
        auto state = GameState::initial({.size = 5, .players = players, .walls = 1, .max_plies = 2});
        const mcts::evaluator_type evaluate = [](const auto & batch, auto logits, auto probs)
        {
            ASSERT_EQ(batch.states.size(), 1U);
            std::ranges::fill(logits, 0.0F);
            std::ranges::fill(probs, 0.0F);
            probs[0] = 0.75F;
            probs[nn::value_index(batch.states.front(), -1)] = 0.25F;
        };
        const auto result = mcts::search(state, {.visits = 1}, evaluate);
        if (players == 2)
        {
            EXPECT_EQ(result.root_value, (mcts::seat_values_type{-0.75F, 0.75F, 0.0F, 0.0F}));
        }
        else
        {
            EXPECT_EQ(result.root_value, (mcts::seat_values_type{0.0625F, 0.8125F, 0.0625F, 0.0625F}));
        }
        ASSERT_TRUE(result.best_action);
        state.apply_checked(*result.best_action);
        auto calls = 0;
        const auto draw = mcts::search(state, {.visits = 23}, [&](const auto & batch, auto logits, auto probs)
                                       {
                                           ++calls;
                                           evaluate(batch, logits, probs); });
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(draw.root_value, (players == 2 ? mcts::seat_values_type{} : mcts::seat_values_type{0.25F, 0.25F, 0.25F, 0.25F}));
        expect_legal_result(state, draw, 23);
        ASSERT_TRUE(draw.best_action);
        state.apply_checked(*draw.best_action);
        const auto terminal = mcts::search(state, {.visits = 1}, {});
        EXPECT_FALSE(terminal.best_action);
        EXPECT_TRUE(terminal.pv.empty());
        EXPECT_EQ(terminal.root_value, draw.root_value);
    }
}

TEST(MctsSearch, SelectsUsingTheSeatToMoveInFourPlayerPositions)
{
    const auto state = GameState::initial({.size = 5, .players = 4, .walls = 0});
    const auto root_move = parse_action("c2", 5);
    const auto reply = parse_action("b3", 5);
    const mcts::evaluator_type evaluate = [&](const auto & batch, auto logits, auto probs)
    {
        ASSERT_EQ(batch.states.size(), 1U);
        const auto & leaf = batch.states.front();
        std::ranges::fill(logits, 0.0F);
        std::ranges::fill(probs, 0.0F);
        if (leaf.ply() == 0)
        {
            std::ranges::fill(logits, -std::numeric_limits<float>::infinity());
            logits[nn::action_to_index(leaf, root_move)] = 0.0F;
        }
        const int winner = leaf.ply() < 2 ? -1 : (leaf.pawn_square(1) == reply.square ? 1 : 0);
        probs[nn::value_index(leaf, winner)] = 1.0F;
    };
    const auto result = mcts::search(state, {.visits = 20, .batch_size = 1}, evaluate, {.c_puct = 3.0F, .fpu_reduction = 0.0F});
    expect_legal_result(state, result, 20);
    ASSERT_GE(result.pv.size(), 2U);
    EXPECT_EQ(result.pv[0], root_move);
    EXPECT_EQ(result.pv[1], reply);
    EXPECT_GT(result.root_value[1], result.root_value[0]);
}

TEST(MctsSearch, SearchesAForcedPassWhenAllLogitsAreNegativeInfinity)
{
    auto state = GameState::initial({.size = 3, .players = 4, .walls = 1, .max_plies = 5});
    for (const auto notation : {"b1v", "b2", "a1v", "c3"})
    {
        state.apply_checked(parse_action(notation, 3));
    }
    const auto result = mcts::search(state, {.visits = 12}, [](const auto & batch, auto logits, auto probs)
                                     {
                                         ASSERT_EQ(batch.states.size(), 1U);
                                         std::ranges::fill(logits, -std::numeric_limits<float>::infinity());
                                         std::ranges::fill(probs, 0.0F);
                                         probs[nn::value_index(batch.states.front(), -1)] = 1.0F; });
    expect_legal_result(state, result, 12);
    EXPECT_EQ(result.best_action, parse_action("pass", 3));
}

TEST(MctsSearch, CombinedLimitsStopAtVisitsOrDepthWithoutOvershooting)
{
    using namespace std::chrono_literals;
    const auto state = GameState::initial({.size = 5, .players = 2, .walls = 2});
    const mcts::evaluator_type evaluate = [](const auto & batch, auto logits, auto probs)
    {
        std::ranges::fill(logits, 0.0F);
        std::ranges::fill(probs, 0.0F);
        for (std::size_t row = 0; row < batch.states.size(); ++row)
        {
            probs[row * nn::VALUE_CATEGORIES + nn::value_index(batch.states[row], -1)] = 1.0F;
        }
    };
    for (const int depth : {1, 4})
    {
        int progress_calls = 0;
        const int expected_visits = depth == 1 ? 1 : 7;
        const auto result = mcts::search(state, {.visits = 7, .time = 1h, .depth = depth, .progress_interval = 1h}, evaluate, {}, [&](const auto & progress)
                                         {
                                             ++progress_calls;
                                             EXPECT_EQ(progress.visits, expected_visits);
                                             EXPECT_EQ(progress.depth, 1); });
        EXPECT_EQ(progress_calls, 1);
        expect_legal_result(state, result, expected_visits);
    }

    const auto draw_in_one = GameState::initial({.size = 5, .players = 2, .walls = 1, .max_plies = 1});
    expect_legal_result(draw_in_one, mcts::search(draw_in_one, {.depth = 3}, evaluate), 1);
    expect_legal_result(draw_in_one, mcts::search(draw_in_one, {.visits = 4, .depth = 3}, evaluate), 4);
}

TEST(MctsSearch, CancellingAnEvaluationClearsTheWaitingPath)
{
    const auto state = GameState::initial({.size = 3, .players = 2, .walls = 1});
    mcts::detail::Tree tree(state, {.c_puct = 0.0F, .fpu_reduction = 2.0F, .virtual_loss = 0.3F});
    mcts::detail::Batch batch;
    tree.reserve(2);
    batch.reserve(1);
    const auto root = tree.select();
    ASSERT_TRUE(root.leaf);
    std::array<float, static_cast<std::size_t>(nn::FEATURE_PLANES) * 9> features{};
    std::vector<std::uint8_t> mask(nn::policy_size(3));
    const std::vector<float> logits(mask.size());
    const std::array<float, nn::VALUE_CATEGORIES> probs{0.0F, 0.0F, 0.0F, 0.0F, 1.0F};
    batch.add(tree, root.node, *root.leaf, features, mask);
    batch.submit(logits, probs);

    const auto leaf = tree.select(true, true);
    ASSERT_TRUE(leaf.leaf);
    batch.add(tree, leaf.node, *leaf.leaf, features, mask);
    const auto collision = tree.select(true, true);
    ASSERT_TRUE(collision.collided);
    EXPECT_EQ(collision.node, leaf.node);
    EXPECT_EQ(tree.pending_visits(), 2);
    EXPECT_EQ(tree.visits(), 0);
    tree.clear_collision(collision.node);
    EXPECT_EQ(tree.pending_visits(), 1);
    batch.cancel();
    EXPECT_TRUE(batch.empty());
    EXPECT_EQ(tree.pending_visits(), 0);
    EXPECT_EQ(tree.visits(), 0);

    const auto retry = tree.select(true, true);
    ASSERT_TRUE(retry.leaf);
    EXPECT_EQ(retry.node, leaf.node);
    batch.add(tree, retry.node, *retry.leaf, features, mask);
    batch.submit(logits, probs);
    EXPECT_EQ(tree.pending_visits(), 0);
    expect_legal_result(state, tree.result(), 1);
}

TEST(MctsSearch, DepthOnlySearchContinuesPastAShallowTerminalLeaf)
{
    auto state = GameState::initial({.size = 3, .players = 2, .walls = 1});
    for (const auto move : {"a1", "c3", "a2", "b3"})
    {
        state.apply_checked(parse_action(move, 3));
    }
    const auto win = nn::action_to_index(state, parse_action("a3", 3));
    const mcts::evaluator_type evaluate = [win](const auto & batch, auto logits, auto probs)
    {
        std::ranges::fill(logits, 0.0F);
        std::ranges::fill(probs, 0.0F);
        for (std::size_t row = 0; row < batch.states.size(); ++row)
        {
            const auto & leaf = batch.states[row];
            probs[row * nn::VALUE_CATEGORIES + nn::value_index(leaf, -1)] = 1.0F;
            if (leaf.ply() == 4)
            {
                std::ranges::fill(logits, -std::numeric_limits<float>::infinity());
                logits[win] = 0.0F;
            }
        }
    };
    mcts::SearchStop stop;
    int depth = -1;
    int visits = -1;
    const auto result = mcts::search(state, {.depth = 2, .stop = &stop, .progress_interval = std::chrono::milliseconds(1)}, evaluate, {}, [&](const auto & progress)
                                     {
                                         depth = progress.depth;
                                         visits = progress.visits;
                                         if (visits > 10)
                                         {
                                             stop.set();
                                         } });
    EXPECT_EQ(depth, 2);
    EXPECT_EQ(result.visit_counts[win], 1);
    expect_legal_result(state, result, visits);
}

} /* end anonymous namespace */
} /* end namespace quoridor */
