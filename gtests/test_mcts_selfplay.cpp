#include <quoridor/mcts/selfplay.hpp>
#include <quoridor/mcts/tree.hpp>
#include <quoridor/nn/encoding.hpp>
#include <quoridor/rules/notation.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>

namespace quoridor
{
namespace
{

void evaluate_gumbel_root(mcts::detail::Tree & tree, std::span<const float> logits, const std::array<float, 5> & probs = {0, 0, 0, 0, 1})
{
    const auto root = tree.select();
    ASSERT_EQ(root.node, 0);
    ASSERT_TRUE(root.leaf);
    tree.evaluate(root.node, *root.leaf, logits, probs);
}

TEST(GumbelRoot, SamplesDistinctLegalActionsBySeed)
{
    constexpr int SIZE = 5;
    constexpr int CANDIDATES = 5;
    const auto state = GameState::initial({.size = SIZE, .walls = 2, .max_plies = 1});
    std::array<float, nn::policy_size(SIZE)> logits{};
    const int favored = nn::action_to_index(state, parse_action("c2", SIZE));
    logits[favored] = 1000.0F;
    const auto draw = [&](std::uint64_t seed)
    {
        std::mt19937_64 rng(seed);
        mcts::detail::Tree tree(state, {});
        tree.reserve(1 + CANDIDATES);
        tree.reset_gumbel(state, rng, CANDIDATES, CANDIDATES);
        evaluate_gumbel_root(tree, logits);
        for (int visit = 0; visit < CANDIDATES; ++visit)
        {
            EXPECT_TRUE(tree.select().progressed);
        }
        return tree.result().visit_counts;
    };

    const auto first = draw(17);
    EXPECT_EQ(first, draw(17));
    EXPECT_NE(first, draw(23));
    EXPECT_EQ(std::accumulate(first.begin(), first.end(), 0), CANDIDATES);
    EXPECT_EQ(std::ranges::count(first, 1), CANDIDATES);
    EXPECT_EQ(first[favored], 1);
    std::array<std::uint8_t, logits.size()> mask{};
    nn::encode_policy_mask(state, mask);
    for (std::size_t index = 0; index < mask.size(); ++index)
    {
        EXPECT_LE(first[index], mask[index]);
    }
}

TEST(GumbelRoot, HalvesSurvivorsAndSpendsTheFullBudget)
{
    constexpr int SIZE = 5;
    const auto state = GameState::initial({.size = SIZE, .walls = 4, .max_plies = 1});
    const std::array<float, nn::policy_size(SIZE)> logits{};
    for (const int budget : {4, 16, 32, 33})
    {
        SCOPED_TRACE(budget);
        std::mt19937_64 rng(13);
        mcts::detail::Tree tree(state, {});
        tree.reserve(1 + budget);
        tree.reset_gumbel(state, rng, budget, 16);
        evaluate_gumbel_root(tree, logits);
        const auto check_phase = [&](int simulations, int survivors, int rounds)
        {
            const auto before = tree.result().visit_counts;
            for (int visit = 0; visit < simulations; ++visit)
            {
                ASSERT_TRUE(tree.select().progressed);
            }
            const auto after = tree.result().visit_counts;
            const int previous_max = *std::ranges::max_element(before);
            int changed = 0;
            for (std::size_t index = 0; index < after.size(); ++index)
            {
                const int added = after[index] - before[index];
                if (added != 0)
                {
                    ++changed;
                    EXPECT_EQ(added, rounds);
                    EXPECT_EQ(before[index], previous_max);
                }
            }
            EXPECT_EQ(changed, survivors);
        };
        const int initial = std::min(budget, 16);
        check_phase(initial, initial, 1);
        if (budget >= 32)
        {
            check_phase(8, 8, 1);
            check_phase(4, 4, 1);
            check_phase(4, 2, 2);
        }
        if (budget == 33)
        {
            check_phase(1, 1, 1);
        }
        EXPECT_EQ(tree.visits(), budget);
        EXPECT_FALSE(tree.select().progressed);
    }
}

TEST(GumbelRoot, WritesPriorWithoutVisitsAndUsesTheMixedValueAfterSearch)
{
    constexpr int SIZE = 5;
    const auto state = GameState::initial({.size = SIZE, .walls = 0});
    const auto low_value = parse_action("b1", SIZE);
    const auto high_value = parse_action("c2", SIZE);
    const auto unvisited = parse_action("d1", SIZE);
    const int low_index = nn::action_to_index(state, low_value);
    const int high_index = nn::action_to_index(state, high_value);
    const int unvisited_index = nn::action_to_index(state, unvisited);
    std::array<float, nn::policy_size(SIZE)> logits{};
    logits[high_index] = std::log(0.5F);
    logits[unvisited_index] = -7.0F;
    std::mt19937_64 rng(13);
    mcts::detail::Tree tree(state, {});
    tree.reserve(3);
    tree.reset_gumbel(state, rng, 2, 2);
    evaluate_gumbel_root(tree, logits, {0.625F, 0.375F, 0, 0, 0});

    std::array<std::uint8_t, logits.size()> mask{};
    std::array<float, logits.size()> policy{};
    nn::encode_policy_mask(state, mask);
    tree.write_policy(policy);
    const double prior_total = 1.5 + std::exp(-7.0);
    EXPECT_NEAR(policy[low_index], 1.0 / prior_total, 1e-7);
    EXPECT_NEAR(policy[high_index], 0.5 / prior_total, 1e-7);
    EXPECT_NEAR(policy[unvisited_index], std::exp(-7.0) / prior_total, 1e-9);
    EXPECT_NEAR(std::accumulate(policy.begin(), policy.end(), 0.0), 1.0, 1e-7);
    for (std::size_t index = 0; index < mask.size(); ++index)
    {
        if (mask[index] == 0)
        {
            EXPECT_EQ(policy[index], 0.0F);
        }
    }

    // Both candidates can be queued before any leaf value is backed up.
    const auto first = tree.select();
    const auto second = tree.select();
    ASSERT_TRUE(first.leaf);
    ASSERT_TRUE(second.leaf);
    EXPECT_EQ(tree.pending_visits(), 2);
    EXPECT_FALSE(tree.select().progressed);
    for (const auto & selection : {first, second})
    {
        const auto square = selection.leaf->pawn_square(0);
        ASSERT_TRUE(square == low_value.square || square == high_value.square);
        const float win = square == low_value.square ? 0.375F : 0.5625F;
        const std::array probs{1.0F - win, win, 0.0F, 0.0F, 0.0F};
        tree.evaluate(selection.node, *selection.leaf, logits, probs);
    }
    EXPECT_EQ(tree.visits(), 2);
    EXPECT_EQ(tree.best_action(), high_value);
    tree.write_policy(policy);
    // Q = [-0.25, 0.125]. The prior-weighted Q is -0.125, so the mixed value is 0.
    const double low_weight = std::exp(-51.0 * 0.25);
    const double high_weight = 0.5 * std::exp(51.0 * 0.125);
    const double unvisited_weight = std::exp(-7.0);
    const double total = low_weight + high_weight + unvisited_weight;
    EXPECT_NEAR(policy[low_index], low_weight / total, 1e-11);
    EXPECT_NEAR(policy[high_index], high_weight / total, 1e-7);
    EXPECT_NEAR(policy[unvisited_index], unvisited_weight / total, 1e-10);
    EXPECT_NEAR(std::accumulate(policy.begin(), policy.end(), 0.0), 1.0, 1e-7);
    for (std::size_t index = 0; index < mask.size(); ++index)
    {
        if (mask[index] == 0)
        {
            EXPECT_EQ(policy[index], 0.0F);
        }
    }
}

TEST(GumbelRoot, SpendsEveryVisitOnAForcedPass)
{
    constexpr int SIZE = 3;
    constexpr int BUDGET = 7;
    auto state = GameState::initial({.size = SIZE, .players = 4, .walls = 1, .max_plies = 5});
    for (const auto move : {"b1v", "b2", "a1v", "c3"})
    {
        state.apply_checked(parse_action(move, SIZE));
    }
    std::mt19937_64 rng(13);
    mcts::detail::Tree tree(state, {});
    tree.reserve(1 + BUDGET);
    tree.reset_gumbel(state, rng, BUDGET, 16);
    std::array<float, nn::policy_size(SIZE)> logits;
    logits.fill(-std::numeric_limits<float>::infinity());
    evaluate_gumbel_root(tree, logits);
    for (int visit = 0; visit < BUDGET; ++visit)
    {
        ASSERT_TRUE(tree.select().progressed);
    }
    EXPECT_EQ(tree.visits(), BUDGET);
    EXPECT_FALSE(tree.select().progressed);
    const auto pass = parse_action("pass", SIZE);
    EXPECT_EQ(tree.best_action(), pass);
    std::array<float, logits.size()> policy{};
    tree.write_policy(policy);
    EXPECT_EQ(policy[nn::action_to_index(state, pass)], 1.0F);
    EXPECT_EQ(std::accumulate(policy.begin(), policy.end(), 0.0F), 1.0F);
}

TEST(SelfPlayPool, FinishesGamesAcrossPartialBatchesAndLabelsDraws)
{
    constexpr int SIZE = 5;
    constexpr int GAMES = 4;
    constexpr int PLIES = 3;
    constexpr std::size_t WIDTH = 5;
    constexpr int POLICY_LENGTH = nn::policy_size(SIZE);
    const mcts::SelfPlayConfig config{
        .game = {.size = SIZE, .players = 4, .walls = 1, .max_plies = PLIES},
        .search = {},
        .full_visits = 15,
        .fast_visits = 4,
        .full_probability = 1.0F,
    };
    mcts::SelfPlayPool pool(config, GAMES, 7);
    std::vector<float> features(WIDTH * nn::FEATURE_PLANES * SIZE * SIZE);
    std::vector<std::uint8_t> masks(WIDTH * POLICY_LENGTH);
    std::vector<float> logits(WIDTH * POLICY_LENGTH);
    std::vector<float> probs(WIDTH * nn::VALUE_CATEGORIES);
    const auto draw = nn::value_index(GameState::initial(config.game), -1);
    for (std::size_t row = 0; row < WIDTH; ++row)
    {
        probs[row * nn::VALUE_CATEGORIES + draw] = 1.0F;
    }

    std::array<bool, GAMES> finished{};
    for (int batch = 0; batch < GAMES * PLIES * (config.full_visits + 1) && !pool.done(); ++batch)
    {
        const auto count = pool.collect(features, masks);
        if (count != 0)
        {
            pool.submit(std::span(logits).first(count * POLICY_LENGTH), std::span(probs).first(count * nn::VALUE_CATEGORIES));
        }
        for (const auto & result : pool.take_results())
        {
            ASSERT_GE(result.game_id, 0);
            ASSERT_LT(result.game_id, GAMES);
            EXPECT_FALSE(finished[result.game_id]);
            finished[result.game_id] = true;
            EXPECT_EQ(result.plies, PLIES);
            EXPECT_FALSE(result.winner);
            ASSERT_EQ(result.samples.size(), PLIES);
            auto frame = GameState::initial(config.game);
            for (std::size_t ply = 0; ply < result.samples.size(); ++ply)
            {
                const auto & sample = result.samples[ply];
                EXPECT_EQ(sample.game_id, result.game_id);
                EXPECT_EQ(sample.ply, ply);
                EXPECT_EQ(sample.value_category, draw);
                EXPECT_EQ(sample.players, config.game.players);
                EXPECT_TRUE(sample.full_search);
                EXPECT_FLOAT_EQ(sample.moves_left, static_cast<float>(PLIES - ply) / PLIES);
                EXPECT_NEAR(std::accumulate(sample.policy.begin(), sample.policy.end(), 0.0F), 1.0F, 1e-6F);
                for (int index = 0; index < POLICY_LENGTH; ++index)
                {
                    if (sample.legal_mask[index] == 0)
                    {
                        EXPECT_FLOAT_EQ(sample.policy[index], 0.0F);
                    }
                }
                if (ply + 1 == result.samples.size())
                {
                    EXPECT_TRUE(sample.opponent_policy.empty());
                    EXPECT_TRUE(sample.opponent_legal_mask.empty());
                    break;
                }
                auto next_frame = frame;
                next_frame.apply(parse_action("pass", SIZE));
                const auto & next = result.samples[ply + 1];
                std::vector<float> reply(POLICY_LENGTH);
                std::vector<std::uint8_t> reply_mask(POLICY_LENGTH);
                for (int index = 0; index < POLICY_LENGTH; ++index)
                {
                    if (next.legal_mask[index] != 0)
                    {
                        const int mapped = nn::action_to_index(frame, nn::index_to_action(next_frame, index));
                        reply[mapped] = next.policy[index];
                        reply_mask[mapped] = next.legal_mask[index];
                    }
                }
                EXPECT_EQ(sample.opponent_policy, reply);
                EXPECT_EQ(sample.opponent_legal_mask, reply_mask);
                frame = next_frame;
            }
        }
    }
    EXPECT_TRUE(pool.done());
    EXPECT_EQ(std::ranges::count(finished, true), GAMES);
    EXPECT_EQ(pool.collect(features, masks), 0U);
    EXPECT_TRUE(pool.take_results().empty());
    EXPECT_TRUE(pool.take_samples().empty());
}

} /* end anonymous namespace */
} /* end namespace quoridor */
