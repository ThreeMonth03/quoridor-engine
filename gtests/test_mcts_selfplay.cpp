#include <quoridor/mcts/selfplay.hpp>

#include <quoridor/nn/encoding.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <numeric>

namespace quoridor
{
namespace
{

TEST(SelfPlayPool, FinishesGamesAcrossPartialBatchesAndLabelsDraws)
{
    constexpr int SIZE = 5;
    constexpr int GAMES = 4;
    constexpr int PLIES = 3;
    constexpr int WIDTH = 5;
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
    for (int row = 0; row < WIDTH; ++row)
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
            for (std::size_t ply = 0; ply < result.samples.size(); ++ply)
            {
                const auto & sample = result.samples[ply];
                EXPECT_EQ(sample.game_id, result.game_id);
                EXPECT_EQ(sample.ply, ply);
                EXPECT_EQ(sample.value_category, draw);
                EXPECT_EQ(sample.players, config.game.players);
                EXPECT_TRUE(sample.full_search);
                EXPECT_NEAR(std::accumulate(sample.policy.begin(), sample.policy.end(), 0.0F), 1.0F, 1e-6F);
                for (int index = 0; index < POLICY_LENGTH; ++index)
                {
                    if (sample.legal_mask[index] == 0)
                    {
                        EXPECT_FLOAT_EQ(sample.policy[index], 0.0F);
                    }
                }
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
