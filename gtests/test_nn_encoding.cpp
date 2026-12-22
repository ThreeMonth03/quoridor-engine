#include <quoridor/nn/encoding.hpp>
#include <quoridor/rules/notation.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace quoridor
{
namespace
{

TEST(NnEncoding, RoundTripsLegalActionsInEveryFrame)
{
    for (const int players : {2, 4})
    {
        for (int size = MIN_BOARD_SIZE; size <= MAX_BOARD_SIZE; ++size)
        {
            auto state = GameState::initial({.size = size, .players = players, .walls = 3});
            const int area = size * size;
            std::array<std::uint8_t, nn::policy_size(MAX_BOARD_SIZE)> mask_storage{};
            const auto mask = std::span(mask_storage).first(nn::policy_size(size));
            for (int seat = 0; seat < players; ++seat)
            {
                SCOPED_TRACE(::testing::Message() << size << 'x' << size << ", players=" << players << ", seat=" << seat);
                EXPECT_EQ(state.current_player(), seat);
                ActionList legal;
                state.legal_actions(legal);
                nn::encode_policy_mask(state, mask);
                EXPECT_EQ(std::ranges::count(mask, std::uint8_t{1}), legal.size());
                for (const auto action : legal)
                {
                    const int index = nn::action_to_index(state, action);
                    EXPECT_EQ(mask[index], 1);
                    EXPECT_EQ(nn::index_to_action(state, index), action);
                }
                for (int index = area; index < 3 * area; ++index)
                {
                    const int square = index % area;
                    if (square % size == size - 1 || square / size == size - 1)
                    {
                        EXPECT_EQ(mask[index], 0);
                        EXPECT_THROW(nn::index_to_action(state, index), std::invalid_argument);
                    }
                }
                ASSERT_FALSE(legal.empty());
                state.apply(legal[0]);
            }
        }
    }
}

TEST(NnEncoding, CounterClockwiseTurnsRotateWallCentersAndOrientations)
{
    constexpr int SIZE = 5;
    constexpr std::size_t AREA = std::size_t{SIZE} * SIZE;
    auto state = GameState::initial({.size = SIZE, .players = 4, .walls = 2});
    state.apply_checked(parse_action("b2h", SIZE));
    EXPECT_EQ(state.current_player(), 1);
    EXPECT_EQ(nn::action_to_index(state, parse_action("b2h", SIZE)), 2 * AREA + parse_square("c2", SIZE));
    EXPECT_EQ(nn::action_to_index(state, parse_action("a1v", SIZE)), AREA + parse_square("d1", SIZE));
    std::array<float, nn::FEATURE_PLANES * AREA> features{};
    nn::encode_features(state, features);
    EXPECT_EQ(features[parse_square("c1", SIZE)], 1.0F);
    EXPECT_EQ(features[5 * AREA + parse_square("c2", SIZE)], 1.0F);
    EXPECT_EQ(features[13 * AREA], 0.1F);

    std::array<float, nn::FEATURE_PLANES * AREA> mirrored{};
    nn::mirror_features(SIZE, features, mirrored);
    EXPECT_EQ(mirrored[5 * AREA + parse_square("b2", SIZE)], 1.0F);
    EXPECT_EQ(mirrored[11 * AREA], 0.1F);
    EXPECT_EQ(nn::mirror_value_index(4, nn::value_index(state, 0)), 1);
    std::array<float, nn::FEATURE_PLANES * AREA> restored{};
    nn::mirror_features(SIZE, mirrored, restored);
    EXPECT_EQ(restored, features);
}

TEST(NnEncoding, PassAndTerminalPositionsHaveDifferentMasks)
{
    constexpr int SIZE = 3;
    constexpr int PASS_INDEX = nn::policy_size(SIZE) - 1;
    auto state = GameState::initial({.size = SIZE, .players = 4, .walls = 1, .max_plies = 5});
    for (const std::string_view notation : {"b1v", "b2", "a1v", "c3"})
    {
        state.apply_checked(parse_action(notation, SIZE));
    }
    const Action pass = parse_action("pass", SIZE);
    std::array<std::uint8_t, nn::policy_size(SIZE)> mask{};
    nn::encode_policy_mask(state, mask);
    EXPECT_EQ(std::ranges::count(mask, std::uint8_t{1}), 1);
    EXPECT_EQ(mask[PASS_INDEX], 1);
    EXPECT_EQ(nn::action_to_index(state, pass), PASS_INDEX);
    EXPECT_EQ(nn::index_to_action(state, PASS_INDEX), pass);
    EXPECT_EQ(nn::mirror_policy_index(SIZE, PASS_INDEX), PASS_INDEX);
    state.apply_checked(pass);
    EXPECT_TRUE(state.is_terminal());
    nn::encode_policy_mask(state, mask);
    EXPECT_TRUE(std::ranges::all_of(mask, [](auto slot)
                                    { return slot == 0; }));
    EXPECT_EQ(nn::value_index(state, -1), 4);
    EXPECT_THROW(nn::index_to_action(state, -1), std::invalid_argument);
    EXPECT_THROW(nn::index_to_action(state, PASS_INDEX + 1), std::invalid_argument);
}

} /* end anonymous namespace */
} /* end namespace quoridor */
