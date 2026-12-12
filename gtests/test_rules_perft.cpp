#include <quoridor/rules/notation.hpp>
#include <quoridor/rules/perft.hpp>
#include <quoridor/rules/state.hpp>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string_view>

namespace quoridor
{
namespace
{

TEST(Perft, CountsStandardTwoPlayerStart)
{
    const auto state = GameState::initial({9, 2, 10, 0});
    EXPECT_EQ(perft(state, 0), 1ULL);
    EXPECT_EQ(perft(state, 1), 131ULL);
    EXPECT_EQ(perft(state, 2), 16677ULL);
    EXPECT_EQ(perft(state, 3), 2062264ULL);
}

TEST(Perft, CountsFourPlayerStart)
{
    const auto state = GameState::initial({5, 4, 2, 0});
    EXPECT_EQ(perft(state, 1), 35ULL);
    EXPECT_EQ(perft(state, 2), 1109ULL);
}

TEST(Perft, CountsSmallTwoPlayerStart)
{
    const auto state = GameState::initial({3, 2, 1, 0});
    EXPECT_EQ(perft(state, 1), 11ULL);
    EXPECT_EQ(perft(state, 2), 77ULL);
    EXPECT_EQ(perft(state, 3), 316ULL);
    EXPECT_EQ(perft(state, 4), 1172ULL);
}

TEST(Perft, CountsAForcedPassAsOnePly)
{
    auto state = GameState::initial({3, 4, 1, 0});
    for (const std::string_view notation : {"b1v", "b2", "a1v", "c3"})
    {
        state.apply(parse_action(notation, state));
    }
    EXPECT_EQ(perft(state, 1), 1ULL);
    EXPECT_EQ(perft(state, 2), 1ULL);
}

TEST(Perft, CountsATerminalPositionAtDepthZeroOnly)
{
    auto state = GameState::initial({3, 2, 0, 1});
    EXPECT_EQ(perft(state, 1), 3ULL);
    EXPECT_EQ(perft(state, 2), 0ULL);
    state.apply(parse_action("b2", state));
    EXPECT_EQ(perft(state, 0), 1ULL);
    EXPECT_EQ(perft(state, 1), 0ULL);
    EXPECT_EQ(perft(state, 2), 0ULL);
    EXPECT_THROW(perft(state, -1), std::invalid_argument);
}

} /* end namespace */
} /* end namespace quoridor */
