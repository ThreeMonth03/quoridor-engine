#include <quoridor/rules/notation.hpp>
#include <quoridor/rules/state.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace quoridor
{
namespace
{

static_assert(std::is_trivially_copyable_v<GameState>);

GameState replay(GameConfig config, const char * record)
{
    auto state = GameState::initial(config);
    std::istringstream input(record);
    for (std::string token; input >> token;)
    {
        state.apply_checked(parse_action(token, config.size));
    }
    return state;
}

std::vector<std::string> pawn_moves(const GameState & state)
{
    ActionList actions;
    state.legal_actions(actions);
    std::vector<std::string> moves;
    for (const Action action : actions)
    {
        if (action.kind == ActionKind::MOVE)
        {
            moves.push_back(format_action(action, state.config().size));
        }
    }
    std::sort(moves.begin(), moves.end());
    return moves;
}

TEST(GameState, StartPosition)
{
    const auto state = replay({9, 2, 10, 0}, "");
    ActionList actions;
    state.legal_actions(actions);

    EXPECT_EQ(state.current_player(), 0);
    EXPECT_EQ(state.pawn_square(0), parse_action("e1", 9).square);
    EXPECT_EQ(state.pawn_square(1), parse_action("e9", 9).square);
    EXPECT_EQ(state.walls_remaining(0), 10);
    EXPECT_EQ(state.walls_remaining(1), 10);
    EXPECT_EQ(state.ply(), 0);
    EXPECT_EQ(pawn_moves(state), (std::vector<std::string>{"d1", "e2", "f1"}));
    EXPECT_EQ(actions.size(), 131U);
    EXPECT_FALSE(state.is_legal(parse_action("pass", 9)));
}

TEST(GameState, StraightJump)
{
    const auto state = replay({9, 2, 10, 0}, "e2 e8 e3 e7 e4 e6 e5");
    EXPECT_EQ(state.current_player(), 1);
    EXPECT_EQ(state.pawn_square(0), parse_action("e5", 9).square);
    EXPECT_EQ(state.pawn_square(1), parse_action("e6", 9).square);
    EXPECT_EQ(pawn_moves(state), (std::vector<std::string>{"d6", "e4", "e7", "f6"}));
}

TEST(GameState, DiagonalJumpCausedByWall)
{
    const auto state = replay({9, 2, 10, 0}, "e2 e8 e3 e7 e4 e6 e3h e5 a8h");
    EXPECT_EQ(state.current_player(), 1);
    EXPECT_EQ(state.pawn_square(0), parse_action("e4", 9).square);
    EXPECT_EQ(state.pawn_square(1), parse_action("e5", 9).square);
    EXPECT_EQ(pawn_moves(state), (std::vector<std::string>{"d4", "d5", "e6", "f4", "f5"}));
    EXPECT_EQ(state.walls_remaining(0), 8);
    EXPECT_EQ(state.walls_remaining(1), 10);
}

TEST(GameState, DiagonalJumpAtBoardEdge)
{
    const auto state = replay({5, 2, 3, 0}, "c2 b5 c3 c5 c4 a1h");
    EXPECT_EQ(state.current_player(), 0);
    EXPECT_EQ(state.pawn_square(0), parse_action("c4", 5).square);
    EXPECT_EQ(state.pawn_square(1), parse_action("c5", 5).square);
    EXPECT_EQ(pawn_moves(state), (std::vector<std::string>{"b4", "b5", "c3", "d4", "d5"}));
    for (const char * move : {"b5", "d5"})
    {
        auto child = state;
        child.apply_checked(parse_action(move, 5));
        EXPECT_EQ(child.winner(), 0);
        EXPECT_TRUE(child.is_terminal());
    }
}

TEST(GameState, NoJumpOverTwoPawns)
{
    const auto state = replay({5, 4, 2, 0}, "c2 b3 c4 d3 a4h c3 d1h a1h");
    EXPECT_EQ(state.current_player(), 0);
    EXPECT_EQ(state.pawn_square(0), parse_action("c2", 5).square);
    EXPECT_EQ(state.pawn_square(1), parse_action("c3", 5).square);
    EXPECT_EQ(state.pawn_square(2), parse_action("c4", 5).square);
    EXPECT_EQ(pawn_moves(state), (std::vector<std::string>{"b2", "c1", "d2"}));
}

TEST(GameState, ForcedPass)
{
    auto state = replay({3, 4, 1, 0}, "b1v b2 a1v c3");
    ActionList actions;
    state.legal_actions(actions);
    const auto pass = parse_action("pass", 3);

    EXPECT_EQ(state.current_player(), 0);
    EXPECT_EQ(state.walls_remaining(0), 0);
    ASSERT_EQ(actions.size(), 1U);
    EXPECT_EQ(actions[0], pass);
    const auto before = state;
    state.apply_checked(pass);
    EXPECT_EQ(state.current_player(), 1);
    EXPECT_EQ(state.ply(), before.ply() + 1);
    for (int player = 0; player < 4; ++player)
    {
        EXPECT_EQ(state.pawn_square(player), before.pawn_square(player));
        EXPECT_EQ(state.walls_remaining(player), before.walls_remaining(player));
        EXPECT_EQ(state.distance_to_goal(player), before.distance_to_goal(player));
    }
}

TEST(GameState, OverlappingWalls)
{
    const auto state = replay({9, 2, 10, 0}, "e3h");
    EXPECT_EQ(state.current_player(), 1);
    for (const char * wall : {"d3h", "e3h", "f3h", "e3v"})
    {
        EXPECT_FALSE(state.is_legal(parse_action(wall, 9))) << wall;
    }
    for (const char * wall : {"c3h", "g3h", "d3v", "f3v"})
    {
        EXPECT_TRUE(state.is_legal(parse_action(wall, 9))) << wall;
    }
}

TEST(GameState, WallsCannotCutPaths)
{
    auto state = replay({3, 2, 2, 0}, "a1h");
    EXPECT_EQ(state.current_player(), 1);
    EXPECT_FALSE(state.is_legal(parse_action("b1v", 3)));
    EXPECT_FALSE(state.is_legal(parse_action("b2v", 3)));
    EXPECT_TRUE(state.is_legal(parse_action("b2h", 3)));
    EXPECT_EQ(state.distance_to_goal(0), 3);
    EXPECT_EQ(state.distance_to_goal(1), 3);
    state.apply_checked(parse_action("b2h", 3));
    EXPECT_EQ(state.distance_to_goal(0), 5);
    EXPECT_EQ(state.distance_to_goal(1), 5);
}

TEST(GameState, WinByJumping)
{
    const auto state = replay({3, 2, 0, 0}, "b2 b1");
    ActionList actions;
    state.legal_actions(actions);
    EXPECT_EQ(state.winner(), 1);
    EXPECT_TRUE(state.is_terminal());
    EXPECT_EQ(actions.size(), 0U);
    EXPECT_FALSE(state.is_legal(parse_action("pass", 3)));
    EXPECT_EQ(state.distance_to_goal(1), 0);
}

TEST(GameState, PlyLimit)
{
    const auto state = replay({9, 2, 10, 2}, "e2 e8");
    ActionList actions;
    state.legal_actions(actions);
    EXPECT_EQ(state.ply(), 2);
    EXPECT_EQ(state.winner(), -1);
    EXPECT_TRUE(state.is_terminal());
    EXPECT_EQ(actions.size(), 0U);
    EXPECT_FALSE(state.is_legal(parse_action("pass", 9)));
}

TEST(GameState, FourPlayerStartsAndDistance)
{
    for (const int size : {4, 9})
    {
        SCOPED_TRACE(size);
        const auto state = GameState::initial({size, 4, 5, 0});
        const auto starts = size == 4 ? std::array{"c1", "a2", "b4", "d3"} : std::array{"e1", "a5", "e9", "i5"};
        EXPECT_EQ(state.current_player(), 0);
        for (int player = 0; player < 4; ++player)
        {
            EXPECT_EQ(state.pawn_square(player), parse_action(starts[player], size).square);
            EXPECT_EQ(state.distance_to_goal(player), size - 1);
        }
    }
}

TEST(GameState, FourPlayerGoals)
{
    EXPECT_EQ(replay({3, 4, 0, 0}, "a1 b2 a3 c3 b1 c2").winner(), 1);
    EXPECT_EQ(replay({3, 4, 0, 0}, "a1 a3 b2 c3 a2 b3 b1").winner(), 2);
    EXPECT_EQ(replay({3, 4, 0, 0}, "a1 a3 c3 b2 b1 b3 c2 a2").winner(), 3);
}

TEST(GameState, DiagonalDestinationAppearsOnce)
{
    const auto state = replay({3, 4, 1, 0}, "b2 a3 a1v b1h");
    EXPECT_EQ(pawn_moves(state), std::vector<std::string>{"c3"});
}

TEST(GameState, VerticallyOverlappingWalls)
{
    const auto state = replay({9, 2, 10, 0}, "e3v");
    for (const char * wall : {"e2v", "e3v", "e4v", "e3h"})
    {
        EXPECT_FALSE(state.is_legal(parse_action(wall, 9))) << wall;
    }
    for (const char * wall : {"e1v", "e5v", "e2h", "e4h"})
    {
        EXPECT_TRUE(state.is_legal(parse_action(wall, 9))) << wall;
    }
}

TEST(GameState, WinningOnLastPly)
{
    const auto state = replay({3, 2, 0, 2}, "b2 b1");
    EXPECT_EQ(state.ply(), 2);
    EXPECT_EQ(state.winner(), 1);
    EXPECT_TRUE(state.is_terminal());
}

TEST(GameState, PassCountsTowardPlyLimit)
{
    const auto state = replay({3, 4, 1, 5}, "b1v b2 a1v c3 pass");
    EXPECT_EQ(state.ply(), 5);
    EXPECT_EQ(state.winner(), -1);
    EXPECT_TRUE(state.is_terminal());
}

TEST(GameState, StuckPawnMustPlaceWallWhenPossible)
{
    const auto state = replay({5, 4, 4, 0}, "b1v b3 c4 e4 c1v c3 a4v e3 a1h c2 c3 e4");
    ActionList actions;
    state.legal_actions(actions);
    ASSERT_FALSE(actions.empty());
    EXPECT_TRUE(std::all_of(actions.begin(), actions.end(), [](Action action)
                            { return action.kind == ActionKind::HWALL || action.kind == ActionKind::VWALL; }));
    EXPECT_FALSE(state.is_legal(parse_action("pass", 5)));
}

TEST(GameState, RejectsInvalidConfiguration)
{
    EXPECT_THROW(GameState::initial((GameConfig{2, 2, 10, 0})), std::invalid_argument);
    EXPECT_THROW(GameState::initial((GameConfig{10, 2, 10, 0})), std::invalid_argument);
    EXPECT_THROW(GameState::initial((GameConfig{9, 3, 10, 0})), std::invalid_argument);
    EXPECT_THROW(GameState::initial((GameConfig{9, 2, -1, 0})), std::invalid_argument);
    EXPECT_THROW(GameState::initial((GameConfig{9, 2, 21, 0})), std::invalid_argument);
    EXPECT_THROW(GameState::initial((GameConfig{9, 2, 10, -1})), std::invalid_argument);
    EXPECT_EQ(GameState::initial((GameConfig{3, 4, 20, 0})).walls_remaining(0), 20);
}

TEST(GameState, RejectsIllegalActionWithoutChangingState)
{
    auto state = GameState::initial({3, 2, 0, 0});
    for (const Action illegal : {Action{ActionKind::MOVE, -1}, Action{ActionKind::MOVE, 9}, parse_action("a1h", 3), parse_action("pass", 3), parse_action("b3", 3)})
    {
        EXPECT_FALSE(state.is_legal(illegal));
        EXPECT_THROW(state.apply_checked(illegal), std::invalid_argument);
    }
    EXPECT_EQ(state.ply(), 0);
    EXPECT_EQ(state.current_player(), 0);
    EXPECT_EQ(state.pawn_square(0), parse_action("b1", 3).square);
    EXPECT_EQ(state.winner(), -1);
}

TEST(GameState, FastAndSlowWallChecksAgree)
{
    std::mt19937 random(74851);
    for (const int size : {3, 4, 5, 7, 9})
    {
        for (const int players : {2, 4})
        {
            for (int game = 0; game < 12; ++game)
            {
                auto state = GameState::initial({size, players, size / 2 + 1, 80});
                ActionList fast;
                ActionList slow;
                while (true)
                {
                    SCOPED_TRACE(testing::Message()
                                 << "size=" << size << " players=" << players << " game=" << game << " ply=" << state.ply());
                    state.legal_actions(fast);
                    state.legal_actions_slow(slow);
                    ASSERT_EQ(fast.size(), slow.size());
                    ASSERT_TRUE(std::is_permutation(fast.begin(), fast.end(), slow.begin(), slow.end()));
                    if (state.is_terminal())
                    {
                        EXPECT_EQ(fast.size(), 0U);
                        break;
                    }
                    ASSERT_GT(fast.size(), 0U);
                    std::uniform_int_distribution<std::size_t> pick(0, fast.size() - 1);
                    state.apply_checked(fast[pick(random)]);
                }
            }
        }
    }
}

} /* end namespace */
} /* end namespace quoridor */
