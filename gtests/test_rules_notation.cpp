#include <quoridor/rules/notation.hpp>
#include <quoridor/rules/state.hpp>
#include <gtest/gtest.h>
#include <array>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

namespace quoridor
{
namespace
{

TEST(Notation, UsesCanonicalSquareNamesAndActionSuffixes)
{
    EXPECT_EQ(parse_square("a1", 9), 0);
    EXPECT_EQ(parse_square("i9", 9), 80);
    EXPECT_EQ(format_square(21, 9), "d3");
    EXPECT_EQ(parse_action("e2", 9), (Action{ActionKind::MOVE, 13}));
    EXPECT_EQ(parse_action("e3h", 9), (Action{ActionKind::HWALL, 22}));
    EXPECT_EQ(parse_action("e3v", 9), (Action{ActionKind::VWALL, 22}));
    EXPECT_EQ(parse_action("pass", 9), (Action{ActionKind::PASS, PASS_SQUARE}));
    EXPECT_EQ(format_action({ActionKind::MOVE, 13}, 9), "e2");
    EXPECT_EQ(format_action({ActionKind::HWALL, 22}, 9), "e3h");
    EXPECT_EQ(format_action({ActionKind::VWALL, 22}, 9), "e3v");
    EXPECT_EQ(format_action({ActionKind::PASS, PASS_SQUARE}, 9), "pass");
}

TEST(Notation, RejectsMalformedAndOffBoardActions)
{
    constexpr std::array<std::string_view, 21> MALFORMED{
        "",
        "a",
        "A1",
        "a0",
        "a10",
        "a01",
        "j1",
        "1a",
        " a1",
        "a1 ",
        "a1\t",
        "a1\n",
        "a1H",
        "a1x",
        "a1hv",
        "a 1",
        "i1v",
        "a9h",
        "Pass",
        "pass ",
        std::string_view{"a1\0", 3},
    };
    for (const std::string_view notation : MALFORMED)
    {
        EXPECT_THROW(parse_action(notation, 9), std::invalid_argument) << notation;
    }

    EXPECT_THROW(parse_action("d1", 3), std::invalid_argument);
    EXPECT_THROW(parse_action("a4", 3), std::invalid_argument);
    EXPECT_THROW(parse_action("pass", 2), std::invalid_argument);
    EXPECT_THROW(format_square(-1, 3), std::invalid_argument);
    EXPECT_THROW(format_square(9, 3), std::invalid_argument);
    EXPECT_THROW(format_action((Action{ActionKind::HWALL, 2}), 3), std::invalid_argument);
    EXPECT_THROW(format_action((Action{ActionKind::PASS, 0}), 3), std::invalid_argument);
}

TEST(Notation, ChecksActionLegalityWhenGivenAState)
{
    auto state = GameState::initial({3, 2, 1, 1});
    EXPECT_THROW(parse_action("pass", state), std::invalid_argument);
    EXPECT_THROW(parse_action("a2", state), std::invalid_argument);
    const Action action = parse_action("a1h", state);
    EXPECT_EQ(action, (Action{ActionKind::HWALL, 0}));
    state.apply_checked(action);
    EXPECT_THROW(parse_action("b2", state), std::invalid_argument);
}

TEST(Notation, RoundTripsEveryLegalActionInSeededPlayouts)
{
    std::mt19937 random{716};
    for (int size = MIN_BOARD_SIZE; size <= MAX_BOARD_SIZE; ++size)
    {
        for (const int players : {2, 4})
        {
            for (int game = 0; game < 5; ++game)
            {
                auto state = GameState::initial({size, players, 4, 32});
                while (!state.is_terminal())
                {
                    ActionList actions;
                    state.legal_actions(actions);
                    ASSERT_FALSE(actions.empty());
                    for (const Action action : actions)
                    {
                        const std::string notation = format_action(action, size);
                        EXPECT_EQ(parse_action(notation, size), action) << notation;
                        EXPECT_EQ(parse_action(notation, state), action) << notation;
                    }
                    std::uniform_int_distribution<std::size_t> choose(0, actions.size() - 1);
                    state.apply(actions[choose(random)]);
                }
            }
        }
    }
}

} /* end namespace */
} /* end namespace quoridor */
