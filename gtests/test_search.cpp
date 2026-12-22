#include <quoridor/rules/notation.hpp>
#include <quoridor/search/players.hpp>
#include <quoridor/search/search.hpp>
#include <quoridor/rules/state.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <future>
#include <initializer_list>
#include <random>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace quoridor
{
namespace
{

GameState replay(GameConfig config, std::initializer_list<std::string_view> record)
{
    auto state = GameState::initial(config);
    for (const auto notation : record)
    {
        state.apply(parse_action(notation, state));
    }
    return state;
}

void expect_legal_pv(GameState state, const ActionList & pv)
{
    for (const auto action : pv)
    {
        ASSERT_TRUE(state.is_legal(action));
        state.apply(action);
    }
}

TEST(Search, FindsAWinInOneOnTheLastAllowedPly)
{
    const auto state = replay({5, 2, 3, 7}, {"c2", "b5", "c3", "c5", "c4", "a1h"});
    Searcher searcher(1);
    const std::atomic_bool stop{false};
    SearchInfo info;
    const auto best = searcher.search(state, {.depth = 1}, stop, [&](const SearchInfo & update)
                                      { info = update; });

    ASSERT_TRUE(state.is_legal(best));
    auto child = state;
    child.apply(best);
    EXPECT_EQ(child.winner(), state.current_player());
    EXPECT_EQ(info.depth, 1);
    EXPECT_EQ(info.score, SEARCH_MATE_SCORE - 1);
    ASSERT_FALSE(info.pv.empty());
    EXPECT_EQ(info.pv[0], best);
    expect_legal_pv(state, info.pv);
}

TEST(Search, FindsAForcedWinInThreeStartingWithAWall)
{
    const auto state = replay({3, 2, 1, 0}, {"a1v"});
    Searcher searcher(1);
    const std::atomic_bool stop{false};
    SearchInfo info;
    const auto best = searcher.search(state, {.depth = 3}, stop, [&](const SearchInfo & update)
                                      { info = update; });

    // After b1v the walls force South to play b2, allowing North to jump to b1.
    EXPECT_EQ(best, parse_action("b1v", state));
    EXPECT_EQ(info.depth, 3);
    EXPECT_EQ(info.score, SEARCH_MATE_SCORE - 3);
    ASSERT_FALSE(info.pv.empty());
    EXPECT_EQ(info.pv[0], best);
    expect_legal_pv(state, info.pv);
}

TEST(Search, FindsAForcedWinInThreeWithMultipleReplies)
{
    const auto state = replay({4, 2, 1, 0}, {"c2", "a1h"});
    Searcher searcher(1);
    const std::atomic_bool stop{false};
    SearchInfo info;
    const auto best = searcher.search(state, {.depth = 3}, stop, [&](const SearchInfo & update)
                                      { info = update; });

    // After c3, either c4 or a diagonal jump wins against each North reply.
    EXPECT_EQ(best, parse_action("c3", state));
    EXPECT_EQ(info.score, SEARCH_MATE_SCORE - 3);
    expect_legal_pv(state, info.pv);
}

TEST(Search, ScoresAForcedLossInTwoFromTheRootSeatsPerspective)
{
    const auto state = replay({3, 2, 1, 0}, {"a1", "a1v", "a2"});
    Searcher searcher(1);
    const std::atomic_bool stop{false};
    SearchInfo info;
    const auto best = searcher.search(state, {.depth = 2}, stop, [&](const SearchInfo & update)
                                      { info = update; });

    // South wins with b3 after a3, or with a3 after either other North move.
    EXPECT_TRUE(state.is_legal(best));
    EXPECT_EQ(info.score, -SEARCH_MATE_SCORE + 2);
    expect_legal_pv(state, info.pv);
}

TEST(Search, ScoresThePlyLimitAsADraw)
{
    const auto state = GameState::initial({3, 2, 1, 1});
    Searcher searcher(1);
    const std::atomic_bool stop{false};
    SearchInfo info;
    const auto best = searcher.search(state, {.depth = 1}, stop, [&](const SearchInfo & update)
                                      { info = update; });

    EXPECT_TRUE(state.is_legal(best));
    EXPECT_EQ(info.depth, 1);
    EXPECT_EQ(info.score, 0);
}

TEST(Search, KeepsThePawnRaceAliveWhenBehindOnWalls)
{
    const auto state = replay(
        {},
        {"e2", "f9", "d2", "f8", "e7h", "g8", "g7h", "h8", "h8v", "g8", "d3", "f8", "d4", "e8", "d7v", "e9", "d5", "d9", "c8h", "c9", "d6", "b9", "b7h", "a9", "a6h", "a8", "a7v", "a9", "e6", "b9", "f6", "b8", "f5", "c8", "f6", "d8", "f5", "d7", "f6", "d6"});
    Searcher searcher(256);
    const std::atomic_bool stop{false};

    // On ply 41, f5 gives up the race against shortest-path replies.
    // From g6 South can reach the goal in 15 plies even if North varies its ties.
    EXPECT_EQ(searcher.search(state, {.depth = 8}, stop), parse_action("g6", state));
}

TEST(Search, ReturnsLegalActionsOnRandomPositionsForEveryBoardAndSeatCount)
{
    std::mt19937 rng(17);
    const std::atomic_bool stop{false};
    Searcher searcher(1);

    for (int size = MIN_BOARD_SIZE; size <= MAX_BOARD_SIZE; ++size)
    {
        for (const int players : {2, 4})
        {
            const auto start = GameState::initial({size, players, 2, 0});
            auto state = start;
            for (int sample = 0; sample < 12; ++sample)
            {
                SCOPED_TRACE(::testing::Message() << "size=" << size << " players=" << players << " sample=" << sample);
                const auto action = searcher.search(state, {.depth = 2, .nodes = 256}, stop);
                ASSERT_TRUE(state.is_legal(action));

                ActionList legal;
                state.legal_actions(legal);
                std::uniform_int_distribution<std::size_t> index(0, legal.size() - 1);
                state.apply(legal[index(rng)]);
                if (state.is_terminal())
                {
                    state = start;
                }
            }
        }
    }
}

TEST(Search, ReturnsAForcedFourPlayerPassEvenWithNoCompletedDepth)
{
    const auto state = replay({3, 4, 1, 0}, {"b1v", "b2", "a1v", "c3"});
    const auto pass = parse_action("pass", state);
    Searcher searcher(1);
    const std::atomic_bool running{false};
    const std::atomic_bool stopped{true};

    EXPECT_EQ(searcher.search(state, {.depth = 3}, running), pass);
    EXPECT_EQ(searcher.search(state, {.depth = 3}, stopped), pass);
}

TEST(Search, RankedScoresMatchSeparateSearchesAtTheSameDepth)
{
    const std::vector<std::pair<GameState, int>> positions{
        {GameState::initial({5, 2, 2, 0}), 4},
        {replay({3, 2, 1, 0}, {"a1v"}), 5},
        {replay({3, 2, 1, 0}, {"a1", "a1v", "a2"}), 2},
        {replay({4, 4, 2, 0}, {"c2", "b2"}), 3},
    };
    const std::atomic_bool stop{false};
    for (const auto & [state, depth] : positions)
    {
        Searcher searcher(1);
        std::vector<SearchInfo> lines;
        const auto best = searcher.search(state, {.depth = depth, .multipv = 3}, stop, [&](const SearchInfo & info)
                                          { lines.push_back(info); });
        ActionList legal;
        state.legal_actions(legal);
        const auto count = std::min<std::size_t>(3, legal.size());
        ASSERT_GE(lines.size(), count);
        const auto final = std::span(lines).last(count);
        EXPECT_EQ(final.front().pv[0], best);
        for (std::size_t index = 0; index < final.size(); ++index)
        {
            const auto & line = final[index];
            SCOPED_TRACE(::testing::Message() << "size=" << state.config().size
                                              << " players=" << state.config().players << " rank=" << index + 1);
            EXPECT_EQ(line.multipv, index + 1);
            EXPECT_EQ(line.depth, final.front().depth);
            EXPECT_EQ(line.nodes, final.front().nodes);
            EXPECT_EQ(line.time, final.front().time);
            ASSERT_FALSE(line.pv.empty());
            expect_legal_pv(state, line.pv);
            if (index > 0)
            {
                EXPECT_GE(final[index - 1].score, line.score);
                const auto previous = final.first(index);
                EXPECT_TRUE(std::ranges::none_of(previous, [&](const SearchInfo & other)
                                                 { return other.pv[0] == line.pv[0]; }));
            }
            SearchInfo restricted;
            Searcher(1).search(state, {.depth = line.depth, .root_move = line.pv[0]}, stop, [&](const SearchInfo & info)
                               { restricted = info; });
            EXPECT_EQ(restricted.score, line.score);
        }
    }
}

TEST(Search, RankedSearchPublishesOnlyCompleteDepths)
{
    const auto state = GameState::initial({5, 2, 2, 0});
    const std::atomic_bool stop{false};
    std::vector<SearchInfo> lines;
    const auto report = [&lines](const SearchInfo & info)
    { lines.push_back(info); };
    const auto best = Searcher(1).search(state, {.depth = 1, .multipv = 3}, stop, report);
    ASSERT_EQ(lines.size(), 3);
    const auto budget = lines.back().nodes + 1;
    lines.clear();
    EXPECT_EQ(Searcher(1).search(state, {.nodes = budget, .multipv = 3}, stop, report), best);
    ASSERT_EQ(lines.size(), 3);
    EXPECT_EQ(lines.back().depth, 1);

    lines.clear();
    EXPECT_TRUE(state.is_legal(Searcher(1).search(state, {.nodes = 1, .multipv = 3}, stop, report)));
    EXPECT_TRUE(lines.empty());
}

TEST(Search, RankedSearchReportsTheOnlyLegalAction)
{
    const auto state = replay({3, 4, 1, 0}, {"b1v", "b2", "a1v", "c3"});
    const std::atomic_bool stop{false};
    std::vector<SearchInfo> lines;
    const auto best = Searcher(1).search(state, {.depth = 1, .multipv = 5}, stop, [&](const SearchInfo & info)
                                         { lines.push_back(info); });
    ASSERT_EQ(lines.size(), 1);
    EXPECT_EQ(best, parse_action("pass", state));
    EXPECT_EQ(lines[0].multipv, 1);
    ASSERT_FALSE(lines[0].pv.empty());
    EXPECT_EQ(lines[0].pv[0], best);
}

TEST(Search, ReportsEveryCompletedDepthThroughTheDepthLimit)
{
    const auto state = GameState::initial({9, 2, 10, 0});
    Searcher searcher(1);
    const std::atomic_bool stop{false};
    std::vector<int> depths;
    const auto action = searcher.search(
        state, {.depth = 3}, stop, [&](const SearchInfo & info)
        {
            depths.push_back(info.depth);
            ASSERT_FALSE(info.pv.empty());
            expect_legal_pv(state, info.pv); });

    EXPECT_TRUE(state.is_legal(action));
    EXPECT_EQ(depths, (std::vector<int>{1, 2, 3}));
}

TEST(Search, StopsAtTheNodeBudgetWhenItIsReachedBeforeTheDepthLimit)
{
    const auto state = GameState::initial({9, 2, 10, 0});
    const std::atomic_bool stop{false};
    Searcher depth_limited(1);
    SearchInfo first_depth;
    depth_limited.search(state, {.depth = 1}, stop, [&](const SearchInfo & info)
                         { first_depth = info; });
    ASSERT_EQ(first_depth.depth, 1);
    ASSERT_GT(first_depth.nodes, 0U);

    Searcher node_limited(1);
    std::vector<int> depths;
    const auto action = node_limited.search(
        state, {.depth = 3, .nodes = first_depth.nodes}, stop, [&](const SearchInfo & info)
        {
            depths.push_back(info.depth);
            EXPECT_LE(info.nodes, first_depth.nodes); });

    EXPECT_TRUE(state.is_legal(action));
    EXPECT_EQ(depths, (std::vector<int>{1}));
}

TEST(Search, ObservesMoveTimeWhileSearching)
{
    using namespace std::chrono_literals;

    const auto state = GameState::initial({9, 2, 10, 0});
    Searcher searcher(1);
    const std::atomic_bool stop{false};
    const auto start = std::chrono::steady_clock::now();
    const auto action = searcher.search(state, {.depth = 32, .movetime = 25ms}, stop);
    const auto elapsed = std::chrono::steady_clock::now() - start;

    EXPECT_TRUE(state.is_legal(action));
    EXPECT_GE(elapsed, 10ms);
    EXPECT_LT(elapsed, 500ms);
}

TEST(Search, ReportsLegalPrincipalVariationsWithSharedSearchWorkers)
{
    using namespace std::chrono_literals;

    auto state = GameState::initial({9, 2, 10, 200});
    Searcher searcher(1);
    const std::atomic_bool stop{false};
    for (int turn = 0; turn < 3; ++turn)
    {
        SearchInfo last;
        const auto action = searcher.search(state, {.movetime = 100ms, .threads = 8}, stop, [&](const SearchInfo & info)
                                            {
                                                EXPECT_GT(info.depth, last.depth);
                                                EXPECT_GE(info.nodes, last.nodes);
                                                expect_legal_pv(state, info.pv);
                                                last = info; });
        ASSERT_FALSE(last.pv.empty());
        EXPECT_EQ(last.pv[0], action);
        ASSERT_TRUE(state.is_legal(action));
        state.apply(action);
    }
}

TEST(Search, RespondsPromptlyToAStopFlagFromAnotherThread)
{
    using namespace std::chrono_literals;

    const auto state = GameState::initial({9, 2, 10, 0});
    Searcher searcher(1);
    std::atomic_bool stop{false};
    std::promise<void> first_depth;
    auto started = first_depth.get_future();
    auto result = std::async(
        std::launch::async,
        [&]
        {
            return searcher.search(
                state, {.depth = 32, .movetime = 3s, .threads = 4}, stop, [&](const SearchInfo & info)
                {
                    if (info.depth == 1)
                    {
                        first_depth.set_value();
                    } });
        });

    EXPECT_EQ(started.wait_for(1s), std::future_status::ready);
    EXPECT_EQ(result.wait_for(1ms), std::future_status::timeout);
    stop.store(true);
    EXPECT_EQ(result.wait_for(500ms), std::future_status::ready);
    EXPECT_TRUE(state.is_legal(result.get()));
}

TEST(Players, GreedyChoosesShortestLegalPawnMovesWithSeededTies)
{
    const auto state = replay({5, 2, 3, 0}, {"c2", "b5", "c3", "c5", "c4", "a1h"});
    std::mt19937 first(17);
    std::mt19937 second(17);
    for (int sample = 0; sample < 32; ++sample)
    {
        const auto action = greedy_action(state, first);
        EXPECT_EQ(action, greedy_action(state, second));
        ASSERT_TRUE(state.is_legal(action));
        EXPECT_EQ(action.kind, ActionKind::MOVE);
        auto child = state;
        child.apply(action);
        EXPECT_EQ(child.distance_to_goal(state.current_player()), 0);
    }
}

TEST(Players, RandomSamplesPawnMovesAndWallsWithARepeatableSeed)
{
    const auto state = GameState::initial({3, 2, 1, 0});
    std::mt19937 first(17);
    std::mt19937 second(17);
    ActionList legal;
    state.legal_actions(legal);
    std::vector<bool> seen(legal.size(), false);
    for (int sample = 0; sample < 256; ++sample)
    {
        const auto action = random_action(state, first);
        EXPECT_EQ(action, random_action(state, second));
        const auto found = std::ranges::find(legal, action);
        ASSERT_NE(found, legal.end());
        seen[static_cast<std::size_t>(found - legal.begin())] = true;
    }
    EXPECT_TRUE(std::ranges::all_of(seen, [](bool found)
                                    { return found; }));
}

TEST(Players, BothBaselinesReturnAForcedPass)
{
    const auto state = replay({3, 4, 1, 0}, {"b1v", "b2", "a1v", "c3"});
    const auto pass = parse_action("pass", state);
    std::mt19937 rng(17);
    EXPECT_EQ(greedy_action(state, rng), pass);
    EXPECT_EQ(random_action(state, rng), pass);
}

TEST(Players, GreedyReturnsALegalActionInAFourPlayerPositionWithOnlyWalls)
{
    const auto state = replay(
        {5, 4, 5, 0},
        {"b4v", "d4h", "a4h", "d2h", "a1h", "a3h", "d3h", "a2h", "d1", "d1h", "c4", "d3", "c1", "b1v", "c3", "b3", "d1"});
    ActionList legal;
    state.legal_actions(legal);
    ASSERT_FALSE(legal.empty());
    ASSERT_TRUE(std::ranges::all_of(legal, [](Action action)
                                    { return action.kind == ActionKind::VWALL; }));

    std::mt19937 rng(17);
    EXPECT_TRUE(state.is_legal(greedy_action(state, rng)));
}

} /* end namespace */
} /* end namespace quoridor */
