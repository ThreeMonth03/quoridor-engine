#include <quoridor/rules/notation.hpp>
#include <quoridor/search/players.hpp>
#include <quoridor/search/search.hpp>
#include <quoridor/rules/state.hpp>
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <utility>

namespace quoridor
{
namespace
{

constexpr int OPENINGS = 10;
constexpr int OPENING_PLIES = 4;
constexpr std::uint64_t GAME_PLY_LIMIT = 160;
constexpr auto MOVE_TIME = std::chrono::milliseconds(1000);

struct GameResult
{
    int outcome = 0;
    int search_moves = 0;
    int depth_sum = 0;
    std::chrono::duration<double, std::milli> search_time{};
    std::string record;
}; /* end struct GameResult */

void play_and_record(GameState & state, std::string & record, Action action)
{
    state.apply_checked(action);
    if (!record.empty())
    {
        record += ' ';
    }
    record += format_action(action, state.config().size);
}

std::pair<GameState, std::string> random_opening(std::mt19937::result_type seed)
{
    auto state = GameState::initial({});
    std::string record;
    std::mt19937 random(seed);
    ActionList moves;
    for (int ply = 0; ply < OPENING_PLIES; ++ply)
    {
        state.legal_pawn_actions(moves);
        std::uniform_int_distribution<std::size_t> index(0, moves.size() - 1);
        play_and_record(state, record, moves[index(random)]);
    }
    return {state, record};
}

GameResult play_game(GameState state, const std::string & opening, int search_seat, std::mt19937::result_type seed, unsigned threads)
{
    Searcher searcher(256);
    const std::atomic_bool stop{false};
    std::mt19937 random(seed);
    GameResult result;
    result.record = opening;
    while (!state.is_terminal() && state.ply() < GAME_PLY_LIMIT)
    {
        if (state.current_player() == search_seat)
        {
            int depth = 0;
            const auto record_depth = [&depth](const SearchInfo & info)
            { depth = info.depth; };
            const auto start = std::chrono::steady_clock::now();
            const Action action = searcher.search(state, {.movetime = MOVE_TIME, .threads = threads}, stop, record_depth);
            result.search_time += std::chrono::steady_clock::now() - start;
            result.depth_sum += depth;
            ++result.search_moves;
            play_and_record(state, result.record, action);
        }
        else
        {
            play_and_record(state, result.record, greedy_action(state, random));
        }
    }
    if (state.winner() >= 0)
    {
        result.outcome = state.winner() == search_seat ? 1 : -1;
    }
    return result;
}

// Run explicitly with --gtest_also_run_disabled_tests for the one-second match.
TEST(SearchStrength, DISABLED_OneSecondAgainstGreedy)
{
    const auto hardware = std::max(1U, std::thread::hardware_concurrency());
    const auto threads = std::min(8U, hardware);
    const auto concurrent_pairs = std::clamp(hardware / threads, 1U, 2U);
    std::array<std::array<GameResult, 2>, OPENINGS> matches;
    std::array<std::future<void>, 2> workers;
    for (unsigned worker = 0; worker < concurrent_pairs; ++worker)
    {
        const auto play_pairs = [&, worker]
        {
            for (std::size_t index = worker; index < matches.size(); index += concurrent_pairs)
            {
                const auto seed = static_cast<std::mt19937::result_type>(index);
                const auto [state, record] = random_opening(seed);
                matches[index] = {play_game(state, record, 0, seed, threads), play_game(state, record, 1, seed, threads)};
            }
        };
        workers[worker] = std::async(std::launch::async, play_pairs);
    }
    for (unsigned worker = 0; worker < concurrent_pairs; ++worker)
    {
        workers[worker].get();
    }

    int wins = 0;
    int draws = 0;
    int search_moves = 0;
    int depth_sum = 0;
    std::chrono::duration<double, std::milli> search_time{};
    for (std::size_t index = 0; index < matches.size(); ++index)
    {
        const auto & pair = matches[index];
        for (std::size_t seat = 0; seat < pair.size(); ++seat)
        {
            const auto & result = pair[seat];
            wins += result.outcome > 0;
            draws += result.outcome == 0;
            search_moves += result.search_moves;
            depth_sum += result.depth_sum;
            search_time += result.search_time;
            std::cout << "Opening " << index << ", search seat " << seat << ", outcome " << result.outcome
                      << ", search moves " << result.search_moves << '\n';
            if (result.outcome <= 0)
            {
                std::cout << "Record: " << result.record << '\n';
            }
        }
    }
    ASSERT_GT(search_moves, 0);
    const int games = 2 * OPENINGS;
    std::cout << games << " games, " << wins << " wins, " << draws << " draws, " << games - wins - draws
              << " losses, " << search_time.count() / search_moves << " ms per search move, mean depth "
              << static_cast<double>(depth_sum) / search_moves << '\n';
    EXPECT_EQ(wins, games);
}

} /* end namespace */
} /* end namespace quoridor */
