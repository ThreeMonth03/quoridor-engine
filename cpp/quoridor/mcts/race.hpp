#pragma once

#include <quoridor/rules/state.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace quoridor::mcts::detail
{

bool is_pawn_race(const GameState & state);

struct RaceResult
{
    int winner;
    std::uint64_t end_ply;
}; /* end struct RaceResult */

class RaceTable
{
public:
    explicit RaceTable(const GameState & state);
    RaceTable(const RaceTable &) = default;
    RaceTable(RaceTable &&) = default;
    RaceTable & operator=(const RaceTable &) = default;
    RaceTable & operator=(RaceTable &&) = default;
    ~RaceTable() = default;

    RaceResult result(const GameState & state) const;

private:
    static constexpr int SQUARES = quoridor::detail::MAX_SQUARES;
    // The sign is relative to the mover. Zero marks a draw without a ply limit.
    // A decisive race takes at most one ply per distinct nonterminal position.
    std::array<std::array<std::array<std::int16_t, SQUARES>, SQUARES>, 2> m_plies{};
}; /* end class RaceTable */

class RaceCache
{
public:
    RaceCache();
    RaceCache(const RaceCache &) = delete;
    RaceCache(RaceCache &&) = delete;
    RaceCache & operator=(const RaceCache &) = delete;
    RaceCache & operator=(RaceCache &&) = delete;
    ~RaceCache() = default;

    RaceResult result(const GameState & state);
    Action best_action(const GameState & state);

private:
    struct Key
    {
        quoridor::detail::bitboard_type horizontal;
        quoridor::detail::bitboard_type vertical;
        int size;
        bool operator==(const Key &) const = default;
    }; /* end struct Key */

    struct Entry
    {
        Key key;
        RaceTable table;
    }; /* end struct Entry */

    const RaceTable & table(const GameState & state);

    // Each layout uses about 26 KiB. A cache holds at most 6.5 MiB.
    static constexpr int CAPACITY = 256;
    std::array<int, CAPACITY> m_slots{};
    std::vector<Entry> m_entries;
}; /* end class RaceCache */

} /* end namespace quoridor::mcts::detail */
