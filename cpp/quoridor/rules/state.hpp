#pragma once

#include <quoridor/rules/action.hpp>
#include <quoridor/rules/bitboard.hpp>
#include <quoridor/rules/config.hpp>

#include <array>
#include <cstdint>

namespace quoridor
{

class GameState
{
public:
    GameState(const GameState &) = default;
    GameState(GameState &&) = default;
    GameState & operator=(const GameState &) = default;
    GameState & operator=(GameState &&) = default;
    ~GameState() = default;

    static GameState initial(GameConfig config);

    const GameConfig & config() const noexcept { return m_config; }
    int current_player() const noexcept { return m_current_player; }
    int winner() const noexcept { return m_winner; }
    std::uint64_t ply() const noexcept { return m_ply; }
    bool is_terminal() const noexcept;
    int pawn_square(int player) const;
    int walls_remaining(int player) const;
    const detail::edge_masks_type & open_edges() const noexcept { return m_open_edges; }
    const detail::WallAnchors & placed_walls() const noexcept { return m_walls; }
    // Return the goal squares of a valid seat.
    detail::bitboard_type goals(int player) const noexcept;

    // Generate legal pawn destinations, excluding wall placements and passes.
    void legal_pawn_actions(ActionList & actions) const noexcept;
    // Generate all legal actions into reusable storage.
    void legal_actions(ActionList & actions) const noexcept;
    // Generate the same actions, checking every candidate wall by flood fill.
    void legal_actions_slow(ActionList & actions) const noexcept;
    bool is_legal(Action action) const noexcept;

    // Apply an action already known to be legal.
    void apply(Action action) noexcept;
    void apply_checked(Action action);

    // Return the shortest path length with pawns ignored, or -1 if unreachable.
    int distance_to_goal(int player) const;

private:
    GameState() = default;

    using player_paths_type = std::array<detail::EdgeSet, 4>;

    detail::bitboard_type pawn_moves() const noexcept;
    detail::WallAnchors available_wall_anchors() const noexcept;
    bool keeps_paths(detail::EdgeSet blocked, const player_paths_type * paths) const noexcept;
    void legal_actions_impl(ActionList & actions, bool use_paths) const noexcept;
    void append_walls(ActionList & actions, bool use_paths) const noexcept;
    void validate_player(int player) const;

    detail::edge_masks_type m_open_edges{};
    detail::WallAnchors m_walls;
    GameConfig m_config;
    std::uint64_t m_ply = 0;
    std::array<std::uint8_t, 4> m_pawns{};
    std::array<std::uint8_t, 4> m_walls_remaining{};
    int m_current_player = 0;
    int m_winner = -1;
}; /* end class GameState */

} /* end namespace quoridor */
