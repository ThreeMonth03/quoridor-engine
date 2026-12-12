#pragma once

#include <quoridor/rules/config.hpp>

#include <array>
#include <bit>
#include <cstdint>

namespace quoridor::detail
{

// GCC and Clang support a single integer wide enough for all 81 squares.
__extension__ using bitboard_type = unsigned __int128;

inline constexpr int MAX_SQUARES = MAX_BOARD_SIZE * MAX_BOARD_SIZE;

enum Direction : std::uint8_t
{
    NORTH,
    EAST,
    SOUTH,
    WEST,
}; /* end enum Direction */

inline constexpr std::array<Direction, 4> DIRECTIONS{NORTH, EAST, SOUTH, WEST};
using edge_masks_type = std::array<bitboard_type, DIRECTIONS.size()>;

struct EdgeSet
{
    // The bits mark the southern or western endpoint of each edge.
    bitboard_type north = 0;
    bitboard_type east = 0;
}; /* end struct EdgeSet */

struct WallAnchors
{
    bitboard_type horizontal = 0;
    bitboard_type vertical = 0;
}; /* end struct WallAnchors */

constexpr bitboard_type square_bit(int square) noexcept
{
    return bitboard_type{1} << square;
}

// The caller supplies a nonempty set.
inline int first_square(bitboard_type squares) noexcept
{
    const auto low = static_cast<std::uint64_t>(squares);
    return low != 0 ? std::countr_zero(low) : 64 + std::countr_zero(static_cast<std::uint64_t>(squares >> 64));
}

inline bitboard_type step(bitboard_type squares, Direction direction, const edge_masks_type & open, int size) noexcept
{
    const bitboard_type sources = squares & open[direction];
    switch (direction)
    {
    case NORTH:
        return sources << size;
    case EAST:
        return sources << 1;
    case SOUTH:
        return sources >> size;
    case WEST:
        return sources >> 1;
    }
    return 0;
}

inline bitboard_type expand(bitboard_type squares, const edge_masks_type & open, int size) noexcept
{
    return step(squares, NORTH, open, size) | step(squares, EAST, open, size) | step(squares, SOUTH, open, size) |
           step(squares, WEST, open, size);
}

inline void close_edges(edge_masks_type & open, EdgeSet blocked, int size) noexcept
{
    open[NORTH] &= ~blocked.north;
    open[SOUTH] &= ~(blocked.north << size);
    open[EAST] &= ~blocked.east;
    open[WEST] &= ~(blocked.east << 1);
}

} /* end namespace quoridor::detail */
