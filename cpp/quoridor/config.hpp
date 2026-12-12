#pragma once

#include <stdexcept>

namespace quoridor
{

inline constexpr int MIN_BOARD_SIZE = 3;
inline constexpr int MAX_BOARD_SIZE = 9;
inline constexpr int MAX_WALLS = 20;

struct GameConfig
{
    int size = MAX_BOARD_SIZE;
    int players = 2;
    int walls = players == 4 ? 5 : 10;
    int max_plies = 0;

    void validate() const;
}; /* end struct GameConfig */

inline void GameConfig::validate() const
{
    if (size < MIN_BOARD_SIZE || size > MAX_BOARD_SIZE)
    {
        throw std::invalid_argument("board size must be between 3 and 9");
    }
    if (players != 2 && players != 4)
    {
        throw std::invalid_argument("player count must be 2 or 4");
    }
    if (walls < 0 || walls > MAX_WALLS)
    {
        throw std::invalid_argument("walls per player must be between 0 and 20");
    }
    if (max_plies < 0)
    {
        throw std::invalid_argument("ply limit must be nonnegative");
    }
}

} /* end namespace quoridor */
