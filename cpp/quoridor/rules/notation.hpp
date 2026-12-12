#pragma once

#include <quoridor/rules/action.hpp>
#include <string>
#include <string_view>

namespace quoridor
{

class GameState;

// Convert between a square name and its row-major board index.
int parse_square(std::string_view name, int size);
std::string format_square(int square, int size);

// Parse notation and validate the square or wall anchor against the board size.
Action parse_action(std::string_view notation, int size);

// Parse notation and require that the action is legal in the given position.
Action parse_action(std::string_view notation, const GameState & state);

// Write an action in canonical lowercase notation.
std::string format_action(Action action, int size);

} /* end namespace quoridor */
