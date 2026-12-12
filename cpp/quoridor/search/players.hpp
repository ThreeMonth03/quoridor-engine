#pragma once

#include <quoridor/rules/action.hpp>
#include <random>

namespace quoridor
{

class GameState;

// Choose a legal pawn move that leaves the shortest distance to the goal.
// If the pawn cannot move, choose among the remaining legal actions.
Action greedy_action(const GameState & state, std::mt19937 & random);

// Choose uniformly among all legal actions in an ongoing game.
Action random_action(const GameState & state, std::mt19937 & random);

} /* end namespace quoridor */
