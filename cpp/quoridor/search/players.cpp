#include <quoridor/search/players.hpp>
#include <quoridor/rules/state.hpp>
#include <cassert>
#include <limits>

namespace quoridor::detail
{

Action sample_action(const ActionList & actions, std::mt19937 & random)
{
    assert(!actions.empty());
    std::uniform_int_distribution<std::size_t> index(0, actions.size() - 1);
    return actions[index(random)];
}

} /* end namespace quoridor::detail */

namespace quoridor
{

Action greedy_action(const GameState & state, std::mt19937 & random)
{
    ActionList moves;
    state.legal_pawn_actions(moves);
    if (moves.empty())
    {
        // An enclosed pawn may only have wall placements or a forced pass.
        return random_action(state, random);
    }

    const int player = state.current_player();
    int best_distance = std::numeric_limits<int>::max();
    ActionList best_moves;
    for (const Action action : moves)
    {
        auto child = state;
        child.apply(action);
        const int distance = child.distance_to_goal(player);
        if (distance < best_distance)
        {
            best_distance = distance;
            best_moves.clear();
        }
        if (distance == best_distance)
        {
            best_moves.push_back(action);
        }
    }
    return detail::sample_action(best_moves, random);
}

Action random_action(const GameState & state, std::mt19937 & random)
{
    ActionList actions;
    state.legal_actions(actions);
    return detail::sample_action(actions, random);
}

} /* end namespace quoridor */
