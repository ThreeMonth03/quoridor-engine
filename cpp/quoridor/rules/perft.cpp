#include <quoridor/rules/perft.hpp>
#include <quoridor/rules/state.hpp>
#include <stdexcept>

namespace quoridor
{

std::uint64_t perft(const GameState & state, int depth)
{
    if (depth < 0)
    {
        throw std::invalid_argument("perft depth must be nonnegative");
    }
    if (depth == 0)
    {
        return 1;
    }

    ActionList actions;
    state.legal_actions(actions);
    if (depth == 1)
    {
        return actions.size();
    }

    std::uint64_t nodes = 0;
    for (const Action action : actions)
    {
        GameState child = state;
        child.apply(action);
        nodes += perft(child, depth - 1);
    }
    return nodes;
}

} /* end namespace quoridor */
