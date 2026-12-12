#include <quoridor/python/wrap_mcts.hpp>
#include <quoridor/python/wrap_nn.hpp>
#include <quoridor/python/wrap_state.hpp>

#include <pybind11/pybind11.h>

PYBIND11_MODULE(_core, module)
{
    module.doc() = "Quoridor rules, notation, neural-network encoding, and MCTS backed by the C++ core.";
    quoridor::detail::wrap_state(module);
    quoridor::detail::wrap_nn(module);
    quoridor::detail::wrap_mcts(module);
}
