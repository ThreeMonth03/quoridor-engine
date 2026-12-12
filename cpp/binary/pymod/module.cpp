#include <quoridor/python/wrap_state.hpp>

#include <pybind11/pybind11.h>

PYBIND11_MODULE(_core, module)
{
    module.doc() = "Quoridor rules and notation backed by the C++ core.";
    quoridor::detail::wrap_state(module);
}
