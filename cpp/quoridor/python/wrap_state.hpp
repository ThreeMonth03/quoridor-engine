#pragma once

#include <pybind11/pybind11.h>

namespace quoridor::detail
{

void wrap_state(pybind11::module_ & module);

} /* end namespace quoridor::detail */
