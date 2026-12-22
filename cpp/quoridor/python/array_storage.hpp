#pragma once

#include <pybind11/numpy.h>

#include <cstdint>

namespace quoridor::detail
{

inline bool arrays_overlap(const pybind11::array & first, const pybind11::array & second)
{
    const auto first_address = reinterpret_cast<std::uintptr_t>(first.data());
    const auto second_address = reinterpret_cast<std::uintptr_t>(second.data());
    return first_address <= second_address ? second_address - first_address < static_cast<std::uintptr_t>(first.nbytes())
                                           : first_address - second_address < static_cast<std::uintptr_t>(second.nbytes());
}

} /* end namespace quoridor::detail */
