#pragma once

#include <cstdint>

namespace quoridor
{

class GameState;

// Count legal action sequences of exactly the specified depth.
std::uint64_t perft(const GameState & state, int depth);

} /* end namespace quoridor */
