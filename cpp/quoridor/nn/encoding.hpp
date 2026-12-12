#pragma once

#include <quoridor/rules/state.hpp>

#include <cstdint>
#include <span>

namespace quoridor::nn
{

inline constexpr int FEATURE_PLANES = 16;
inline constexpr int VALUE_CATEGORIES = 5;

constexpr int policy_size(int size) noexcept { return 3 * size * size + 1; }

// Convert between board-frame actions and canonical policy slots. Legality is
// independent of this mapping. Invalid actions and padding slots throw.
int action_to_index(const GameState & state, Action action);
Action index_to_action(const GameState & state, int index);

void encode_features(const GameState & state, std::span<float> features);
void encode_policy_mask(const GameState & state, std::span<std::uint8_t> legal_mask);

// Label the position using the eventual absolute winning seat, or -1 for draw.
int value_index(const GameState & state, int winner);

int mirror_policy_index(int size, int index);
int mirror_value_index(int players, int index);

// Reflect a single encoded position into separate output storage.
void mirror_features(int size, std::span<const float> features, std::span<float> mirrored);

} /* end namespace quoridor::nn */
