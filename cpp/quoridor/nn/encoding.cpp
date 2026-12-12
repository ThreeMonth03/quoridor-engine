#include <quoridor/nn/encoding.hpp>

#include <quoridor/rules/bitboard.hpp>

#include <algorithm>
#include <array>
#include <stdexcept>

namespace quoridor::detail
{

constexpr int PAWN_PLANE = 0;
constexpr int HWALL_PLANE = 4;
constexpr int VWALL_PLANE = 5;
constexpr int DISTANCE_PLANE = 6;
constexpr int WALLS_LEFT_PLANE = 10;
constexpr int BOARD_PLANE = 14;
constexpr int FOUR_PLAYER_PLANE = 15;
constexpr float WALLS_SCALE = 10.0F;
constexpr float UNREACHABLE = -1.0F;
constexpr std::array POLICY_KINDS{ActionKind::MOVE, ActionKind::HWALL, ActionKind::VWALL};

void validate_encoding_size(int size)
{
    if (size < MIN_BOARD_SIZE || size > MAX_BOARD_SIZE)
    {
        throw std::invalid_argument("board size must be between 3 and 9");
    }
}

int canonical_turns(const GameState & state) noexcept
{
    return state.current_player() * (4 / state.config().players);
}

int rotate_square(int square, int size, int last, int turns) noexcept
{
    const int column = square % size;
    const int row = square / size;
    switch (turns)
    {
    case 0:
        return square;
    case 1:
        return column * size + (last - row);
    case 2:
        return (last - row) * size + (last - column);
    default: // Three counter-clockwise quarter turns.
        return (last - column) * size + row;
    }
}

bool is_wall_padding(int square, int size) noexcept
{
    return square % size == size - 1 || square / size == size - 1;
}

Action rotate_action(Action action, int size, int turns) noexcept
{
    if (action.kind == ActionKind::MOVE)
    {
        action.square = rotate_square(action.square, size, size - 1, turns);
    }
    else if (action.kind != ActionKind::PASS)
    {
        action.square = rotate_square(action.square, size, size - 2, turns);
        if (turns % 2 != 0)
        {
            action.kind = action.kind == ActionKind::HWALL ? ActionKind::VWALL : ActionKind::HWALL;
        }
    }
    return action;
}

int canonical_policy_index(Action action, int area) noexcept
{
    switch (action.kind)
    {
    case ActionKind::MOVE:
        return action.square;
    case ActionKind::HWALL:
        return area + action.square;
    case ActionKind::VWALL:
        return 2 * area + action.square;
    case ActionKind::PASS:
        return 3 * area;
    }
    return -1; // The caller supplies a valid action kind.
}

void validate_policy_index(int size, int index)
{
    if (index < 0 || index >= nn::policy_size(size))
    {
        throw std::invalid_argument("policy index is outside the policy");
    }
}

void validate_feature_length(std::size_t area, std::size_t length)
{
    if (length != nn::FEATURE_PLANES * area)
    {
        throw std::invalid_argument("feature buffer has the wrong length");
    }
}

void encode_distance_plane(const GameState & state, int player, std::span<const int> canonical_squares, std::span<float> plane) noexcept
{
    const int size = state.config().size;
    const auto scale = static_cast<float>(size - 1);
    std::ranges::fill(plane, UNREACHABLE);
    auto frontier = state.goals(player);
    auto reached = frontier;
    for (int distance = 0; frontier != 0; ++distance)
    {
        const float value = static_cast<float>(distance) / scale;
        for (auto squares = frontier; squares != 0; squares &= squares - 1)
        {
            plane[canonical_squares[first_square(squares)]] = value;
        }
        frontier = expand(frontier, state.open_edges(), size) & ~reached;
        reached |= frontier;
    }
}

int mirror_square(int square, int size, int last) noexcept
{
    return (square / size) * size + (last - square % size);
}

int mirror_relative_seat(int players, int seat) noexcept
{
    return players == 4 && (seat == 1 || seat == 3) ? 4 - seat : seat;
}

int mirror_feature_plane(int players, int plane) noexcept
{
    for (const int first : {PAWN_PLANE, DISTANCE_PLANE, WALLS_LEFT_PLANE})
    {
        if (first <= plane && plane < first + 4)
        {
            return first + mirror_relative_seat(players, plane - first);
        }
    }
    return plane;
}

} /* end namespace quoridor::detail */

namespace quoridor::nn
{

int action_to_index(const GameState & state, Action action)
{
    using namespace detail;
    const int size = state.config().size;
    const int area = size * size;
    if (action.kind == ActionKind::PASS && action.square == PASS_SQUARE)
    {
        return policy_size(size) - 1;
    }
    if (action.square < 0 || action.square >= area ||
        std::ranges::find(POLICY_KINDS, action.kind) == POLICY_KINDS.end() ||
        (action.kind != ActionKind::MOVE && is_wall_padding(action.square, size)))
    {
        throw std::invalid_argument("action has no policy index on this board");
    }
    return canonical_policy_index(rotate_action(action, size, canonical_turns(state)), area);
}

Action index_to_action(const GameState & state, int index)
{
    using namespace detail;
    const int size = state.config().size;
    validate_policy_index(size, index);
    if (index == policy_size(size) - 1)
    {
        return {.kind = ActionKind::PASS, .square = PASS_SQUARE};
    }
    const int area = size * size;
    const Action action{.kind = POLICY_KINDS[index / area], .square = index % area};
    if (action.kind != ActionKind::MOVE && is_wall_padding(action.square, size))
    {
        throw std::invalid_argument("policy index names a wall padding slot");
    }
    return rotate_action(action, size, (4 - canonical_turns(state)) % 4);
}

void encode_features(const GameState & state, std::span<float> features)
{
    using namespace detail;
    const auto & config = state.config();
    const int size = config.size;
    const int area = size * size;
    const int turns = canonical_turns(state);
    const auto plane_length = static_cast<std::size_t>(area);
    validate_feature_length(plane_length, features.size());
    const auto plane = [features, plane_length](int channel)
    { return features.subspan(channel * plane_length, plane_length); };

    std::ranges::fill(features, 0.0F);
    std::ranges::fill(plane(BOARD_PLANE), 1.0F);
    std::ranges::fill(plane(FOUR_PLAYER_PLANE), config.players == 4 ? 1.0F : 0.0F);

    std::array<int, MAX_SQUARES> canonical_squares;
    for (int square = 0; square < area; ++square)
    {
        canonical_squares[square] = rotate_square(square, size, size - 1, turns);
    }
    for (int relative = 0; relative < config.players; ++relative)
    {
        const int player = (state.current_player() + relative) % config.players;
        plane(PAWN_PLANE + relative)[canonical_squares[state.pawn_square(player)]] = 1.0F;
        encode_distance_plane(state, player, std::span(canonical_squares).first(area), plane(DISTANCE_PLANE + relative));
        std::ranges::fill(plane(WALLS_LEFT_PLANE + relative), static_cast<float>(state.walls_remaining(player)) / WALLS_SCALE);
    }

    const auto write_walls = [&](bitboard_type anchors, ActionKind kind)
    {
        for (; anchors != 0; anchors &= anchors - 1)
        {
            const Action wall = rotate_action({.kind = kind, .square = first_square(anchors)}, size, turns);
            plane(wall.kind == ActionKind::HWALL ? HWALL_PLANE : VWALL_PLANE)[wall.square] = 1.0F;
        }
    };
    write_walls(state.placed_walls().horizontal, ActionKind::HWALL);
    write_walls(state.placed_walls().vertical, ActionKind::VWALL);
}

void encode_policy_mask(const GameState & state, std::span<std::uint8_t> legal_mask)
{
    using namespace detail;
    const int size = state.config().size;
    const int area = size * size;
    const int turns = canonical_turns(state);
    if (legal_mask.size() != static_cast<std::size_t>(policy_size(size)))
    {
        throw std::invalid_argument("legal mask buffer has the wrong length");
    }
    std::ranges::fill(legal_mask, std::uint8_t{0});
    ActionList actions;
    state.legal_actions(actions);
    for (const Action action : actions)
    {
        legal_mask[canonical_policy_index(rotate_action(action, size, turns), area)] = 1;
    }
}

int value_index(const GameState & state, int winner)
{
    const int players = state.config().players;
    if (winner == -1)
    {
        return VALUE_CATEGORIES - 1;
    }
    if (winner < 0 || winner >= players)
    {
        throw std::invalid_argument("winning seat is outside the game");
    }
    return (winner - state.current_player() + players) % players;
}

int mirror_policy_index(int size, int index)
{
    using namespace detail;
    validate_encoding_size(size);
    validate_policy_index(size, index);
    if (index == policy_size(size) - 1)
    {
        return index;
    }
    const int area = size * size;
    const int plane = index / area;
    const int square = index % area;
    if (plane != 0 && is_wall_padding(square, size))
    {
        return index;
    }
    return plane * area + mirror_square(square, size, size - (plane == 0 ? 1 : 2));
}

int mirror_value_index(int players, int index)
{
    if (players != 2 && players != 4)
    {
        throw std::invalid_argument("player count must be 2 or 4");
    }
    if (index < 0 || index >= VALUE_CATEGORIES)
    {
        throw std::invalid_argument("value index is outside the value target");
    }
    return detail::mirror_relative_seat(players, index);
}

void mirror_features(int size, std::span<const float> features, std::span<float> mirrored)
{
    using namespace detail;
    validate_encoding_size(size);
    const int area = size * size;
    const auto plane_length = static_cast<std::size_t>(area);
    validate_feature_length(plane_length, features.size());
    validate_feature_length(plane_length, mirrored.size());
    const int players = features[FOUR_PLAYER_PLANE * plane_length] == 0.0F ? 2 : 4;
    for (int plane = 0; plane < FEATURE_PLANES; ++plane)
    {
        const bool wall = plane == HWALL_PLANE || plane == VWALL_PLANE;
        const auto source = features.subspan(plane * plane_length, plane_length);
        const auto target = mirrored.subspan(mirror_feature_plane(players, plane) * plane_length, plane_length);
        for (int square = 0; square < area; ++square)
        {
            const int reflected = wall && is_wall_padding(square, size) ? square : mirror_square(square, size, size - (wall ? 2 : 1));
            target[reflected] = source[square];
        }
    }
}

} /* end namespace quoridor::nn */
