#include <quoridor/rules/state.hpp>

#include <array>
#include <cassert>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace quoridor::detail
{

struct Board
{
    edge_masks_type open{};
    edge_masks_type goals{};
    bitboard_type anchors = 0;
}; /* end struct Board */

constexpr Board make_board(int size) noexcept
{
    Board board;
    bitboard_type squares = 0;
    for (int row = 0; row < size; ++row)
    {
        for (int column = 0; column < size; ++column)
        {
            const auto square = square_bit(row * size + column);
            squares |= square;
            if (row < size - 1)
            {
                board.open[NORTH] |= square;
            }
            if (column < size - 1)
            {
                board.open[EAST] |= square;
            }
            if (row > 0)
            {
                board.open[SOUTH] |= square;
            }
            if (column > 0)
            {
                board.open[WEST] |= square;
            }
        }
    }
    for (const auto direction : DIRECTIONS)
    {
        board.goals[direction] = squares & ~board.open[direction];
    }
    board.anchors = board.open[NORTH] & board.open[EAST];
    return board;
}

constexpr auto make_boards() noexcept
{
    std::array<Board, MAX_BOARD_SIZE - MIN_BOARD_SIZE + 1> boards{};
    for (int size = MIN_BOARD_SIZE; size <= MAX_BOARD_SIZE; ++size)
    {
        boards[size - MIN_BOARD_SIZE] = make_board(size);
    }
    return boards;
}

constexpr auto BOARDS = make_boards();

constexpr const Board & board_for(int size) noexcept
{
    return BOARDS[size - MIN_BOARD_SIZE];
}

EdgeSet wall_edges(ActionKind kind, bitboard_type anchor, int size) noexcept
{
    return kind == ActionKind::HWALL ? EdgeSet{.north = anchor | (anchor << 1)} : EdgeSet{.east = anchor | (anchor << size)};
}

using layers_type = std::array<bitboard_type, MAX_SQUARES>;

int flood_to_goal(bitboard_type start, bitboard_type goal, const edge_masks_type & open, int size, layers_type * layers = nullptr) noexcept
{
    auto frontier = start;
    auto reached = start;
    int depth = 0;
    for (;;)
    {
        if (layers != nullptr)
        {
            (*layers)[depth] = frontier;
        }
        if ((frontier & goal) != 0)
        {
            return depth;
        }
        frontier = expand(frontier, open, size) & ~reached;
        if (frontier == 0)
        {
            return -1;
        }
        reached |= frontier;
        ++depth;
    }
}

EdgeSet path_to_goal(bitboard_type start, bitboard_type goal, const edge_masks_type & open, int size) noexcept
{
    layers_type layers;
    int depth = flood_to_goal(start, goal, open, size, &layers);
    assert(depth >= 0);
    auto square = square_bit(first_square(layers[depth] & goal));
    EdgeSet path;
    // Every square in a BFS layer has a parent in the previous layer.
    while (depth > 0)
    {
        const auto previous = layers[--depth];
        for (const auto direction : DIRECTIONS)
        {
            const auto parent = step(square, direction, open, size) & previous;
            if (parent == 0)
            {
                continue;
            }
            switch (direction)
            {
            case NORTH:
                path.north |= square;
                break;
            case EAST:
                path.east |= square;
                break;
            case SOUTH:
                path.north |= parent;
                break;
            case WEST:
                path.east |= parent;
                break;
            }
            square = parent;
            break;
        }
    }
    return path;
}

} /* end namespace quoridor::detail */

namespace quoridor
{

static_assert(std::is_trivially_copyable_v<GameState>);

GameState GameState::initial(GameConfig config)
{
    config.validate();
    const int size = config.size;
    const int last = size - 1;
    const int middle = size / 2;
    const int opposite_middle = last - middle;
    const auto north = static_cast<std::uint8_t>(last * size + opposite_middle);

    GameState state;
    state.m_config = config;
    state.m_open_edges = detail::board_for(size).open;
    state.m_pawns[0] = static_cast<std::uint8_t>(middle);
    if (config.players == 2)
    {
        state.m_pawns[1] = north;
    }
    else
    {
        state.m_pawns[1] = static_cast<std::uint8_t>(opposite_middle * size);
        state.m_pawns[2] = north;
        state.m_pawns[3] = static_cast<std::uint8_t>(middle * size + last);
    }
    state.m_walls_remaining.fill(static_cast<std::uint8_t>(config.walls));
    return state;
}

bool GameState::is_terminal() const noexcept
{
    return m_winner != -1 || (m_config.max_plies > 0 && std::cmp_greater_equal(m_ply, m_config.max_plies));
}

void GameState::validate_player(int player) const
{
    if (player < 0 || player >= m_config.players)
    {
        throw std::out_of_range("player index is outside the game");
    }
}

int GameState::pawn_square(int player) const
{
    validate_player(player);
    return m_pawns[player];
}

int GameState::walls_remaining(int player) const
{
    validate_player(player);
    return m_walls_remaining[player];
}

detail::bitboard_type GameState::goals(int player) const noexcept
{
    const int goal_direction = player * (4 / m_config.players);
    return detail::board_for(m_config.size).goals[goal_direction];
}

detail::bitboard_type GameState::pawn_moves() const noexcept
{
    using namespace detail;
    bitboard_type occupied = 0;
    for (int player = 0; player < m_config.players; ++player)
    {
        occupied |= square_bit(m_pawns[player]);
    }

    const auto pawn = square_bit(m_pawns[m_current_player]);
    const int size = m_config.size;
    bitboard_type moves = 0;
    for (const auto direction : DIRECTIONS)
    {
        const auto adjacent = step(pawn, direction, m_open_edges, size);
        if ((adjacent & occupied) == 0)
        {
            moves |= adjacent;
            continue;
        }
        const auto beyond = step(adjacent, direction, m_open_edges, size);
        if (beyond != 0)
        {
            moves |= beyond & ~occupied;
            continue;
        }
        const auto clockwise = DIRECTIONS[(direction + 1) % DIRECTIONS.size()];
        const auto counterclockwise = DIRECTIONS[(direction + 3) % DIRECTIONS.size()];
        moves |= (step(adjacent, clockwise, m_open_edges, size) | step(adjacent, counterclockwise, m_open_edges, size)) &
                 ~occupied;
    }
    return moves;
}

detail::WallAnchors GameState::available_wall_anchors() const noexcept
{
    const int size = m_config.size;
    const auto anchors = detail::board_for(size).anchors;
    const auto occupied = m_walls.horizontal | m_walls.vertical;
    // The anchor mask removes shifts that cross the east or west board edge.
    return {.horizontal = anchors & ~(occupied | (m_walls.horizontal << 1) | (m_walls.horizontal >> 1)),
            .vertical = anchors & ~(occupied | (m_walls.vertical << size) | (m_walls.vertical >> size))};
}

bool GameState::keeps_paths(detail::EdgeSet blocked, const player_paths_type * paths) const noexcept
{
    auto open = m_open_edges;
    const int size = m_config.size;
    detail::close_edges(open, blocked, size);
    for (int player = 0; player < m_config.players; ++player)
    {
        if (paths != nullptr)
        {
            const auto & path = (*paths)[player];
            if (((blocked.north & path.north) | (blocked.east & path.east)) == 0)
            {
                continue;
            }
        }
        if (detail::flood_to_goal(detail::square_bit(m_pawns[player]), goals(player), open, size) < 0)
        {
            return false;
        }
    }
    return true;
}

void GameState::append_walls(ActionList & actions, bool use_paths) const noexcept
{
    using namespace detail;
    const auto available = available_wall_anchors();
    if ((available.horizontal | available.vertical) == 0)
    {
        return;
    }

    const int size = m_config.size;
    player_paths_type paths;
    WallAnchors needs_check = available;
    if (use_paths)
    {
        EdgeSet used_edges;
        for (int player = 0; player < m_config.players; ++player)
        {
            auto & path = paths[player];
            path = path_to_goal(square_bit(m_pawns[player]), goals(player), m_open_edges, size);
            used_edges.north |= path.north;
            used_edges.east |= path.east;
        }
        // An anchor can cover a path edge with either of its two segments.
        needs_check.horizontal = used_edges.north | (used_edges.north >> 1);
        needs_check.vertical = used_edges.east | (used_edges.east >> size);
    }

    const auto append = [&](ActionKind kind, bitboard_type anchors, bitboard_type check)
    {
        while (anchors != 0)
        {
            const int square = first_square(anchors);
            anchors &= anchors - 1;
            const auto anchor = square_bit(square);
            if ((check & anchor) == 0 || keeps_paths(wall_edges(kind, anchor, size), use_paths ? &paths : nullptr))
            {
                actions.push_back({.kind = kind, .square = square});
            }
        }
    };
    append(ActionKind::HWALL, available.horizontal, needs_check.horizontal);
    append(ActionKind::VWALL, available.vertical, needs_check.vertical);
}

void GameState::legal_pawn_actions(ActionList & actions) const noexcept
{
    actions.clear();
    if (is_terminal())
    {
        return;
    }

    auto moves = pawn_moves();
    while (moves != 0)
    {
        actions.push_back({.kind = ActionKind::MOVE, .square = detail::first_square(moves)});
        moves &= moves - 1;
    }
}

void GameState::legal_actions_impl(ActionList & actions, bool use_paths) const noexcept
{
    legal_pawn_actions(actions);
    if (is_terminal())
    {
        return;
    }
    if (m_walls_remaining[m_current_player] > 0)
    {
        append_walls(actions, use_paths);
    }
    if (actions.empty())
    {
        actions.push_back({.kind = ActionKind::PASS, .square = PASS_SQUARE});
    }
}

void GameState::legal_actions(ActionList & actions) const noexcept
{
    legal_actions_impl(actions, true);
}

void GameState::legal_actions_slow(ActionList & actions) const noexcept
{
    legal_actions_impl(actions, false);
}

bool GameState::is_legal(Action action) const noexcept
{
    if (is_terminal())
    {
        return false;
    }
    if (action.kind == ActionKind::PASS)
    {
        if (action.square != PASS_SQUARE || pawn_moves() != 0)
        {
            return false;
        }
        ActionList walls;
        if (m_walls_remaining[m_current_player] > 0)
        {
            append_walls(walls, true);
        }
        return walls.empty();
    }

    const int size = m_config.size;
    if (action.square < 0 || action.square >= size * size)
    {
        return false;
    }
    const auto square = detail::square_bit(action.square);
    switch (action.kind)
    {
    case ActionKind::MOVE:
        return (pawn_moves() & square) != 0;
    case ActionKind::HWALL:
    case ActionKind::VWALL:
    {
        if (m_walls_remaining[m_current_player] == 0)
        {
            return false;
        }
        const auto anchors = available_wall_anchors();
        const auto allowed = action.kind == ActionKind::HWALL ? anchors.horizontal : anchors.vertical;
        return (allowed & square) != 0 && keeps_paths(detail::wall_edges(action.kind, square, size), nullptr);
    }
    case ActionKind::PASS:
        break; // Handled above, where no square is expected.
    }
    return false;
}

void GameState::apply(Action action) noexcept
{
    switch (action.kind)
    {
    case ActionKind::MOVE:
        m_pawns[m_current_player] = static_cast<std::uint8_t>(action.square);
        if ((goals(m_current_player) & detail::square_bit(action.square)) != 0)
        {
            m_winner = m_current_player;
        }
        break;
    case ActionKind::HWALL:
    case ActionKind::VWALL:
    {
        const auto anchor = detail::square_bit(action.square);
        auto & placed = action.kind == ActionKind::HWALL ? m_walls.horizontal : m_walls.vertical;
        placed |= anchor;
        detail::close_edges(m_open_edges, detail::wall_edges(action.kind, anchor, m_config.size), m_config.size);
        --m_walls_remaining[m_current_player];
        break;
    }
    case ActionKind::PASS:
        break;
    }
    m_current_player = (m_current_player + 1) % m_config.players;
    ++m_ply;
}

void GameState::apply_checked(Action action)
{
    if (!is_legal(action))
    {
        throw std::invalid_argument("action is not legal in the current position");
    }
    apply(action);
}

int GameState::distance_to_goal(int player) const
{
    validate_player(player);
    return detail::flood_to_goal(detail::square_bit(m_pawns[player]), goals(player), m_open_edges, m_config.size);
}

} /* end namespace quoridor */
