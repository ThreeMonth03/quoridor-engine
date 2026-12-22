#pragma once

#include <quoridor/rules/state.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <span>

namespace quoridor::detail
{

constexpr int MAX_PLAYERS = 4;
constexpr int STEP_VALUE = 100;
constexpr int PAWN_ORDER = 100000;
constexpr int WIN_ORDER = PAWN_ORDER * 2;
constexpr int WALL_PROGRESS_ORDER = 1000;
constexpr int HISTORY_MAX = 250;

struct PathMap
{
    int distance = 0;
    int last_layer = 0;
    // A wall intersects an optimal route if its anchor is in one of these sets.
    WallAnchors blocking_anchors;
    bitboard_type path_squares = 0;
    std::array<bitboard_type, MAX_SQUARES> layers;
}; /* end struct PathMap */

void build_path_map(const GameState & state, int seat, bool find_blocking_anchors, PathMap & map)
{
    const auto & open = state.open_edges();
    const int size = state.config().size;
    const auto pawn = square_bit(state.pawn_square(seat));
    auto frontier = state.goals(seat);
    auto reached = frontier;
    map.distance = -1;
    map.last_layer = 0;
    const int extra_layers = seat == state.current_player() ? 2 : 0;
    for (int depth = 0; frontier != 0; ++depth)
    {
        map.layers[depth] = frontier;
        map.last_layer = depth;
        if ((frontier & pawn) != 0)
        {
            map.distance = depth;
        }
        if (map.distance >= 0 && depth == map.distance + extra_layers)
        {
            break;
        }
        frontier = expand(frontier, open, size) & ~reached;
        reached |= frontier;
    }
    assert(map.distance >= 0);
    if (!find_blocking_anchors)
    {
        return;
    }

    // Walk all distance-decreasing edges reachable from the pawn.
    EdgeSet path;
    frontier = pawn;
    map.path_squares = pawn;
    for (int depth = map.distance; depth > 0; --depth)
    {
        const auto previous = map.layers[depth - 1];
        const auto north = step(frontier, NORTH, open, size) & previous;
        const auto east = step(frontier, EAST, open, size) & previous;
        const auto south = step(frontier, SOUTH, open, size) & previous;
        const auto west = step(frontier, WEST, open, size) & previous;
        path.north |= (north >> size) | south;
        path.east |= (east >> 1) | west;
        frontier = north | east | south | west;
        map.path_squares |= frontier;
    }
    map.blocking_anchors = {
        .horizontal = path.north | (path.north >> 1),
        .vertical = path.east | (path.east >> size),
    };
}

int pawn_move_distance(const PathMap & map, int square) noexcept
{
    const auto destination = square_bit(square);
    for (int depth = std::max(0, map.distance - 2); depth <= map.last_layer; ++depth)
    {
        if ((map.layers[depth] & destination) != 0)
        {
            return depth;
        }
    }
    // Every legal pawn move follows at most two open edges.
    assert(false);
    return map.distance + 2;
}

bool blocks_route(Action action, const PathMap & map) noexcept
{
    const auto anchors = action.kind == ActionKind::HWALL ? map.blocking_anchors.horizontal : map.blocking_anchors.vertical;
    return (anchors & square_bit(action.square)) != 0;
}

bitboard_type anchors_touching(bitboard_type squares, int size) noexcept
{
    return squares | (squares >> 1) | (squares >> size) | (squares >> (size + 1));
}

bitboard_type anchors_near_walls(const GameState & state) noexcept
{
    const auto & placed = state.placed_walls();
    const auto all_walls = placed.horizontal | placed.vertical;
    const int size = state.config().size;
    return (all_walls << 1) | (all_walls >> 1) | (all_walls << size) | (all_walls >> size) |
           (placed.horizontal << 2) | (placed.horizontal >> 2) | (placed.vertical << (2 * size)) |
           (placed.vertical >> (2 * size));
}

struct OrderedMove
{
    Action action{};
    int score = 0;
    bool preferred = true;
    bool quiet_wall = false;
    std::uint16_t race_cost = 0;
}; /* end struct OrderedMove */

struct MoveList
{
    std::array<OrderedMove, ActionList::CAPACITY> moves;
    std::size_t size = 0;
    std::size_t preferred = 0;
}; /* end struct MoveList */

using path_maps_type = std::array<PathMap, MAX_PLAYERS>;
using history_type = std::array<std::array<int, MAX_SQUARES>, MAX_PLAYERS>;

int wall_progress(const GameState & state, Action action, const path_maps_type & maps)
{
    const int seat = state.current_player();
    const int players = state.config().players;
    auto child = state;
    child.apply(action);
    int before = MAX_SQUARES;
    int after = MAX_SQUARES;
    for (int opponent = 0; opponent < players; ++opponent)
    {
        if (opponent != seat)
        {
            const int base = maps[opponent].distance;
            before = std::min(before, base);
            after = std::min(after, blocks_route(action, maps[opponent]) ? child.distance_to_goal(opponent) : base);
        }
    }
    const int own = blocks_route(action, maps[seat]) ? child.distance_to_goal(seat) - maps[seat].distance : 0;
    return after - before - own;
}

MoveList order_moves(const GameState & state, bool root, const history_type & history, const std::array<int, 2> & killers)
{
    ActionList legal;
    state.legal_actions(legal);
    assert(!legal.empty());
    if (legal.size() == 1)
    {
        return {.moves = {OrderedMove{.action = legal[0]}}, .size = 1, .preferred = 1};
    }
    const int seat = state.current_player();
    const int players = state.config().players;
    const int size = state.config().size;
    const bool has_walls = legal[legal.size() - 1].kind != ActionKind::MOVE;

    bitboard_type pawns = 0;
    bitboard_type opponent_paths = 0;
    path_maps_type maps;
    for (int player = 0; player < players; ++player)
    {
        if (has_walls || player == seat)
        {
            build_path_map(state, player, has_walls, maps[player]);
        }
        if (has_walls)
        {
            pawns |= square_bit(state.pawn_square(player));
            if (player != seat)
            {
                opponent_paths |= maps[player].path_squares;
            }
        }
    }
    const auto near = anchors_touching(pawns, size) |
                      (anchors_touching(opponent_paths, size) & anchors_near_walls(state));

    MoveList result;
    result.size = legal.size();
    std::size_t tail = result.size;
    for (const auto action : legal)
    {
        OrderedMove next{.action = action};
        if (action.kind == ActionKind::MOVE)
        {
            const int distance = pawn_move_distance(maps[seat], action.square);
            int killer_bonus = 0;
            if (action.square == killers[0])
            {
                killer_bonus = 2 * HISTORY_MAX;
            }
            else if (action.square == killers[1])
            {
                killer_bonus = HISTORY_MAX;
            }
            next.score = distance == 0 ? WIN_ORDER
                                       : PAWN_ORDER - STEP_VALUE * distance + killer_bonus + history[seat][action.square];
        }
        else if (action.kind != ActionKind::PASS)
        {
            bool stops_opponent_path = false;
            for (int player = 0; player < players; ++player)
            {
                if (player != seat && blocks_route(action, maps[player]))
                {
                    stops_opponent_path = true;
                    break;
                }
            }
            const bool nearby = (near & square_bit(action.square)) != 0;
            next.preferred = root || stops_opponent_path || nearby;
            if (next.preferred && (stops_opponent_path || blocks_route(action, maps[seat])))
            {
                next.score = WALL_PROGRESS_ORDER * wall_progress(state, action, maps);
            }
            next.quiet_wall = next.score <= 0 && !nearby;
        }
        if (next.preferred)
        {
            result.moves[result.preferred++] = next;
        }
        else
        {
            result.moves[--tail] = next;
        }
    }
    auto ordered = std::span(result.moves).first(result.size);
    std::ranges::reverse(ordered.subspan(tail));
    std::ranges::sort(ordered.first(result.preferred),
                      [](const auto & left, const auto & right)
                      {
                          if (left.score != right.score)
                          {
                              return left.score > right.score;
                          }
                          if (left.action.kind != right.action.kind)
                          {
                              return left.action.kind < right.action.kind;
                          }
                          return left.action.square < right.action.square;
                      });
    if (result.preferred == 0)
    {
        result.preferred = result.size;
    }
    return result;
}

void promote_move(MoveList & moves, Action action)
{
    auto ordered = std::span(moves.moves).first(moves.size);
    const auto chosen = std::ranges::find(ordered, action, &OrderedMove::action);
    if (chosen == ordered.end())
    {
        return;
    }
    if (!chosen->preferred && moves.preferred < moves.size)
    {
        ++moves.preferred;
    }
    std::rotate(ordered.begin(), chosen, chosen + 1);
}

} /* end namespace quoridor::detail */
