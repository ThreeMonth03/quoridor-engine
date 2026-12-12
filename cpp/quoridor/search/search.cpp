#include <quoridor/search/search.hpp>
#include <quoridor/rules/state.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace quoridor::detail
{

using clock_type = std::chrono::steady_clock;
using hash_type = std::uint64_t;

constexpr int MAX_DEPTH = 64;
constexpr int INFINITY_SCORE = SEARCH_MATE_SCORE + 1;
constexpr int ASPIRATION_RADIUS = 100;
constexpr int MAX_PLAYERS = 4;
constexpr int STEP_VALUE = 100;
constexpr int TEMPO = 12;
constexpr int PAWN_ORDER = 100000;
constexpr int WIN_ORDER = PAWN_ORDER * 2;
constexpr int WALL_PROGRESS_ORDER = 1000;
constexpr int HISTORY_MAX = 250;
constexpr std::size_t BYTES_PER_MB = std::size_t{1024} * 1024;
constexpr hash_type CONFIG_DOMAIN = hash_type{1} << 62;
constexpr hash_type PLY_LIMIT_DOMAIN = hash_type{1} << 63;
constexpr std::chrono::milliseconds DEFAULT_MOVE_TIME{1000};
// The last few walls are important for keeping a lead when the opponent can
// still divert our route. A large reserve has much less value per wall.
constexpr std::array WALL_VALUE{
    0,
    180,
    310,
    410,
    485,
    545,
    590,
    625,
    655,
    680,
    700,
    718,
    735,
    751,
    766,
    780,
    793,
    805,
    816,
    826,
    835,
};
static_assert(WALL_VALUE.size() == MAX_WALLS + 1);

constexpr hash_type mix_hash(hash_type key) noexcept
{
    // SplitMix64's output permutation gives deterministic, independent-looking keys.
    key += 0x9e3779b97f4a7c15ULL;
    key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
    key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
    return key ^ (key >> 31);
}

struct Zobrist
{
    std::array<std::array<hash_type, MAX_SQUARES>, MAX_PLAYERS> pawns{};
    std::array<std::array<hash_type, MAX_WALLS + 1>, MAX_PLAYERS> reserves{};
    std::array<std::array<hash_type, MAX_SQUARES>, 2> walls{};
    std::array<hash_type, MAX_PLAYERS> turns{};
}; /* end struct Zobrist */

constexpr Zobrist make_zobrist() noexcept
{
    Zobrist keys;
    hash_type index = 0;
    const auto fill = [&index](auto & row)
    {
        for (auto & key : row)
        {
            key = mix_hash(++index);
        }
    };
    for (auto & row : keys.pawns)
    {
        fill(row);
    }
    for (auto & row : keys.reserves)
    {
        fill(row);
    }
    for (auto & row : keys.walls)
    {
        fill(row);
    }
    fill(keys.turns);
    return keys;
}

constexpr Zobrist ZOBRIST = make_zobrist();

int wall_orientation(ActionKind kind) noexcept
{
    return kind == ActionKind::HWALL ? 0 : 1;
}

hash_type position_key(const GameState & state)
{
    const auto & config = state.config();
    const auto layout = static_cast<hash_type>(config.size) * MAX_PLAYERS + static_cast<hash_type>(config.players);
    auto key = mix_hash(CONFIG_DOMAIN | layout);
    key ^= ZOBRIST.turns[state.current_player()];
    for (int seat = 0; seat < config.players; ++seat)
    {
        key ^= ZOBRIST.pawns[seat][state.pawn_square(seat)] ^ ZOBRIST.reserves[seat][state.walls_remaining(seat)];
    }
    const auto & walls = state.placed_walls();
    for (int orientation = 0; orientation < 2; ++orientation)
    {
        auto placed = orientation == 0 ? walls.horizontal : walls.vertical;
        while (placed != 0)
        {
            key ^= ZOBRIST.walls[orientation][first_square(placed)];
            placed &= placed - 1;
        }
    }
    return key;
}

hash_type child_key(const GameState & state, Action action, hash_type key)
{
    const int seat = state.current_player();
    key ^= ZOBRIST.turns[seat] ^ ZOBRIST.turns[1 - seat];
    if (action.kind == ActionKind::MOVE)
    {
        return key ^ ZOBRIST.pawns[seat][state.pawn_square(seat)] ^ ZOBRIST.pawns[seat][action.square];
    }
    if (action.kind != ActionKind::PASS)
    {
        const int reserve = state.walls_remaining(seat);
        return key ^ ZOBRIST.reserves[seat][reserve] ^ ZOBRIST.reserves[seat][reserve - 1] ^
               ZOBRIST.walls[wall_orientation(action.kind)][action.square];
    }
    return key;
}

hash_type table_key(const GameState & state, hash_type key) noexcept
{
    // The same board can have a different value when its draw deadline is closer.
    const auto limit = static_cast<hash_type>(state.config().max_plies);
    return limit == 0 ? key : key ^ mix_hash(PLY_LIMIT_DOMAIN | (limit - state.ply()));
}

enum class Bound : std::uint8_t
{
    EXACT,
    LOWER,
    UPPER,
}; /* end enum class Bound */

struct TableEntry
{
    hash_type key = 0;
    Action action{};
    std::uint32_t generation = 0;
    std::int16_t score = 0;
    std::int8_t depth = 0;
    Bound bound = Bound::EXACT;
}; /* end struct TableEntry */

struct TableBucket
{
    TableEntry deep;
    TableEntry recent;
}; /* end struct TableBucket */

std::size_t bucket_count(std::size_t megabytes)
{
    if (megabytes > std::numeric_limits<std::size_t>::max() / BYTES_PER_MB)
    {
        throw std::invalid_argument("hash size is too large");
    }
    return std::max(std::size_t{1}, megabytes) * BYTES_PER_MB / sizeof(TableBucket);
}

class TranspositionTable
{
public:
    explicit TranspositionTable(std::size_t hash_mb);
    TranspositionTable(const TranspositionTable &) = delete;
    TranspositionTable(TranspositionTable &&) = delete;
    TranspositionTable & operator=(const TranspositionTable &) = delete;
    TranspositionTable & operator=(TranspositionTable &&) = delete;
    ~TranspositionTable() = default;

    void begin_search();
    std::uint32_t generation() const noexcept { return m_generation; }
    const TableEntry * find(hash_type key) const noexcept;
    void store(hash_type key, Action action, int score, int depth, Bound bound) noexcept;

private:
    std::vector<TableBucket> m_buckets;
    std::uint32_t m_generation = 0;
}; /* end class TranspositionTable */

TranspositionTable::TranspositionTable(std::size_t hash_mb)
    : m_buckets(bucket_count(hash_mb))
{
}

void TranspositionTable::begin_search()
{
    if (++m_generation == 0)
    {
        std::ranges::fill(m_buckets, TableBucket{});
        ++m_generation;
    }
}

const TableEntry * TranspositionTable::find(hash_type key) const noexcept
{
    const auto & bucket = m_buckets[key % m_buckets.size()];
    for (const auto * entry : {&bucket.deep, &bucket.recent})
    {
        if (entry->key == key && entry->generation != 0)
        {
            return entry;
        }
    }
    return nullptr;
}

void TranspositionTable::store(hash_type key, Action action, int score, int depth, Bound bound) noexcept
{
    auto & bucket = m_buckets[key % m_buckets.size()];
    TableEntry * target = &bucket.recent;
    if (bucket.deep.key == key ||
        (bucket.recent.key != key && (bucket.deep.generation != m_generation || depth >= bucket.deep.depth)))
    {
        target = &bucket.deep;
    }
    if (target->key == key && target->generation == m_generation &&
        (target->depth > depth || (target->depth == depth && target->bound == Bound::EXACT)))
    {
        return;
    }
    *target = {
        .key = key,
        .action = action,
        .generation = m_generation,
        .score = static_cast<std::int16_t>(score),
        .depth = static_cast<std::int8_t>(depth),
        .bound = bound,
    };
}

int score_for_table(int score, int ply) noexcept
{
    if (score >= SEARCH_MATE_THRESHOLD)
    {
        return score + ply;
    }
    if (score <= -SEARCH_MATE_THRESHOLD)
    {
        return score - ply;
    }
    return score;
}

int score_from_table(int score, int ply) noexcept
{
    return score_for_table(score, -ply);
}

int terminal_score(const GameState & state, int seat, int ply) noexcept
{
    if (state.winner() == -1)
    {
        return 0;
    }
    return state.winner() == seat ? SEARCH_MATE_SCORE - ply : ply - SEARCH_MATE_SCORE;
}

int square_separation(int first, int second, int size) noexcept
{
    return std::abs(first % size - second % size) + std::abs(first / size - second / size);
}

int evaluate_two(const GameState & state, int ply)
{
    const int seat = state.current_player();
    const int opponent = 1 - seat;
    const int own_distance = state.distance_to_goal(seat);
    const int other_distance = state.distance_to_goal(opponent);
    const int own_walls = state.walls_remaining(seat);
    const int other_walls = state.walls_remaining(opponent);
    if (own_walls == 0 && other_walls == 0)
    {
        // Before the pawns can become neighbours, each move can cover only one edge.
        const int winning_ply = std::min(2 * own_distance - 1, 2 * other_distance);
        const int separation = square_separation(state.pawn_square(seat), state.pawn_square(opponent), state.config().size);
        if (winning_ply < separation)
        {
            const auto limit = static_cast<std::uint64_t>(state.config().max_plies);
            if (limit != 0 && state.ply() + static_cast<std::uint64_t>(winning_ply) > limit)
            {
                return 0;
            }
            const int score = SEARCH_MATE_SCORE - ply - winning_ply;
            return own_distance <= other_distance ? score : -score;
        }
    }
    return STEP_VALUE * (other_distance - own_distance) + WALL_VALUE[own_walls] - WALL_VALUE[other_walls] + TEMPO;
}

int evaluate_four(const GameState & state, int seat)
{
    const auto value = [&](int player)
    {
        return -STEP_VALUE * state.distance_to_goal(player) + WALL_VALUE[state.walls_remaining(player)] +
               (player == state.current_player() ? TEMPO : 0);
    };
    int threat = -INFINITY_SCORE;
    for (int player = 0; player < state.config().players; ++player)
    {
        if (player != seat)
        {
            threat = std::max(threat, value(player));
        }
    }
    return value(seat) - threat;
}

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
}; /* end struct OrderedMove */

struct MoveList
{
    std::array<OrderedMove, ActionList::CAPACITY> moves;
    std::size_t size = 0;
    std::size_t preferred = 0;
}; /* end struct MoveList */

using path_maps_type = std::array<PathMap, MAX_PLAYERS>;
using history_type = std::array<std::array<int, MAX_SQUARES>, MAX_PLAYERS>;
using killers_type = std::array<std::array<int, 2>, MAX_DEPTH>;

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

class SearchSession
{
public:
    SearchSession(const GameState & state,
                  SearchLimits limits,
                  const std::atomic_bool & stop,
                  TranspositionTable & table);
    SearchSession(const SearchSession &) = delete;
    SearchSession(SearchSession &&) = delete;
    SearchSession & operator=(const SearchSession &) = delete;
    SearchSession & operator=(SearchSession &&) = delete;
    ~SearchSession() = default;

    Action run(const std::function<void(const SearchInfo &)> & on_info);

private:
    bool should_stop(bool check_time = false);
    bool enter_node(int ply);
    bool repeats(hash_type key, int ply) noexcept;
    void update_line(int ply, Action action) noexcept;
    void update_killers(const GameState & state, Action action, int ply, int depth) noexcept;
    int search_two(const GameState & state, hash_type key, int ply, int depth, int alpha, int beta);
    int search_four(const GameState & state, int ply, int depth, int alpha, int beta);
    int search_iteration(int depth, int previous_score);

    const GameState & m_root;
    SearchLimits m_limits;
    const std::atomic_bool & m_stop;
    TranspositionTable & m_table;
    clock_type::time_point m_started = clock_type::now();
    MoveList m_root_moves{};
    hash_type m_root_key = 0;
    std::uint64_t m_nodes = 0;
    bool m_aborted = false;
    history_type m_history{};
    killers_type m_killers{};
    std::array<hash_type, MAX_DEPTH + 1> m_ancestors{};
    std::array<bool, MAX_DEPTH + 1> m_repeated{};
    std::array<ActionList, MAX_DEPTH + 1> m_pv{};
}; /* end class SearchSession */

SearchSession::SearchSession(const GameState & state,
                             SearchLimits limits,
                             const std::atomic_bool & stop,
                             TranspositionTable & table)
    : m_root(state)
    , m_limits(limits)
    , m_stop(stop)
    , m_table(table)
{
    if (m_limits.depth <= 0 && m_limits.nodes == 0 && m_limits.movetime.count() <= 0)
    {
        m_limits.movetime = DEFAULT_MOVE_TIME;
    }
    m_killers.fill({PASS_SQUARE, PASS_SQUARE});
    m_root_moves = order_moves(state, true, m_history, m_killers[0]);
    m_root_key = position_key(state);
    m_table.begin_search();
}

bool SearchSession::should_stop(bool check_time)
{
    const bool check_clock = check_time || m_nodes % 64 == 0;
    m_aborted = m_stop.load(std::memory_order_relaxed) ||
                (m_limits.nodes != 0 && m_nodes >= m_limits.nodes) ||
                (check_clock && m_limits.movetime.count() > 0 &&
                 std::chrono::duration_cast<std::chrono::milliseconds>(clock_type::now() - m_started) >= m_limits.movetime);
    return m_aborted;
}

bool SearchSession::enter_node(int ply)
{
    m_pv[ply].clear();
    m_repeated[ply] = false;
    if (should_stop())
    {
        return false;
    }
    ++m_nodes;
    return true;
}

bool SearchSession::repeats(hash_type key, int ply) noexcept
{
    if (ply >= 4)
    {
        for (int ancestor = ply - 4; ancestor >= 0; ancestor -= 2)
        {
            if (m_ancestors[ancestor] == key)
            {
                m_repeated[ply] = true;
                return true;
            }
        }
    }
    m_ancestors[ply] = key;
    return false;
}

void SearchSession::update_line(int ply, Action action) noexcept
{
    auto & line = m_pv[ply];
    line.clear();
    line.push_back(action);
    for (const auto next : m_pv[ply + 1])
    {
        line.push_back(next);
    }
}

void SearchSession::update_killers(const GameState & state, Action action, int ply, int depth) noexcept
{
    if (action.kind == ActionKind::MOVE)
    {
        auto & killers = m_killers[ply];
        if (action.square != killers[0])
        {
            killers[1] = killers[0];
            killers[0] = action.square;
        }
        auto & history = m_history[state.current_player()][action.square];
        const int bonus = std::min(depth * depth, HISTORY_MAX);
        history += bonus * (HISTORY_MAX - history) / HISTORY_MAX;
    }
}

int SearchSession::search_two(const GameState & state, hash_type key, int ply, int depth, int alpha, int beta)
{
    if (!enter_node(ply))
    {
        return 0;
    }
    if (state.is_terminal())
    {
        return terminal_score(state, state.current_player(), ply);
    }
    if (repeats(key, ply))
    {
        return 0;
    }
    if (depth == 0)
    {
        return evaluate_two(state, ply);
    }

    const int original_alpha = alpha;
    const auto hash = table_key(state, key);
    const auto * entry = m_table.find(hash);
    std::optional<Action> tt_move;
    if (entry != nullptr)
    {
        tt_move = entry->action;
        if (beta == alpha + 1 && entry->generation == m_table.generation() && entry->depth >= depth)
        {
            const int score = score_from_table(entry->score, ply);
            if (entry->bound == Bound::EXACT ||
                (entry->bound == Bound::LOWER && score >= beta) ||
                (entry->bound == Bound::UPPER && score <= alpha))
            {
                return score;
            }
        }
    }

    int best = -INFINITY_SCORE;
    Action best_move{};
    const auto visit = [&](Action action, bool reduce)
    {
        auto child = state;
        child.apply(action);
        const auto next_key = child_key(state, action, key);
        int score;
        if (best == -INFINITY_SCORE)
        {
            score = -search_two(child, next_key, ply + 1, depth - 1, -beta, -alpha);
        }
        else
        {
            score = -search_two(child, next_key, ply + 1, depth - (reduce ? 2 : 1), -alpha - 1, -alpha);
            if (reduce && score > alpha && !m_aborted)
            {
                score = -search_two(child, next_key, ply + 1, depth - 1, -alpha - 1, -alpha);
            }
            if (score > alpha && score < beta && !m_aborted)
            {
                score = -search_two(child, next_key, ply + 1, depth - 1, -beta, -alpha);
            }
        }
        if (m_aborted)
        {
            return true;
        }
        m_repeated[ply] = m_repeated[ply] || m_repeated[ply + 1];
        if (score > best)
        {
            best = score;
            best_move = action;
            update_line(ply, best_move);
        }
        alpha = std::max(alpha, score);
        if (alpha >= beta)
        {
            update_killers(state, action, ply, depth);
            return true;
        }
        return best == SEARCH_MATE_SCORE - ply - 1;
    };

    // Deep transpositions often supply the cutoff move without generating walls.
    const bool tried_tt_move = ply > 0 && tt_move && state.is_legal(*tt_move);
    if (!tried_tt_move || !visit(*tt_move, false))
    {
        auto moves = ply == 0 ? m_root_moves : order_moves(state, false, m_history, m_killers[ply]);
        if (tt_move)
        {
            promote_move(moves, *tt_move);
        }
        for (std::size_t index = tried_tt_move ? 1 : 0; index < moves.size; ++index)
        {
            // If the preferred set appears to lose, verify every possible defence.
            if (index == moves.preferred && best > -SEARCH_MATE_THRESHOLD)
            {
                break;
            }
            const auto & move = moves.moves[index];
            const bool reduce = ply > 0 && depth >= 4 && index >= 8 && index < moves.preferred &&
                                best > -SEARCH_MATE_THRESHOLD && move.quiet_wall;
            if (visit(move.action, reduce))
            {
                break;
            }
        }
    }
    if (m_aborted)
    {
        return 0;
    }
    if (!m_repeated[ply])
    {
        const auto bound = best >= beta ? Bound::LOWER : (best <= original_alpha ? Bound::UPPER : Bound::EXACT);
        m_table.store(hash, best_move, score_for_table(best, ply), depth, bound);
    }
    return best;
}

int SearchSession::search_four(const GameState & state, int ply, int depth, int alpha, int beta)
{
    if (!enter_node(ply))
    {
        return 0;
    }
    const int seat = m_root.current_player();
    if (state.is_terminal())
    {
        return terminal_score(state, seat, ply);
    }
    if (depth == 0)
    {
        return evaluate_four(state, seat);
    }

    const auto moves = ply == 0 ? m_root_moves : order_moves(state, true, m_history, m_killers[ply]);
    const bool maximize = state.current_player() == seat;
    int best = maximize ? -INFINITY_SCORE : INFINITY_SCORE;
    for (const auto & move : std::span(moves.moves).first(moves.size))
    {
        auto child = state;
        child.apply(move.action);
        const int score = search_four(child, ply + 1, depth - 1, alpha, beta);
        if (m_aborted)
        {
            return 0;
        }
        if (maximize ? score > best : score < best)
        {
            best = score;
            update_line(ply, move.action);
        }
        if (maximize)
        {
            alpha = std::max(alpha, best);
        }
        else
        {
            beta = std::min(beta, best);
        }
        if (alpha >= beta)
        {
            break;
        }
    }
    return best;
}

int SearchSession::search_iteration(int depth, int previous_score)
{
    if (m_root.config().players == MAX_PLAYERS)
    {
        return search_four(m_root, 0, depth, -INFINITY_SCORE, INFINITY_SCORE);
    }
    if (depth > 1 && std::abs(previous_score) < SEARCH_MATE_THRESHOLD)
    {
        const int alpha = previous_score - ASPIRATION_RADIUS;
        const int beta = previous_score + ASPIRATION_RADIUS;
        const int score = search_two(m_root, m_root_key, 0, depth, alpha, beta);
        if (m_aborted || (score > alpha && score < beta))
        {
            return score;
        }
    }
    return search_two(m_root, m_root_key, 0, depth, -INFINITY_SCORE, INFINITY_SCORE);
}

Action SearchSession::run(const std::function<void(const SearchInfo &)> & on_info)
{
    assert(m_root_moves.size != 0);
    Action best = m_root_moves.moves.front().action;
    const int cap = m_root.config().players == MAX_PLAYERS ? 3 : MAX_DEPTH;
    const int max_depth = m_limits.depth > 0 ? std::min(m_limits.depth, cap) : cap;
    int score = 0;
    for (int depth = 1; depth <= max_depth && !should_stop(true); ++depth)
    {
        score = search_iteration(depth, score);
        if (m_aborted)
        {
            break;
        }
        best = m_pv[0][0];
        if (on_info)
        {
            on_info({
                .depth = depth,
                .score = score,
                .nodes = m_nodes,
                .time = std::chrono::duration_cast<std::chrono::milliseconds>(clock_type::now() - m_started),
                .pv = m_pv[0],
            });
        }
        const int distance = SEARCH_MATE_SCORE - std::abs(score);
        if (std::abs(score) >= SEARCH_MATE_THRESHOLD && distance <= depth)
        {
            break;
        }
    }
    return best;
}

} /* end namespace quoridor::detail */

namespace quoridor
{

Searcher::Searcher(std::size_t hash_mb)
    : m_table(std::make_unique<detail::TranspositionTable>(hash_mb))
{
}

Searcher::Searcher(Searcher &&) noexcept = default;
Searcher & Searcher::operator=(Searcher &&) noexcept = default;
Searcher::~Searcher() = default;

Action Searcher::search(const GameState & state,
                        const SearchLimits & limits,
                        const std::atomic_bool & stop,
                        const std::function<void(const SearchInfo &)> & on_info)
{
    return detail::SearchSession(state, limits, stop, *m_table).run(on_info);
}

} /* end namespace quoridor */
