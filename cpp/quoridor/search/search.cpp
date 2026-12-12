#include <quoridor/search/search.hpp>
#include <quoridor/rules/state.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <system_error>
#include <thread>
#include <utility>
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

constexpr hash_type SQUARE_FIELD = 0x7f;
constexpr int KIND_SHIFT = 7;
constexpr int DEPTH_SHIFT = 9;
constexpr int SCORE_SHIFT = 16;
constexpr int BOUND_SHIFT = 32;
constexpr int GENERATION_SHIFT = 34;
constexpr auto GENERATION_LIMIT = std::uint32_t{1} << (64 - GENERATION_SHIFT);
static_assert(MAX_SQUARES <= SQUARE_FIELD && MAX_DEPTH <= 0x7f);

struct TableRecord
{
    alignas(std::atomic_ref<hash_type>::required_alignment) hash_type data = 0;
    alignas(std::atomic_ref<hash_type>::required_alignment) hash_type signature = 0;

    TableEntry load(bool shared) const noexcept;
    void write(const TableEntry & entry, bool shared) noexcept;
}; /* end struct TableRecord */

TableEntry TableRecord::load(bool shared) const noexcept
{
    const auto packed = shared ? std::atomic_ref<const hash_type>(data).load(std::memory_order_relaxed) : data;
    const auto check = shared ? std::atomic_ref<const hash_type>(signature).load(std::memory_order_relaxed) : signature;
    const auto square = packed & SQUARE_FIELD;
    return {
        .key = packed ^ check,
        .action = {
            .kind = static_cast<ActionKind>((packed >> KIND_SHIFT) & 3),
            .square = square == SQUARE_FIELD ? PASS_SQUARE : static_cast<int>(square),
        },
        .generation = static_cast<std::uint32_t>(packed >> GENERATION_SHIFT),
        .score = static_cast<std::int16_t>((packed >> SCORE_SHIFT) & 0xffff),
        .depth = static_cast<std::int8_t>((packed >> DEPTH_SHIFT) & 0x7f),
        .bound = static_cast<Bound>((packed >> BOUND_SHIFT) & 3),
    };
}

void TableRecord::write(const TableEntry & entry, bool shared) noexcept
{
    const auto square = entry.action.square == PASS_SQUARE ? SQUARE_FIELD : static_cast<hash_type>(entry.action.square);
    const auto packed = square |
                        (static_cast<hash_type>(entry.action.kind) << KIND_SHIFT) |
                        (static_cast<hash_type>(entry.depth) << DEPTH_SHIFT) |
                        (static_cast<hash_type>(static_cast<std::uint16_t>(entry.score)) << SCORE_SHIFT) |
                        (static_cast<hash_type>(entry.bound) << BOUND_SHIFT) |
                        (static_cast<hash_type>(entry.generation) << GENERATION_SHIFT);
    // A reader tests the full key reconstructed from both words. A mixed
    // read during replacement normally misses instead of using the new data
    // for the old position.
    if (shared)
    {
        std::atomic_ref<hash_type>(data).store(packed, std::memory_order_relaxed);
        std::atomic_ref<hash_type>(signature).store(entry.key ^ packed, std::memory_order_relaxed);
    }
    else
    {
        data = packed;
        signature = entry.key ^ packed;
    }
}

struct TableBucket
{
    TableRecord deep;
    TableRecord recent;
}; /* end struct TableBucket */

struct FreeBuckets
{
    void operator()(TableBucket * buckets) const noexcept;
}; /* end struct FreeBuckets */

void FreeBuckets::operator()(TableBucket * buckets) const noexcept
{
    std::free(buckets);
}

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
    explicit TranspositionTable(std::size_t buckets);
    TranspositionTable(const TranspositionTable &) = delete;
    TranspositionTable(TranspositionTable &&) = delete;
    TranspositionTable & operator=(const TranspositionTable &) = delete;
    TranspositionTable & operator=(TranspositionTable &&) = delete;
    ~TranspositionTable() = default;

    void begin_search(bool shared);
    std::uint32_t generation() const noexcept { return m_generation; }
    bool shared() const noexcept { return m_shared; }
    std::optional<TableEntry> find(hash_type key) const noexcept;
    void store(hash_type key, Action action, int score, int depth, Bound bound) noexcept;

private:
    std::unique_ptr<TableBucket[], FreeBuckets> m_buckets;
    std::size_t m_size;
    std::uint32_t m_generation = 0;
    bool m_shared = false;
}; /* end class TranspositionTable */

TranspositionTable::TranspositionTable(std::size_t buckets)
    // Generation zero marks unused entries. Zeroed storage lets the allocator
    // supply untouched pages lazily instead of writing the whole hash on go.
    : m_buckets(static_cast<TableBucket *>(std::calloc(buckets, sizeof(TableBucket))))
    , m_size(buckets)
{
    if (!m_buckets)
    {
        throw std::bad_alloc();
    }
}

void TranspositionTable::begin_search(bool shared)
{
    m_shared = shared;
    if (++m_generation == GENERATION_LIMIT)
    {
        std::fill_n(m_buckets.get(), m_size, TableBucket{});
        m_generation = 1;
    }
}

std::optional<TableEntry> TranspositionTable::find(hash_type key) const noexcept
{
    const auto & bucket = m_buckets[key % m_size];
    for (const auto * record : {&bucket.deep, &bucket.recent})
    {
        const auto entry = record->load(m_shared);
        if (entry.key == key && entry.generation != 0)
        {
            return entry;
        }
    }
    return std::nullopt;
}

void TranspositionTable::store(hash_type key, Action action, int score, int depth, Bound bound) noexcept
{
    auto & bucket = m_buckets[key % m_size];
    const auto deep = bucket.deep.load(m_shared);
    const auto recent = bucket.recent.load(m_shared);
    const bool keep_deep = deep.key != key &&
                           (recent.key == key || (deep.generation == m_generation && depth < deep.depth));
    const auto & target = keep_deep ? recent : deep;
    if (target.key == key && target.generation == m_generation &&
        (target.depth > depth || (target.depth == depth && target.bound == Bound::EXACT)))
    {
        return;
    }
    auto & record = keep_deep ? bucket.recent : bucket.deep;
    record.write({
                     .key = key,
                     .action = action,
                     .generation = m_generation,
                     .score = static_cast<std::int16_t>(score),
                     .depth = static_cast<std::int8_t>(depth),
                     .bound = bound,
                 },
                 m_shared);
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

int cost_adjusted_score(int score, int cost) noexcept
{
    return score < 0 && score > -SEARCH_MATE_THRESHOLD ? std::max(score - cost, 1 - SEARCH_MATE_THRESHOLD) : score;
}

int unadjusted_alpha(int alpha, int cost) noexcept
{
    // Find the greatest raw score whose adjusted score does not exceed alpha.
    return alpha < 0 && alpha > -SEARCH_MATE_THRESHOLD ? std::min(alpha + cost, -1) : alpha;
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
    return STEP_VALUE * (other_distance - own_distance) + 2 * (WALL_VALUE[own_walls] - WALL_VALUE[other_walls]) + TEMPO;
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

class MoveTimer
{
public:
    explicit MoveTimer(const SearchLimits & limits);
    std::chrono::milliseconds elapsed() const;
    bool hard_limit_reached() const { return m_hard.count() > 0 && elapsed() >= m_hard; }
    bool soft_limit_reached() const { return m_soft.count() > 0 && elapsed() >= m_soft; }

private:
    clock_type::time_point m_started = clock_type::now();
    std::chrono::milliseconds m_hard;
    std::chrono::milliseconds m_soft;
}; /* end class MoveTimer */

MoveTimer::MoveTimer(const SearchLimits & limits)
{
    auto budget = limits.movetime;
    if (limits.depth <= 0 && limits.nodes == 0 && budget.count() <= 0)
    {
        budget = DEFAULT_MOVE_TIME;
    }
    using namespace std::chrono_literals;
    m_hard = budget > 1ms ? budget - std::clamp(budget / 20, 1ms, 20ms) : budget;
    m_soft = m_hard - std::min(budget / 10, std::chrono::milliseconds(30));
}

std::chrono::milliseconds MoveTimer::elapsed() const
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(clock_type::now() - m_started);
}

class SearchSession
{
public:
    SearchSession(const GameState & state,
                  const SearchLimits & limits,
                  const MoveTimer & timer,
                  const std::atomic_bool & stop,
                  TranspositionTable & table,
                  unsigned worker = 0,
                  std::stop_token stop_worker = {});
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
    const SearchLimits & m_limits;
    const MoveTimer & m_timer;
    const std::atomic_bool & m_stop;
    TranspositionTable & m_table;
    unsigned m_worker;
    std::stop_token m_stop_worker;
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
                             const SearchLimits & limits,
                             const MoveTimer & timer,
                             const std::atomic_bool & stop,
                             TranspositionTable & table,
                             unsigned worker,
                             std::stop_token stop_worker)
    : m_root(state)
    , m_limits(limits)
    , m_timer(timer)
    , m_stop(stop)
    , m_table(table)
    , m_worker(worker)
    , m_stop_worker(std::move(stop_worker))
{
    m_killers.fill({PASS_SQUARE, PASS_SQUARE});
    m_root_moves = order_moves(state, true, m_history, m_killers[0]);
    if (m_worker != 0)
    {
        // Keep the order of tactical groups and vary ties across helpers.
        auto preferred = std::span(m_root_moves.moves).first(m_root_moves.preferred);
        while (!preferred.empty())
        {
            const int score = preferred.front().score;
            const auto next = std::ranges::find_if(preferred, [score](const auto & move)
                                                   { return move.score != score; });
            const auto count = next - preferred.begin();
            std::rotate(preferred.begin(), preferred.begin() + (m_worker % count), next);
            preferred = preferred.subspan(static_cast<std::size_t>(count));
        }
    }
    m_root_key = position_key(state);
    const int seat = state.current_player();
    if (state.config().players == 2)
    {
        const int other_walls = state.walls_remaining(1 - seat);
        const int wall_deficit = 2 * (WALL_VALUE[other_walls] - WALL_VALUE[state.walls_remaining(seat)]);
        // A long run of pawn moves makes the race on the current board a
        // better guide to practical chances than still-unspent opposing walls.
        const bool opponent_racing = other_walls == state.config().walls &&
                                     state.ply() >= 2 * static_cast<std::uint64_t>(state.config().size);
        const int cost = std::clamp(wall_deficit - (opponent_racing ? 0 : 4 * STEP_VALUE), 0, 4 * STEP_VALUE);
        if (cost > 0)
        {
            // A search well behind on walls can defer threats beyond the horizon
            // by retreating. Charge for losing race time on the current board.
            PathMap map;
            build_path_map(state, seat, false, map);
            for (auto & move : std::span(m_root_moves.moves).first(m_root_moves.size))
            {
                if (move.action.kind == ActionKind::MOVE)
                {
                    if (pawn_move_distance(map, move.action.square) > map.distance)
                    {
                        move.race_cost = static_cast<std::uint16_t>(cost);
                    }
                }
                else if (opponent_racing && move.action.kind != ActionKind::PASS && move.score <= 0)
                {
                    move.race_cost = static_cast<std::uint16_t>(cost / 2);
                }
            }
        }
    }
}

bool SearchSession::should_stop(bool check_time)
{
    const bool check_clock = check_time || m_nodes % 64 == 0;
    m_aborted = m_stop.load(std::memory_order_relaxed) || m_stop_worker.stop_requested() ||
                (m_limits.nodes != 0 && m_nodes >= m_limits.nodes) ||
                (check_clock && m_timer.hard_limit_reached());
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
    const auto entry = m_table.find(hash);
    std::optional<Action> tt_move;
    if (entry)
    {
        tt_move = entry->action;
        if (entry->generation == m_table.generation() && entry->depth >= depth)
        {
            const bool null_window = beta == alpha + 1;
            const int score = score_from_table(entry->score, ply);
            if (ply == 0 && m_table.shared() && entry->bound == Bound::EXACT && state.is_legal(entry->action))
            {
                m_pv[0].push_back(entry->action);
                return score;
            }
            if ((entry->bound == Bound::EXACT && (null_window || (m_table.shared() && ply > 0))) ||
                (null_window && entry->bound == Bound::LOWER && score >= beta) ||
                (null_window && entry->bound == Bound::UPPER && score <= alpha))
            {
                return score;
            }
        }
    }

    int best = -INFINITY_SCORE;
    Action best_move{};
    const auto visit = [&](Action action, int reduction, int cost)
    {
        auto child = state;
        child.apply(action);
        const auto next_key = child_key(state, action, key);
        const auto search_child = [&](int child_depth, int lower, int upper)
        {
            if (cost == 0)
            {
                return -search_two(child, next_key, ply + 1, child_depth, -upper, -lower);
            }
            const int child_alpha = -unadjusted_alpha(upper - 1, cost) - 1;
            const int child_beta = -unadjusted_alpha(lower, cost);
            return cost_adjusted_score(-search_two(child, next_key, ply + 1, child_depth, child_alpha, child_beta), cost);
        };
        int score;
        if (best == -INFINITY_SCORE)
        {
            score = search_child(depth - 1, alpha, beta);
        }
        else
        {
            score = search_child(depth - 1 - reduction, alpha, alpha + 1);
            if (reduction > 0 && score > alpha && !m_aborted)
            {
                score = search_child(depth - 1, alpha, alpha + 1);
            }
            if (score > alpha && score < beta && !m_aborted)
            {
                score = search_child(depth - 1, alpha, beta);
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
    if (!tried_tt_move || !visit(*tt_move, 0, 0))
    {
        auto moves = ply == 0 ? m_root_moves : order_moves(state, false, m_history, m_killers[ply]);
        if (ply == 0 && m_worker != 0 && static_cast<unsigned>(depth) % 2 == m_worker % 2)
        {
            // Keep some helpers working on alternate root moves while the
            // primary and other helpers search the transposition move first.
            promote_move(moves, moves.moves[m_worker % moves.size].action);
        }
        else if (tt_move)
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
            int reduction = 0;
            if (depth >= 3 && index >= 6 && best > -SEARCH_MATE_THRESHOLD && move.quiet_wall)
            {
                // A late wall that neither slows a shortest route nor affects a
                // nearby pawn gets a full-depth search only if it raises alpha.
                reduction = depth >= 5 && index >= 16 ? 2 : 1;
            }
            if (visit(move.action, reduction, move.race_cost))
            {
                break;
            }
        }
    }
    if (m_aborted)
    {
        return 0;
    }
    // The root has the same repetition history for every worker this turn.
    if (!m_repeated[ply] || (ply == 0 && m_table.shared()))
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
    int stable_depths = 0;
    const int first_depth = std::min(1 + static_cast<int>(m_worker % 3), max_depth);
    for (int depth = first_depth; depth <= max_depth && !should_stop(true); ++depth)
    {
        // Give helpers different iteration schedules so they can seed the
        // table ahead of the primary search and explore different move orders.
        if (m_worker != 0 && depth > 1 && depth < max_depth &&
            (static_cast<unsigned>(depth) + m_worker) % (2 + m_worker % 3) == 0)
        {
            continue;
        }
        score = search_iteration(depth, score);
        if (m_aborted)
        {
            break;
        }
        const auto next = m_pv[0][0];
        stable_depths = next == best ? stable_depths + 1 : 0;
        best = next;
        if (on_info)
        {
            on_info({
                .depth = depth,
                .score = score,
                .nodes = m_nodes,
                .time = m_timer.elapsed(),
                .pv = m_pv[0],
            });
        }
        const int distance = SEARCH_MATE_SCORE - std::abs(score);
        if (std::abs(score) >= SEARCH_MATE_THRESHOLD && distance <= depth)
        {
            break;
        }
        if (stable_depths >= 2 && m_timer.soft_limit_reached())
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
    : m_bucket_count(detail::bucket_count(hash_mb))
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
    const detail::MoveTimer timer(limits);
    if (!m_table)
    {
        m_table = std::make_unique<detail::TranspositionTable>(m_bucket_count);
    }
    // Node limits apply to the whole search. Four-player search does not use
    // the transposition table that lets independent workers share their work.
    const unsigned threads = limits.nodes == 0 && state.config().players == 2 ? std::clamp(limits.threads, 1U, SEARCH_MAX_THREADS) : 1;
    m_table->begin_search(threads > 1);
    if (threads == 1 || stop.load(std::memory_order_relaxed) || timer.hard_limit_reached())
    {
        return detail::SearchSession(state, limits, timer, stop, *m_table).run(on_info);
    }

    std::vector<SearchInfo> helper_results(threads - 1);
    std::vector<std::jthread> helpers;
    helpers.reserve(helper_results.size());
    for (unsigned worker = 1; worker < threads && !timer.hard_limit_reached(); ++worker)
    {
        try
        {
            helpers.emplace_back(
                [&, worker](std::stop_token cancelled)
                {
                    auto & result = helper_results[worker - 1];
                    detail::SearchSession(state, limits, timer, stop, *m_table, worker, std::move(cancelled)).run([&result](const SearchInfo & info)
                                                                                                                  { result = info; });
                });
        }
        catch (const std::system_error &)
        {
            break;
        }
    }
    SearchInfo primary;
    const auto best = detail::SearchSession(state, limits, timer, stop, *m_table).run([&](const SearchInfo & info)
                                                                                      {
            primary = info;
            if (on_info)
            {
                on_info(info);
            } });
    for (auto & helper : helpers)
    {
        helper.request_stop();
    }
    helpers.clear();
    const auto deepest = std::ranges::max_element(helper_results, {}, &SearchInfo::depth);
    if (deepest->depth > primary.depth)
    {
        if (on_info)
        {
            deepest->nodes += primary.nodes;
            deepest->time = timer.elapsed();
            on_info(*deepest);
        }
        return deepest->pv[0];
    }
    return best;
}

} /* end namespace quoridor */
