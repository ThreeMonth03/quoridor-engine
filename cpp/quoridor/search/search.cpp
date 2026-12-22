#include <quoridor/search/search.hpp>
// Keep the search helpers in this translation unit for inlining.
#include <quoridor/search/move_ordering.ipp>
#include <quoridor/search/transposition_table.ipp>

#include <quoridor/rules/state.hpp>

#include <algorithm>
#include <array>
#include <cassert>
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

constexpr int MAX_DEPTH = 64;
static_assert(MAX_DEPTH <= TABLE_DEPTH_LIMIT);
using killers_type = std::array<std::array<int, 2>, MAX_DEPTH>;
constexpr int INFINITY_SCORE = SEARCH_MATE_SCORE + 1;
constexpr int ASPIRATION_RADIUS = 100;
constexpr int TEMPO = 12;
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
    Action run_ranked(const std::function<void(const SearchInfo &)> & on_info);
    bool rank_iteration(int depth, std::span<SearchInfo> lines, const MoveList & root_moves);

    const GameState & m_root;
    const SearchLimits & m_limits;
    const MoveTimer & m_timer;
    const std::atomic_bool & m_stop;
    TranspositionTable & m_table;
    unsigned m_worker;
    std::stop_token m_stop_worker;
    MoveList m_root_moves{};
    bool m_ranked;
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
    , m_ranked(limits.multipv > 1 || limits.root_move.has_value())
{
    m_killers.fill({PASS_SQUARE, PASS_SQUARE});
    m_root_moves = order_moves(state, true, m_history, m_killers[0]);
    if (limits.root_move)
    {
        if (!state.is_legal(*limits.root_move))
        {
            throw std::invalid_argument("illegal root move");
        }
        promote_move(m_root_moves, *limits.root_move);
        m_root_moves.size = 1;
        m_root_moves.preferred = 1;
    }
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
    // The legal root subset changes between ranks, so its scores cannot share an entry.
    const auto entry = m_ranked && ply == 0 ? std::nullopt : m_table.find(hash);
    std::optional<Action> tt_move;
    if (entry)
    {
        tt_move = entry->action;
        if (entry->generation == m_table.generation() && (m_ranked ? entry->depth == depth : entry->depth >= depth))
        {
            const bool null_window = beta == alpha + 1;
            const int score = score_from_table(entry->score, ply);
            if (ply == 0 && m_table.shared() && entry->bound == Bound::EXACT && state.is_legal(entry->action))
            {
                m_pv[0].push_back(entry->action);
                return score;
            }
            if ((entry->bound == Bound::EXACT && (null_window || (!m_ranked && m_table.shared() && ply > 0))) ||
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
            // Ranked searches compare scores at a common horizon, without quiet wall pruning.
            // If the preferred set appears to lose, verify every possible defence.
            if (!m_ranked && index == moves.preferred && best > -SEARCH_MATE_THRESHOLD)
            {
                break;
            }
            const auto & move = moves.moves[index];
            int reduction = 0;
            if (!m_ranked && depth >= 3 && index >= 6 && best > -SEARCH_MATE_THRESHOLD && move.quiet_wall)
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
    if (!(m_ranked && ply == 0) && (!m_repeated[ply] || (ply == 0 && m_table.shared())))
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
    if (m_ranked && m_worker == 0)
    {
        return run_ranked(on_info);
    }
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

bool SearchSession::rank_iteration(int depth, std::span<SearchInfo> lines, const MoveList & root_moves)
{
    m_root_moves = root_moves;
    for (auto & line : lines)
    {
        if (!line.pv.empty())
        {
            promote_move(m_root_moves, line.pv[0]);
        }
        const int score = m_root.config().players == 2
                              ? search_two(m_root, m_root_key, 0, depth, -INFINITY_SCORE, INFINITY_SCORE)
                              : search_four(m_root, 0, depth, -INFINITY_SCORE, INFINITY_SCORE);
        if (m_aborted)
        {
            return false;
        }
        line.depth = depth;
        line.score = score;
        line.pv = m_pv[0];
        // Move the selected action to the front and remove it from this pass.
        promote_move(m_root_moves, line.pv[0]);
        auto moves = std::span(m_root_moves.moves).first(m_root_moves.size);
        std::ranges::rotate(moves, moves.begin() + 1);
        --m_root_moves.size;
        --m_root_moves.preferred;
    }
    return true;
}

Action SearchSession::run_ranked(const std::function<void(const SearchInfo &)> & on_info)
{
    const MoveList root_moves = m_root_moves;
    Action best = root_moves.moves.front().action;
    const int cap = m_root.config().players == MAX_PLAYERS ? 3 : MAX_DEPTH;
    const int max_depth = m_limits.depth > 0 ? std::min(m_limits.depth, cap) : cap;
    std::array<SearchInfo, SEARCH_MAX_MULTIPV> results{};
    const auto count = std::min<std::size_t>(std::clamp(m_limits.multipv, 1U, SEARCH_MAX_MULTIPV), root_moves.size);
    const auto lines = std::span(results).first(count);
    int stable_depths = 0;
    for (int depth = 1; depth <= max_depth && !should_stop(true); ++depth)
    {
        if (!rank_iteration(depth, lines, root_moves))
        {
            break;
        }
        const auto next = lines.front().pv[0];
        stable_depths = next == best ? stable_depths + 1 : 0;
        best = next;
        const auto elapsed = m_timer.elapsed();
        for (unsigned index = 0; on_info && index < count; ++index)
        {
            auto & line = lines[index];
            line.nodes = m_nodes;
            line.time = elapsed;
            line.multipv = m_limits.multipv > 1 ? index + 1 : 0;
            on_info(line);
        }
        const bool solved = std::ranges::all_of(lines, [depth](const SearchInfo & line)
                                                { return SEARCH_MATE_SCORE - std::abs(line.score) <= depth &&
                                                         std::abs(line.score) >= SEARCH_MATE_THRESHOLD; });
        if (solved || (stable_depths >= 2 && m_timer.soft_limit_reached()))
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
    const unsigned threads = limits.nodes == 0 && !limits.root_move && state.config().players == 2
                                 ? std::clamp(limits.threads, 1U, SEARCH_MAX_THREADS)
                                 : 1;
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
    if (limits.multipv == 1 && deepest->depth > primary.depth)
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
