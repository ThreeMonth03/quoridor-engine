#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

namespace quoridor::great_escape
{

using clock_type = std::chrono::steady_clock;

constexpr int SIZE = 9;
constexpr int CELLS = SIZE * SIZE;
constexpr int WALLS = CELLS * 2;
constexpr int PLAYERS = 3;
constexpr int DIRECTIONS = 4;
constexpr int UNREACHABLE = 99;
constexpr int WIN = 10000;
constexpr int DISTANCE_WEIGHT = 16;
constexpr int WALL_WEIGHT = 27;
constexpr auto TIME_BUDGET = std::chrono::milliseconds(48);
constexpr std::array<int, DIRECTIONS> DX{-1, 1, 0, 0};
constexpr std::array<int, DIRECTIONS> DY{0, 0, -1, 1};
constexpr std::array<char const *, DIRECTIONS> MOVE_NAMES{"LEFT", "RIGHT", "UP", "DOWN"};

enum Direction : std::uint8_t
{
    LEFT,
    RIGHT,
    UP,
    DOWN
};
enum Orientation : std::uint8_t
{
    HORIZONTAL,
    VERTICAL
};

using mask_type = std::uint8_t;
using distances_type = std::array<mask_type, CELLS>;
using wall_set_type = std::bitset<WALLS>;

struct Wall
{
    std::array<int, 2> cells{};
    int direction = 0;
    int crossing = -1;
}; /* end struct Wall */

struct Geometry
{
    std::array<std::array<int, DIRECTIONS>, CELLS> neighbors{};
    std::array<mask_type, CELLS> open_exits{};
    std::array<Wall, WALLS> walls{};
    std::array<std::array<std::array<int, 2>, DIRECTIONS>, CELLS> covering_walls{};
    std::array<std::array<int, SIZE>, PLAYERS> goals{};
}; /* end struct Geometry */

struct Position
{
    std::array<mask_type, CELLS> exits{};
    wall_set_type placed{};
    std::array<int, PLAYERS> cells{-1, -1, -1};
    std::array<int, PLAYERS> walls_left{};
}; /* end struct Position */

struct Candidate
{
    int action = -1;
    int score = -WIN;
}; /* end struct Candidate */

struct Candidates
{
    std::array<Candidate, DIRECTIONS + WALLS> items{};
    int count = 0;
}; /* end struct Candidates */

struct Search
{
    Geometry const & geometry;
    int root;
    clock_type::time_point deadline;
    bool three_player_match;
    bool interrupted = false;
    bool best_reply = false;
}; /* end struct Search */

bool inside(int col, int row)
{
    return 0 <= col && col < SIZE && 0 <= row && row < SIZE;
}

int cell_at(int col, int row)
{
    return row * SIZE + col;
}

int wall_at(int col, int row, int orientation)
{
    return 2 * cell_at(col, row) + orientation;
}

Geometry make_geometry()
{
    Geometry geometry;
    for (int cell = 0; cell < CELLS; ++cell)
    {
        int col = cell % SIZE;
        int row = cell / SIZE;
        for (int direction = 0; direction < DIRECTIONS; ++direction)
        {
            int next_col = col + DX[direction];
            int next_row = row + DY[direction];
            geometry.neighbors[cell][direction] = -1;
            geometry.covering_walls[cell][direction].fill(-1);
            if (inside(next_col, next_row))
            {
                geometry.neighbors[cell][direction] = cell_at(next_col, next_row);
                geometry.open_exits[cell] |= 1 << direction;
            }
        }
        if (col + 1 < SIZE && row > 0)
        {
            geometry.walls[wall_at(col, row, HORIZONTAL)] = {
                {cell, cell + 1}, UP, wall_at(col + 1, row - 1, VERTICAL)};
        }
        if (col > 0 && row + 1 < SIZE)
        {
            geometry.walls[wall_at(col, row, VERTICAL)] = {
                {cell, cell + SIZE}, LEFT, wall_at(col - 1, row + 1, HORIZONTAL)};
        }
    }
    for (int wall_id = 0; wall_id < WALLS; ++wall_id)
    {
        Wall const & wall = geometry.walls[wall_id];
        if (wall.crossing == -1)
        {
            continue;
        }
        for (int cell : wall.cells)
        {
            int other = geometry.neighbors[cell][wall.direction];
            auto & forward = geometry.covering_walls[cell][wall.direction];
            auto & reverse = geometry.covering_walls[other][wall.direction ^ 1];
            forward[forward[0] != -1] = wall_id;
            reverse[reverse[0] != -1] = wall_id;
        }
    }
    for (int offset = 0; offset < SIZE; ++offset)
    {
        geometry.goals[0][offset] = cell_at(SIZE - 1, offset);
        geometry.goals[1][offset] = cell_at(0, offset);
        geometry.goals[2][offset] = cell_at(offset, SIZE - 1);
    }
    return geometry;
}

void place_wall(Geometry const & geometry, Position & position, int wall_id)
{
    Wall const & wall = geometry.walls[wall_id];
    for (int cell : wall.cells)
    {
        int other = geometry.neighbors[cell][wall.direction];
        position.exits[cell] &= ~(1 << wall.direction);
        position.exits[other] &= ~(1 << (wall.direction ^ 1));
    }
    position.placed.set(wall_id);
}

bool fits(Position const & position, Wall const & wall)
{
    int bit = 1 << wall.direction;
    return !position.placed[wall.crossing] &&
           (position.exits[wall.cells[0]] & position.exits[wall.cells[1]] & bit);
}

distances_type goal_distances(Geometry const & geometry, Position const & position, int player)
{
    distances_type distances;
    distances.fill(UNREACHABLE);
    std::array<int, CELLS> queue;
    int end = 0;
    for (int goal : geometry.goals[player])
    {
        distances[goal] = 0;
        queue[end++] = goal;
    }
    for (int head = 0; head < end; ++head)
    {
        int cell = queue[head];
        int exits = position.exits[cell];
        for (int direction = 0; direction < DIRECTIONS; ++direction)
        {
            if (exits & (1 << direction))
            {
                int other = geometry.neighbors[cell][direction];
                if (distances[other] == UNREACHABLE)
                {
                    distances[other] = distances[cell] + 1;
                    queue[end++] = other;
                }
            }
        }
    }
    return distances;
}

bool is_goal(int cell, int player)
{
    return player == 0   ? cell % SIZE == SIZE - 1
           : player == 1 ? cell % SIZE == 0
                         : cell / SIZE == SIZE - 1;
}

int shortest_distance(Geometry const & geometry, Position const & position, int player)
{
    distances_type distances;
    distances.fill(UNREACHABLE);
    int start = position.cells[player];
    std::array<int, CELLS> queue;
    int end = 1;
    queue[0] = start;
    distances[start] = 0;
    for (int head = 0; head < end; ++head)
    {
        int cell = queue[head];
        if (is_goal(cell, player))
        {
            return distances[cell];
        }
        int exits = position.exits[cell];
        for (int direction = 0; direction < DIRECTIONS; ++direction)
        {
            if (exits & (1 << direction))
            {
                int other = geometry.neighbors[cell][direction];
                if (distances[other] == UNREACHABLE)
                {
                    distances[other] = distances[cell] + 1;
                    queue[end++] = other;
                }
            }
        }
    }
    return UNREACHABLE;
}

int shortest_step(Geometry const & geometry, Position const & position, distances_type const & distances, int cell)
{
    for (int direction = 0; direction < DIRECTIONS; ++direction)
    {
        if (position.exits[cell] & (1 << direction))
        {
            int other = geometry.neighbors[cell][direction];
            if (distances[other] + 1 == distances[cell])
            {
                return direction;
            }
        }
    }
    return -1;
}

wall_set_type route_walls(Geometry const & geometry, Position const & position, distances_type const & distances, int cell)
{
    wall_set_type walls;
    while (distances[cell] != 0 && distances[cell] != UNREACHABLE)
    {
        int direction = shortest_step(geometry, position, distances, cell);
        for (int wall : geometry.covering_walls[cell][direction])
        {
            if (wall >= 0)
            {
                walls.set(wall);
            }
        }
        cell = geometry.neighbors[cell][direction];
    }
    return walls;
}

int next_player(Position const & position, int player)
{
    do
    {
        player = (player + 1) % PLAYERS;
    } while (position.cells[player] < 0);
    return player;
}

int evaluate(Position const & position, std::array<int, PLAYERS> const & distances, int root)
{
    // Keep walls in reserve when a small delay is available now.
    int own = DISTANCE_WEIGHT * distances[root] - WALL_WEIGHT * position.walls_left[root];
    int rival = WIN;
    for (int player = 0; player < PLAYERS; ++player)
    {
        if (player != root && position.cells[player] >= 0)
        {
            int cost = DISTANCE_WEIGHT * distances[player] - WALL_WEIGHT * position.walls_left[player];
            rival = std::min(rival, cost);
        }
    }
    return rival - own;
}

bool out_of_time(Search & search)
{
    if (clock_type::now() < search.deadline)
    {
        return false;
    }
    search.interrupted = true;
    return true;
}

void add_walls(Search & search, Position const & position, int player, std::array<int, PLAYERS> const & distances, std::array<wall_set_type, PLAYERS> const & routes, Candidates & candidates)
{
    wall_set_type targets;
    for (int seat = 0; seat < PLAYERS; ++seat)
    {
        if (seat != player)
        {
            targets |= routes[seat];
        }
    }
    for (int wall_id = 0; wall_id < WALLS; ++wall_id)
    {
        if (!targets[wall_id] || !fits(position, search.geometry.walls[wall_id]))
        {
            continue;
        }
        if (out_of_time(search))
        {
            return;
        }
        Position trial = position;
        place_wall(search.geometry, trial, wall_id);
        --trial.walls_left[player];
        auto trial_distances = distances;
        bool legal = true;
        for (int seat = 0; seat < PLAYERS; ++seat)
        {
            // An untouched shortest route is still optimal after adding a wall.
            if (routes[seat][wall_id])
            {
                trial_distances[seat] = shortest_distance(search.geometry, trial, seat);
                if (trial_distances[seat] == UNREACHABLE)
                {
                    legal = false;
                    break;
                }
            }
        }
        if (legal)
        {
            candidates.items[candidates.count++] = {DIRECTIONS + wall_id, evaluate(trial, trial_distances, search.root)};
        }
    }
}

Candidates generate(Search & search, Position const & position, int player, int ply)
{
    Candidates candidates;
    Geometry const & geometry = search.geometry;
    std::array<int, PLAYERS> distances{};
    std::array<wall_set_type, PLAYERS> routes{};
    distances_type actor_distances{};
    for (int seat = 0; seat < PLAYERS; ++seat)
    {
        if (position.cells[seat] < 0)
        {
            continue;
        }
        auto map = goal_distances(geometry, position, seat);
        distances[seat] = map[position.cells[seat]];
        if (seat == player)
        {
            actor_distances = map;
        }
        if (position.walls_left[player] > 0)
        {
            routes[seat] = route_walls(geometry, position, map, position.cells[seat]);
        }
    }
    int cell = position.cells[player];
    for (int direction = 0; direction < DIRECTIONS; ++direction)
    {
        if (!(position.exits[cell] & (1 << direction)))
        {
            continue;
        }
        auto trial_distances = distances;
        trial_distances[player] = actor_distances[geometry.neighbors[cell][direction]];
        // In three-player matches, sideways steps can repeat while walls stay in reserve.
        if (ply == 0 && search.three_player_match && trial_distances[player] >= distances[player])
        {
            continue;
        }
        if (trial_distances[player] == 0)
        {
            candidates.items[0] = {direction, (player == search.root ? 1 : -1) * (WIN - ply)};
            candidates.count = 1;
            return candidates;
        }
        candidates.items[candidates.count++] = {direction, evaluate(position, trial_distances, search.root)};
    }
    if (position.walls_left[player] > 0)
    {
        add_walls(search, position, player, distances, routes, candidates);
    }
    return candidates;
}

Position apply_action(Geometry const & geometry, Position position, int player, int action)
{
    if (action < DIRECTIONS)
    {
        position.cells[player] = geometry.neighbors[position.cells[player]][action];
    }
    else
    {
        place_wall(geometry, position, action - DIRECTIONS);
        --position.walls_left[player];
    }
    return position;
}

int search_tree(Search & search, Position const & position, int player, int ply, int depth, int alpha, int beta, int & best_action)
{
    if (out_of_time(search))
    {
        return 0;
    }
    Candidates candidates = generate(search, position, player, ply);
    if (search.interrupted)
    {
        return 0;
    }
    bool maximizing = player == search.root;
    auto better = [maximizing](Candidate const & first, Candidate const & second)
    {
        return maximizing ? first.score > second.score : first.score < second.score;
    };
    auto start = candidates.items.begin();
    auto end = start + candidates.count;
    if (depth == 1 || candidates.count == 1)
    {
        auto best = std::min_element(start, end, better);
        if (depth == 1 || std::abs(best->score) >= WIN - ply)
        {
            best_action = best->action;
            return best->score;
        }
    }
    int width = std::min(candidates.count, ply == 0 ? 14 : 6);
    std::partial_sort(start, start + width, end, better);
    // Reuse the previous completed iteration's best root move for ordering.
    if (ply == 0)
    {
        auto previous = std::find_if(start, end, [best_action](Candidate const & item)
                                     { return item.action == best_action; });
        if (previous != end)
        {
            std::rotate(start, previous, previous + 1);
        }
    }
    int best = maximizing ? -WIN - 1 : WIN + 1;
    // In best-reply search only one rival acts before the root moves again.
    int next = search.best_reply && !maximizing ? search.root : next_player(position, player);
    for (int index = 0; index < width; ++index)
    {
        Candidate const & candidate = candidates.items[index];
        Position child = apply_action(search.geometry, position, player, candidate.action);
        int ignored = -1;
        int score = search_tree(search, child, next, ply + 1, depth - 1, alpha, beta, ignored);
        if (search.best_reply && maximizing && !search.interrupted && score > alpha)
        {
            // Either rival can supply the reply. The first may already refute the move.
            int other = next_player(position, next);
            int reply = search_tree(search, child, other, ply + 1, depth - 1, alpha, std::min(beta, score), ignored);
            score = std::min(score, reply);
        }
        if (search.interrupted)
        {
            return 0;
        }
        if (maximizing ? score > best : score < best)
        {
            best = score;
            best_action = candidate.action;
        }
        if (maximizing)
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

int choose_action(Search & search, Position const & position)
{
    int root = search.root;
    auto distances = goal_distances(search.geometry, position, root);
    int own_distance = distances[position.cells[root]];
    int best = shortest_step(search.geometry, position, distances, position.cells[root]);
    bool winning_race = true;
    bool any_walls = position.walls_left[root] > 0;
    int opponents = 0;
    for (int player = next_player(position, root); player != root; player = next_player(position, player))
    {
        ++opponents;
        any_walls |= position.walls_left[player] > 0;
        winning_race &= position.walls_left[player] == 0 &&
                        shortest_distance(search.geometry, position, player) >= own_distance;
    }
    if (own_distance == 1 || winning_race || !any_walls)
    {
        return best;
    }
    search.best_reply = opponents == 2;
    int max_depth = search.best_reply ? 4 : 8;
    for (int depth = 1; depth <= max_depth; ++depth)
    {
        int iteration_best = best;
        int score = search_tree(search, position, root, 0, depth, -WIN - 1, WIN + 1, iteration_best);
        if (search.interrupted)
        {
            break;
        }
        best = iteration_best;
        if (score >= WIN - depth)
        {
            break;
        }
    }
    return best;
}

bool read_turn(std::string const & first, int players, Position & position, Geometry const & geometry)
{
    position.exits = geometry.open_exits;
    std::istringstream first_pawn(first);
    for (int player = 0; player < players; ++player)
    {
        std::istream & input = player == 0 ? first_pawn : std::cin;
        int col;
        int row;
        int walls_left;
        if (!(input >> col >> row >> walls_left))
        {
            return false;
        }
        if (inside(col, row))
        {
            position.cells[player] = cell_at(col, row);
            position.walls_left[player] = walls_left;
        }
    }
    int count;
    if (!(std::cin >> count))
    {
        return false;
    }
    for (int index = 0; index < count; ++index)
    {
        int col;
        int row;
        char orientation;
        if (!(std::cin >> col >> row >> orientation))
        {
            return false;
        }
        place_wall(geometry, position, wall_at(col, row, orientation == 'H' ? HORIZONTAL : VERTICAL));
    }
    std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    return true;
}

void write_action(int action)
{
    if (action >= DIRECTIONS)
    {
        int wall = action - DIRECTIONS;
        int cell = wall / 2;
        std::cout << cell % SIZE << ' ' << cell / SIZE << ' ' << (wall % 2 == HORIZONTAL ? 'H' : 'V');
    }
    else
    {
        std::cout << MOVE_NAMES[action];
    }
    std::cout << '\n'
              << std::flush;
}

int run()
{
    int width;
    int height;
    int players;
    int seat;
    if (!(std::cin >> width >> height >> players >> seat) || width != SIZE || height != SIZE || players < 2 || players > PLAYERS || seat < 0 || seat >= players)
    {
        return 0;
    }
    std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    Geometry const geometry = make_geometry();
    std::string first;
    while (std::getline(std::cin, first))
    {
        Search search{geometry, seat, clock_type::now() + TIME_BUDGET, players == PLAYERS};
        Position position;
        if (!read_turn(first, players, position, geometry) || position.cells[seat] < 0)
        {
            break;
        }
        write_action(choose_action(search, position));
    }
    return 0;
}

} /* end namespace quoridor::great_escape */

int main()
{
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    return quoridor::great_escape::run();
}
