#include <quoridor/mcts/race.hpp>

#include <cstdlib>
#include <stdexcept>

namespace quoridor::mcts::detail
{
namespace
{

using quoridor::detail::bitboard_type;
using quoridor::detail::DIRECTIONS;
using quoridor::detail::edge_masks_type;
using quoridor::detail::expand;
using quoridor::detail::first_square;
using quoridor::detail::square_bit;
using quoridor::detail::step;

// Precompute moves from the squares that touch this opponent. The other
// squares use ordinary steps, which expand in reverse from the targets.
struct PawnMoves
{
    struct Contact
    {
        bitboard_type source;
        bitboard_type targets;
    }; /* end struct Contact */

    bitboard_type ordinary_sources;
    bitboard_type pass_sources;
    std::array<Contact, DIRECTIONS.size()> contacts;

    bitboard_type sources_into(bitboard_type targets, const edge_masks_type & open, int size) const;
}; /* end struct PawnMoves */

bitboard_type PawnMoves::sources_into(bitboard_type targets, const edge_masks_type & open, int size) const
{
    auto sources = (expand(targets, open, size) & ordinary_sources) | (targets & pass_sources);
    for (const auto & contact : contacts)
    {
        if ((contact.targets & targets) != 0)
        {
            sources |= contact.source;
        }
    }
    return sources;
}

PawnMoves pawn_moves(bitboard_type other, bitboard_type board, const edge_masks_type & open, int size)
{
    PawnMoves moves{
        .ordinary_sources = board & ~other & ~expand(other, open, size),
        .pass_sources = 0,
        .contacts = {},
    };
    for (const auto direction : DIRECTIONS)
    {
        const auto source = step(other, DIRECTIONS[(direction + 2) % DIRECTIONS.size()], open, size);
        auto jump = step(other, direction, open, size);
        if (jump == 0)
        {
            jump = step(other, DIRECTIONS[(direction + 1) % DIRECTIONS.size()], open, size) |
                   step(other, DIRECTIONS[(direction + 3) % DIRECTIONS.size()], open, size);
        }
        moves.contacts[direction] = {.source = source, .targets = jump | (expand(source, open, size) & ~other)};
    }
    moves.pass_sources = board & ~other & ~moves.sources_into(board & ~other, open, size);
    return moves;
}

} /* end anonymous namespace */

bool is_pawn_race(const GameState & state)
{
    return state.config().players == 2 && !state.is_terminal() && state.walls_remaining(0) == 0 && state.walls_remaining(1) == 0;
}

RaceTable::RaceTable(const GameState & state)
{
    const int size = state.config().size;
    const int area = size * size;
    const auto board = square_bit(area) - 1;
    const auto & open = state.open_edges();
    const std::array goals{state.goals(0), state.goals(1)};
    std::array<PawnMoves, SQUARES> moves{};
    using square_sets_type = std::array<std::array<bitboard_type, SQUARES>, 2>;
    square_sets_type unresolved{};
    square_sets_type wins_by_mover{};
    square_sets_type losses_by_mover{};
    for (int opponent = 0; opponent < area; ++opponent)
    {
        const auto other = square_bit(opponent);
        moves[opponent] = pawn_moves(other, board, open, size);
        for (int seat = 0; seat < 2; ++seat)
        {
            if ((other & goals[1 - seat]) == 0)
            {
                unresolved[seat][opponent] = board & ~other & ~goals[seat];
            }
        }
    }

    // For each fixed opponent square, solve many mover squares at once.
    // A win needs one move to the goal or to a loss. A loss has no move
    // outside the opponent's wins. Swapping the pawns also swaps the turn.
    // Scan by distance to find the quickest win and the longest loss.
    int empty_rounds = 0;
    for (int depth = 1; empty_rounds < 2; ++depth)
    {
        const bool winning = depth % 2 == 1;
        auto & solved_by_mover = winning ? wins_by_mover : losses_by_mover;
        ++empty_rounds;
        for (int seat = 0; seat < 2; ++seat)
        {
            for (int opponent = 0; opponent < area; ++opponent)
            {
                auto & remaining = unresolved[seat][opponent];
                if (remaining == 0)
                {
                    continue;
                }
                const auto targets = winning ? goals[seat] | losses_by_mover[1 - seat][opponent]
                                             : board & ~wins_by_mover[1 - seat][opponent];
                const auto sources = moves[opponent].sources_into(targets & ~square_bit(opponent), open, size);
                const auto solved = remaining & (winning ? sources : ~sources);
                if (solved != 0)
                {
                    empty_rounds = 0;
                    remaining &= ~solved;
                    for (auto bits = solved; bits != 0; bits &= bits - 1)
                    {
                        const int mover = first_square(bits);
                        solved_by_mover[seat][mover] |= square_bit(opponent);
                        m_plies[seat][opponent][mover] = static_cast<std::int16_t>(winning ? depth : -depth);
                    }
                }
            }
        }
    }
}

RaceResult RaceTable::result(const GameState & state) const
{
    if (state.is_terminal())
    {
        return {.winner = state.winner(), .end_ply = state.ply()};
    }
    const int seat = state.current_player();
    const int plies = m_plies[seat][state.pawn_square(1 - seat)][state.pawn_square(seat)];
    const auto limit = static_cast<std::uint64_t>(state.config().max_plies);
    const auto end_ply = state.ply() + static_cast<std::uint64_t>(std::abs(plies));
    if (limit > 0 && (plies == 0 || end_ply > limit))
    {
        return {.winner = -1, .end_ply = limit};
    }
    return {.winner = plies == 0 ? -1 : (plies > 0 ? seat : 1 - seat), .end_ply = end_ply};
}

RaceCache::RaceCache()
{
    m_entries.reserve(CAPACITY);
}

const RaceTable & RaceCache::table(const GameState & state)
{
    const auto & walls = state.placed_walls();
    const Key key{.horizontal = walls.horizontal, .vertical = walls.vertical, .size = state.config().size};
    const auto fold = [](bitboard_type bits)
    {
        return static_cast<std::uint64_t>(bits ^ (bits >> 64));
    };
    const auto hash = fold(key.horizontal) * 0x9E3779B97F4A7C15ULL ^ fold(key.vertical) * 0xC2B2AE3D27D4EB4FULL;
    auto & slot = m_slots[(hash >> 32) % m_slots.size()];
    if (slot == 0)
    {
        m_entries.push_back({.key = key, .table = RaceTable(state)});
        slot = static_cast<int>(m_entries.size());
    }
    auto & entry = m_entries[slot - 1];
    if (entry.key != key)
    {
        entry = {.key = key, .table = RaceTable(state)};
    }
    return entry.table;
}

RaceResult RaceCache::result(const GameState & state)
{
    return table(state).result(state);
}

Action RaceCache::best_action(const GameState & state)
{
    const auto & solved = table(state);
    const auto expected = solved.result(state);
    ActionList actions;
    state.legal_actions(actions);
    for (const auto action : actions)
    {
        auto child = state;
        child.apply(action);
        const auto actual = solved.result(child);
        if (actual.winner == expected.winner && (expected.winner == -1 || actual.end_ply == expected.end_ply))
        {
            return action;
        }
    }
    throw std::logic_error("no move preserves the solved race result");
}

} /* end namespace quoridor::mcts::detail */
