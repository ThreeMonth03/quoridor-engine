#include <quoridor/rules/notation.hpp>
#include <quoridor/rules/config.hpp>
#include <quoridor/rules/state.hpp>
#include <stdexcept>

namespace quoridor
{
namespace detail
{

void check_notation_size(int size)
{
    if (size < MIN_BOARD_SIZE || size > MAX_BOARD_SIZE)
    {
        throw std::invalid_argument("invalid board size");
    }
}

void check_wall_anchor(int square, int size)
{
    if (square % size == size - 1 || square / size == size - 1)
    {
        throw std::invalid_argument("wall anchor is outside the board grooves");
    }
}

} /* end namespace detail */

int parse_square(std::string_view name, int size)
{
    detail::check_notation_size(size);
    if (name.size() != 2 || name[0] < 'a' || name[0] >= 'a' + size ||
        name[1] < '1' || name[1] >= '1' + size)
    {
        throw std::invalid_argument("invalid square notation");
    }
    return (name[1] - '1') * size + name[0] - 'a';
}

std::string format_square(int square, int size)
{
    detail::check_notation_size(size);
    if (square < 0 || square >= size * size)
    {
        throw std::invalid_argument("square is outside the board");
    }
    return {static_cast<char>('a' + square % size), static_cast<char>('1' + square / size)};
}

Action parse_action(std::string_view notation, int size)
{
    if (notation == "pass")
    {
        detail::check_notation_size(size);
        return {.kind = ActionKind::PASS, .square = PASS_SQUARE};
    }
    if (notation.size() == 2)
    {
        return {.kind = ActionKind::MOVE, .square = parse_square(notation, size)};
    }
    if (notation.size() == 3 && (notation[2] == 'h' || notation[2] == 'v'))
    {
        const int square = parse_square(notation.substr(0, 2), size);
        detail::check_wall_anchor(square, size);
        return {.kind = notation[2] == 'h' ? ActionKind::HWALL : ActionKind::VWALL, .square = square};
    }
    throw std::invalid_argument("invalid action notation");
}

Action parse_action(std::string_view notation, const GameState & state)
{
    const Action action = parse_action(notation, state.config().size);
    if (!state.is_legal(action))
    {
        throw std::invalid_argument("action is illegal in this position");
    }
    return action;
}

std::string format_action(Action action, int size)
{
    switch (action.kind)
    {
    case ActionKind::MOVE:
        return format_square(action.square, size);
    case ActionKind::HWALL:
    case ActionKind::VWALL:
    {
        std::string notation = format_square(action.square, size);
        detail::check_wall_anchor(action.square, size);
        notation += action.kind == ActionKind::HWALL ? 'h' : 'v';
        return notation;
    }
    case ActionKind::PASS:
        detail::check_notation_size(size);
        if (action.square != PASS_SQUARE)
        {
            throw std::invalid_argument("pass has no square");
        }
        return "pass";
    }
    throw std::invalid_argument("invalid action kind");
}

} /* end namespace quoridor */
