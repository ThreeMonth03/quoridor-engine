#pragma once

#include <quoridor/rules/config.hpp>

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace quoridor
{

enum class ActionKind : std::uint8_t
{
    MOVE,
    HWALL,
    VWALL,
    PASS,
}; /* end enum ActionKind */

inline constexpr int PASS_SQUARE = -1;

struct Action
{
    ActionKind kind;
    // A move destination or wall anchor, indexed south to north by row.
    int square;

    bool operator==(const Action &) const = default;
}; /* end struct Action */

class ActionList
{
public:
    // Each direction can contribute two pawn destinations. A pass is exclusive.
    static constexpr std::size_t CAPACITY = 8 + 2 * (MAX_BOARD_SIZE - 1) * (MAX_BOARD_SIZE - 1);

    ActionList() = default;
    ActionList(const ActionList &) = default;
    ActionList(ActionList &&) = default;
    ActionList & operator=(const ActionList &) = default;
    ActionList & operator=(ActionList &&) = default;
    ~ActionList() = default;

    void clear() noexcept { m_size = 0; }
    bool empty() const noexcept { return m_size == 0; }
    std::size_t size() const noexcept { return m_size; }
    const Action * begin() const noexcept { return m_actions.data(); }
    const Action * end() const noexcept { return begin() + m_size; }
    const Action & operator[](std::size_t index) const noexcept { return m_actions[index]; }

    void push_back(Action action) noexcept;

private:
    std::array<Action, CAPACITY> m_actions{};
    std::size_t m_size = 0;
}; /* end class ActionList */

inline void ActionList::push_back(Action action) noexcept
{
    assert(m_size < CAPACITY);
    m_actions[m_size++] = action;
}

} /* end namespace quoridor */
