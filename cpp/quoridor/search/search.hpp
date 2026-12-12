#pragma once

#include <quoridor/rules/action.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace quoridor
{

class GameState;

namespace detail
{
class TranspositionTable;
} /* end namespace detail */

inline constexpr int SEARCH_MATE_SCORE = 30000;
inline constexpr int SEARCH_MATE_THRESHOLD = 29000;
inline constexpr unsigned SEARCH_MAX_THREADS = 64;

struct SearchLimits
{
    int depth = 0;
    std::uint64_t nodes = 0;
    std::chrono::milliseconds movetime{0};
    unsigned threads = 1;
}; /* end struct SearchLimits */

struct SearchInfo
{
    int depth = 0;
    int score = 0;
    std::uint64_t nodes = 0;
    std::chrono::milliseconds time{0};
    ActionList pv;
}; /* end struct SearchInfo */

class Searcher
{
public:
    explicit Searcher(std::size_t hash_mb = 16);
    Searcher(const Searcher &) = delete;
    Searcher(Searcher &&) noexcept;
    Searcher & operator=(const Searcher &) = delete;
    Searcher & operator=(Searcher &&) noexcept;
    ~Searcher();

    // Search a live position, reporting each completed depth. Zero leaves a limit unset.
    // If no depth completes, return a legal move chosen by the root move ordering.
    Action search(const GameState & state,
                  const SearchLimits & limits,
                  const std::atomic_bool & stop,
                  const std::function<void(const SearchInfo &)> & on_info = {});

private:
    std::size_t m_bucket_count;
    std::unique_ptr<detail::TranspositionTable> m_table;
}; /* end class Searcher */

} /* end namespace quoridor */
