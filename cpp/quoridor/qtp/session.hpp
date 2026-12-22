#pragma once

#include <quoridor/rules/state.hpp>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iosfwd>
#include <memory>
#include <mutex>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace quoridor
{

class Searcher;
struct SearchInfo;

class QtpSession
{
public:
    explicit QtpSession(std::ostream & output, unsigned max_threads = 1, std::size_t default_hash_mb = 16);
    QtpSession(const QtpSession &) = delete;
    QtpSession(QtpSession &&) = delete;
    QtpSession & operator=(const QtpSession &) = delete;
    QtpSession & operator=(QtpSession &&) = delete;
    ~QtpSession();

    // Queue one input line. A valid quit closes input and returns false.
    bool submit(std::string_view line);
    // Signal end of input and let queued commands finish.
    void finish_input();
    // Process commands on the output thread until quit or end of input.
    void run();

private:
    using arguments_type = std::span<const std::string_view>;

    static constexpr std::mt19937::result_type DEFAULT_SEED = 0;
    static constexpr int MAX_SEED = 2147483647;
    static constexpr std::size_t MAX_HASH_MB = 256;

    enum class CommandKind : std::uint8_t
    {
        NORMAL,
        GO,
        STOP,
        QUIT
    }; /* end enum CommandKind */
    enum class PlayerKind : std::uint8_t
    {
        SEARCH,
        GREEDY,
        RANDOM
    }; /* end enum PlayerKind */

    struct SearchRequest
    {
        std::atomic_bool stop{false};
        bool produced_move = false;
    }; /* end struct SearchRequest */

    struct Command
    {
        std::string line;
        CommandKind kind = CommandKind::NORMAL;
        std::shared_ptr<SearchRequest> search;
    }; /* end struct Command */

    struct MoveRecord
    {
        Action action;
        GameState before;
    }; /* end struct MoveRecord */

    std::shared_ptr<SearchRequest> pending_search() const;
    std::string execute(const Command & command);
    void write_line(std::string_view line);
    void handshake();
    void new_game(arguments_type arguments);
    void set_option(arguments_type arguments);
    void set_position(arguments_type arguments);
    void play(std::string_view notation);
    void undo();
    std::string legal() const;
    std::string state() const;
    void show();
    Action go(arguments_type arguments, const std::atomic_bool & stop);
    void write_info(const SearchInfo & info);

    std::ostream & m_output;
    GameState m_state;
    std::vector<MoveRecord> m_record;
    PlayerKind m_player = PlayerKind::SEARCH;
    std::mt19937 m_random{DEFAULT_SEED};
    unsigned m_max_threads;
    unsigned m_threads;
    unsigned m_multipv = 1;
    std::size_t m_default_hash_mb;
    std::size_t m_hash_mb;
    std::unique_ptr<Searcher> m_searcher;

    std::mutex m_input_mutex;
    std::condition_variable m_input_ready;
    std::deque<Command> m_commands;
    std::shared_ptr<SearchRequest> m_active_search;
    bool m_input_finished = false;
}; /* end class QtpSession */

} /* end namespace quoridor */
