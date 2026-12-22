#include <quoridor/qtp/session.hpp>
#include <quoridor/rules/notation.hpp>
#include <quoridor/search/players.hpp>
#include <quoridor/search/search.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <limits>
#include <optional>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace quoridor
{
namespace detail
{

std::vector<std::string_view> split_qtp_words(std::string_view line)
{
    if (!std::ranges::all_of(line, [](unsigned char character)
                             { return character >= ' ' && character <= '~'; }))
    {
        throw std::invalid_argument("expected printable ASCII");
    }
    if (line.front() == ' ' || line.back() == ' ' || line.find("  ") != std::string_view::npos)
    {
        throw std::invalid_argument("expected single spaces between words");
    }

    std::vector<std::string_view> words;
    for (std::size_t space = line.find(' '); space != std::string_view::npos; space = line.find(' '))
    {
        words.push_back(line.substr(0, space));
        line.remove_prefix(space + 1);
    }
    words.push_back(line);
    return words;
}

void require_count(std::span<const std::string_view> arguments, std::size_t count, std::string_view command)
{
    if (arguments.size() != count)
    {
        throw std::invalid_argument("bad arguments for " + std::string(command));
    }
}

std::pair<std::string_view, std::string_view> option_value(std::string_view argument)
{
    const auto equals = argument.find('=');
    if (equals == std::string_view::npos || equals == 0 || equals + 1 == argument.size())
    {
        throw std::invalid_argument("expected key=value");
    }
    return {argument.substr(0, equals), argument.substr(equals + 1)};
}

void require_new_key(std::vector<std::string_view> & keys, std::string_view name)
{
    if (std::ranges::find(keys, name) != keys.end())
    {
        throw std::invalid_argument("duplicate " + std::string(name));
    }
    keys.push_back(name);
}

template <typename Integer>
Integer parse_number(std::string_view value, std::string_view name, Integer minimum, Integer maximum)
{
    Integer number{};
    const auto * begin = value.data();
    const auto * end = begin + value.size();
    const auto result = std::from_chars(begin, end, number);
    if (result.ec != std::errc{} || result.ptr != end || number < minimum || number > maximum)
    {
        throw std::invalid_argument("invalid " + std::string(name));
    }
    return number;
}

Action parse_qtp_action(std::string_view notation, const GameState & state, std::optional<std::uint64_t> ply = std::nullopt)
{
    try
    {
        return parse_action(notation, state);
    }
    catch (const std::invalid_argument &)
    {
        std::string error = "illegal action " + std::string(notation);
        if (ply)
        {
            error += " at ply " + std::to_string(*ply);
        }
        throw std::invalid_argument(error);
    }
}

template <typename Value>
void write_seats(std::ostream & output, int players, const Value & value)
{
    for (int player = 0; player < players; ++player)
    {
        if (player > 0)
        {
            output << ',';
        }
        output << value(player);
    }
}

void append_notation(std::string & record, std::string_view notation)
{
    if (!record.empty())
    {
        record += ',';
    }
    record += notation;
}

} /* end namespace detail */

QtpSession::QtpSession(std::ostream & output, unsigned max_threads, std::size_t default_hash_mb)
    : m_output(output)
    , m_state(GameState::initial(GameConfig{}))
    , m_max_threads(std::clamp(max_threads, 1U, SEARCH_MAX_THREADS))
    , m_threads(std::min(8U, m_max_threads))
    , m_default_hash_mb(std::clamp<std::size_t>(default_hash_mb, 1, MAX_HASH_MB))
    , m_hash_mb(m_default_hash_mb)
{
}

QtpSession::~QtpSession() = default;

std::shared_ptr<QtpSession::SearchRequest> QtpSession::pending_search() const
{
    if (m_active_search)
    {
        return m_active_search;
    }
    const auto next = std::ranges::find(m_commands, CommandKind::GO, &Command::kind);
    return next == m_commands.end() ? nullptr : next->search;
}

bool QtpSession::submit(std::string_view line)
{
    const std::scoped_lock lock(m_input_mutex);
    if (m_input_finished)
    {
        return false;
    }
    if (line.empty())
    {
        return true;
    }

    Command command{.line = std::string(line), .kind = CommandKind::NORMAL, .search = nullptr};
    if (line == "stop")
    {
        command.kind = CommandKind::STOP;
        command.search = pending_search();
        if (command.search)
        {
            command.search->stop.store(true, std::memory_order_relaxed);
        }
    }
    else if (line == "quit")
    {
        command.kind = CommandKind::QUIT;
        m_input_finished = true;
        if (m_active_search)
        {
            m_active_search->stop.store(true, std::memory_order_relaxed);
        }
        for (const auto & queued : m_commands)
        {
            if (queued.kind == CommandKind::GO)
            {
                queued.search->stop.store(true, std::memory_order_relaxed);
            }
        }
    }
    else if (line.substr(0, line.find(' ')) == "go")
    {
        command.kind = CommandKind::GO;
        command.search = std::make_shared<SearchRequest>();
    }

    m_commands.push_back(std::move(command));
    m_input_ready.notify_one();
    return !m_input_finished;
}

void QtpSession::finish_input()
{
    const std::scoped_lock lock(m_input_mutex);
    m_input_finished = true;
    m_input_ready.notify_one();
}

void QtpSession::run()
{
    for (;;)
    {
        Command command;
        {
            std::unique_lock lock(m_input_mutex);
            m_input_ready.wait(lock, [this]
                               { return m_input_finished || !m_commands.empty(); });
            if (m_commands.empty())
            {
                return;
            }
            command = std::move(m_commands.front());
            m_commands.pop_front();
            if (command.kind == CommandKind::GO)
            {
                m_active_search = command.search;
            }
        }

        std::string response;
        try
        {
            response = execute(command);
        }
        catch (const std::invalid_argument & error)
        {
            response = std::string("error ") + error.what();
        }

        if (command.kind == CommandKind::GO)
        {
            const std::scoped_lock lock(m_input_mutex);
            command.search->produced_move = response.starts_with("bestmove ");
            write_line(response);
            m_active_search.reset();
        }
        else if (!response.empty())
        {
            write_line(response);
        }
        if (command.kind == CommandKind::QUIT)
        {
            return;
        }
    }
}

std::string QtpSession::execute(const Command & command)
{
    const auto words = detail::split_qtp_words(command.line);
    const auto name = words.front();
    const auto arguments = arguments_type(words).subspan(1);
    if (name == "newgame")
    {
        new_game(arguments);
    }
    else if (name == "setoption")
    {
        set_option(arguments);
    }
    else if (name == "position")
    {
        set_position(arguments);
    }
    else if (name == "play")
    {
        detail::require_count(arguments, 1, name);
        play(arguments.front());
    }
    else if (name == "go")
    {
        const Action action = go(arguments, command.search->stop);
        return "bestmove " + format_action(action, m_state.config().size);
    }
    else if (name == "qtp")
    {
        detail::require_count(arguments, 0, name);
        handshake();
    }
    else if (name == "undo")
    {
        detail::require_count(arguments, 0, name);
        undo();
    }
    else if (name == "legal")
    {
        detail::require_count(arguments, 0, name);
        return legal();
    }
    else if (name == "state")
    {
        detail::require_count(arguments, 0, name);
        return state();
    }
    else if (name == "show")
    {
        detail::require_count(arguments, 0, name);
        show();
    }
    else if (name == "stop")
    {
        detail::require_count(arguments, 0, name);
        if (command.search && command.search->produced_move)
        {
            return {};
        }
    }
    else if (name == "quit")
    {
        detail::require_count(arguments, 0, name);
    }
    else
    {
        throw std::invalid_argument("unknown command " + std::string(name));
    }
    return "ok";
}

void QtpSession::write_line(std::string_view line)
{
    m_output << line << '\n'
             << std::flush;
}

void QtpSession::handshake()
{
    write_line("id name quoridor-engine");
    write_line("id version 0.1.0");
    write_line("option name player type combo default search var search var greedy var random");
    write_line("option name seed type spin default " + std::to_string(DEFAULT_SEED) +
               " min 0 max " + std::to_string(MAX_SEED));
    write_line("option name threads type spin default " + std::to_string(std::min(8U, m_max_threads)) +
               " min 1 max " + std::to_string(m_max_threads));
    write_line("option name hash type spin default " + std::to_string(m_default_hash_mb) +
               " min 1 max " + std::to_string(MAX_HASH_MB));
    write_line("option name multipv type spin default 1 min 1 max " + std::to_string(SEARCH_MAX_MULTIPV));
}

void QtpSession::new_game(arguments_type arguments)
{
    GameConfig config;
    std::optional<int> walls;
    std::vector<std::string_view> keys;
    for (const auto argument : arguments)
    {
        const auto [name, value] = detail::option_value(argument);
        detail::require_new_key(keys, name);
        if (name == "size")
        {
            config.size = detail::parse_number(value, name, MIN_BOARD_SIZE, MAX_BOARD_SIZE);
        }
        else if (name == "players")
        {
            config.players = detail::parse_number(value, name, 2, 4);
        }
        else if (name == "walls")
        {
            walls = detail::parse_number(value, name, 0, MAX_WALLS);
        }
        else if (name == "max_plies")
        {
            config.max_plies = detail::parse_number(value, name, 0, std::numeric_limits<int>::max());
        }
        else
        {
            throw std::invalid_argument("unknown newgame key " + std::string(name));
        }
    }
    if (config.players != 2 && config.players != 4)
    {
        throw std::invalid_argument("invalid players");
    }
    config.walls = walls.value_or(config.players == 4 ? 5 : 10);
    m_state = GameState::initial(config);
    m_record.clear();
}

void QtpSession::set_option(arguments_type arguments)
{
    detail::require_count(arguments, 1, "setoption");
    const auto [name, value] = detail::option_value(arguments.front());
    if (name == "player")
    {
        if (value == "search")
        {
            m_player = PlayerKind::SEARCH;
        }
        else if (value == "greedy")
        {
            m_player = PlayerKind::GREEDY;
        }
        else if (value == "random")
        {
            m_player = PlayerKind::RANDOM;
        }
        else
        {
            throw std::invalid_argument("invalid player");
        }
    }
    else if (name == "seed")
    {
        const auto seed = detail::parse_number(value, name, 0, MAX_SEED);
        m_random.seed(static_cast<std::mt19937::result_type>(seed));
    }
    else if (name == "threads")
    {
        m_threads = detail::parse_number(value, name, 1U, m_max_threads);
    }
    else if (name == "hash")
    {
        m_hash_mb = detail::parse_number<std::size_t>(value, name, 1, MAX_HASH_MB);
        m_searcher.reset();
    }
    else if (name == "multipv")
    {
        m_multipv = detail::parse_number(value, name, 1U, SEARCH_MAX_MULTIPV);
    }
    else
    {
        throw std::invalid_argument("unknown option " + std::string(name));
    }
}

void QtpSession::set_position(arguments_type arguments)
{
    auto state = GameState::initial(m_state.config());
    std::vector<MoveRecord> record;
    record.reserve(arguments.size());
    for (const auto notation : arguments)
    {
        const auto action = detail::parse_qtp_action(notation, state, state.ply());
        record.push_back({.action = action, .before = state});
        state.apply(action);
    }
    m_state = state;
    m_record = std::move(record);
}

void QtpSession::play(std::string_view notation)
{
    const auto action = detail::parse_qtp_action(notation, m_state);
    m_record.push_back({.action = action, .before = m_state});
    m_state.apply(action);
}

void QtpSession::undo()
{
    if (m_record.empty())
    {
        throw std::invalid_argument("nothing to undo");
    }
    m_state = m_record.back().before;
    m_record.pop_back();
}

std::string QtpSession::legal() const
{
    ActionList actions;
    m_state.legal_actions(actions);
    std::vector<std::string> notations;
    notations.reserve(actions.size());
    for (const auto action : actions)
    {
        notations.push_back(format_action(action, m_state.config().size));
    }
    std::ranges::sort(notations);
    std::string response = "ok";
    for (const auto & notation : notations)
    {
        response += ' ';
        response += notation;
    }
    return response;
}

std::string QtpSession::state() const
{
    const auto & config = m_state.config();
    std::ostringstream response;
    response << "ok size=" << config.size << " players=" << config.players
             << " walls=" << config.walls << " max_plies=" << config.max_plies
             << " ply=" << m_state.ply() << " to_move=";
    if (m_state.is_terminal())
    {
        response << "- result=" << (m_state.winner() < 0 ? "draw" : "win");
    }
    else
    {
        response << m_state.current_player() << " result=ongoing";
    }
    response << " winner=";
    if (m_state.winner() < 0)
    {
        response << '-';
    }
    else
    {
        response << m_state.winner();
    }

    response << " pawns=";
    detail::write_seats(response, config.players, [this, &config](int player)
                        { return format_square(m_state.pawn_square(player), config.size); });
    response << " walls_left=";
    detail::write_seats(response, config.players, [this](int player)
                        { return m_state.walls_remaining(player); });
    response << " distances=";
    detail::write_seats(response, config.players, [this](int player)
                        { return m_state.distance_to_goal(player); });

    std::string walls;
    std::string record;
    for (const auto & entry : m_record)
    {
        const auto notation = format_action(entry.action, config.size);
        detail::append_notation(record, notation);
        if (entry.action.kind == ActionKind::HWALL || entry.action.kind == ActionKind::VWALL)
        {
            detail::append_notation(walls, notation);
        }
    }
    response << " placed=" << (walls.empty() ? "-" : walls)
             << " record=" << (record.empty() ? "-" : record);
    return response.str();
}

void QtpSession::show()
{
    const int size = m_state.config().size;
    const int height = 2 * size;
    const int width = 4 * size;
    std::vector<std::string> board(height + 1, std::string(width + 1, ' '));
    for (int row = 0; row <= height; ++row)
    {
        auto & line = board[row];
        if (row % 2 == 0)
        {
            if (row == 0 || row == height)
            {
                std::ranges::fill(line, '-');
            }
            for (int column = 0; column <= width; column += 4)
            {
                line[column] = '+';
            }
        }
        else
        {
            line.front() = '|';
            line.back() = '|';
            for (int column = 2; column < width; column += 4)
            {
                line[column] = '.';
            }
        }
    }
    for (int player = 0; player < m_state.config().players; ++player)
    {
        const int square = m_state.pawn_square(player);
        board[2 * (square / size) + 1][4 * (square % size) + 2] = static_cast<char>('0' + player);
    }
    for (const auto & entry : m_record)
    {
        if (entry.action.kind != ActionKind::HWALL && entry.action.kind != ActionKind::VWALL)
        {
            continue;
        }
        const int row = 2 * (entry.action.square / size) + 2;
        const int column = 4 * (entry.action.square % size) + 4;
        if (entry.action.kind == ActionKind::HWALL)
        {
            board[row].replace(column - 3, 7, "---+---");
        }
        else
        {
            board[row - 1][column] = '|';
            board[row + 1][column] = '|';
        }
    }
    for (int row = height; row >= 0; --row)
    {
        std::string line = "# ";
        if (row % 2 == 0)
        {
            line += "  ";
        }
        else
        {
            line += static_cast<char>('1' + row / 2);
            line += ' ';
        }
        line += board[row];
        write_line(line);
    }
    std::string columns = "#  ";
    for (int column = 0; column < size; ++column)
    {
        columns += "   ";
        columns += static_cast<char>('a' + column);
    }
    write_line(columns);
}

Action QtpSession::go(arguments_type arguments, const std::atomic_bool & stop)
{
    SearchLimits limits{.threads = m_threads, .multipv = m_multipv};
    std::vector<std::string_view> keys;
    for (const auto argument : arguments)
    {
        const auto [name, value] = detail::option_value(argument);
        detail::require_new_key(keys, name);
        if (name == "movetime")
        {
            limits.movetime = std::chrono::milliseconds(detail::parse_number(value, name, 1, std::numeric_limits<int>::max()));
        }
        else if (name == "depth")
        {
            limits.depth = detail::parse_number(value, name, 1, std::numeric_limits<int>::max());
        }
        else if (name == "nodes")
        {
            limits.nodes = detail::parse_number<std::uint64_t>(value, name, 1, std::numeric_limits<std::uint64_t>::max());
        }
        else
        {
            throw std::invalid_argument("unknown go limit " + std::string(name));
        }
    }
    if (m_state.is_terminal())
    {
        throw std::invalid_argument("game over");
    }
    switch (m_player)
    {
    case PlayerKind::GREEDY:
        return greedy_action(m_state, m_random);
    case PlayerKind::RANDOM:
        return random_action(m_state, m_random);
    case PlayerKind::SEARCH:
        if (!m_searcher)
        {
            m_searcher = std::make_unique<Searcher>(m_hash_mb);
        }
        return m_searcher->search(m_state, limits, stop, [this](const SearchInfo & info)
                                  { write_info(info); });
    }
    throw std::logic_error("invalid player kind");
}

void QtpSession::write_info(const SearchInfo & info)
{
    std::ostringstream line;
    line << "info depth " << info.depth;
    if (info.multipv > 0)
    {
        line << " multipv " << info.multipv;
    }
    line << " score ";
    if (info.score >= SEARCH_MATE_THRESHOLD)
    {
        line << "win " << SEARCH_MATE_SCORE - info.score;
    }
    else if (info.score <= -SEARCH_MATE_THRESHOLD)
    {
        line << "loss " << SEARCH_MATE_SCORE + info.score;
    }
    else
    {
        line << "cp " << info.score;
    }
    const auto millis = info.time.count();
    const auto nps = info.nodes * 1000 / std::max<decltype(info.time)::rep>(1, millis);
    line << " nodes " << info.nodes << " nps " << nps << " time " << millis;
    if (!info.pv.empty())
    {
        line << " pv";
        for (const auto action : info.pv)
        {
            line << ' ' << format_action(action, m_state.config().size);
        }
    }
    write_line(line.str());
}

} /* end namespace quoridor */
