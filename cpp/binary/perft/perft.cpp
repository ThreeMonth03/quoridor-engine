#include <quoridor/rules/config.hpp>
#include <quoridor/rules/notation.hpp>
#include <quoridor/rules/perft.hpp>
#include <quoridor/rules/state.hpp>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace quoridor::detail
{

struct PerftOptions
{
    GameConfig config{};
    int depth = 3;
    std::string_view moves;
}; /* end struct PerftOptions */

int parse_integer(std::string_view value, std::string_view option)
{
    int result = 0;
    const char * const begin = value.data();
    const char * const end = begin + value.size();
    const auto [last, error] = std::from_chars(begin, end, result);
    if (error != std::errc{} || last != end)
    {
        throw std::invalid_argument(std::string(option) + " requires an integer");
    }
    return result;
}

PerftOptions parse_options(std::span<char * const> arguments)
{
    PerftOptions options;
    std::optional<int> walls;
    while (!arguments.empty())
    {
        const std::string_view option = arguments.front();
        if (arguments.size() < 2)
        {
            throw std::invalid_argument(std::string(option) + " requires a value");
        }
        const std::string_view value = arguments[1];
        arguments = arguments.subspan(2);

        if (option == "--size")
        {
            options.config.size = parse_integer(value, option);
        }
        else if (option == "--players")
        {
            options.config.players = parse_integer(value, option);
        }
        else if (option == "--walls")
        {
            walls = parse_integer(value, option);
        }
        else if (option == "--depth")
        {
            options.depth = parse_integer(value, option);
        }
        else if (option == "--moves")
        {
            options.moves = value;
        }
        else
        {
            throw std::invalid_argument("unknown option " + std::string(option));
        }
    }

    const GameConfig defaults{.players = options.config.players};
    options.config.walls = walls.value_or(defaults.walls);
    if (options.depth < 0)
    {
        throw std::invalid_argument("--depth must be nonnegative");
    }
    return options;
}

void apply_record(GameState & state, std::string_view record)
{
    if (record.empty())
    {
        return;
    }

    while (true)
    {
        const auto separator = record.find(' ');
        const Action action = parse_action(record.substr(0, separator), state.config().size);
        state.apply_checked(action);
        if (separator == std::string_view::npos)
        {
            return;
        }
        record.remove_prefix(separator + 1);
    }
}

void report_perft(const GameState & state, int depth)
{
    const auto start = std::chrono::steady_clock::now();
    const auto nodes = perft(state, depth);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    const double seconds = elapsed.count();
    const double rate = seconds > 0.0 ? static_cast<double>(nodes) / seconds : 0.0;
    std::cout << "depth " << depth << ": " << nodes
              << " (" << std::fixed << std::setprecision(6) << seconds << " s, "
              << std::setprecision(0) << rate << " nodes/s)\n";
}

} /* end namespace quoridor::detail */

int main(int argc, char * argv[])
{
    const std::span arguments{argv, static_cast<std::size_t>(argc)};
    if (arguments.size() == 2 && std::string_view(arguments[1]) == "--help")
    {
        std::cout << "Usage: quoridor_perft [--size N] [--players N] [--walls N]"
                     " [--depth N] [--moves \"e2 e8 ...\"]\n";
        return EXIT_SUCCESS;
    }

    try
    {
        const auto option_arguments = arguments.empty() ? arguments : arguments.subspan(1);
        const auto options = quoridor::detail::parse_options(option_arguments);
        auto state = quoridor::GameState::initial(options.config);
        quoridor::detail::apply_record(state, options.moves);
        if (options.depth == 0)
        {
            quoridor::detail::report_perft(state, 0);
        }
        for (int depth = 0; depth < options.depth; ++depth)
        {
            quoridor::detail::report_perft(state, depth + 1);
        }
    }
    catch (const std::exception & error)
    {
        std::cerr << "quoridor_perft: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
