#include <quoridor/python/wrap_mcts.hpp>

#include <quoridor/mcts/selfplay.hpp>
#include <quoridor/nn/encoding.hpp>
#include <quoridor/python/array_storage.hpp>
#include <quoridor/rules/notation.hpp>

#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace quoridor::detail
{

namespace py = pybind11;

namespace
{

py::array contiguous_array(py::handle object, const char * name)
{
    if (!py::isinstance<py::array>(object))
    {
        throw py::value_error(std::string(name) + " must be a NumPy array");
    }
    auto array = py::reinterpret_borrow<py::array>(object);
    if ((array.flags() & py::array::c_style) == 0)
    {
        throw py::value_error(std::string(name) + " must be C-contiguous");
    }
    return array;
}

py::array float_array(py::handle object, const char * name)
{
    auto array = contiguous_array(object, name);
    if (!array.dtype().is(py::dtype::of<float>()) || reinterpret_cast<std::uintptr_t>(array.data()) % alignof(float) != 0)
    {
        throw py::value_error(std::string(name) + " must be aligned and have native float32 dtype");
    }
    return array;
}

void check_matrix(const py::array & array, py::ssize_t columns, py::ssize_t rows, const char * name)
{
    if (array.ndim() != 2 || array.shape(0) != rows || array.shape(1) != columns)
    {
        throw py::value_error(std::string(name) + " has the wrong shape");
    }
}

std::span<const float> floats(const py::array & array)
{
    return {static_cast<const float *>(array.data()), static_cast<std::size_t>(array.size())};
}

std::size_t collect(mcts::SelfPlayPool & pool, py::handle features_out, py::handle mask_out)
{
    auto features = float_array(features_out, "features_out");
    auto mask = contiguous_array(mask_out, "mask_out");
    const int size = pool.size();
    if (features.ndim() != 4 || features.shape(0) == 0 || features.shape(1) != nn::FEATURE_PLANES ||
        features.shape(2) != size || features.shape(3) != size)
    {
        throw py::value_error("features_out must have shape (B, 16, n, n) with B > 0");
    }
    check_matrix(mask, nn::policy_size(size), features.shape(0), "mask_out");
    if (!mask.dtype().is(py::dtype::of<bool>()) && !mask.dtype().is(py::dtype::of<std::uint8_t>()))
    {
        throw py::value_error("mask_out must have bool or uint8 dtype");
    }
    if (!features.writeable() || !mask.writeable() || arrays_overlap(features, mask))
    {
        throw py::value_error("features_out and mask_out must be writable and disjoint");
    }

    const std::span feature_data(static_cast<float *>(features.mutable_data()), static_cast<std::size_t>(features.size()));
    const std::span mask_data(static_cast<std::uint8_t *>(mask.mutable_data()), static_cast<std::size_t>(mask.size()));
    const py::gil_scoped_release release;
    return pool.collect(feature_data, mask_data);
}

void submit(mcts::SelfPlayPool & pool, py::handle policy_logits, py::handle value_probs)
{
    const auto policy = float_array(policy_logits, "policy_logits");
    const auto values = float_array(value_probs, "value_probs");
    check_matrix(policy, nn::policy_size(pool.size()), policy.ndim() == 2 ? policy.shape(0) : 0, "policy_logits");
    check_matrix(values, nn::VALUE_CATEGORIES, policy.shape(0), "value_probs");
    const auto policy_data = floats(policy);
    const auto value_data = floats(values);
    const py::gil_scoped_release release;
    pool.submit(policy_data, value_data);
}

py::list samples_to_python(const std::vector<mcts::SelfPlaySample> & samples, int size)
{
    py::list results;
    for (const auto & sample : samples)
    {
        py::array_t<float> features({nn::FEATURE_PLANES, size, size}, sample.features.data());
        py::array_t<std::uint8_t> legal_mask(nn::policy_size(size), sample.legal_mask.data());
        py::array_t<float> policy(nn::policy_size(size), sample.policy.data());
        py::dict result;
        result["features"] = std::move(features);
        result["legal_mask"] = std::move(legal_mask);
        result["policy"] = std::move(policy);
        if (sample.opponent_policy.empty())
        {
            result["opponent_policy"] = py::none();
            result["opponent_legal_mask"] = py::none();
        }
        else
        {
            result["opponent_policy"] = py::array_t<float>(nn::policy_size(size), sample.opponent_policy.data());
            result["opponent_legal_mask"] = py::array_t<std::uint8_t>(nn::policy_size(size), sample.opponent_legal_mask.data());
        }
        result["moves_left"] = sample.moves_left;
        result["value_category"] = sample.value_category;
        result["root_value"] = py::array_t<float>(nn::VALUE_CATEGORIES, sample.root_value.data());
        result["players"] = sample.players;
        result["full_search"] = sample.full_search;
        result["game_id"] = sample.game_id;
        result["ply"] = sample.ply;
        results.append(std::move(result));
    }
    return results;
}

py::list take_samples(mcts::SelfPlayPool & pool)
{
    const auto samples = [&pool]()
    {
        const py::gil_scoped_release release;
        return pool.take_samples();
    }();
    return samples_to_python(samples, pool.size());
}

py::list take_results(mcts::SelfPlayPool & pool)
{
    const auto games = [&pool]()
    {
        const py::gil_scoped_release release;
        return pool.take_results();
    }();
    py::list results;
    for (const auto & game : games)
    {
        py::dict result;
        result["game_id"] = game.game_id;
        result["plies"] = game.plies;
        result["winner"] = py::cast(game.winner);
        result["samples"] = samples_to_python(game.samples, pool.size());
        results.append(std::move(result));
    }
    return results;
}

void evaluate_in_python(const py::function & evaluator, const mcts::EvaluationBatch & batch, std::span<float> logits, std::span<float> probs)
{
    const py::gil_scoped_acquire acquire;
    const auto count = static_cast<py::ssize_t>(batch.states.size());
    const auto size = static_cast<py::ssize_t>(batch.states.front().config().size);
    const auto policy_length = static_cast<py::ssize_t>(nn::policy_size(static_cast<int>(size)));
    const py::array_t<float> features({count, static_cast<py::ssize_t>(nn::FEATURE_PLANES), size, size}, batch.features.data());
    const py::array_t<std::uint8_t> mask({count, policy_length}, batch.legal_mask.data());
    const auto outputs = evaluator(features, mask);
    if (!py::isinstance<py::tuple>(outputs) || py::len(outputs) != 2)
    {
        throw py::value_error("evaluator must return a (policy_logits, value_probs) tuple");
    }
    const auto pair = py::reinterpret_borrow<py::tuple>(outputs);
    const auto policy = float_array(pair[0], "policy_logits");
    const auto values = float_array(pair[1], "value_probs");
    check_matrix(policy, policy_length, count, "policy_logits");
    check_matrix(values, nn::VALUE_CATEGORIES, count, "value_probs");
    std::ranges::copy(floats(policy), logits.begin());
    std::ranges::copy(floats(values), probs.begin());
}

py::list format_pv(const std::vector<Action> & actions, int size)
{
    py::list pv;
    for (const auto action : actions)
    {
        pv.append(format_action(action, size));
    }
    return pv;
}

py::list format_search_lines(const std::vector<mcts::SearchLine> & lines, const GameConfig & config)
{
    py::list result;
    for (const auto & line : lines)
    {
        py::dict entry;
        entry["pv"] = format_pv(line.pv, config.size);
        entry["visits"] = line.visits;
        if (line.value)
        {
            entry["value"] = py::array_t<float>(config.players, line.value->data());
        }
        else
        {
            entry["value"] = py::none();
        }
        result.append(entry);
    }
    return result;
}

py::tuple search(const GameState & state, const py::function & evaluator, std::optional<int> simulations, std::optional<std::int64_t> time_ms, int batch_size, float c_puct, float fpu_reduction, std::optional<int> depth, const mcts::SearchStop * stop, const std::optional<py::function> & on_progress, std::int64_t progress_ms, float virtual_loss, int collision_limit, int batch_visit_divisor, int lines)
{
    const GameState snapshot = state;
    const mcts::SearchLimits limits{
        .visits = simulations.value_or(0),
        .time = std::chrono::milliseconds(time_ms.value_or(0)),
        .batch_size = batch_size,
        .depth = depth.value_or(0),
        .stop = stop,
        .progress_interval = std::chrono::milliseconds(progress_ms),
        .lines = lines,
    };
    if ((simulations && *simulations < 1) || (time_ms && *time_ms < 1) || (depth && *depth < 1))
    {
        throw py::value_error("simulations, time_ms and depth must be positive when supplied");
    }

    const auto & config = snapshot.config();
    mcts::progress_callback_type report;
    if (on_progress)
    {
        report = [&](const mcts::SearchProgress & progress)
        {
            const py::gil_scoped_acquire acquire;
            py::dict info;
            info["depth"] = progress.depth;
            info["visits"] = progress.visits;
            info["value"] = py::array_t<float>(config.players, progress.root_value.data());
            info["pv"] = format_pv(progress.pv, config.size);
            info["time_ms"] = progress.time.count();
            if (lines > 0)
            {
                info["lines"] = format_search_lines(progress.lines, config);
            }
            (*on_progress)(info);
        };
    }
    const auto result = [&]()
    {
        const py::gil_scoped_release release;
        return mcts::search(
            snapshot, limits, [&evaluator](const auto & batch, auto logits, auto probs)
            { evaluate_in_python(evaluator, batch, logits, probs); },
            {.c_puct = c_puct, .fpu_reduction = fpu_reduction, .virtual_loss = virtual_loss, .collision_limit = collision_limit, .batch_visit_divisor = batch_visit_divisor},
            report);
    }();

    const py::array_t<int> counts(nn::policy_size(config.size), result.visit_counts.data());
    const py::array_t<float> values(config.players, result.root_value.data());
    auto best = result.best_action ? py::cast(format_action(*result.best_action, config.size)) : py::none();
    return py::make_tuple(std::move(best), counts, values, format_pv(result.pv, config.size));
}

mcts::SelfPlayConfig self_play_config(int size, int players, std::optional<int> walls, int max_plies, int full_visits, std::optional<int> fast_visits, float full_probability, int temperature_plies, float c_puct, float fpu_reduction, const std::string & root, int gumbel_actions, bool solve_races, int opening_plies)
{
    if (root != "puct" && root != "gumbel")
    {
        throw py::value_error("root must be puct or gumbel");
    }
    const mcts::SelfPlayConfig config{
        .game = {.size = size, .players = players, .walls = walls.value_or(players == 4 ? 5 : 10), .max_plies = max_plies},
        .search = {.c_puct = c_puct, .fpu_reduction = fpu_reduction},
        .full_visits = full_visits,
        .fast_visits = fast_visits.value_or(std::max(1, full_visits / 4)),
        .full_probability = full_probability,
        .temperature_plies = temperature_plies,
        .root = root == "gumbel" ? mcts::RootRule::GUMBEL : mcts::RootRule::PUCT,
        .gumbel_actions = gumbel_actions,
        .solve_races = solve_races,
        .opening_plies = opening_plies,
    };
    config.validate();
    return config;
}

} /* end anonymous namespace */

void wrap_mcts(py::module_ & module)
{
    py::class_<mcts::SelfPlayConfig>(module, "SelfPlayConfig", "Configure the board and self-play search.")
        .def(py::init(&self_play_config),
             py::arg("size") = MAX_BOARD_SIZE,
             py::arg("players") = 2,
             py::arg("walls") = py::none(),
             py::arg("max_plies") = 512,
             py::kw_only(),
             py::arg("full_visits") = 200,
             py::arg("fast_visits") = py::none(),
             py::arg("full_probability") = 0.25F,
             py::arg("temperature_plies") = 15,
             py::arg("c_puct") = 1.5F,
             py::arg("fpu_reduction") = 0.25F,
             py::arg("root") = "puct",
             py::arg("gumbel_actions") = 16,
             py::arg("solve_races") = false,
             py::arg("opening_plies") = 0);
    py::class_<mcts::SelfPlayPool>(module, "SelfPlayPool", "Play independent games using batches supplied by an evaluator.")
        .def(py::init([](const mcts::SelfPlayConfig & config, int games, std::uint64_t seed)
                      {
                          const py::gil_scoped_release release;
                          return std::make_unique<mcts::SelfPlayPool>(config, games, seed); }),
             py::arg("config"),
             py::arg("games"),
             py::arg("seed"))
        .def("collect", &collect, py::arg("features_out"), py::arg("mask_out"), "Fill the first returned rows of the input buffers.")
        .def("submit", &submit, py::arg("policy_logits"), py::arg("value_probs"), "Apply the evaluation of the outstanding batch.")
        .def("done", &mcts::SelfPlayPool::done, py::call_guard<py::gil_scoped_release>(), "Return whether all games have finished.")
        .def("take_samples", &take_samples, "Drain the available training samples from completed games.")
        .def("take_results", &take_results, "Drain completed games and their training samples in completion order.");

    py::class_<mcts::SearchStop>(module, "SearchStop", "Signal a running search to stop between batches.")
        .def(py::init<>())
        .def("set", &mcts::SearchStop::set)
        .def("clear", &mcts::SearchStop::clear)
        .def("is_set", &mcts::SearchStop::is_set);

    module.def("search", &search, py::arg("state"), py::arg("evaluator"), py::kw_only(), py::arg("simulations") = py::none(), py::arg("time_ms") = py::none(), py::arg("batch_size") = 8, py::arg("c_puct") = 1.5F, py::arg("fpu_reduction") = 0.25F, py::arg("depth") = py::none(), py::arg("stop") = py::none(), py::arg("on_progress") = py::none(), py::arg("progress_ms") = 100, py::arg("virtual_loss") = 1.0F, py::arg("collision_limit") = -1, py::arg("batch_visit_divisor") = 0, py::arg("lines") = 0, "Search a position using a batched evaluator and return the action, visits, values, and principal variation.");
}

} /* end namespace quoridor::detail */
