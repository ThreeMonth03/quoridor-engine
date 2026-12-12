#include <quoridor/notation.hpp>
#include <quoridor/perft.hpp>
#include <quoridor/state.hpp>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace quoridor::detail
{

namespace py = pybind11;

std::vector<std::string> legal_notations(const GameState & state)
{
    ActionList actions;
    state.legal_actions(actions);
    std::vector<std::string> notations;
    notations.reserve(actions.size());
    for (const Action action : actions)
    {
        notations.push_back(format_action(action, state.config().size));
    }
    std::ranges::sort(notations);
    return notations;
}

std::string_view action_notation(py::handle action)
{
    if (!PyUnicode_Check(action.ptr()) || !PyUnicode_IS_ASCII(action.ptr()))
    {
        throw py::value_error("action must be an ASCII notation string");
    }
    return action.cast<std::string_view>();
}

PYBIND11_MODULE(_core, module)
{
    module.doc() = "Quoridor rules and notation backed by the C++ core.";

    py::enum_<ActionKind>(module, "ActionKind")
        .value("MOVE", ActionKind::MOVE)
        .value("HWALL", ActionKind::HWALL)
        .value("VWALL", ActionKind::VWALL)
        .value("PASS", ActionKind::PASS);

    py::class_<Action>(module, "Action", "A parsed action with a row-major square index.")
        .def_readonly("kind", &Action::kind)
        .def_readonly("square", &Action::square);

    module.def("parse_square", &parse_square, py::arg("notation"), py::arg("size"), "Parse a square name into a row-major index.");
    module.def("format_square", &format_square, py::arg("square"), py::arg("size"), "Format a row-major index as a square name.");
    module.def(
        "parse_action", [](py::handle notation, int size)
        { return parse_action(action_notation(notation), size); },
        py::arg("notation"),
        py::arg("size"),
        "Parse board notation into an action.");
    module.def("format_action", &format_action, py::arg("action"), py::arg("size"), "Format an action in canonical notation.");

    py::class_<GameState>(module, "GameState", "A mutable Quoridor position.")
        .def(
            py::init([](int size, int players, int walls, int max_plies)
                     { return GameState::initial({.size = size, .players = players, .walls = walls, .max_plies = max_plies}); }),
            py::arg("size"),
            py::arg("players"),
            py::arg("walls"),
            py::arg("max_plies") = 0)
        .def("legal_actions", &legal_notations, "Return legal actions in ascending notation order.")
        .def(
            "apply",
            [](GameState & state, py::handle notation)
            { state.apply_checked(parse_action(action_notation(notation), state.config().size)); },
            py::arg("notation"),
            "Apply a legal action or raise ValueError.")
        .def("copy", [](const GameState & state)
             { return GameState(state); },
             "Return an independent copy.")
        .def_property_readonly("current_player", &GameState::current_player)
        .def_property_readonly("winner", [](const GameState & state) -> std::optional<int>
                               {
                if (state.winner() < 0)
                {
                    return std::nullopt;
                }
                return state.winner(); })
        .def_property_readonly("is_terminal", &GameState::is_terminal)
        .def_property_readonly("ply", &GameState::ply)
        .def_property_readonly("pawns", [](const GameState & state)
                               {
                std::vector<std::string> pawns;
                const auto & config = state.config();
                pawns.reserve(static_cast<std::size_t>(config.players));
                for (int seat = 0; seat < config.players; ++seat)
                {
                    pawns.push_back(format_square(state.pawn_square(seat), config.size));
                }
                return pawns; })
        .def_property_readonly("walls_left", [](const GameState & state)
                               {
                std::vector<int> walls_left;
                walls_left.reserve(static_cast<std::size_t>(state.config().players));
                for (int seat = 0; seat < state.config().players; ++seat)
                {
                    walls_left.push_back(state.walls_remaining(seat));
                }
                return walls_left; })
        .def("distance_to_goal", &GameState::distance_to_goal, py::arg("seat"), "Return the shortest distance to the seat's goal with pawns ignored.")
        .def("perft", [](const GameState & state, int depth)
             {
                // Traverse a snapshot so other Python threads can advance the original.
                const GameState snapshot = state;
                const py::gil_scoped_release release;
                return perft(snapshot, depth); },
             py::arg("depth"),
             "Count legal action sequences of exactly the given depth.");
}

} /* end namespace quoridor::detail */
