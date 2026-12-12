#include <quoridor/python/wrap_nn.hpp>

#include <quoridor/nn/encoding.hpp>
#include <quoridor/rules/notation.hpp>

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace quoridor::detail
{

namespace py = pybind11;

namespace
{

int checked_board_size(py::ssize_t size)
{
    if (size < MIN_BOARD_SIZE || size > MAX_BOARD_SIZE)
    {
        throw py::value_error("board size must be between 3 and 9");
    }
    return static_cast<int>(size);
}

py::array output_array(py::handle object)
{
    if (!py::isinstance<py::array>(object))
    {
        throw py::value_error("batch outputs must be NumPy arrays");
    }
    auto array = py::reinterpret_borrow<py::array>(object);
    if (!array.writeable() || (array.flags() & py::array::c_style) == 0)
    {
        throw py::value_error("batch outputs must be writable and C-contiguous");
    }
    return array;
}

void check_float_storage(const py::array & features)
{
    if (!features.dtype().is(py::dtype::of<float>()) || (features.flags() & py::array::c_style) == 0 ||
        reinterpret_cast<std::uintptr_t>(features.data()) % alignof(float) != 0)
    {
        throw py::value_error("features must be an aligned, C-contiguous native float32 array");
    }
}

bool arrays_overlap(const py::array & first, const py::array & second)
{
    const auto first_address = reinterpret_cast<std::uintptr_t>(first.data());
    const auto second_address = reinterpret_cast<std::uintptr_t>(second.data());
    return first_address <= second_address ? second_address - first_address < static_cast<std::uintptr_t>(first.nbytes())
                                           : first_address - second_address < static_cast<std::uintptr_t>(second.nbytes());
}

void encode_batch(const py::list & states, py::handle features, py::handle legal_mask)
{
    auto features_array = output_array(features);
    auto mask_array = output_array(legal_mask);
    check_float_storage(features_array);
    if (!mask_array.dtype().is(py::dtype::of<bool>()) && !mask_array.dtype().is(py::dtype::of<std::uint8_t>()))
    {
        throw py::value_error("legal_mask must have bool or uint8 dtype");
    }

    const auto count = static_cast<py::ssize_t>(states.size());
    if (features_array.ndim() != 4 || features_array.shape(0) != count || features_array.shape(1) != nn::FEATURE_PLANES ||
        features_array.shape(2) != features_array.shape(3))
    {
        throw py::value_error("features must have shape (B, 16, n, n)");
    }
    const int size = checked_board_size(features_array.shape(2));
    const int mask_length = nn::policy_size(size);
    if (mask_array.ndim() != 2 || mask_array.shape(0) != count || mask_array.shape(1) != mask_length)
    {
        throw py::value_error("legal_mask must have shape (B, 3*n*n+1)");
    }
    if (count == 0)
    {
        return;
    }
    if (arrays_overlap(features_array, mask_array))
    {
        throw py::value_error("batch output arrays must be disjoint");
    }

    // Python can modify the original states after the GIL is released.
    std::vector<GameState> snapshots;
    snapshots.reserve(states.size());
    for (const auto item : states)
    {
        if (!py::isinstance<GameState>(item))
        {
            throw py::value_error("states must contain GameState objects");
        }
        const auto & state = item.cast<const GameState &>();
        if (state.config().size != size)
        {
            throw py::value_error("all states must match the output board size");
        }
        snapshots.push_back(state);
    }

    auto * feature_data = static_cast<float *>(features_array.mutable_data());
    auto * mask_data = static_cast<std::uint8_t *>(mask_array.mutable_data());
    const auto feature_length = static_cast<std::size_t>(nn::FEATURE_PLANES) * size * size;
    const auto mask_stride = static_cast<std::size_t>(mask_length);
    const py::gil_scoped_release release;
    for (const auto & state : snapshots)
    {
        nn::encode_features(state, {feature_data, feature_length});
        nn::encode_policy_mask(state, {mask_data, mask_stride});
        feature_data += feature_length;
        mask_data += mask_stride;
    }
}

py::array_t<float> state_features(const GameState & state)
{
    const int size = state.config().size;
    py::array_t<float> features({nn::FEATURE_PLANES, size, size});
    nn::encode_features(state, {features.mutable_data(), static_cast<std::size_t>(features.size())});
    return features;
}

py::array_t<bool> state_policy_mask(const GameState & state)
{
    py::array_t<bool> mask(nn::policy_size(state.config().size));
    nn::encode_policy_mask(state, {reinterpret_cast<std::uint8_t *>(mask.mutable_data()), static_cast<std::size_t>(mask.size())});
    return mask;
}

py::array_t<float> mirror_features_array(const py::array & features)
{
    check_float_storage(features);
    const auto dimensions = features.ndim();
    if (dimensions < 3 || features.shape(dimensions - 3) != nn::FEATURE_PLANES ||
        features.shape(dimensions - 2) != features.shape(dimensions - 1))
    {
        throw py::value_error("features must have shape (..., 16, n, n)");
    }
    const int size = checked_board_size(features.shape(dimensions - 1));
    const auto feature_length = static_cast<std::size_t>(nn::FEATURE_PLANES) * size * size;
    const std::vector<py::ssize_t> shape(features.shape(), features.shape() + dimensions);
    py::array_t<float> mirrored(shape);
    const auto * source = static_cast<const float *>(features.data());
    auto * destination = mirrored.mutable_data();
    const auto length = static_cast<std::size_t>(features.size());
    for (std::size_t offset = 0; offset < length; offset += feature_length)
    {
        nn::mirror_features(size, {source + offset, feature_length}, {destination + offset, feature_length});
    }
    return mirrored;
}

py::array mirror_last_axis(const py::array & array, int length, const auto & mirror_index)
{
    if (array.ndim() == 0 || array.shape(array.ndim() - 1) != length)
    {
        throw py::value_error("last axis must match the policy or value length");
    }
    py::array_t<py::ssize_t> indices(length);
    auto * data = indices.mutable_data();
    for (int index = 0; index < length; ++index)
    {
        data[index] = mirror_index(index);
    }
    return array.attr("take")(indices, -1).cast<py::array>();
}

} /* end anonymous namespace */

void wrap_nn(py::module_ & module)
{
    auto state_class = py::reinterpret_borrow<py::class_<GameState>>(module.attr("GameState"));
    state_class
        .def("features", &state_features, "Encode the position as canonical feature planes.")
        .def("policy_mask", &state_policy_mask, "Return the canonical mask of legal actions.")
        .def("action_index", [](const GameState & state, const py::str & notation)
             { return nn::action_to_index(state, parse_action(notation.cast<std::string_view>(), state.config().size)); },
             py::arg("notation").noconvert(),
             "Map board notation to a canonical policy index.")
        .def("action_from_index", [](const GameState & state, int index)
             { return format_action(nn::index_to_action(state, index), state.config().size); },
             py::arg("index"),
             "Decode a canonical policy index as board notation.");

    module.def("action_to_index", &nn::action_to_index, py::arg("state"), py::arg("action"), "Map an action to a canonical policy index.");
    module.def("index_to_action", &nn::index_to_action, py::arg("state"), py::arg("index"), "Decode a canonical policy index into an action.");
    module.def("value_index", [](const GameState & state, std::optional<int> winner)
               { return nn::value_index(state, winner.value_or(-1)); },
               py::arg("state"),
               py::arg("winner"),
               "Map a winning seat or None for a draw to a relative value category.");
    module.def("encode_batch", &encode_batch, py::arg("states").noconvert(), py::arg("features"), py::arg("legal_mask"), "Fill preallocated feature and legal mask arrays from a list of positions.");
    module.def("mirror_features", &mirror_features_array, py::arg("features").noconvert(), "Mirror canonical feature planes left to right.");
    module.def("mirror_policy", [](const py::array & policy, int size)
               {
                   checked_board_size(size);
                   return mirror_last_axis(policy, nn::policy_size(size), [size](int index) { return nn::mirror_policy_index(size, index); }); },
               py::arg("policy").noconvert(),
               py::arg("n"),
               "Mirror canonical policies or masks left to right.");
    module.def("mirror_value", [](const py::array & value, int players)
               { return mirror_last_axis(value, nn::VALUE_CATEGORIES, [players](int index)
                                         { return nn::mirror_value_index(players, index); }); },
               py::arg("value").noconvert(),
               py::arg("players"),
               "Mirror value distributions for the given player count.");
}

} /* end namespace quoridor::detail */
