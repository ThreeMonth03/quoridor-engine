cmake_minimum_required(VERSION 3.21)
project(quoridor_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTING "Build the C++ tests" ON)
option(QUORIDOR_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

if(NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    message(FATAL_ERROR "The Quoridor rules core requires GCC or Clang")
endif()

if(BUILD_TESTING)
    include(FetchContent)
    set(BUILD_GMOCK OFF)
    set(INSTALL_GTEST OFF)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG 52eb8108c5bdec04579160ae17225d66034bd723 # v1.17.0
    )
    FetchContent_MakeAvailable(googletest)
endif()

add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Werror)
if(QUORIDOR_SANITIZERS)
    add_compile_options(
        -fsanitize=address,undefined
        -fno-omit-frame-pointer
        -fno-sanitize-recover=undefined
    )
    add_link_options(-fsanitize=address,undefined)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_library(quoridor_rules STATIC
    cpp/quoridor/rules/state.cpp
    cpp/quoridor/rules/notation.cpp
    cpp/quoridor/rules/perft.cpp
)
target_include_directories(quoridor_rules PUBLIC cpp)
target_compile_features(quoridor_rules PUBLIC cxx_std_20)
set_target_properties(quoridor_rules PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(quoridor_nn STATIC cpp/quoridor/nn/encoding.cpp)
target_link_libraries(quoridor_nn PUBLIC quoridor_rules)
set_target_properties(quoridor_nn PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(quoridor_mcts STATIC
    cpp/quoridor/mcts/mcts.cpp
    cpp/quoridor/mcts/race.cpp
    cpp/quoridor/mcts/selfplay.cpp
)
target_link_libraries(quoridor_mcts PUBLIC quoridor_nn)
set_target_properties(quoridor_mcts PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(quoridor_search STATIC
    cpp/quoridor/search/search.cpp
    cpp/quoridor/search/players.cpp
)
target_link_libraries(quoridor_search PUBLIC quoridor_rules)

find_package(Threads REQUIRED)
target_link_libraries(quoridor_mcts PRIVATE Threads::Threads)
add_library(quoridor_qtp STATIC cpp/quoridor/qtp/session.cpp)
target_link_libraries(quoridor_qtp
    PUBLIC quoridor_rules Threads::Threads
    PRIVATE quoridor_search
)

add_executable(quoridor_engine cpp/binary/engine/engine.cpp)
target_link_libraries(quoridor_engine PRIVATE quoridor_qtp)

add_executable(quoridor_perft cpp/binary/perft/perft.cpp)
target_link_libraries(quoridor_perft PRIVATE quoridor_rules)

find_package(Python COMPONENTS Interpreter Development.Module QUIET)
if(Python_FOUND)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE QUORIDOR_PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    find_package(pybind11 CONFIG QUIET HINTS "${QUORIDOR_PYBIND11_CMAKE_DIR}")
endif()
option(QUORIDOR_BUILD_PYTHON "Build the Python bindings" ${pybind11_FOUND})

if(QUORIDOR_BUILD_PYTHON)
    if(NOT Python_FOUND OR NOT pybind11_FOUND)
        message(FATAL_ERROR "QUORIDOR_BUILD_PYTHON requires Python development files and pybind11")
    endif()
    set(QUORIDOR_PYTHON_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/quoridor"
        CACHE PATH "Output directory for the quoridor._core extension")
    add_library(quoridor_python STATIC
        cpp/quoridor/python/wrap_state.cpp
        cpp/quoridor/python/wrap_nn.cpp
        cpp/quoridor/python/wrap_mcts.cpp
    )
    target_link_libraries(quoridor_python PUBLIC quoridor_rules quoridor_nn quoridor_mcts pybind11::module)
    set_target_properties(quoridor_python PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        POSITION_INDEPENDENT_CODE ON
    )

    pybind11_add_module(_core cpp/binary/pymod/module.cpp)
    target_link_libraries(_core PRIVATE quoridor_python)
    set_target_properties(_core PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${QUORIDOR_PYTHON_OUTPUT_DIR}"
    )
endif()

if(BUILD_TESTING)
    enable_testing()
    add_executable(quoridor_gtests
        gtests/test_mcts_search.cpp
        gtests/test_mcts_selfplay.cpp
        gtests/test_nn_encoding.cpp
        gtests/test_rules_state.cpp
        gtests/test_rules_notation.cpp
        gtests/test_rules_perft.cpp
        gtests/test_search.cpp
        gtests/test_search_strength.cpp
        gtests/test_qtp_session.cpp
    )
    target_link_libraries(quoridor_gtests PRIVATE
        quoridor_qtp quoridor_search quoridor_rules quoridor_nn quoridor_mcts GTest::gtest_main
    )
    include(GoogleTest)
    gtest_discover_tests(quoridor_gtests DISCOVERY_MODE PRE_TEST)
endif()
