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
        GIT_TAG v1.17.0
        GIT_SHALLOW TRUE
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

add_library(quoridor_core STATIC
    cpp/quoridor/state.cpp
    cpp/quoridor/notation.cpp
    cpp/quoridor/perft.cpp
)
target_include_directories(quoridor_core PUBLIC cpp)
target_compile_features(quoridor_core PUBLIC cxx_std_20)
set_target_properties(quoridor_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(quoridor_perft tools/perft.cpp)
target_link_libraries(quoridor_perft PRIVATE quoridor_core)
set_target_properties(quoridor_perft PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools"
)

if(BUILD_TESTING)
    enable_testing()
    add_executable(quoridor_gtests
        gtests/test_state.cpp
        gtests/test_notation.cpp
        gtests/test_perft.cpp
    )
    target_link_libraries(quoridor_gtests PRIVATE quoridor_core GTest::gtest_main)
    include(GoogleTest)
    gtest_discover_tests(quoridor_gtests DISCOVERY_MODE PRE_TEST)
endif()
