cmake_minimum_required(VERSION 3.16)
project(caldera_arena LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(caldera_arena_lib STATIC
    src/metrics.cpp
    src/sse_client.cpp
    src/workload.cpp
    src/runner.cpp
)

target_include_directories(caldera_arena_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(caldera_arena_lib PUBLIC Threads::Threads)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(caldera_arena_lib PRIVATE -Wall -Wextra -Werror)
endif()

add_executable(caldera_arena_driver src/driver_main.cpp)
target_link_libraries(caldera_arena_driver PRIVATE caldera_arena_lib)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(caldera_arena_driver PRIVATE -Wall -Wextra -Werror)
endif()

enable_testing()
add_executable(test_arena tests/test_arena.cpp)
target_link_libraries(test_arena PRIVATE caldera_arena_lib)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_arena PRIVATE -Wall -Wextra -Werror)
endif()
add_test(NAME test_arena COMMAND test_arena)
