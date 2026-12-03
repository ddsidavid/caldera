cmake_minimum_required(VERSION 3.16)
project(caldera_router LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(caldera_router_lib STATIC
    src/json_extract.cpp
    src/consistent_hash.cpp
    src/health_probe.cpp
    src/proxy_server.cpp
)

target_include_directories(caldera_router_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(caldera_router_lib PUBLIC Threads::Threads)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(caldera_router_lib PRIVATE -Wall -Wextra -Werror)
endif()

add_executable(caldera-router src/main.cpp)
target_link_libraries(caldera-router PRIVATE caldera_router_lib)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(caldera-router PRIVATE -Wall -Wextra -Werror)
endif()

enable_testing()
add_executable(test_router tests/test_router.cpp)
target_link_libraries(test_router PRIVATE caldera_router_lib)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_router PRIVATE -Wall -Wextra -Werror)
endif()
add_test(NAME test_router COMMAND test_router)
