cmake_minimum_required(VERSION 3.20)
project(caldera_http_cpp VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(Threads REQUIRED)

set(CALDERA_HTTP_CORE_SRCS
  src/hash.cpp
  src/json.cpp
  src/detokenizer.cpp
  src/inkling2_template.cpp
  src/inkling2_parser.cpp
  src/unicode_flags.cpp
  src/pretok_inkling2_ref.cpp
  src/bpe_tokenizer.cpp
  src/runtime_bridge.cpp
  src/uds_proxy.cpp
  src/sse_formatter.cpp
  src/python_fallback.cpp
)

# Drop-in static library ready to link directly into `basalt --serve --http-cpp`
add_library(caldera_http_cpp STATIC
  ${CALDERA_HTTP_CORE_SRCS}
  src/http_server.cpp
)

target_include_directories(caldera_http_cpp
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(caldera_http_cpp PUBLIC Threads::Threads)

set(CALDERA_HTTP_WARN_FLAGS "")
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  set(CALDERA_HTTP_WARN_FLAGS -Wall -Wextra -Werror -Wno-unused-parameter)
  target_compile_options(caldera_http_cpp PRIVATE ${CALDERA_HTTP_WARN_FLAGS})
  if(CMAKE_BUILD_TYPE STREQUAL "Release")
    target_compile_options(caldera_http_cpp PRIVATE -O3)
  endif()
endif()

# Standalone server executable (can be disabled when included as a subdirectory in Basalt)
option(CALDERA_HTTP_BUILD_STANDALONE "Build standalone caldera-http-cpp executable" ON)
if(CALDERA_HTTP_BUILD_STANDALONE)
  add_executable(caldera-http-cpp src/main.cpp)
  target_link_libraries(caldera-http-cpp PRIVATE caldera_http_cpp)
  target_compile_options(caldera-http-cpp PRIVATE ${CALDERA_HTTP_WARN_FLAGS})
endif()

# Unit tests, parity bridge CLI, and 64-way concurrent stress benchmark
option(CALDERA_HTTP_BUILD_TESTS "Build unit tests, parity bridge, and stress benchmarks" ON)
if(CALDERA_HTTP_BUILD_TESTS)
  enable_testing()

  add_executable(caldera_unit_tests tests/test_unit.cpp)
  target_link_libraries(caldera_unit_tests PRIVATE caldera_http_cpp)
  target_compile_definitions(caldera_unit_tests PRIVATE CALDERA_HTTP_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(caldera_unit_tests PRIVATE ${CALDERA_HTTP_WARN_FLAGS})
  add_test(NAME caldera_unit_tests COMMAND caldera_unit_tests)

  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Compile and test the full Linux CALDERA_USE_EPOLL reactor path on macOS/BSD via poll()-backed epoll shim!
    add_executable(caldera_unit_tests_epoll
      tests/test_unit.cpp
      src/http_server.cpp
      ${CALDERA_HTTP_CORE_SRCS}
    )
    target_include_directories(caldera_unit_tests_epoll
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(caldera_unit_tests_epoll PRIVATE Threads::Threads)
    target_compile_definitions(caldera_unit_tests_epoll PRIVATE
      CALDERA_MOCK_EPOLL=1
      CALDERA_HTTP_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_compile_options(caldera_unit_tests_epoll PRIVATE ${CALDERA_HTTP_WARN_FLAGS})
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU" AND CMAKE_BUILD_TYPE STREQUAL "Release")
      target_compile_options(caldera_unit_tests_epoll PRIVATE -O3)
    endif()
    add_test(NAME caldera_unit_tests_epoll COMMAND caldera_unit_tests_epoll)
  endif()

  add_executable(caldera_parity_bridge tests/test_parity_bridge.cpp)
  target_link_libraries(caldera_parity_bridge PRIVATE caldera_http_cpp)
  target_compile_options(caldera_parity_bridge PRIVATE ${CALDERA_HTTP_WARN_FLAGS})

  add_executable(caldera_bench_stress tests/bench_stress.cpp)
  target_link_libraries(caldera_bench_stress PRIVATE caldera_http_cpp)
  target_compile_definitions(caldera_bench_stress PRIVATE CALDERA_HTTP_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(caldera_bench_stress PRIVATE ${CALDERA_HTTP_WARN_FLAGS})
endif()
