cmake_minimum_required(VERSION 3.16)
project(bufann_mini_page_tests LANGUAGES CXX)
find_package(Threads REQUIRED)
set(BUFANN_ROOT "${CMAKE_CURRENT_LIST_DIR}/../..")
add_executable(mini_page_tests mini_page_tests.cpp
    ${BUFANN_ROOT}/src/bufann/buffer_pool_stats.cpp
    ${BUFANN_ROOT}/src/bufann/circular_mini_page_arena.cpp
    ${BUFANN_ROOT}/src/bufann/heap_page_io.cpp
    ${BUFANN_ROOT}/src/bufann/mini_page_buffer_pool.cpp)
target_compile_features(mini_page_tests PRIVATE cxx_std_17)
target_include_directories(mini_page_tests PRIVATE ${BUFANN_ROOT}/include)
target_link_libraries(mini_page_tests PRIVATE Threads::Threads)
enable_testing()
add_test(NAME mini_page_tests COMMAND mini_page_tests)
