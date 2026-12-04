cmake_minimum_required(VERSION 3.16)
project(AgroADAS VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()

add_subdirectory(core)

add_executable(agroadas_sim_demo simulation/sim_demo.cpp)
target_link_libraries(agroadas_sim_demo PRIVATE agroadas_core)

add_executable(agroadas_robot_server core/src/robot_server_main.cpp)
target_link_libraries(agroadas_robot_server PRIVATE agroadas_core)

add_executable(agroadas_core_tests tests/cpp/test_core.cpp)
target_link_libraries(agroadas_core_tests PRIVATE agroadas_core)

add_test(NAME agroadas_core_tests COMMAND agroadas_core_tests)
