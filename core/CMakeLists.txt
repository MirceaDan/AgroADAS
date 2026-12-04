add_library(agroadas_core STATIC
    src/hardware_abstraction.cpp
    src/world_model.cpp
    src/safety_supervisor.cpp
    src/follow_me.cpp
    src/rssi_localizer.cpp
    src/coverage_planner.cpp
    src/preflight_gate.cpp
    src/task_manager.cpp
    src/protocol.cpp
    src/tcp_server.cpp
)

target_include_directories(agroadas_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(agroadas_core PRIVATE -Wall -Wextra -Wpedantic)
