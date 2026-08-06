cmake_minimum_required(VERSION 3.16)
set(CMAKE_CXX_COMPILER "/usr/bin/g++")
project(agroadas_inference LANGUAGES CXX)

# =========================
# Compiler settings
# =========================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

SET(TEST_MODE False)
if (TEST_MODE)
    add_compile_definitions(TEST_MODE=1)
else()
    add_compile_definitions(TEST_MODE=0)
endif()

# =========================
# OpenCV
# =========================
find_package(OpenCV REQUIRED)
message(STATUS "Found OpenCV version: ${OpenCV_VERSION}")

# =========================
# JsonCpp
# =========================
find_package(jsoncpp REQUIRED)

# =========================
# LibTorch
# =========================set(Torch_DIR
set(Torch_DIR ${CMAKE_SOURCE_DIR}/thirdparty/libtorch/share/cmake/Torch)    
find_package(Torch REQUIRED)
message(STATUS "Found Torch")

# =========================
# LibCamera
# =========================
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBCAMERA REQUIRED libcamera)
message(STATUS "Found LibCamera")

include_directories(
    ${LIBCAMERA_INCLUDE_DIRS}
)

link_directories(
    ${LIBCAMERA_LIBRARY_DIRS}
)

# =========================
# Executable
# =========================
if (TEST_MODE)    
    add_executable(agroadas_test
        src/main.cpp
        inference/inference.cpp
        test/test.cpp
    )

    # =========================
    # Include paths
    # =========================
    target_include_directories(agroadas_test PRIVATE
        ${OpenCV_INCLUDE_DIRS}
    )

    # =========================
    # Link libraries
    # =========================
    target_link_libraries(agroadas_test
        ${OpenCV_LIBS}
        ${TORCH_LIBRARIES}
        jsoncpp
    )

    # =========================
    # Torch compile flags
    # =========================
    set_property(TARGET agroadas_test PROPERTY CXX_STANDARD 17)

    # Fix for Raspberry Pi + GCC
    target_compile_definitions(agroadas_test PRIVATE
        -D_GLIBCXX_USE_CXX11_ABI=1
    )

    # =========================
    # RPATH (important on Pi)
    # =========================
    set_target_properties(agroadas_test PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
    )
else()
    add_executable(agroadas
        src/main.cpp
        camera/camera.cpp
        inference/inference.cpp
    )

    # =========================
    # Include paths
    # =========================
    target_include_directories(agroadas PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        camera
    )

    # =========================
    # Link libraries
    # =========================
    target_link_libraries(agroadas
        ${OpenCV_LIBS}
        ${TORCH_LIBRARIES}
        ${LIBCAMERA_LDFLAGS}
        jsoncpp
    )

    # =========================
    # Torch compile flags
    # =========================
    set_property(TARGET agroadas PROPERTY CXX_STANDARD 17)

    # Fix for Raspberry Pi + GCC
    target_compile_definitions(agroadas PRIVATE
        -D_GLIBCXX_USE_CXX11_ABI=1
    )

    # =========================
    # RPATH (important on Pi)
    # =========================
    set_target_properties(agroadas PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
    )
endif()


