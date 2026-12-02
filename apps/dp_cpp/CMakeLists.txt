cmake_minimum_required(VERSION 3.10)
project(dual_projector)

find_package(OpenCV REQUIRED)
find_package(OpenGL REQUIRED)
find_package(glfw3 REQUIRED)

# Add GLAD (if you have glad.c in your src folder)
set(GLAD_ROOT "$ENV{HOME}/glad")
add_library(glad ${GLAD_ROOT}/src/glad.c)
target_include_directories(glad PUBLIC ${GLAD_ROOT}/include)

option(USE_CIRCLE_CALIBRATOR "Calibrate with a circle grid instead of a chessboard" OFF)

# dp_calib
set(DP_CALIB_SRC
    fp_calib.cpp
    display_helper.cpp
    calib_parameters.cpp
    dual_projection.cpp
    config.cpp
)
if (USE_CIRCLE_CALIBRATOR)
    list(APPEND DP_CALIB_SRC circle_calibrator.cpp)
else ()
    list(APPEND DP_CALIB_SRC chessboard_calibrator.cpp)
endif()
add_executable(
    dp_calib
    ${DP_CALIB_SRC}
)
if (USE_CIRCLE_CALIBRATOR)
    target_compile_definitions(
        dp_calib PRIVATE
        -D USE_CIRCLE_CALIBRATOR
    )
endif()
target_include_directories(
    dp_calib PRIVATE
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(
    dp_calib PRIVATE
    ${OpenCV_LIBS}
    OpenGL::GL
    glad
    glfw
)

# gp_calib
set(GP_CALIB_SRC
    gp_calib.cpp
    display_helper.cpp
    calib_parameters.cpp
    dual_projection.cpp
    config.cpp
)
if (USE_CIRCLE_CALIBRATOR)
    list(APPEND GP_CALIB_SRC circle_calibrator.cpp)
else ()
    list(APPEND GP_CALIB_SRC chessboard_calibrator.cpp)
endif()
add_executable(
    gp_calib
    ${GP_CALIB_SRC}
)
if (USE_CIRCLE_CALIBRATOR)
    target_compile_definitions(
        gp_calib PRIVATE
        -D USE_CIRCLE_CALIBRATOR
    )
endif()
target_include_directories(
    gp_calib PRIVATE
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(
    gp_calib PRIVATE
    ${OpenCV_LIBS}
    OpenGL::GL
    glad
    glfw
)


# dp_player
add_executable(
    dp_player
    dp_player.cpp
    calib_parameters.cpp
    video_render.cpp
)

target_include_directories(
    dp_player PRIVATE
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(
    dp_player PRIVATE
    ${OpenCV_LIBS}
    OpenGL::GL
    glad
    glfw
)

# af_pattern
add_executable(
    af_pattern
    af_pattern.cpp
)
target_include_directories(
    af_pattern PRIVATE
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(
    af_pattern PRIVATE
    ${OpenCV_LIBS}
)

# af_emulator
add_executable(
    af_emulator
    af_emulate.cpp
    af_emulator.cpp
    af_utils.cpp
    display_helper.cpp
    config.cpp
)
target_include_directories(
    af_emulator PRIVATE
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(
    af_emulator PRIVATE
    ${OpenCV_LIBS}
    OpenGL::GL
    glad
    glfw
)

# dp_player_ex
add_executable(
    dp_player_ex
    dp_player_ex.cpp
    calib_parameters.cpp
    face_detector.cpp
    video_render.cpp
    yunet.cpp
    config.cpp
)
target_include_directories(
    dp_player_ex PRIVATE
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(
    dp_player_ex PRIVATE
    ${OpenCV_LIBS}
    OpenGL::GL
    glad
    glfw
)