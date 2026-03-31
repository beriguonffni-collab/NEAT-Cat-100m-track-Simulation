cmake_minimum_required(VERSION 3.16)
project(evolutionary_locomotion_lab LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(ELLAB_FETCH_GLFW "Fetch GLFW via CMake FetchContent if not found" OFF)

add_library(ellab
  src/core/config.cpp
  src/core/random.cpp
  src/neural/genome.cpp
  src/physics/terrain.cpp
  src/physics/lite_physics.cpp
  src/physics/articulated_cat.cpp
  src/simulation/evaluator.cpp
  src/experiments/store.cpp
  src/evolution/trainer.cpp
  src/visualization/replay.cpp
  src/race/sim.cpp
)

target_include_directories(ellab PUBLIC include)

add_executable(ellab_train apps/train.cpp)
add_executable(ellab_replay apps/replay.cpp)
add_executable(ellab_compare apps/compare.cpp)
add_executable(ellab_dashboard apps/dashboard.cpp)
add_executable(ellab_viewer apps/viewer.cpp)
target_sources(ellab_viewer PRIVATE src/visualization/glfw_viewer.cpp)
add_executable(ellab_race apps/race.cpp)

foreach(app ellab_train ellab_replay ellab_compare ellab_dashboard ellab_viewer ellab_race)
  target_link_libraries(${app} PRIVATE ellab)
endforeach()

find_package(glfw3 QUIET)
find_package(OpenGL QUIET)

if((NOT glfw3_FOUND) AND ELLAB_FETCH_GLFW)
  include(FetchContent)
  FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
  )
  set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
  set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_WAYLAND OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_X11 ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(glfw)
  set(glfw3_FOUND TRUE)
endif()

if(glfw3_FOUND AND OpenGL_FOUND)
  target_compile_definitions(ellab PRIVATE ELLAB_ENABLE_GLFW=1)
  target_compile_definitions(ellab_viewer PRIVATE ELLAB_ENABLE_GLFW=1)
  target_compile_definitions(ellab_race PRIVATE ELLAB_ENABLE_GLFW=1)
  target_link_libraries(ellab_viewer PRIVATE glfw OpenGL::GL)
  target_link_libraries(ellab_race PRIVATE glfw OpenGL::GL)
else()
  message(WARNING "GLFW/OpenGL not found. ellab_viewer will build as a stub with instructions.")
endif()
