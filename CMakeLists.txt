cmake_minimum_required(VERSION 3.24)
set(CMAKE_OSX_DEPLOYMENT_TARGET 26.2 CACHE STRING "Same as the MLX wheel")
project(mlx_alpha_zero VERSION 0.2.0 LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_FLAGS "${CMAKE_OBJCXX_FLAGS} -fobjc-arc")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# MLX comes from a Python environment that has the `mlx` wheel: this repository's .venv
# (`make mlx`), else the research repository's, so both sides run the same MLX version
# when we compare them.
set(MAZ_RESEARCH_DIR "${CMAKE_SOURCE_DIR}/../mac-alpha-zero" CACHE PATH "Research repository (the oracle)")
if(EXISTS "${CMAKE_SOURCE_DIR}/.venv/bin/python")
  set(maz_default_python "${CMAKE_SOURCE_DIR}/.venv/bin/python")
else()
  set(maz_default_python "${MAZ_RESEARCH_DIR}/.venv/bin/python")
endif()
set(MAZ_PYTHON "${maz_default_python}" CACHE FILEPATH "Python with mlx installed")
execute_process(
  COMMAND "${MAZ_PYTHON}" -m mlx --cmake-dir
  OUTPUT_VARIABLE MLX_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE mlx_found)
if(NOT mlx_found EQUAL 0)
  message(FATAL_ERROR "Could not run ${MAZ_PYTHON} -m mlx --cmake-dir. Run `make mlx`, or pass -DMAZ_PYTHON=<a Python with mlx installed>.")
endif()
list(APPEND CMAKE_PREFIX_PATH "${MLX_ROOT}")
find_package(MLX CONFIG REQUIRED)
set(CMAKE_BUILD_RPATH "${MLX_ROOT}/lib")

# One library per module directory under src/, so a half-written module never breaks the
# build of another. maz_module(<name> <dir> [deps...]) builds src/<dir>/*.cpp into
# maz_<name> and tests/<dir>/*.cpp into the test executable test_<name>.
add_library(maz_core INTERFACE)
target_include_directories(maz_core INTERFACE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(maz_core INTERFACE mlx)

add_library(maz_test_main STATIC tests/harness.cpp)
target_include_directories(maz_test_main PUBLIC "${CMAKE_SOURCE_DIR}/tests")
target_compile_definitions(maz_test_main PUBLIC
  MAZ_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/fixtures"
  MAZ_RESEARCH_DIR="${MAZ_RESEARCH_DIR}")
target_link_libraries(maz_test_main PUBLIC maz_core)

enable_testing()

function(maz_module name dir)
  file(GLOB sources CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/${dir}/*.cpp" "${CMAKE_SOURCE_DIR}/src/${dir}/*.mm")
  if(sources)
    add_library(maz_${name} STATIC ${sources})
  else()
    add_library(maz_${name} INTERFACE)
  endif()
  if(sources)
    target_link_libraries(maz_${name} PUBLIC maz_core ${ARGN})
  else()
    target_link_libraries(maz_${name} INTERFACE maz_core ${ARGN})
  endif()
  file(GLOB tests CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/tests/${dir}/*.cpp")
  if(tests)
    add_executable(test_${name} ${tests})
    target_link_libraries(test_${name} PRIVATE maz_${name} maz_test_main)
    add_test(NAME ${name} COMMAND test_${name})
  endif()
endfunction()

maz_module(connect4 games/connect4)
maz_module(othello games/othello)
maz_module(chess games/chess)
maz_module(search search maz_connect4)
maz_module(nn nn "-framework Foundation" "-framework Metal" "-framework MetalPerformanceShaders" "-framework MetalPerformanceShadersGraph")
# Game-agnostic loop pieces (self-play, replay buffer, matches); tests use Connect4.
maz_module(selfplay selfplay maz_connect4)
# Search-based agents, engines and the training runner.
if(EXISTS "${CMAKE_SOURCE_DIR}/src/training")
  maz_module(training training maz_selfplay maz_search maz_nn maz_othello maz_chess)
endif()
if(EXISTS "${CMAKE_SOURCE_DIR}/src/app")
  file(GLOB app_sources CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/app/*.cpp")
  add_executable(maz ${app_sources})
  target_link_libraries(maz PRIVATE maz_training)
  target_compile_definitions(maz PRIVATE MAZ_VERSION="${PROJECT_VERSION}")
endif()
