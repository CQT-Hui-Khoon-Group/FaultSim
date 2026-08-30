cmake_minimum_required(VERSION 4.1)
# FetchContent_Populate(alglib_fc): upstream ALGLIB mirror has no CMakeLists; we only download sources.
if(POLICY CMP0169)
  cmake_policy(SET CMP0169 OLD)
endif()

# Silence developer/deprecation warnings from CMake and third-party subprojects.
set(CMAKE_SUPPRESS_DEVELOPER_WARNINGS ON CACHE BOOL "" FORCE)
set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL "" FORCE)

project(FaultSim LANGUAGES CXX C)
set(PROJECT_VERSION "1.0") 

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Apple SDK headers (e.g. mach/message.h) use C11 `_Static_assert` inside macros. GCC's C++
# frontend rejects that spelling in `.cpp` translation units; Clang treats it as an extension.
# Redirect to ISO C++ `static_assert` when building C++ with GCC on Darwin (googletest pulls Mach headers).
if(APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:_Static_assert=static_assert>)
endif()

# Project-only flags (do not use add_compile_options here: FetchContent subprojects
# inherit directory compile options and would pick up -Wall/-Wextra for stim/pymatching.)
set(FAULTSIM_WARNING_OPTIONS -Wall -Wextra -Wno-attributes)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  # stim/pymatching headers are included in many TUs; without these, the same third-party
  # warnings repeat once per .cpp (not "recompiling" deps—each TU parses those headers).
  # Stim defines custom copy assignment on PauliStringRef/simd_bits_range_ref without an
  # explicit copy ctor, so -Wall/-Wextra trigger -Wdeprecated-copy on template code.
  list(APPEND FAULTSIM_WARNING_OPTIONS -Wno-ignored-qualifiers -Wno-psabi -Wno-deprecated-copy)
endif()
set(FAULTSIM_PERFORMANCE_OPTIONS -O3 -ffast-math)

if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.1")
  set(PKG_CONFIG_USE_CMAKE_PREFIX_PATH ON)
endif()

find_package(Eigen3 CONFIG REQUIRED)
find_package(TBB CONFIG REQUIRED)
find_package(PkgConfig REQUIRED)

pkg_check_modules(FAULTSIM_CLP REQUIRED IMPORTED_TARGET clp)
pkg_check_modules(FAULTSIM_COINUTILS REQUIRED IMPORTED_TARGET coinutils)
pkg_check_modules(FAULTSIM_NLOPT REQUIRED IMPORTED_TARGET nlopt)
pkg_check_modules(FAULTSIM_ZSTD REQUIRED IMPORTED_TARGET libzstd)

pkg_check_modules(FAULTSIM_GLPK_PC QUIET IMPORTED_TARGET glpk)
add_library(faultsim_glpk INTERFACE)
# Homebrew's glpk.pc usually sets Cflags to -I/opt/homebrew/include. That is searched before FetchContent
# gtest's -I and pulls Homebrew's gtest/gtest.h while linking FetchContent libgtest (ABI mismatch).
# On Apple, always use a narrow GLPK prefix (opt/glpk/include or CMAKE_PREFIX_PATH) instead of PkgConfig.
if(FAULTSIM_GLPK_PC_FOUND AND NOT APPLE)
  target_link_libraries(faultsim_glpk INTERFACE PkgConfig::FAULTSIM_GLPK_PC)
else()
  # Prefer GLPK's own prefix (e.g. Homebrew opt/glpk/include) over generic /opt/homebrew/include so
  # dependents do not add -I/opt/homebrew/include (which shadows FetchContent GoogleTest with Homebrew gtest).
  find_path(FAULTSIM_GLPK_INCLUDE_DIR NAMES glpk.h
    PATHS
      /opt/homebrew/opt/glpk/include
      /usr/local/opt/glpk/include
    NO_DEFAULT_PATH
  )
  if(NOT FAULTSIM_GLPK_INCLUDE_DIR)
    find_path(FAULTSIM_GLPK_INCLUDE_DIR NAMES glpk.h REQUIRED)
  endif()
  find_library(FAULTSIM_GLPK_LIBRARY NAMES glpk libglpk REQUIRED)
  target_include_directories(faultsim_glpk INTERFACE "${FAULTSIM_GLPK_INCLUDE_DIR}")
  target_link_libraries(faultsim_glpk INTERFACE "${FAULTSIM_GLPK_LIBRARY}")
endif()

include(FetchContent)

# Header-only and third-party sources (no vendored copies under include/)
set(ARGPARSE_GIT_TAG "v3.2" CACHE STRING "p-ranav/argparse git tag")
FetchContent_Declare(
  argparse_fc
  GIT_REPOSITORY https://github.com/p-ranav/argparse.git
  GIT_TAG ${ARGPARSE_GIT_TAG}
  GIT_SHALLOW TRUE
)
set(ARGPARSE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(argparse_fc)

set(INIPP_GIT_TAG "1.0.13" CACHE STRING "mcmtroffaes/inipp git tag")
FetchContent_Declare(
  inipp_fc
  GIT_REPOSITORY https://github.com/mcmtroffaes/inipp.git
  GIT_TAG ${INIPP_GIT_TAG}
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(inipp_fc)

set(NLOHMANN_JSON_GIT_TAG "v3.11.3" CACHE STRING "nlohmann/json git tag")
FetchContent_Declare(
  nlohmann_json_fc
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG ${NLOHMANN_JSON_GIT_TAG}
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(nlohmann_json_fc)

set(ALGLIB_GIT_TAG "v4.01.0" CACHE STRING "georgehodgkins/ALGLIB git tag")
FetchContent_Declare(
  alglib_fc
  GIT_REPOSITORY https://github.com/georgehodgkins/ALGLIB.git
  GIT_TAG ${ALGLIB_GIT_TAG}
  GIT_SHALLOW TRUE
)
FetchContent_GetProperties(alglib_fc)
if(NOT alglib_fc_POPULATED)
  FetchContent_Populate(alglib_fc)
endif()
set(ALGLIB_SRC_ROOT "${alglib_fc_SOURCE_DIR}/src")
file(GLOB ALGLIB_SOURCES CONFIGURE_DEPENDS "${ALGLIB_SRC_ROOT}/*.cpp")
# Mirror fetched src/ into build dir as alglib/ so #include <alglib/...> works without vendoring.
# Uses a normal directory copy (no symlinks) so configure works on Windows without Developer Mode.
set(_faultsim_alglib_view "${CMAKE_BINARY_DIR}/generated/alglib_fsview")
file(MAKE_DIRECTORY "${_faultsim_alglib_view}")
if(EXISTS "${_faultsim_alglib_view}/alglib")
  file(REMOVE_RECURSE "${_faultsim_alglib_view}/alglib")
endif()
execute_process(
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${ALGLIB_SRC_ROOT}" "${_faultsim_alglib_view}/alglib"
  COMMAND_ERROR_IS_FATAL ANY
)
add_library(alglib STATIC ${ALGLIB_SOURCES})
target_include_directories(alglib
  PUBLIC "${_faultsim_alglib_view}"
  PRIVATE "${ALGLIB_SRC_ROOT}"
)
target_compile_options(alglib PRIVATE "-w")
# GCC on Apple: recent SDKs reference rsize_t in system headers; alglib includes pull that path.
# Expose Annex K typedefs for those headers when compiling with GNU libstdc++ on macOS.
if(APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_definitions(alglib PRIVATE __STDC_WANT_LIB_EXT1__=1)
endif()

# PyMatching runs find_package(Python/pybind11); resolve .venv Python and FetchContent pybind11 first so
# Homebrew / system pybind11 is not used when a managed copy exists.
if(EXISTS "${CMAKE_SOURCE_DIR}/.venv/bin/python")
  set(Python3_EXECUTABLE "${CMAKE_SOURCE_DIR}/.venv/bin/python" CACHE FILEPATH "Python interpreter (Qiskit)" FORCE)
elseif(EXISTS "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe")
  set(Python3_EXECUTABLE "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe" CACHE FILEPATH "Python interpreter (Qiskit)" FORCE)
endif()
if(APPLE AND Python3_EXECUTABLE)
  set(Python3_FIND_FRAMEWORK NEVER)
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
set(Python_EXECUTABLE "${Python3_EXECUTABLE}" CACHE FILEPATH "Alias for FetchContent subprojects (e.g. stim) that call find_package(Python)" FORCE)

execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c "import qiskit"
  RESULT_VARIABLE QISKIT_IMPORT_OK
  OUTPUT_QUIET
  ERROR_QUIET
)
if(NOT QISKIT_IMPORT_OK EQUAL 0)
  message(FATAL_ERROR
    "Qiskit not importable with: ${Python3_EXECUTABLE}\n"
    "  Create a venv at the project root and: pip install -r requirements.txt\n"
    "  Or set -DPython3_EXECUTABLE= to a Python that has qiskit.")
endif()

execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c "import sysconfig; print(sysconfig.get_path('purelib'))"
  OUTPUT_VARIABLE FAULTSIM_PYTHON_PURELIB
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/generated")
set(_faultsim_pythonpaths_hpp [[#pragma once

namespace faultsim {
inline constexpr const char* PythonSitePackages() {
  return "@FAULTSIM_PYTHON_PURELIB@";
}
}
]])
string(REPLACE "@FAULTSIM_PYTHON_PURELIB@" "${FAULTSIM_PYTHON_PURELIB}" _faultsim_pythonpaths_hpp "${_faultsim_pythonpaths_hpp}")
file(WRITE "${CMAKE_BINARY_DIR}/generated/PythonPaths.hpp" "${_faultsim_pythonpaths_hpp}")

set(PYBIND11_FINDPYTHON ON)
set(PYBIND11_VERSION "v2.13.6")
FetchContent_Declare(
  pybind11_fc
  GIT_REPOSITORY https://github.com/pybind/pybind11.git
  GIT_TAG ${PYBIND11_VERSION}
)
FetchContent_MakeAvailable(pybind11_fc)

set(SCS_GIT_TAG "3.2.11" CACHE STRING "cvxgrp/scs git tag" FORCE)
FetchContent_Declare(
  scs_fc
  GIT_REPOSITORY https://github.com/cvxgrp/scs.git
  GIT_TAG ${SCS_GIT_TAG}
  GIT_SHALLOW TRUE
)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(USE_LAPACK OFF CACHE BOOL "" FORCE)
FetchContent_GetProperties(scs_fc)
if(NOT scs_fc_POPULATED)
  FetchContent_Populate(scs_fc)
  add_subdirectory("${scs_fc_SOURCE_DIR}" "${scs_fc_BINARY_DIR}" EXCLUDE_FROM_ALL)
endif()

set(SCIP_GIT_TAG "v920" CACHE STRING "scipopt/scip git tag" FORCE)
FetchContent_Declare(
  scip_fc
  GIT_REPOSITORY https://github.com/scipopt/scip.git
  GIT_TAG ${SCIP_GIT_TAG}
  GIT_SHALLOW TRUE
)
set(SCIP_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(SHARED OFF CACHE BOOL "" FORCE)
set(LPS "spx" CACHE STRING "" FORCE)
set(IPOPT OFF CACHE BOOL "" FORCE)
set(ZIMPL OFF CACHE BOOL "" FORCE)
set(PAPILO OFF CACHE BOOL "" FORCE)
set(READLINE OFF CACHE BOOL "" FORCE)
set(GMP OFF CACHE BOOL "" FORCE)
set(SYM "none" CACHE STRING "" FORCE)
set(AMPL OFF CACHE BOOL "" FORCE)
set(BOOST OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(CMAKE_BUILD_TYPE "Release" CACHE STRING "" FORCE)
FetchContent_GetProperties(scip_fc)
if(NOT scip_fc_POPULATED)
  FetchContent_Populate(scip_fc)
  add_subdirectory("${scip_fc_SOURCE_DIR}" "${scip_fc_BINARY_DIR}" EXCLUDE_FROM_ALL)
endif()
set(FAULTSIM_SCIP_TARGET "")
if(TARGET libscip)
  set(FAULTSIM_SCIP_TARGET libscip)
elseif(TARGET scip)
  set(FAULTSIM_SCIP_TARGET scip)
else()
  message(FATAL_ERROR "SCIP target not found after FetchContent build.")
endif()

set(PYMATCHING_VERSION "v2.3.1")
FetchContent_Declare(
  pymatching
  GIT_REPOSITORY https://github.com/oscarhiggott/PyMatching.git
  GIT_TAG ${PYMATCHING_VERSION}
  GIT_SUBMODULES ""
)
FetchContent_MakeAvailable(pymatching)
if(DEFINED pymatching_BINARY_DIR)
  # PyMatching unconditionally registers gtest_discover_tests for pymatching_tests,
  # but FaultSim only consumes libpymatching. Keep dependency tests out of CTest.
  set_property(DIRECTORY "${pymatching_BINARY_DIR}" PROPERTY TEST_INCLUDE_FILES "")
endif()

function(faultsim_silence_external_target tgt)
  if(NOT TARGET "${tgt}")
    return()
  endif()
  if(MSVC)
    target_compile_options("${tgt}" PRIVATE /W0)
  else()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
      # BEFORE: dependency CMake may append -Wall after our options.
      target_compile_options("${tgt}" BEFORE PRIVATE -Wno-psabi)
    endif()
    # -w: mute warnings even when the dependency enables -Wall (e.g. stim).
    target_compile_options("${tgt}" PRIVATE -w)
  endif()
endfunction()

foreach(_faultsim_ext_tgt IN ITEMS libstim libpymatching scsdir scsindir libscip scip)
  faultsim_silence_external_target("${_faultsim_ext_tgt}")
endforeach()

foreach(_faultsim_skip IN ITEMS
    stim
    stim_perf
    stim_test
    stim_test_o3
    stim_python_bindings
    _cpp_pymatching
    pymatching
    pymatching_tests
    pymatching_perf
  )
  if(TARGET ${_faultsim_skip})
    set_target_properties(${_faultsim_skip} PROPERTIES EXCLUDE_FROM_ALL ON)
  endif()
endforeach()

set(GOOGLETEST_VERSION "v1.14.0")
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG ${GOOGLETEST_VERSION}
  GIT_SHALLOW TRUE
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
foreach(_faultsim_gtest_tgt IN ITEMS gtest gmock gtest_main gmock_main)
  if(TARGET "${_faultsim_gtest_tgt}")
    set_target_properties("${_faultsim_gtest_tgt}" PROPERTIES EXCLUDE_FROM_ALL TRUE)
  endif()
endforeach()

# QuEST (CPU-only: no GPU, no MPI; static lib for predictable linking)
set(QUEST_GIT_TAG "v4.2.0" CACHE STRING "QuEST-Kit/QuEST git tag")
FetchContent_Declare(
  quest_fc
  GIT_REPOSITORY https://github.com/QuEST-Kit/QuEST.git
  GIT_TAG ${QUEST_GIT_TAG}
  GIT_SHALLOW TRUE
)
set(ENABLE_CUDA OFF CACHE BOOL "" FORCE)
set(ENABLE_CUQUANTUM OFF CACHE BOOL "" FORCE)
set(ENABLE_HIP OFF CACHE BOOL "" FORCE)
set(ENABLE_DISTRIBUTION OFF CACHE BOOL "" FORCE)
set(ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(ENABLE_MULTITHREADING OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(quest_fc)
faultsim_silence_external_target(QuEST)

add_library(faultsim_quest INTERFACE)
target_link_libraries(faultsim_quest INTERFACE QuEST::QuEST)

set(FAULTSIM_PKG_DEPS
  faultsim_glpk
  PkgConfig::FAULTSIM_CLP
  PkgConfig::FAULTSIM_COINUTILS
  PkgConfig::FAULTSIM_NLOPT
  PkgConfig::FAULTSIM_ZSTD
  ${FAULTSIM_SCIP_TARGET}
)
set(ALL_LIBRARIES
  Eigen3::Eigen
  alglib
  TBB::tbb
  ${FAULTSIM_PKG_DEPS}
  faultsim_quest
  nlohmann_json::nlohmann_json
  pybind11::embed
  Python3::Python
  libpymatching
  libstim
  scsdir
)

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS
  ${CMAKE_SOURCE_DIR}/src/*.cpp
)
list(REMOVE_ITEM SOURCES "${CMAKE_SOURCE_DIR}/src/Main.cpp")
add_library(FaultSimLib STATIC ${SOURCES})

# `-ffast-math` breaks `std::isnan` / `std::isfinite` for NaNs; `BuildGnuplotCommand()` would then
# emit `set xrange [nan:nan]` etc., and gnuplot reports `undefined variable: nan` (lowercase).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  set_source_files_properties(
    "${CMAKE_SOURCE_DIR}/src/Simulation/Visualization/Visualization.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Visualization/VisualizationHelpers.cpp"
    PROPERTIES COMPILE_OPTIONS "-fno-fast-math"
  )
endif()

target_include_directories(FaultSimLib PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_BINARY_DIR}/generated
)

add_executable(FaultSim src/Main.cpp)

target_include_directories(FaultSim PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_BINARY_DIR}/generated
)

target_link_libraries(FaultSim
  PRIVATE
    FaultSimLib
    ${ALL_LIBRARIES}
)

set_target_properties(FaultSim PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

target_link_libraries(FaultSimLib
  PUBLIC
    argparse::argparse
    inipp::inipp
    ${FAULTSIM_PKG_DEPS}
  PRIVATE
    ${ALL_LIBRARIES}
)

target_compile_options(FaultSimLib PRIVATE
  ${FAULTSIM_WARNING_OPTIONS}
  ${FAULTSIM_PERFORMANCE_OPTIONS}
)
target_compile_options(FaultSim PRIVATE
  ${FAULTSIM_WARNING_OPTIONS}
  ${FAULTSIM_PERFORMANCE_OPTIONS}
)

message(STATUS "Python3 for Qiskit/embed: ${Python3_EXECUTABLE}")

enable_testing()

file(GLOB_RECURSE TEST_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_SOURCE_DIR}/tests/**/*.cpp
)

set(FAULTSIM_CIRCUIT_VIZ_ARTIFACT_DIR "${CMAKE_BINARY_DIR}/Testing/Results/Visualizations/Testing")
configure_file(
  "${CMAKE_SOURCE_DIR}/cmake/TestCircuitVizArtifactDir.hpp.in"
  "${CMAKE_BINARY_DIR}/generated/TestCircuitVizArtifactDir.hpp"
  @ONLY)

add_executable(FaultSimTests ${TEST_SOURCES})
set_target_properties(FaultSimTests PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

target_include_directories(FaultSimTests PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_BINARY_DIR}/generated
)
# FetchContent gtest must resolve before Homebrew's gtest/gtest.h. GCC/clang search all -I before any -isystem.
# NO_SYSTEM_FROM_IMPORTED would turn Eigen/pybind -isystem dirs into -I, putting /opt/homebrew/include ahead of
# GTest's -isystem bundled headers — same MakeAndRegisterTestInfo link failure as mixing Homebrew headers + FC libs.
target_include_directories(FaultSimTests BEFORE PRIVATE
  "${gtest_SOURCE_DIR}/include"
  "${gmock_SOURCE_DIR}/include"
)

target_link_libraries(FaultSimTests
  PRIVATE
    FaultSimLib
    GTest::gtest_main
    GTest::gmock
    ${ALL_LIBRARIES}
)

target_compile_options(FaultSimTests PRIVATE
  ${FAULTSIM_WARNING_OPTIONS}
  ${FAULTSIM_PERFORMANCE_OPTIONS}
)

target_compile_definitions(FaultSimTests PRIVATE
  FAULTSIM_EXECUTABLE_PATH="$<TARGET_FILE:FaultSim>"
)

# libstim exposes its headers with -I, so our TUs still get -Wunused-parameter etc. on Stim templates.
# Duplicate path as -isystem so diagnostics in Stim sources are treated as system headers.
if(DEFINED stim_SOURCE_DIR)
  foreach(_faultsim_stim_consumer IN ITEMS FaultSimLib FaultSim FaultSimTests)
    target_include_directories("${_faultsim_stim_consumer}" SYSTEM PRIVATE "${stim_SOURCE_DIR}/src")
  endforeach()
endif()

# Default `make` / `cmake --build` builds only FaultSim (and its dependencies). Build tests with `make tests`.
set_target_properties(FaultSimTests PROPERTIES EXCLUDE_FROM_ALL TRUE)

add_custom_target(tests
    DEPENDS FaultSimTests
    COMMENT "Building FaultSim tests"
)

add_dependencies(FaultSimTests FaultSimLib FaultSim)

set(FAULTSIM_TEST_ENVIRONMENT "PYTHONPATH=${FAULTSIM_PYTHON_PURELIB}")

add_test(
  NAME FaultSimTests
  COMMAND FaultSimTests --gtest_filter=-SimulatorPerformanceCombinedPlot.*)
set_tests_properties(FaultSimTests PROPERTIES
  ENVIRONMENT "${FAULTSIM_TEST_ENVIRONMENT}")

add_test(
  NAME FaultSimSimulatorPerformanceCombinedPlot
  COMMAND FaultSimTests --gtest_filter=SimulatorPerformanceCombinedPlot.*)
set_tests_properties(FaultSimSimulatorPerformanceCombinedPlot PROPERTIES
  DEPENDS FaultSimTests
  ENVIRONMENT "${FAULTSIM_TEST_ENVIRONMENT}")

find_package(Doxygen QUIET)
if(DOXYGEN_FOUND)
  find_program(DOT_EXECUTABLE dot)
  if(NOT DOT_EXECUTABLE)
    message(WARNING "Graphviz (dot) was not found. Doxygen diagrams may fail; install Graphviz for full documentation support.")
  endif()

  find_program(LATEX_EXECUTABLE pdflatex)
  if(NOT LATEX_EXECUTABLE)
    message(WARNING "LaTeX (pdflatex) not found. PDF documentation will not be generated. Install LaTeX for full documentation support.")
  endif()

  find_program(MAKEINDEX_EXECUTABLE makeindex)
  if(NOT MAKEINDEX_EXECUTABLE)
    message(WARNING "makeindex not found. LaTeX index generation will be limited. Install LaTeX for full documentation support.")
  endif()

  set(DOXYGEN_INPUT_DIRS
    "${CMAKE_SOURCE_DIR}/src"
    "${CMAKE_SOURCE_DIR}/README.md"
    "${CMAKE_SOURCE_DIR}/CONTRIBUTING.md"
  )

  set(DOXYGEN_OUTPUT_DIR "${CMAKE_SOURCE_DIR}/docs")
  set(DOXYGEN_MAINPAGE "${CMAKE_SOURCE_DIR}/README.md")
  set(DOXYFILE_IN  "${CMAKE_SOURCE_DIR}/Doxyfile.in")
  set(DOXYFILE_OUT "${CMAKE_BINARY_DIR}/Doxyfile")

  string(JOIN " " DOXYGEN_INPUT ${DOXYGEN_INPUT_DIRS})

  configure_file("${DOXYFILE_IN}" "${DOXYFILE_OUT}" @ONLY)

  add_custom_target(docs
    COMMENT "Generating FaultSim documentation with Doxygen"
    COMMAND ${DOXYGEN_EXECUTABLE} "${DOXYFILE_OUT}"
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
    VERBATIM
  )

  message(STATUS "Documentation (optional): `cmake --build <dir> --target docs` — Doxygen: ${DOXYGEN_EXECUTABLE}")
  if(DOT_EXECUTABLE)
    message(STATUS "  Graphviz (dot): ${DOT_EXECUTABLE}")
  else()
    message(STATUS "  Graphviz (dot): NOT FOUND")
  endif()
  if(LATEX_EXECUTABLE)
    message(STATUS "  LaTeX (pdflatex): ${LATEX_EXECUTABLE}")
  else()
    message(STATUS "  LaTeX (pdflatex): NOT FOUND")
  endif()
  if(MAKEINDEX_EXECUTABLE)
    message(STATUS "  makeindex: ${MAKEINDEX_EXECUTABLE}")
  else()
    message(STATUS "  makeindex: NOT FOUND")
  endif()
else()
  add_custom_target(docs
    COMMENT "Doxygen not available"
    COMMAND ${CMAKE_COMMAND} -E echo "Doxygen was not found. Install it and re-run CMake to enable the docs target."
    COMMAND ${CMAKE_COMMAND} -E false
    VERBATIM
  )
endif()

# Nuke build tree outputs, generated HTML/LaTeX under docs, and the FaultSim binary in repo root.
set(_faultsim_exe_path "${CMAKE_SOURCE_DIR}/FaultSim")
if(WIN32)
  set(_faultsim_exe_path "${CMAKE_SOURCE_DIR}/FaultSim.exe")
endif()
if(CMAKE_HOST_UNIX)
  add_custom_target(clear
    COMMAND bash -c "find \"${CMAKE_BINARY_DIR}\" -mindepth 1 -maxdepth 1 -exec rm -rf {} +"
    COMMAND ${CMAKE_COMMAND} -E rm -f "${_faultsim_exe_path}"
    COMMAND ${CMAKE_COMMAND} -E rm -rf "${CMAKE_SOURCE_DIR}/docs"
    COMMENT "Removing build directory contents, FaultSim, and docs"
    VERBATIM
  )
else()
  add_custom_target(clear
    COMMAND ${CMAKE_COMMAND} -E echo "Target clear is only fully implemented for Unix hosts; delete your build dir manually."
    COMMAND ${CMAKE_COMMAND} -E rm -f "${_faultsim_exe_path}"
    COMMAND ${CMAKE_COMMAND} -E rm -rf "${CMAKE_SOURCE_DIR}/docs"
    VERBATIM
  )
endif()
