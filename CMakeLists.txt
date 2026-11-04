cmake_minimum_required(VERSION 4.1)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "FaultSim requires a separate build directory; use cmake -S . -B build.")
endif()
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
set(FAULTSIM_WARNING_OPTIONS)
if(MSVC)
  set(FAULTSIM_WARNING_OPTIONS /W4)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  set(FAULTSIM_WARNING_OPTIONS -Wall -Wextra -Wno-attributes)
  # stim/pymatching headers are included in many TUs; without these, the same third-party
  # warnings repeat once per .cpp (not "recompiling" deps—each TU parses those headers).
  # Stim defines custom copy assignment on PauliStringRef/simd_bits_range_ref without an
  # explicit copy ctor, so -Wall/-Wextra trigger -Wdeprecated-copy on template code.
  list(APPEND FAULTSIM_WARNING_OPTIONS -Wno-ignored-qualifiers -Wno-psabi -Wno-deprecated-copy)
endif()
set(FAULTSIM_PERFORMANCE_OPTIONS)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  set(FAULTSIM_PERFORMANCE_OPTIONS "$<$<CONFIG:Release>:-O3>" "$<$<CONFIG:Release>:-ffast-math>")
endif()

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
# On Apple, resolve GLPK through a narrow prefix (opt/glpk/include or CMAKE_PREFIX_PATH).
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

# Consume native libraries only: disable optional Python bindings in dependencies.
set(CMAKE_DISABLE_FIND_PACKAGE_Python TRUE)
set(CMAKE_DISABLE_FIND_PACKAGE_Python3 TRUE)
set(CMAKE_DISABLE_FIND_PACKAGE_pybind11 TRUE)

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
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build configuration" FORCE)
endif()
FetchContent_GetProperties(scip_fc)
if(NOT scip_fc_POPULATED)
  FetchContent_Populate(scip_fc)
  # SCIP configures missing SoPlex in a separate CMake process. Forward the
  # selected compilers so that its C++ runtime matches FaultSim's runtime.
  foreach(_compiler IN ITEMS CC CXX)
    set(_saved_${_compiler}_defined FALSE)
    if(DEFINED ENV{${_compiler}})
      set(_saved_${_compiler}_defined TRUE)
      set(_saved_${_compiler} "$ENV{${_compiler}}")
    endif()
  endforeach()
  set(ENV{CC} "${CMAKE_C_COMPILER}")
  set(ENV{CXX} "${CMAKE_CXX_COMPILER}")
  add_subdirectory("${scip_fc_SOURCE_DIR}" "${scip_fc_BINARY_DIR}" EXCLUDE_FROM_ALL)
  foreach(_compiler IN ITEMS CC CXX)
    if(_saved_${_compiler}_defined)
      set(ENV{${_compiler}} "${_saved_${_compiler}}")
    else()
      unset(ENV{${_compiler}})
    endif()
  endforeach()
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
# Work around an older Stim version missing an explicit <cstdint> include.
# Pymatching is pulling in an old version of Stim that doesn't include this fix in a newer version of Stim: https://github.com/quantumlib/Stim/pull/1064
# This section backports the include cstdint fix to the old version of Stim that is pulled in so that it can be compiled on Fedora GCC 16.
if(DEFINED stim_SOURCE_DIR)
  set(STIM_DEM_HEADER
      "${stim_SOURCE_DIR}/src/stim/dem/dem_instruction.h")

  if(EXISTS "${STIM_DEM_HEADER}")
    file(READ "${STIM_DEM_HEADER}" STIM_HEADER_CONTENT)

    if(NOT STIM_HEADER_CONTENT MATCHES "#include <cstdint>")
      string(REPLACE
        "#include <memory>"
        "#include <memory>\n#include <cstdint>"
        STIM_HEADER_CONTENT
        "${STIM_HEADER_CONTENT}"
      )

      file(WRITE "${STIM_DEM_HEADER}" "${STIM_HEADER_CONTENT}")
      message(STATUS "Applied Stim GCC 16 compatibility fix: added <cstdint>")
    endif()
  else()
    message(WARNING "Stim header not found: ${STIM_DEM_HEADER}")
  endif()
endif()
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
  libpymatching
  libstim
  scsdir
)

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS
  ${CMAKE_SOURCE_DIR}/src/*.cpp
)
list(REMOVE_ITEM SOURCES "${CMAKE_SOURCE_DIR}/src/Main.cpp")
add_library(FaultSimLib STATIC ${SOURCES})
include(cmake/Gnuplot.cmake)

# Circuit visualization uses Cairo/Poppler for native vector-PDF composition.
pkg_check_modules(FAULTSIM_NATIVE_PDF REQUIRED IMPORTED_TARGET poppler-glib cairo-pdf)
target_link_libraries(FaultSimLib PUBLIC PkgConfig::FAULTSIM_NATIVE_PDF)
find_package(PNG REQUIRED)
target_sources(FaultSimLib PRIVATE ${CMAKE_SOURCE_DIR}/cmake/FastPng.cpp)
target_link_libraries(FaultSimLib PRIVATE PNG::PNG)
target_include_directories(FaultSimLib PRIVATE ${CMAKE_SOURCE_DIR}/cmake)

# Preserve finite-value checks in plotting, decoding, collation, fitting, and bounded sampling.
# Structural noise-support certification also requires reliable exact-zero comparisons.
# Localization coverage uses infinity sentinels and log-domain zero probabilities.
# Fitting also requires small projected losses to survive arithmetic reassociation.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  set_source_files_properties(
    "${CMAKE_SOURCE_DIR}/src/Simulation/Utility/Numeric.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Simulator/FrameFactoredStateVector.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Noise/Channel/ChannelCalculations.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Noise/Channel/ChannelBase.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Noise/Channel/Unitary.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Noise/Localization/LocalizationBase.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Visualization/Visualization.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Visualization/VisualizationHelpers.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Visualization/CircuitVisualization.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Decoding/MWPM.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Experiment/Experiment.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Experiment/ExperimentHelpers.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Collation/Collation.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Numerics/Statistics.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Numerics/FidelityFitting.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Encoding/ErrorCorrectionCodeBase.cpp"
    "${CMAKE_SOURCE_DIR}/src/Simulation/Encoding/FourTwoTwoCode.cpp"
    PROPERTIES COMPILE_OPTIONS "-fno-fast-math"
  )
endif()

target_include_directories(FaultSimLib PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_BINARY_DIR}/generated
)

add_executable(FaultSim src/Main.cpp)

if(WIN32)
  # Renderer command strings use POSIX shell quoting/redirection on every host.
  # MSYS2 supplies sh; the process implementation uses native Windows pipes.
  find_program(FAULTSIM_SHELL sh REQUIRED)
  target_compile_definitions(FaultSimLib PRIVATE FAULTSIM_SHELL="${FAULTSIM_SHELL}")
endif()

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
# NO_SYSTEM_FROM_IMPORTED would turn Eigen -isystem dirs into -I, putting /opt/homebrew/include ahead of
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
# Keep NaN/infinity assertions and independent references reliable without changing production flags.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  target_compile_options(FaultSimTests PRIVATE -fno-fast-math)
endif()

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

# Classify existing suites from their source ownership without duplicating the
# executable or registering an additional all-tests entry that runs them twice.
set(FAULTSIM_INTEGRATION_FILTER)
set(FAULTSIM_PERFORMANCE_FILTER)
foreach(_test_source IN LISTS TEST_SOURCES)
  if(_test_source MATCHES "/tests/(integration|performance)/")
    set(_test_category "${CMAKE_MATCH_1}")
    # New suite declarations in an existing file must refresh its CTest filter.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_test_source}")
    file(READ "${_test_source}" _test_contents)
    string(REGEX MATCHALL "TEST(_F|_P)?\\([ \t\r\n]*[A-Za-z_][A-Za-z_0-9]*[ \t\r\n]*," _suite_declarations "${_test_contents}")
    foreach(_declaration IN LISTS _suite_declarations)
      string(REGEX REPLACE "TEST(_F|_P)?\\([ \t\r\n]*([A-Za-z_][A-Za-z_0-9]*)[ \t\r\n]*," "\\2" _suite "${_declaration}")
      string(TOUPPER "${_test_category}" _category_upper)
      list(APPEND FAULTSIM_${_category_upper}_FILTER "${_suite}.*" "*/${_suite}.*" "${_suite}/*")
    endforeach()
  endif()
endforeach()
foreach(_category IN ITEMS INTEGRATION PERFORMANCE)
  list(REMOVE_DUPLICATES FAULTSIM_${_category}_FILTER)
  list(JOIN FAULTSIM_${_category}_FILTER ":" FAULTSIM_${_category}_FILTER)
endforeach()
add_test(NAME FaultSimTests COMMAND FaultSimTests
  "--gtest_filter=-${FAULTSIM_INTEGRATION_FILTER}:${FAULTSIM_PERFORMANCE_FILTER}")
set_tests_properties(FaultSimTests PROPERTIES LABELS unit RESOURCE_LOCK FaultSimSharedFixtures)
add_test(NAME FaultSimIntegrationTests COMMAND FaultSimTests
  "--gtest_filter=${FAULTSIM_INTEGRATION_FILTER}")
set_tests_properties(FaultSimIntegrationTests PROPERTIES LABELS integration RESOURCE_LOCK FaultSimSharedFixtures)
add_test(NAME FaultSimPerformanceTests COMMAND FaultSimTests
  "--gtest_filter=${FAULTSIM_PERFORMANCE_FILTER}-SimulatorPerformanceCombinedPlot.*")
set_tests_properties(FaultSimPerformanceTests PROPERTIES LABELS performance RESOURCE_LOCK FaultSimSharedFixtures)
add_test(NAME FaultSimSimulatorPerformanceCombinedPlot
  COMMAND FaultSimTests --gtest_filter=SimulatorPerformanceCombinedPlot.*)
set_tests_properties(FaultSimSimulatorPerformanceCombinedPlot PROPERTIES
  LABELS performance RESOURCE_LOCK FaultSimSharedFixtures DEPENDS FaultSimPerformanceTests)

find_package(Doxygen REQUIRED)
find_program(DOT_EXECUTABLE dot REQUIRED)
find_program(LATEX_EXECUTABLE pdflatex REQUIRED)
find_program(XELATEX_EXECUTABLE xelatex REQUIRED)
find_program(MAKEINDEX_EXECUTABLE makeindex REQUIRED)
find_program(FFMPEG_EXECUTABLE ffmpeg REQUIRED)

set(DOXYGEN_INPUT_DIRS
  "${CMAKE_SOURCE_DIR}/src"
  "${CMAKE_SOURCE_DIR}/README.md"
  "${CMAKE_SOURCE_DIR}/CONTRIBUTING.md"
)
set(DOXYGEN_OUTPUT_DIR "${CMAKE_SOURCE_DIR}/docs")
set(DOXYGEN_MAINPAGE "${CMAKE_SOURCE_DIR}/README.md")
set(DOXYFILE_IN "${CMAKE_SOURCE_DIR}/Doxyfile.in")
set(DOXYFILE_OUT "${CMAKE_BINARY_DIR}/Doxyfile")
string(JOIN " " DOXYGEN_INPUT ${DOXYGEN_INPUT_DIRS})
configure_file("${DOXYFILE_IN}" "${DOXYFILE_OUT}" @ONLY)

add_custom_target(docs
  COMMENT "Generating FaultSim documentation with Doxygen"
  COMMAND ${DOXYGEN_EXECUTABLE} "${DOXYFILE_OUT}"
  WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
  VERBATIM
)
message(STATUS "Documentation: `cmake --build <dir> --target docs` — Doxygen: ${DOXYGEN_EXECUTABLE}")

# Clean only generator-owned build products; preserve caches, run data and source directories.
add_custom_target(clear
  COMMAND ${CMAKE_COMMAND} --build "${CMAKE_BINARY_DIR}" --target clean --config "$<CONFIG>"
  COMMENT "Cleaning generated build products; preserving configuration and user data"
  VERBATIM
)
