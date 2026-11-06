cmake_minimum_required(VERSION 3.28...4.3)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "FaultSim requires a separate build directory; use cmake -S . -B build -G Ninja.")
endif()

# Silence developer/deprecation warnings from CMake and third-party subprojects.
set(CMAKE_SUPPRESS_DEVELOPER_WARNINGS ON CACHE BOOL "" FORCE)
set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL "" FORCE)

# Apple's compiler is not supported (see the parallel-algorithm checks below). On macOS, use the newest
# Homebrew GCC unless a compiler was chosen with CC/CXX or -DCMAKE_C_COMPILER/-DCMAKE_CXX_COMPILER.
if(CMAKE_HOST_APPLE AND NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
  find_program(FAULTSIM_HOMEBREW_GXX NAMES g++-17 g++-16 g++-15 g++-14 g++-13 g++-12
    HINTS /opt/homebrew/bin /usr/local/bin)
  if(NOT FAULTSIM_HOMEBREW_GXX)
    message(FATAL_ERROR "FaultSim needs Homebrew GCC on macOS. Run scripts/install-deps.sh (or brew install gcc tbb).")
  endif()
  set(CMAKE_CXX_COMPILER "${FAULTSIM_HOMEBREW_GXX}")
  if(NOT DEFINED CMAKE_C_COMPILER AND NOT DEFINED ENV{CC})
    string(REGEX REPLACE "g\\+\\+-([0-9]+)$" "gcc-\\1" CMAKE_C_COMPILER "${FAULTSIM_HOMEBREW_GXX}")
  endif()
endif()

project(FaultSim LANGUAGES CXX C)
set(PROJECT_VERSION "1.0")

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build configuration" FORCE)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# FaultSim uses no C++ modules. Scanning for them makes Ninja pass -fmodules-ts to GCC, which breaks ALGLIB.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# Ninja runs at most as many compiles as installed RAM allows. A FaultSim source needs up to
# about 1.8 GB with GCC (1.4 GB with Clang); dependency sources need about 400 MB.
cmake_host_system_information(RESULT FAULTSIM_MEMORY_MIB QUERY TOTAL_PHYSICAL_MEMORY)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set(FAULTSIM_SOURCE_MIB 1800)
else()
  set(FAULTSIM_SOURCE_MIB 1400)
endif()
math(EXPR FAULTSIM_SOURCE_JOBS "${FAULTSIM_MEMORY_MIB} * 7 / 10 / ${FAULTSIM_SOURCE_MIB}")
math(EXPR FAULTSIM_DEPENDENCY_JOBS "${FAULTSIM_MEMORY_MIB} * 3 / 10 / 400")
if(FAULTSIM_SOURCE_JOBS LESS 1)
  set(FAULTSIM_SOURCE_JOBS 1)
endif()
if(FAULTSIM_DEPENDENCY_JOBS LESS 1)
  set(FAULTSIM_DEPENDENCY_JOBS 1)
endif()
set_property(GLOBAL APPEND PROPERTY JOB_POOLS
  faultsim_sources=${FAULTSIM_SOURCE_JOBS}
  faultsim_dependencies=${FAULTSIM_DEPENDENCY_JOBS}
  faultsim_links=2)
set(CMAKE_JOB_POOL_COMPILE faultsim_dependencies)
set(CMAKE_JOB_POOL_LINK faultsim_links)
if(CMAKE_GENERATOR MATCHES "Ninja")
  message(STATUS "Parallel compiles sized for ${FAULTSIM_MEMORY_MIB} MiB RAM: "
    "${FAULTSIM_SOURCE_JOBS} FaultSim, ${FAULTSIM_DEPENDENCY_JOBS} dependency")
else()
  message(STATUS "Build with -G Ninja to size parallel compiles to RAM; with ${CMAKE_GENERATOR}, "
    "pass a job count (cmake --build build -j ${FAULTSIM_SOURCE_JOBS}), never a bare -j.")
endif()

# Trials, collation and rendering run std::execution::par loops of a few hundred elements. libc++ (Apple's
# compiler, or Clang with -stdlib=libc++) splits these loops into 256-element chunks, so small loops run on one
# thread and a 1000-element loop on three. libstdc++ runs them on TBB across all cores.
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("#include <version>
#ifdef _LIBCPP_VERSION
#error libc++
#endif
int main() { return 0; }" FAULTSIM_LIBSTDCXX)
if(NOT FAULTSIM_LIBSTDCXX)
  message(FATAL_ERROR "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} uses libc++, whose parallel algorithms "
    "run loops of fewer than 512 elements on one thread. Use GCC (Homebrew GCC on macOS) or Clang with libstdc++.")
endif()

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

set(PKG_CONFIG_USE_CMAKE_PREFIX_PATH ON)

find_package(Eigen3 CONFIG REQUIRED)
find_package(TBB CONFIG REQUIRED)
find_package(PkgConfig REQUIRED)

# A 256-element std::execution::par loop must run on several threads; libstdc++ runs it serially without TBB.
# The thread running element 0 waits up to 5 seconds for a second thread to run an element, so workers that start
# or are scheduled late on a loaded machine still take part; a serial library waits the full 5 seconds and fails.
set(_faultsim_parallel_check_definitions)
if(APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set(_faultsim_parallel_check_definitions COMPILE_DEFINITIONS -D_Static_assert=static_assert)
endif()
try_run(FAULTSIM_PARALLEL_RUN FAULTSIM_PARALLEL_COMPILE
  SOURCE_FROM_CONTENT parallel_check.cpp [=[
#include <algorithm>
#include <atomic>
#include <chrono>
#include <execution>
#include <iostream>
#include <numeric>
#include <set>
#include <syncstream>
#include <thread>
#include <vector>
int main() {
  if (std::thread::hardware_concurrency() < 2) {
    std::osyncstream(std::cout) << "single core";
    return 0;
  }
  std::vector<std::size_t> indices(256);
  std::iota(indices.begin(), indices.end(), std::size_t{0});
  std::vector<std::thread::id> owners(indices.size());
  std::atomic<std::thread::id> firstOwner{};
  std::atomic<bool> secondOwnerSeen{false};
  std::for_each(std::execution::par, indices.begin(), indices.end(), [&](std::size_t index) {
    const std::thread::id owner = std::this_thread::get_id();
    std::thread::id expected{};
    if (!firstOwner.compare_exchange_strong(expected, owner, std::memory_order_relaxed) && expected != owner) {
      secondOwnerSeen.store(true, std::memory_order_relaxed);
    }
    const auto wait = (index == 0) ? std::chrono::microseconds(5000000) : std::chrono::microseconds(50);
    const auto until = std::chrono::steady_clock::now() + wait;
    while (std::chrono::steady_clock::now() < until &&
           !(index == 0 && secondOwnerSeen.load(std::memory_order_relaxed))) {
    }
    owners[index] = owner;
  });
  const std::size_t threads = std::set<std::thread::id>(owners.begin(), owners.end()).size();
  std::osyncstream(std::cout) << threads << " threads for 256 elements";
  return threads > 1 ? 0 : 1;
}
]=]
  CXX_STANDARD 23
  CXX_STANDARD_REQUIRED ON
  ${_faultsim_parallel_check_definitions}
  LINK_LIBRARIES TBB::tbb
  COMPILE_OUTPUT_VARIABLE FAULTSIM_PARALLEL_COMPILE_OUTPUT
  RUN_OUTPUT_VARIABLE FAULTSIM_PARALLEL_RUN_OUTPUT)
if(NOT FAULTSIM_PARALLEL_COMPILE)
  message(FATAL_ERROR "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} cannot compile std::execution::par "
    "with TBB and std::osyncstream. Use a supported compiler (see Installation in README.md).\n"
    "${FAULTSIM_PARALLEL_COMPILE_OUTPUT}")
endif()
if(NOT FAULTSIM_PARALLEL_RUN EQUAL 0)
  message(FATAL_ERROR "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} runs std::execution::par on one thread "
    "(${FAULTSIM_PARALLEL_RUN_OUTPUT}). Use a supported compiler (see Installation in README.md).")
endif()
message(STATUS "Parallel algorithms: ${FAULTSIM_PARALLEL_RUN_OUTPUT}")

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

# The release archive holds only the library (the git repository is about 190 MB).
FetchContent_Declare(
  nlohmann_json_fc
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
)
FetchContent_MakeAvailable(nlohmann_json_fc)

# The ALGLIB mirror has no CMakeLists.txt, so this only downloads the sources.
set(ALGLIB_GIT_TAG "v4.01.0" CACHE STRING "georgehodgkins/ALGLIB git tag")
FetchContent_Declare(
  alglib_fc
  GIT_REPOSITORY https://github.com/georgehodgkins/ALGLIB.git
  GIT_TAG ${ALGLIB_GIT_TAG}
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(alglib_fc)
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
  EXCLUDE_FROM_ALL
)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(USE_LAPACK OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(scs_fc)

# SCIP would otherwise use any SoPlex installed on the system, whose optional features vary by
# machine (Fedora's links PaPILO, which SCIP rejects). Build one pinned SoPlex at configure time.
# Without Boost and GMP, SoPlex raises FaultSim's 1e-11 LP tolerances to 1e-10.
FetchContent_Declare(
  soplex_fc
  URL https://github.com/scipopt/soplex/archive/refs/tags/release-701.tar.gz
  URL_HASH SHA256=80cce994dcbe45fd52b60e31a3aeb5d2c60a7ddbaae495e0ce6bf58481675696
  SOURCE_SUBDIR configure-time-build
)
FetchContent_MakeAvailable(soplex_fc)
if(NOT EXISTS "${soplex_fc_BINARY_DIR}/soplex-config.cmake")
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -S "${soplex_fc_SOURCE_DIR}" -B "${soplex_fc_BINARY_DIR}" -G "${CMAKE_GENERATOR}"
      -DCMAKE_BUILD_TYPE=Release "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}" "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
      -DBOOST=ON -DGMP=ON -DMPFR=ON -DZLIB=OFF -DPAPILO=OFF -DQUADMATH=OFF
    COMMAND_ERROR_IS_FATAL ANY)
endif()
execute_process(
  COMMAND "${CMAKE_COMMAND}" --build "${soplex_fc_BINARY_DIR}" --target libsoplex --parallel ${FAULTSIM_DEPENDENCY_JOBS}
  COMMAND_ERROR_IS_FATAL ANY)
set(SOPLEX_DIR "${soplex_fc_BINARY_DIR}" CACHE PATH "Pinned SoPlex build for SCIP" FORCE)

set(SCIP_GIT_TAG "v920" CACHE STRING "scipopt/scip git tag" FORCE)
FetchContent_Declare(
  scip_fc
  GIT_REPOSITORY https://github.com/scipopt/scip.git
  GIT_TAG ${SCIP_GIT_TAG}
  GIT_SHALLOW TRUE
  EXCLUDE_FROM_ALL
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
FetchContent_MakeAvailable(scip_fc)
set(FAULTSIM_SCIP_TARGET "")
if(TARGET libscip)
  set(FAULTSIM_SCIP_TARGET libscip)
elseif(TARGET scip)
  set(FAULTSIM_SCIP_TARGET scip)
else()
  message(FATAL_ERROR "SCIP target not found after FetchContent build.")
endif()

# Stim and GoogleTest are declared before PyMatching so these releases replace PyMatching's older pins
# (Stim from April 2025 does not compile with GCC 16; GoogleTest 1.12.1).
FetchContent_Declare(
  stim
  GIT_REPOSITORY https://github.com/quantumlib/Stim.git
  GIT_TAG v1.16.0
  GIT_SHALLOW TRUE
)
set(GOOGLETEST_VERSION "v1.14.0")
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG ${GOOGLETEST_VERSION}
  GIT_SHALLOW TRUE
)

set(PYMATCHING_VERSION "v2.3.1")
FetchContent_Declare(
  pymatching
  GIT_REPOSITORY https://github.com/oscarhiggott/PyMatching.git
  GIT_TAG ${PYMATCHING_VERSION}
  GIT_SHALLOW TRUE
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

# Default `cmake --build` builds only FaultSim (and its dependencies). Build tests with `--target tests`.
set_target_properties(FaultSimTests PROPERTIES EXCLUDE_FROM_ALL TRUE)
set_target_properties(FaultSimLib FaultSim FaultSimTests PROPERTIES JOB_POOL_COMPILE faultsim_sources)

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

# Circuit diagrams and topology videos call these at run time; neither is needed to build.
find_program(FAULTSIM_PDFLATEX pdflatex)
find_program(FAULTSIM_FFMPEG ffmpeg)
if(NOT FAULTSIM_PDFLATEX)
  message(STATUS "pdflatex not found: circuit diagrams need LaTeX with quantikz (scripts/install-deps.sh installs it).")
endif()
if(NOT FAULTSIM_FFMPEG)
  message(STATUS "ffmpeg not found: topology videos need ffmpeg with libx264 (scripts/install-deps.sh installs it).")
endif()

find_package(Doxygen)
if(DOXYGEN_FOUND)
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
else()
  message(STATUS "Doxygen not found: the docs target needs Doxygen and Graphviz (scripts/install-deps.sh --docs).")
endif()

# Clean only generator-owned build products; preserve caches, run data and source directories.
add_custom_target(clear
  COMMAND ${CMAKE_COMMAND} --build "${CMAKE_BINARY_DIR}" --target clean --config "$<CONFIG>"
  COMMENT "Cleaning generated build products; preserving configuration and user data"
  VERBATIM
)
