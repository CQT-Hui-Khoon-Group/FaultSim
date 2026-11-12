# ////////////////////////////////////////////////////////////
# @file Gnuplot.cmake
# @brief Builds the private Cairo renderer with shared lossless Portable Network Graphics (PNG) serialization.
#
# Fetches the pinned GNUplot source and builds its noninteractive Cairo terminals
# with the project's PNG writer. The executable stays in the build tree and is
# passed to FaultSim without replacing the user's system renderer.
#
# Author: Mark Myers II with the aid of Codex
# Tabsize: 2 spaces
# ////////////////////////////////////////////////////////////

include(ExternalProject)
pkg_check_modules(FAULTSIM_PNG REQUIRED libpng)
pkg_check_modules(FAULTSIM_PANGO REQUIRED pangocairo)
find_program(FAULTSIM_MAKE NAMES gmake make REQUIRED)
string(JOIN " " png_flags ${FAULTSIM_PNG_CFLAGS} ${FAULTSIM_PANGO_CFLAGS})
string(JOIN " " png_libraries ${FAULTSIM_PNG_LDFLAGS} ${FAULTSIM_PANGO_LDFLAGS})
set(FAULTSIM_GNUPLOT "${CMAKE_BINARY_DIR}/renderer/src/gnuplot")
ExternalProject_Add(FaultSimGnuplot
  URL https://downloads.sourceforge.net/project/gnuplot/gnuplot/6.0.3/gnuplot-6.0.3.tar.gz
  URL_HASH SHA256=ec52e3af8c4083d4538152b3f13db47f6d29929a3f6ecec5365c834e77f251ab
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SOURCE_DIR "${CMAKE_BINARY_DIR}/renderer-source"
  BINARY_DIR "${CMAKE_BINARY_DIR}/renderer"
  PATCH_COMMAND "${CMAKE_COMMAND}" -DSOURCE=<SOURCE_DIR> -P "${CMAKE_CURRENT_LIST_DIR}/PatchGnuplot.cmake"
  CONFIGURE_COMMAND <SOURCE_DIR>/configure --without-x --without-qt --disable-wxwidgets
    --without-lua --without-readline --without-libcerf --without-latex
    "CPPFLAGS=${png_flags}" "LIBS=${png_libraries}"
  BUILD_COMMAND "${FAULTSIM_MAKE}" -C src
  INSTALL_COMMAND ""
  BUILD_BYPRODUCTS "${FAULTSIM_GNUPLOT}"
  LOG_CONFIGURE TRUE LOG_BUILD TRUE)
ExternalProject_Add_StepDependencies(FaultSimGnuplot patch
  "${CMAKE_CURRENT_LIST_DIR}/FastPng.h" "${CMAKE_CURRENT_LIST_DIR}/FastPng.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/PatchGnuplot.cmake")
add_dependencies(FaultSimLib FaultSimGnuplot)
set_property(SOURCE "${CMAKE_SOURCE_DIR}/src/Simulation/Utility/Process.cpp"
  APPEND PROPERTY COMPILE_DEFINITIONS FAULTSIM_GNUPLOT="${FAULTSIM_GNUPLOT}")
