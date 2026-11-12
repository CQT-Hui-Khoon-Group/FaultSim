# ////////////////////////////////////////////////////////////
# @file PatchGnuplot.cmake
# @brief Connects the pinned private renderer to the shared Portable Network Graphics (PNG) writer.
#
# Redirects the private source tree's Cairo PNG output to FastPng and copies the
# shared implementation into that tree. System GNUplot and Cairo installations
# are not modified; drawing commands retain the upstream rasterization path.
# Startup stays quiet when the locale's character set has no degree sign.
#
# Author: Mark Myers II with the aid of Codex
# Tabsize: 2 spaces
# ////////////////////////////////////////////////////////////

# The pinned C renderer compiles the same C-compatible implementation once, so cairo.trm includes FastPng.cpp.
file(READ "${SOURCE}/term/cairo.trm" source)
if(NOT source MATCHES "FastPng[.]cpp")
  string(REPLACE "#define CAIROTRM_DEFAULT_FONTNAME"
    "#include \"FastPng.cpp\"\n#define CAIROTRM_DEFAULT_FONTNAME" source "${source}")
  string(REPLACE "cairo_surface_write_to_png_stream(" "faultsim_write_png(" source "${source}")
  file(WRITE "${SOURCE}/term/cairo.trm" "${source}")
endif()
file(COPY "${CMAKE_CURRENT_LIST_DIR}/FastPng.h" "${CMAKE_CURRENT_LIST_DIR}/FastPng.cpp" DESTINATION "${SOURCE}/term")

# The Cairo terminals read 8-bit Unicode Transformation Format (UTF-8) text in any locale, so in a locale such as
# plain C the degree sign keeps its UTF-8 default instead of warning at every start.
file(READ "${SOURCE}/src/encoding.c" source)
string(REPLACE "int_warn(NO_CARET, \"iconv failed to convert degree sign\")" "(void)0" source "${source}")
file(WRITE "${SOURCE}/src/encoding.c" "${source}")
