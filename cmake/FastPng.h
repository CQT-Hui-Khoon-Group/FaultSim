////////////////////////////////////////////////////////////
/// @file FastPng.h
/// @brief Shared lossless Portable Network Graphics (PNG) writer for native composition and the private renderer.
///
/// Writes Cairo image pixels through libpng with a low-overhead lossless policy.
/// The C-compatible entry point is shared by native frame composition and the
/// private gnuplot renderer so both preserve the same rasterized pixels.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef FAST_PNG_H
#define FAST_PNG_H

#include <cairo.h>
#include <png.h>

#ifdef __cplusplus
extern "C" {
#endif

////////////////////////////////////////////////////////////
/// @brief Serializes native Cairo pixels without changing rasterization or alpha values.
///
/// Unsupported formats use Cairo's writer. Temporary storage is released on error.
///
/// @param surface Source Cairo image surface.
/// @param write_function Callback receiving encoded PNG bytes.
/// @param closure Opaque user data passed to the callback.
/// @return Cairo success or the corresponding image/write/allocation error status.
////////////////////////////////////////////////////////////
cairo_status_t faultsim_write_png(cairo_surface_t* surface, cairo_write_func_t write_function, void* closure);

////////////////////////////////////////////////////////////
/// @brief Forwards libpng bytes to the Cairo writer and reports callback failures to libpng.
///
/// @param png PNG writer carrying the Cairo output callback.
/// @param data Encoded bytes to forward.
/// @param size Number of bytes to forward.
////////////////////////////////////////////////////////////
void faultsim_png_write(png_structp png, png_bytep data, png_size_t size);

#ifdef __cplusplus
}
#endif

#endif  // FAST_PNG_H
