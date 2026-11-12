////////////////////////////////////////////////////////////
/// @file FastPng.cpp
/// @brief Implements the C-compatible lossless Portable Network Graphics (PNG) writer shared with gnuplot.
///
/// Writes Cairo image pixels through libpng with a low-overhead lossless policy.
/// The C-compatible entry point is shared by native frame composition and the
/// private gnuplot renderer so both preserve the same rasterized pixels.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "FastPng.h"

#include <stdint.h>
#include <stdlib.h>

void faultsim_png_write(png_structp png, png_bytep data, png_size_t size) {
  void** output = (void**)png_get_io_ptr(png);
  if ((*(cairo_write_func_t*)output[0])(output[1], data, (unsigned int)size) != CAIRO_STATUS_SUCCESS) {
    png_error(png, "PNG output failed");
  }
}

cairo_status_t faultsim_write_png(cairo_surface_t* surface, cairo_write_func_t write_function, void* closure) {
  cairo_format_t format;
  png_structp png;
  png_infop info;
  unsigned char* row;
  void* output[2];
  int width, height, stride, x, y, channels;
  volatile int opaque = 1;
  if (cairo_surface_get_type(surface) != CAIRO_SURFACE_TYPE_IMAGE) {
    return cairo_surface_write_to_png_stream(surface, write_function, closure);
  }
  format = cairo_image_surface_get_format(surface);
  if (format != CAIRO_FORMAT_ARGB32 && format != CAIRO_FORMAT_RGB24) {
    return cairo_surface_write_to_png_stream(surface, write_function, closure);
  }
  cairo_surface_flush(surface);
  if (cairo_surface_status(surface) != CAIRO_STATUS_SUCCESS) {
    return cairo_surface_status(surface);
  }
  width = cairo_image_surface_get_width(surface);
  height = cairo_image_surface_get_height(surface);
  stride = cairo_image_surface_get_stride(surface);
  if (format == CAIRO_FORMAT_ARGB32) {
    for (y = 0; y < height && opaque; ++y) {
      const uint32_t* pixels = (const uint32_t*)(cairo_image_surface_get_data(surface) + (size_t)y * stride);
      for (x = 0; x < width; ++x) {
        if ((pixels[x] >> 24) != 255) {
          opaque = 0;
          break;
        }
      }
    }
  }
  channels = (opaque ? 3 : 4);
  row = (unsigned char*)malloc((size_t)width * 4);
  png = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
  info = (png ? png_create_info_struct(png) : NULL);
  if (!row || !png || !info) {
    free(row);
    if (png) {
      png_destroy_write_struct(&png, &info);
    }
    return CAIRO_STATUS_NO_MEMORY;
  }
  if (setjmp(png_jmpbuf(png))) {
    free(row);
    png_destroy_write_struct(&png, &info);
    return CAIRO_STATUS_WRITE_ERROR;
  }
  output[0] = &write_function;
  output[1] = closure;
  png_set_write_fn(png, output, faultsim_png_write, NULL);
  png_set_compression_level(png, 1);
  png_set_filter(png, PNG_FILTER_TYPE_BASE, PNG_FILTER_NONE);
  png_set_IHDR(
      png,
      info,
      width,
      height,
      8,
      opaque ? PNG_COLOR_TYPE_RGB : PNG_COLOR_TYPE_RGBA,
      PNG_INTERLACE_NONE,
      PNG_COMPRESSION_TYPE_DEFAULT,
      PNG_FILTER_TYPE_DEFAULT);
  png_write_info(png, info);
  for (y = 0; y < height; ++y) {
    const uint32_t* pixels = (const uint32_t*)(cairo_image_surface_get_data(surface) + (size_t)y * stride);
    for (x = 0; x < width; ++x) {
      const uint32_t pixel = pixels[x];
      const unsigned int alpha = ((format == CAIRO_FORMAT_RGB24) ? 255 : (pixel >> 24));
      if (alpha == 255) {
        row[channels * x] = (pixel >> 16) & 255;
        row[channels * x + 1] = (pixel >> 8) & 255;
        row[channels * x + 2] = pixel & 255;
      } else {
        row[channels * x] = (alpha ? (((pixel >> 16) & 255) * 255 + alpha / 2) / alpha : 0);
        row[channels * x + 1] = (alpha ? (((pixel >> 8) & 255) * 255 + alpha / 2) / alpha : 0);
        row[channels * x + 2] = (alpha ? ((pixel & 255) * 255 + alpha / 2) / alpha : 0);
      }
      if (!opaque) {
        row[channels * x + 3] = alpha;
      }
    }
    png_write_row(png, row);
  }
  png_write_end(png, info);
  free(row);
  png_destroy_write_struct(&png, &info);
  return CAIRO_STATUS_SUCCESS;
}
