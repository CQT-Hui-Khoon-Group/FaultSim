////////////////////////////////////////////////////////////
/// @file test_process.cpp
/// @brief Process and renderer integration checks for child status, shell semantics, and streaming.
///
/// Exercises shell quoting, redirection, return codes and concurrent renderer
/// launches. Streaming cases check byte delivery and cleanup when either the
/// producer or child process fails.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <FastPng.h>
#include <Simulation/Utility/Process.hpp>

#include <atomic>
#include <cairo.h>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <png.h>
#include <string>
#include <sys/wait.h>
#include <test_paths.hpp>
#include <thread>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Quotes test output paths for /bin/sh, including spaces and apostrophes.
///
/// @param path Path to quote as a shell argument.
/// @return Safely shell-quoted path.
////////////////////////////////////////////////////////////
static std::string QuotePath(const std::filesystem::path& path) {
  std::string result = "'";
  for (const char c : path.string()) {
    result += ((c == '\'') ? "'\\''" : std::string(1, c));
  }
  return result + "'";
}

////////////////////////////////////////////////////////////
/// @brief Preserves renderer exit status, including command-not-found errors.
////////////////////////////////////////////////////////////
TEST(ProcessTest, ReturnsChildExitStatus) {
  EXPECT_EQ(RunShellCommand("exit 0"), 0);
  const int status = RunShellCommand("exit 7");
  EXPECT_EQ(status, 7 << 8);
  const int missing = RunShellCommand("faultsim_missing_renderer_47291 2>/dev/null");
  EXPECT_EQ(missing, 127 << 8);
}

////////////////////////////////////////////////////////////
/// @brief Preserves binary chunks and signals end of input to the child.
////////////////////////////////////////////////////////////
TEST(ProcessTest, StreamsBinaryChunksAndClosesInput) {
  const auto file = std::filesystem::absolute(GetTestResultsPath() / "Process binary input.bin");
  std::filesystem::create_directories(file.parent_path());
  const std::string chunk("abc\0xyz", 7);
  std::string largeChunk(1024 * 1024, '\0');
  for (std::size_t i = 0; i < largeChunk.size(); ++i) {
    largeChunk[i] = static_cast<char>(i % 251);
  }
  ASSERT_EQ(
      RunShellCommand(
          "exec cat > " + QuotePath(file),
          [&](const auto& write) {
            write(chunk);
            write(std::string{});
            write(largeChunk);
            write(chunk);
          }),
      0);
  std::ifstream input(file, std::ios::binary);
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(input), {}), chunk + largeChunk + chunk);
}

////////////////////////////////////////////////////////////
/// @brief Handles closed child input and producer exceptions without killing the parent.
////////////////////////////////////////////////////////////
TEST(ProcessTest, ClosedInputAndProducerFailuresDoNotSignalParent) {
  EXPECT_THROW(
      RunShellCommand(
          "exec true",
          [&](const auto& write) {
            const std::string chunk(1024 * 1024, 'x');
            for (int i = 0; i < 32; ++i) {
              write(chunk);
            }
          }),
      std::system_error);
  EXPECT_THROW(
      RunShellCommand("exec cat >/dev/null", [&](const auto&) { throw std::runtime_error("test producer failure"); }),
      std::runtime_error);
  EXPECT_EQ(RunShellCommand("exit 0"), 0);
}

////////////////////////////////////////////////////////////
/// @brief Keeps concurrent child input streams independent.
////////////////////////////////////////////////////////////
TEST(ProcessTest, ConcurrentInputChildrenReceiveIndependentStreams) {
  auto first = std::async(std::launch::async, [] {
    return RunShellCommand(
        "exec sh -c 'test $(wc -c) -eq 400000'", [](const auto& write) { write(std::string(400000, 'a')); });
  });
  auto second = std::async(std::launch::async, [] {
    return RunShellCommand(
        "exec sh -c 'test $(wc -c) -eq 300000'", [](const auto& write) { write(std::string(300000, 'b')); });
  });
  EXPECT_EQ(first.get(), 0);
  EXPECT_EQ(second.get(), 0);
}

////////////////////////////////////////////////////////////
/// @brief Appends PNG bytes from Cairo's writer or the shared writer to a string.
///
/// @param closure Destination string.
/// @param data Encoded bytes.
/// @param length Number of encoded bytes.
/// @return Cairo success.
////////////////////////////////////////////////////////////
static cairo_status_t AppendPngBytes(void* closure, const unsigned char* data, unsigned int length) {
  static_cast<std::string*>(closure)->append(reinterpret_cast<const char*>(data), length);
  return CAIRO_STATUS_SUCCESS;
}

////////////////////////////////////////////////////////////
/// @brief Decodes PNG bytes to straight 8-bit RGBA pixels.
///
/// @param bytes Encoded PNG.
/// @return Pixels in row order, or an empty vector when the PNG cannot be read.
////////////////////////////////////////////////////////////
static std::vector<unsigned char> DecodeRgba(const std::string& bytes) {
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  std::vector<unsigned char> pixels;
  if (png_image_begin_read_from_memory(&image, bytes.data(), bytes.size()) == 0) {
    return pixels;
  }
  image.format = PNG_FORMAT_RGBA;
  pixels.resize(PNG_IMAGE_SIZE(image));
  if (png_image_finish_read(&image, nullptr, pixels.data(), 0, nullptr) == 0) {
    pixels.clear();
  }
  return pixels;
}

////////////////////////////////////////////////////////////
/// @brief Returns the zlib compression-level bits of a PNG's first image data chunk.
///
/// The shared writer compresses at level 1 (bits 0); Cairo's writer uses zlib's default level (bits 2).
///
/// @param bytes Encoded PNG.
/// @return The two FLEVEL bits of the zlib header, or -1 when the PNG has no image data chunk.
////////////////////////////////////////////////////////////
static int PngCompressionLevelBits(const std::string& bytes) {
  for (std::size_t offset = 8; offset + 10 <= bytes.size();) {
    std::size_t length = 0;
    for (std::size_t index = offset; index < offset + 4; ++index) {
      length = (length << 8) | static_cast<unsigned char>(bytes[index]);
    }
    if (bytes.compare(offset + 4, 4, "IDAT") == 0) {
      return static_cast<unsigned char>(bytes[offset + 9]) >> 6;
    }
    offset += 12 + length;
  }
  return -1;
}

////////////////////////////////////////////////////////////
/// @brief Checks that the shared PNG writer used by the private renderer stores the same straight RGBA pixels as
/// Cairo's own writer, for opaque, translucent and transparent drawing on white, black and transparent backgrounds.
////////////////////////////////////////////////////////////
TEST(ProcessTest, PrivatePngRendererPreservesOpaqueAndTransparentPixels) {
  for (const cairo_format_t format : {CAIRO_FORMAT_ARGB32, CAIRO_FORMAT_RGB24}) {
    for (const std::string background : {"white", "black", "transparent"}) {
      cairo_surface_t* surface = cairo_image_surface_create(format, 320, 240);
      cairo_t* context = cairo_create(surface);
      if (background != "transparent") {
        const double level = (background == "white") ? 1.0 : 0.0;
        cairo_set_source_rgb(context, level, level, level);
        cairo_paint(context);
      }
      cairo_set_source_rgba(context, 1.0, 0.0, 0.0, 0.35);
      cairo_rectangle(context, 64.0, 48.0, 128.0, 120.0);
      cairo_fill(context);
      cairo_set_source_rgb(context, 0.0, 0.3, 0.8);
      cairo_set_line_width(context, 2.0);
      for (int x = 0; x <= 320; x += 4) {
        cairo_line_to(context, x, 120.0 - 80.0 * std::sin(x / 32.0));
      }
      cairo_stroke(context);
      cairo_set_font_size(context, 14.0);
      cairo_move_to(context, 32.0, 24.0);
      cairo_show_text(context, "Measurement +1");
      cairo_destroy(context);
      std::string shared;
      std::string reference;
      const cairo_status_t sharedStatus = faultsim_write_png(surface, AppendPngBytes, &shared);
      const cairo_status_t referenceStatus = cairo_surface_write_to_png_stream(surface, AppendPngBytes, &reference);
      cairo_surface_destroy(surface);
      ASSERT_EQ(sharedStatus, CAIRO_STATUS_SUCCESS);
      ASSERT_EQ(referenceStatus, CAIRO_STATUS_SUCCESS);
      const auto pixels = DecodeRgba(shared);
      ASSERT_EQ(pixels.size(), 320u * 240u * 4u) << background;
      EXPECT_TRUE(pixels == DecodeRgba(reference)) << background << " background, Cairo format " << format;
      if (format == CAIRO_FORMAT_ARGB32 && background == "transparent") {
        bool translucent = false;
        bool clear = false;
        for (std::size_t alpha = 3; alpha < pixels.size(); alpha += 4) {
          translucent = translucent || (pixels[alpha] > 0 && pixels[alpha] < 255);
          clear = clear || (pixels[alpha] == 0);
        }
        EXPECT_TRUE(translucent && clear);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Checks that the private renderer writes its PNGs through the shared writer, with full opacity on an opaque
/// background and translucent and clear pixels on a transparent one.
////////////////////////////////////////////////////////////
TEST(ProcessTest, PrivateRendererWritesPngsThroughSharedWriter) {
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "PngRendererPixels");
  std::filesystem::create_directories(directory);
  for (const std::string background : {"background rgb 'white'", "transparent"}) {
    std::ofstream source(directory / "plot.gnuplot");
    source << "set term pngcairo size 320,240 " << background << "\nset output " << QuotePath(directory / "plot.png")
           << "\nset label 1 'Measurement +1' at graph .1,.9\nset object 1 rectangle from graph .2,.2 to graph .6,.7 "
              "fc rgb 'red' fs transparent solid .35\nplot sin(x) lw 2\nunset output\n";
    source.close();
    ASSERT_EQ(RunShellCommand(GnuplotCommand() + " " + QuotePath(directory / "plot.gnuplot")), 0);
    std::ifstream input(directory / "plot.png", std::ios::binary);
    const std::string bytes(std::istreambuf_iterator<char>(input), {});
    EXPECT_EQ(PngCompressionLevelBits(bytes), 0) << background;
    const auto pixels = DecodeRgba(bytes);
    ASSERT_EQ(pixels.size(), 320u * 240u * 4u) << background;
    std::size_t opaque = 0;
    std::size_t clear = 0;
    for (std::size_t alpha = 3; alpha < pixels.size(); alpha += 4) {
      opaque += (pixels[alpha] == 255) ? 1 : 0;
      clear += (pixels[alpha] == 0) ? 1 : 0;
    }
    if (background == "transparent") {
      EXPECT_GT(clear, 0u);
      EXPECT_LT(opaque + clear, pixels.size() / 4);
    } else {
      EXPECT_EQ(opaque, pixels.size() / 4);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Checks that the private renderer starts without warnings in the plain C locale, whose character set has no
/// degree sign.
////////////////////////////////////////////////////////////
TEST(ProcessTest, PrivateRendererStartsQuietlyInCLocale) {
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "RendererLocale");
  std::filesystem::create_directories(directory);
  const auto log = directory / "startup.log";
  ASSERT_EQ(RunShellCommand("LC_ALL=C " + GnuplotCommand() + " -e 'print 1' >" + QuotePath(log) + " 2>&1"), 0);
  std::ifstream input(log);
  const std::string output(std::istreambuf_iterator<char>(input), {});
  EXPECT_EQ(output, "1\n");
}

////////////////////////////////////////////////////////////
/// @brief Reports child termination by signal.
////////////////////////////////////////////////////////////
TEST(ProcessTest, ReportsSignalTermination) {
  const int status = RunShellCommand("kill -TERM $$");
  ASSERT_TRUE(WIFSIGNALED(status));
  EXPECT_EQ(WTERMSIG(status), SIGTERM);
}

////////////////////////////////////////////////////////////
/// @brief Preserves shell quoting and redirection without changing the parent directory.
////////////////////////////////////////////////////////////
TEST(ProcessTest, PreservesQuotingRedirectionAndParentDirectory) {
  const auto parent = std::filesystem::current_path();
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "Process test's files");
  std::filesystem::create_directories(directory);
  ASSERT_EQ(RunShellCommand("cd " + QuotePath(directory) + " && printf '%s' 'renderer output' > 'result file.txt'"), 0);
  EXPECT_EQ(std::filesystem::current_path(), parent);
  std::ifstream input(directory / "result file.txt");
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(input), {}), "renderer output");
}

////////////////////////////////////////////////////////////
/// @brief Both children must start before either can succeed; serialized launching fails.
///
/// A bounded rendezvous avoids a timing-speedup assertion. Independent async callers
/// test the launcher itself without relying on an execution policy's scheduling choice.
////////////////////////////////////////////////////////////
TEST(ProcessTest, ChildrenCanOverlapAndStatusesRemainIndependent) {
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "ProcessOverlap");
  std::filesystem::create_directories(directory);
  std::filesystem::remove(directory / "first");
  std::filesystem::remove(directory / "second");
  const auto command = [&](const char* own, const char* other, int status) {
    return "cd " + QuotePath(directory) + " && : > " + own + "; i=0; until test -f " + other +
        "; do i=$((i+1)); test $i -lt 500 || exit 99; sleep 0.02; done; exit " + std::to_string(status);
  };
  auto first = std::async(std::launch::async, [&] { return RunShellCommand(command("first", "second", 3)); });
  auto second = std::async(std::launch::async, [&] { return RunShellCommand(command("second", "first", 5)); });
  const int a = first.get();
  const int b = second.get();
  EXPECT_EQ(a, 3 << 8);
  EXPECT_EQ(b, 5 << 8);
}

////////////////////////////////////////////////////////////
/// @brief Checks that the usable core count is at least one and at most the machine's cores.
////////////////////////////////////////////////////////////
TEST(ProcessTest, UsableCoreCountIsBetweenOneAndAllCores) {
  const std::size_t cores = UsableCoreCount();
  EXPECT_GE(cores, 1u);
  EXPECT_LE(cores, std::thread::hardware_concurrency());
}
