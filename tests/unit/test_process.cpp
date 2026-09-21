////////////////////////////////////////////////////////////
/// @file test_process.cpp
/// @brief Renderer command status, shell semantics, and concurrent-child regression tests.
///
/// Exercises shell quoting, redirection, return codes and concurrent renderer
/// launches. Streaming cases check byte delivery and cleanup when either the
/// producer or child process fails.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Utility/Process.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <sys/wait.h>
#include <test_paths.hpp>
#include <unistd.h>

////////////////////////////////////////////////////////////
/// @brief Quotes test output paths for /bin/sh, including spaces and apostrophes.
///
/// @param path Path to quote as a shell argument.
/// @return Safely shell-quoted path.
////////////////////////////////////////////////////////////
static std::string QuotePath(const std::filesystem::path& path) {
  std::string result = "'";
  for (const char c : path.string())
    result += ((c == '\'') ? "'\\''" : std::string(1, c));
  return result + "'";
}

////////////////////////////////////////////////////////////
/// @brief Preserves renderer exit status, including command-not-found errors.
////////////////////////////////////////////////////////////
TEST(ProcessTest, ReturnsChildExitStatus) {
  EXPECT_EQ(RunShellCommand("exit 0"), 0);
  const int status = RunShellCommand("exit 7");
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 7);
  const int missing = RunShellCommand("faultsim_missing_renderer_47291 2>/dev/null");
  ASSERT_TRUE(WIFEXITED(missing));
  EXPECT_EQ(WEXITSTATUS(missing), 127);
}

////////////////////////////////////////////////////////////
/// @brief Preserves binary chunks and signals end of input to the child.
////////////////////////////////////////////////////////////
TEST(ProcessTest, StreamsBinaryChunksAndClosesInput) {
  const auto file = std::filesystem::absolute(GetTestResultsPath() / "Process binary input.bin");
  std::filesystem::create_directories(file.parent_path());
  const std::string chunk("abc\0xyz", 7);
  std::string largeChunk(1024 * 1024, '\0');
  for (std::size_t i = 0; i < largeChunk.size(); ++i)
    largeChunk[i] = static_cast<char>(i % 251);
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
            for (int i = 0; i < 32; ++i)
              write(chunk);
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
/// @brief Compares private PNG rendering for opaque and transparent pixels.
////////////////////////////////////////////////////////////
TEST(ProcessTest, PrivatePngRendererPreservesOpaqueAndTransparentPixels) {
  if (RunShellCommand("command -v gnuplot >/dev/null && command -v ffmpeg >/dev/null") != 0)
    GTEST_SKIP();
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "PngRendererPixels");
  std::filesystem::create_directories(directory);
  const auto read = [](const auto& path) {
    std::ifstream input(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), {});
  };
  for (const std::string background : {"background rgb 'white'", "background rgb 'black'", "transparent"}) {
    for (const std::string renderer : {"system", "private"}) {
      std::ofstream source(directory / "plot.gnuplot");
      source << "set term pngcairo size 320,240 " << background << "\nset output "
             << QuotePath(directory / (renderer + ".png"))
             << "\nset label 1 'Measurement +1' at graph .1,.9\nset object 1 rectangle from graph .2,.2 to graph .6,.7 "
                "fc rgb 'red' fs transparent solid .35\nplot sin(x) lw 2\nunset output\n";
      source.close();
      ASSERT_EQ(
          RunShellCommand(
              ((renderer == "system") ? "gnuplot" : GnuplotCommand()) + " " + QuotePath(directory / "plot.gnuplot")),
          0);
      ASSERT_EQ(
          RunShellCommand(
              "ffmpeg -v error -y -i " + QuotePath(directory / (renderer + ".png")) + " -pix_fmt rgba -f rawvideo " +
              QuotePath(directory / (renderer + ".rgba"))),
          0);
    }
    EXPECT_TRUE(read(directory / "system.rgba") == read(directory / "private.rgba")) << background;
  }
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
  const auto directory =
      std::filesystem::absolute(GetTestResultsPath() / ("ProcessOverlap_" + std::to_string(getpid())));
  std::filesystem::create_directories(directory);
  std::filesystem::remove(directory / "first");
  std::filesystem::remove(directory / "second");
  const auto command = [&](const char* own, const char* other, int status) {
    return "cd " + QuotePath(directory) + " && : > " + own + "; i=0; until test -f " + other +
        "; do i=$((i+1)); test $i -lt 500 || exit 99; sleep 0.02; done; exit " + std::to_string(status);
  };
  auto first = std::async(std::launch::async, [&] { return RunShellCommand(command("first", "second", 3)); });
  auto second = std::async(std::launch::async, [&] { return RunShellCommand(command("second", "first", 5)); });
  const int a = first.get(), b = second.get();
  ASSERT_TRUE(WIFEXITED(a));
  ASSERT_TRUE(WIFEXITED(b));
  EXPECT_EQ(WEXITSTATUS(a), 3);
  EXPECT_EQ(WEXITSTATUS(b), 5);
}
