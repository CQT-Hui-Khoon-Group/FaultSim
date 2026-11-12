////////////////////////////////////////////////////////////
/// @file Process.hpp
/// @brief Concurrent shell-command execution for external renderers, and the cores this process may use.
///
/// Launches renderer commands without serializing unrelated child processes.
/// The streaming overload feeds binary animation frames to a child and handles
/// input closure, failures and child-specific exit-status collection.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef PROCESS_HPP
#define PROCESS_HPP

#include <cstddef>
#include <filesystem>
#include <functional>
#include <string>

////////////////////////////////////////////////////////////
/// @brief Runs a shell command and waits for that child without serializing other launches.
///
/// Runs the command with /bin/sh, so quoting, redirection and command chains keep their shell meaning.
/// The caller's working directory and process-wide signal handlers are unchanged.
///
/// @param command Shell command to execute with the inherited environment.
/// @return Raw waitpid status. Zero indicates success; callers must not treat a nonzero result as an
///         unencoded exit code.
/// @throws std::system_error If the shell cannot be started or the child cannot be reaped.
////////////////////////////////////////////////////////////
int RunShellCommand(const std::string& command);

////////////////////////////////////////////////////////////
/// @brief Streams binary chunks to a child, then closes input and collects its exit status.
///
/// Does not change process-wide signal handlers. Producer failures close input,
/// terminate and reap the child before propagating the exception.
///
/// @param command Shell command; use exec when the command starts one renderer.
/// @param produce Calls the supplied writer with consecutive chunks; chunks are not retained.
/// @return Raw waitpid status, as for the non-streaming overload; zero indicates success.
/// @throws std::system_error If launching the shell, writing its input or waiting for it fails, including when the
///         child closes its input.
////////////////////////////////////////////////////////////
int RunShellCommand(
    const std::string& command,
    const std::function<void(const std::function<void(const std::string&)>&)>& produce);

////////////////////////////////////////////////////////////
/// @brief Quotes one path for a /bin/sh command, including embedded single quotes.
///
/// Wraps the path in single quotes and writes each embedded single quote as `'\''`, so the shell reads the path as
/// one argument with no expansion.
///
/// @param path Path, or any other text, to quote as one shell argument.
/// @return Shell-quoted argument.
////////////////////////////////////////////////////////////
std::string ShellPath(const std::filesystem::path& path);

////////////////////////////////////////////////////////////
/// @brief Returns the shell-quoted private build of the GNUplot plotting program.
///
/// The build renders through the Cairo 2D graphics library and writes Portable Network Graphics (PNG) files with the
/// project's lossless PNG writer.
///
/// @return Shell-quoted path of the configured GNUplot executable.
////////////////////////////////////////////////////////////
std::string GnuplotCommand();

////////////////////////////////////////////////////////////
/// @brief Counts the cores this process may run on.
///
/// Returns the default concurrency of oneAPI Threading Building Blocks (TBB), which follows the core set and
/// central processing unit (CPU) time quota that a job scheduler or taskset gives the process.
///
/// @return Number of usable cores, at least one.
////////////////////////////////////////////////////////////
std::size_t UsableCoreCount();

#endif  // PROCESS_HPP
