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
/// @throws std::system_error On launch, input or wait errors, including a closed child input.
/// @return Raw waitpid status, as for the non-streaming overload; zero indicates success.
////////////////////////////////////////////////////////////
int RunShellCommand(
    const std::string& command,
    const std::function<void(const std::function<void(const std::string&)>&)>& produce);

////////////////////////////////////////////////////////////
/// @brief Returns the shell-quoted private GNUplot executable.
///
/// The private build changes lossless PNG encoding while preserving Cairo rasterization.
///
/// @return Shell-quoted path of the configured GNUplot executable.
////////////////////////////////////////////////////////////
std::string GnuplotCommand();

////////////////////////////////////////////////////////////
/// @brief Counts the cores this process may run on.
///
/// Follows the core set and CPU-time quota that a job scheduler or taskset gives the process, as the
/// parallel algorithms do through TBB, so worker pools match the cores a job was given rather than
/// every core on the machine.
///
/// @return Number of usable cores, at least one.
////////////////////////////////////////////////////////////
std::size_t UsableCoreCount();

#endif  // PROCESS_HPP
