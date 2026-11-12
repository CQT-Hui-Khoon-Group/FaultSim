////////////////////////////////////////////////////////////
/// @file Process.cpp
/// @brief Shell process launch and child-specific exit-status collection.
///
/// Launches renderer commands without serializing unrelated child processes.
/// The streaming overload feeds binary animation frames to a child and handles
/// input closure, failures and child-specific exit-status collection.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Process.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <fcntl.h>
#include <mutex>
#include <oneapi/tbb/info.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <system_error>
#include <thread>
#include <unistd.h>

////////////////////////////////////////////////////////////
/// @brief Process environment inherited by spawned renderer commands.
////////////////////////////////////////////////////////////
extern char** environ;

std::string ShellPath(const std::filesystem::path& path) {
  std::string result = "'";
  for (const char c : path.string()) {
    result += ((c == '\'') ? "'\\''" : std::string(1, c));
  }
  return result + "'";
}

std::string GnuplotCommand() {
  return ShellPath(FAULTSIM_GNUPLOT);
}

std::size_t UsableCoreCount() {
  return static_cast<std::size_t>(std::max(1, tbb::info::default_concurrency()));
}

int RunShellCommand(const std::string& command) {
  return RunShellCommand(command, {});
}

int RunShellCommand(
    const std::string& command,
    const std::function<void(const std::function<void(const std::string&)>&)>& produce) {
  // Protect descriptor setup from concurrent launches, never input streaming or waits.
  static std::mutex processLaunchMutex;
  std::unique_lock launchLock(processLaunchMutex);
  int sockets[2] = {-1, -1};
  posix_spawn_file_actions_t actions;
  if (produce) {
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0) {
      throw std::system_error(errno, std::generic_category(), "Could not create renderer input");
    }
    fcntl(sockets[0], F_SETFD, FD_CLOEXEC);
    fcntl(sockets[1], F_SETFD, FD_CLOEXEC);
    // Best effort: the operating system may cap these values; streaming correctness does not depend on the buffer size.
    const int bufferSize = 1024 * 1024;
    setsockopt(sockets[0], SOL_SOCKET, SO_SNDBUF, &bufferSize, sizeof(bufferSize));
    setsockopt(sockets[1], SOL_SOCKET, SO_RCVBUF, &bufferSize, sizeof(bufferSize));
#ifdef SO_NOSIGPIPE
    const int enabled = 1;
    setsockopt(sockets[0], SOL_SOCKET, SO_NOSIGPIPE, &enabled, sizeof(enabled));
#endif
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, sockets[1], STDIN_FILENO);
    posix_spawn_file_actions_addclose(&actions, sockets[0]);
    posix_spawn_file_actions_addclose(&actions, sockets[1]);
  }
  char shell[] = "sh";
  char option[] = "-c";
  char* arguments[] = {shell, option, const_cast<char*>(command.c_str()), nullptr};
  pid_t child;
  const int error = posix_spawn(&child, "/bin/sh", produce ? &actions : nullptr, nullptr, arguments, environ);
  if (produce) {
    posix_spawn_file_actions_destroy(&actions);
    close(sockets[1]);
  }
  if (error != 0) {
    if (produce) {
      close(sockets[0]);
    }
    throw std::system_error(error, std::generic_category(), "Could not start renderer shell");
  }
  launchLock.unlock();
  std::exception_ptr failure;
  if (produce) {
    try {
      produce([&](const std::string& bytes) {
        std::size_t offset = 0;
        while (offset < bytes.size()) {
#ifdef MSG_NOSIGNAL
          constexpr int flags = MSG_NOSIGNAL;
#else
          constexpr int flags = 0;
#endif
          const auto count = send(sockets[0], bytes.data() + offset, bytes.size() - offset, flags);
          if (count < 0 && errno == EINTR) {
            continue;
          }
          if (count <= 0) {
            throw std::system_error(((count < 0) ? errno : EPIPE), std::generic_category(), "Renderer input closed");
          }
          offset += static_cast<std::size_t>(count);
        }
      });
    } catch (...) {
      failure = std::current_exception();
      kill(child, SIGTERM);
    }
    close(sockets[0]);
  }
  int status;
  while (waitpid(child, &status, 0) < 0) {
    if (errno != EINTR) {
      throw std::system_error(errno, std::generic_category(), "Could not wait for renderer shell");
    }
  }
  if (failure) {
    std::rethrow_exception(failure);
  }
  return status;
}
