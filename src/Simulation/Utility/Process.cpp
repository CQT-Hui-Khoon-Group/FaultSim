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
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

////////////////////////////////////////////////////////////
/// @brief Process environment inherited by spawned renderer commands.
////////////////////////////////////////////////////////////
extern char** environ;
#endif

std::string GnuplotCommand() {
  std::string quoted = "'";
  for (const char c : std::string(FAULTSIM_GNUPLOT)) {
    quoted += ((c == '\'') ? "'\\''" : std::string(1, c));
  }
  return quoted + "'";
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
#ifdef _WIN32
  // Keep the POSIX-shell command language used by existing renderer callers.
  // Only the process transport differs; cmd.exe would reinterpret their quoting.
  const auto fail = [](const char* message) {
    return std::system_error(static_cast<int>(GetLastError()), std::system_category(), message);
  };
  const auto closeHandle = [](void* handle) {
    if (handle && handle != INVALID_HANDLE_VALUE) {
      CloseHandle(handle);
    }
  };
  using OwnedHandle = std::unique_ptr<void, decltype(closeHandle)>;
  SECURITY_ATTRIBUTES security{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
  HANDLE pipeRead = nullptr;
  HANDLE pipeWrite = nullptr;
  if (produce && !CreatePipe(&pipeRead, &pipeWrite, &security, 1024 * 1024)) {
    throw fail("Could not create renderer input");
  }
  OwnedHandle input(pipeRead, closeHandle);
  OwnedHandle writer(pipeWrite, closeHandle);
  if (produce && !SetHandleInformation(writer.get(), HANDLE_FLAG_INHERIT, 0)) {
    throw fail("Could not protect renderer input handle");
  }
  const auto inheritStandard = [&](DWORD kind) -> OwnedHandle {
    HANDLE handle = nullptr;
    const HANDLE standard = GetStdHandle(kind);
    if (!standard || standard == INVALID_HANDLE_VALUE) {
      // Detached jobs may have no console; still give the shell valid standard handles.
      handle = CreateFileW(
          L"NUL",
          kind == STD_INPUT_HANDLE ? GENERIC_READ : GENERIC_WRITE,
          FILE_SHARE_READ | FILE_SHARE_WRITE,
          &security,
          OPEN_EXISTING,
          0,
          nullptr);
      if (handle == INVALID_HANDLE_VALUE) {
        throw fail("Could not open renderer null standard handle");
      }
      return OwnedHandle(handle, closeHandle);
    }
    if (!DuplicateHandle(GetCurrentProcess(), standard, GetCurrentProcess(), &handle, 0, TRUE, DUPLICATE_SAME_ACCESS)) {
      throw fail("Could not inherit renderer standard handle");
    }
    return OwnedHandle(handle, closeHandle);
  };
  if (!produce) {
    input = inheritStandard(STD_INPUT_HANDLE);
  }
  auto output = inheritStandard(STD_OUTPUT_HANDLE);
  auto errorOutput = inheritStandard(STD_ERROR_HANDLE);
  HANDLE inherited[] = {input.get(), output.get(), errorOutput.get()};
  SIZE_T attributesSize = 0;
  InitializeProcThreadAttributeList(nullptr, 1, 0, &attributesSize);
  std::vector<unsigned char> attributes(attributesSize);
  auto* attributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributes.data());
  if (!InitializeProcThreadAttributeList(attributeList, 1, 0, &attributesSize)) {
    throw fail("Could not initialize renderer process attributes");
  }
  const auto deleteAttributes = [](LPPROC_THREAD_ATTRIBUTE_LIST value) { DeleteProcThreadAttributeList(value); };
  std::unique_ptr<_PROC_THREAD_ATTRIBUTE_LIST, decltype(deleteAttributes)> attributeOwner(
      attributeList, deleteAttributes);
  if (!UpdateProcThreadAttribute(
          attributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited, sizeof(inherited), nullptr, nullptr)) {
    throw fail("Could not restrict inherited renderer handles");
  }
  STARTUPINFOEXW startup{};
  startup.StartupInfo.cb = sizeof(startup);
  startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
  startup.StartupInfo.hStdInput = input.get();
  startup.StartupInfo.hStdOutput = output.get();
  startup.StartupInfo.hStdError = errorOutput.get();
  startup.lpAttributeList = attributeList;
  // Windows argv quoting is separate from the POSIX quoting inside the -c argument.
  const auto quoteArgument = [](const std::string& value) {
    std::string result = "\"";
    std::size_t slashes = 0;
    for (char character : value) {
      if (character == '\\') {
        ++slashes;
        continue;
      }
      result.append(slashes * (character == '"' ? 2 : 1), '\\');
      slashes = 0;
      if (character == '"') {
        result += '\\';
      }
      result += character;
    }
    result.append(slashes * 2, '\\');
    return result + '"';
  };
  const std::string arguments = quoteArgument(FAULTSIM_SHELL) + " -c " + quoteArgument(command);
  const int characters = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, arguments.c_str(), -1, nullptr, 0);
  if (!characters) {
    throw fail("Invalid renderer command encoding");
  }
  std::vector<wchar_t> wideArguments(characters);
  if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, arguments.c_str(), -1, wideArguments.data(), characters)) {
    throw fail("Cannot encode renderer command");
  }
  PROCESS_INFORMATION process{};
  if (!CreateProcessW(
          nullptr,
          wideArguments.data(),
          nullptr,
          nullptr,
          TRUE,
          EXTENDED_STARTUPINFO_PRESENT,
          nullptr,
          nullptr,
          &startup.StartupInfo,
          &process)) {
    throw fail("Could not start renderer shell");
  }
  OwnedHandle child(process.hProcess, closeHandle);
  OwnedHandle thread(process.hThread, closeHandle);
  input.reset();
  output.reset();
  errorOutput.reset();
  launchLock.unlock();
  std::exception_ptr failure;
  if (produce) {
    try {
      produce([&](const std::string& bytes) {
        std::size_t offset = 0;
        while (offset < bytes.size()) {
          const auto count = static_cast<DWORD>(std::min<std::size_t>(bytes.size() - offset, 1024 * 1024));
          DWORD written = 0;
          if (!WriteFile(writer.get(), bytes.data() + offset, count, &written, nullptr)) {
            throw fail("Renderer input closed");
          }
          if (!written) {
            throw std::runtime_error("Renderer input accepted no bytes");
          }
          offset += written;
        }
      });
    } catch (...) {
      failure = std::current_exception();
      TerminateProcess(child.get(), 1);
    }
  }
  writer.reset();
  if (WaitForSingleObject(child.get(), INFINITE) != WAIT_OBJECT_0) {
    throw fail("Could not wait for renderer shell");
  }
  DWORD exitCode = 0;
  if (!GetExitCodeProcess(child.get(), &exitCode)) {
    throw fail("Could not collect renderer exit status");
  }
  if (failure) {
    std::rethrow_exception(failure);
  }
  return static_cast<int>((exitCode <= 255U ? exitCode : 127U) << 8);
#else
  int sockets[2] = {-1, -1};
  posix_spawn_file_actions_t actions;
  if (produce) {
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0) {
      throw std::system_error(errno, std::generic_category(), "Could not create renderer input");
    }
    fcntl(sockets[0], F_SETFD, FD_CLOEXEC);
    fcntl(sockets[1], F_SETFD, FD_CLOEXEC);
    // Best effort: the OS may cap these values. Streaming correctness does not
    // depend on the buffer size, and encoder settings remain unchanged.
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
#endif
}
