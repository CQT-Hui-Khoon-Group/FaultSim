#!/usr/bin/env bash
# Installs the system packages FaultSim needs to build, draw circuit diagrams and encode videos.
# Supports macOS (Homebrew), Debian and Ubuntu (apt), Fedora (dnf), Arch (pacman) and openSUSE (zypper).
#
# Usage: scripts/install-deps.sh [--docs] [--print]
#   --docs   also install Doxygen and Graphviz for the docs target
#   --print  print the install commands instead of running them
set -euo pipefail

docs=0
print=0
for arg in "$@"; do
  case "$arg" in
    --docs) docs=1 ;;
    --print) print=1 ;;
    -h | --help)
      sed -n '2,7p' "$0" | sed -E 's/^# ?//'
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (see --help)" >&2
      exit 2
      ;;
  esac
done

run() {
  if [ "$print" = 1 ]; then
    echo "$*"
  else
    echo "+ $*"
    "$@"
  fi
}

as_root() {
  if [ "$(id -u)" = 0 ]; then
    run "$@"
  else
    run sudo "$@"
  fi
}

older() {
  [ "$1" != "$2" ] && [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -n 1)" = "$1" ]
}

notes=()

if [ "$(uname -s)" = Darwin ]; then
  if ! xcode-select -p >/dev/null 2>&1; then
    echo "Install Apple's command line tools first: xcode-select --install" >&2
    exit 1
  fi
  if ! command -v brew >/dev/null 2>&1; then
    echo "Install Homebrew first: https://brew.sh" >&2
    exit 1
  fi
  packages=(gcc tbb cmake ninja pkgconf eigen clp nlopt glpk zstd poppler cairo pango libpng boost gmp mpfr ffmpeg
    gnuplot)
  if [ "$docs" = 1 ]; then
    packages+=(doxygen graphviz)
  fi
  run brew install "${packages[@]}"
  texbin=/Library/TeX/texbin
  if [ ! -x "$texbin/pdflatex" ]; then
    run brew install --cask basictex
  fi
  latex_packages=(quantikz:quantikz.sty standalone:standalone.cls pgf:tikz.sty xcolor:xcolor.sty amsmath:amsmath.sty
    amsfonts:cmr10.pfb xargs:xargs.sty xstring:xstring.sty l3packages:xparse.sty mathtools:mathtools.sty
    environ:environ.sty trimspaces:trimspaces.sty tikz-cd:tikzlibrarycd.code.tex)
  missing=()
  for pair in "${latex_packages[@]}"; do
    if [ ! -x "$texbin/kpsewhich" ] || [ -z "$("$texbin/kpsewhich" "${pair#*:}" 2>/dev/null)" ]; then
      missing+=("${pair%%:*}")
    fi
  done
  if [ "${#missing[@]}" -gt 0 ]; then
    as_root "$texbin/tlmgr" update --self
    as_root "$texbin/tlmgr" install "${missing[@]}"
  fi
elif command -v apt-get >/dev/null 2>&1; then
  packages=(build-essential cmake ninja-build git ca-certificates pkg-config
    libeigen3-dev libtbb-dev coinor-libclp-dev libnlopt-cxx-dev libglpk-dev libzstd-dev
    libpoppler-glib-dev libcairo2-dev libpango1.0-dev libpng-dev libboost-dev libgmp-dev libmpfr-dev
    texlive-latex-base texlive-latex-recommended texlive-latex-extra texlive-pictures ffmpeg gnuplot-nox)
  if [ "$docs" = 1 ]; then
    packages+=(doxygen graphviz)
  fi
  as_root apt-get update
  as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${packages[@]}"
elif command -v dnf >/dev/null 2>&1; then
  packages=(gcc gcc-c++ make cmake ninja-build git pkgconf-pkg-config
    eigen3-devel tbb-devel coin-or-Clp-devel NLopt-devel glpk-devel libzstd-devel
    poppler-glib-devel cairo-devel pango-devel libpng-devel boost-devel gmp-devel mpfr-devel
    texlive-latex texlive-standalone texlive-pgf texlive-quantikz texlive-amsmath texlive-amsfonts texlive-xcolor
    texlive-xargs texlive-xstring texlive-l3packages texlive-mathtools texlive-environ texlive-tikz-cd gnuplot)
  if [ "$docs" = 1 ]; then
    packages+=(doxygen graphviz)
  fi
  if dnf repolist --enabled 2>/dev/null | grep -q rpmfusion-free; then
    as_root dnf install -y --allowerasing "${packages[@]}" ffmpeg
  else
    as_root dnf install -y "${packages[@]}" ffmpeg-free
    notes+=("Fedora's ffmpeg-free has no libx264, so topology videos fail. To make them, enable RPM Fusion (https://rpmfusion.org/Configuration) and run: sudo dnf swap ffmpeg-free ffmpeg --allowerasing")
  fi
elif command -v pacman >/dev/null 2>&1; then
  packages=(base-devel cmake ninja git pkgconf
    eigen onetbb coin-or-clp nlopt glpk zstd poppler-glib cairo pango libpng boost gmp mpfr
    texlive-basic texlive-latex texlive-latexrecommended texlive-latexextra texlive-pictures texlive-mathscience
    ffmpeg gnuplot)
  if [ "$docs" = 1 ]; then
    packages+=(doxygen graphviz)
  fi
  as_root pacman -Syu --needed --noconfirm "${packages[@]}"
elif command -v zypper >/dev/null 2>&1; then
  packages=(gcc-c++ make cmake ninja git pkgconf
    eigen3-devel tbb-devel coin-or-Clp-devel coin-or-CoinUtils-devel nlopt-devel glpk-devel libzstd-devel
    libpoppler-glib-devel cairo-devel pango-devel libpng16-devel libboost_headers-devel gmp-devel mpfr-devel
    texlive-latex-bin texlive-standalone texlive-pgf texlive-quantikz texlive-amsmath texlive-xcolor
    texlive-xargs texlive-mathtools texlive-tikz-cd ffmpeg gnuplot)
  if [ "$docs" = 1 ]; then
    packages+=(doxygen graphviz)
  fi
  as_root zypper --non-interactive install "${packages[@]}"
  notes+=("openSUSE's ffmpeg has no libx264, so topology videos fail. To make them, install ffmpeg from Packman (https://en.opensuse.org/Additional_package_repositories#Packman).")
else
  echo "No supported package manager found (brew, apt-get, dnf, pacman or zypper)." >&2
  echo "Install the packages listed under Installation in README.md by hand." >&2
  exit 1
fi

if [ "$print" = 0 ]; then
  cmake_version=$(cmake --version | head -n 1 | awk '{print $3}')
  if older "$cmake_version" 3.28; then
    notes+=("CMake $cmake_version is older than 3.28. Install a newer one with: python3 -m pip install --user cmake")
  fi
  if [ "$(uname -s)" != Darwin ]; then
    gcc_version=$(g++ -dumpfullversion)
    if older "$gcc_version" 12; then
      notes+=("GCC $gcc_version is older than 12. Use a newer distribution release or install g++-12 or newer.")
    fi
  fi
fi

for note in "${notes[@]+"${notes[@]}"}"; do
  echo "Note: $note"
done
echo "Next: cmake -S . -B build -G Ninja && cmake --build build"
