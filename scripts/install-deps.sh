#!/usr/bin/env bash
# Installs the system packages FaultSim needs to build, draw circuit diagrams and encode videos.
# Supports macOS (Homebrew), Debian and Ubuntu (apt), Fedora (dnf), Arch (pacman) and openSUSE (zypper).
# On Fedora and openSUSE it adds the RPM Fusion or Packman repository for an FFmpeg with libx264.
# Without root on Linux (for example on a cluster), --prefix installs everything into one folder instead.
#
# Usage: scripts/install-deps.sh [--docs] [--print] [--prefix DIR]
#   --docs        also install Doxygen and Graphviz for the docs target
#   --print       print the install commands instead of running them
#   --prefix DIR  install into DIR without root: conda-forge packages with micromamba and TeX Live;
#                 then run `source DIR/env.sh` before building or running FaultSim
set -euo pipefail

docs=0
print=0
prefix=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --docs) docs=1 ;;
    --print) print=1 ;;
    --prefix)
      if [ "$#" -lt 2 ]; then
        echo "--prefix needs a folder (see --help)" >&2
        exit 2
      fi
      prefix=$2
      shift
      ;;
    -h | --help)
      sed -n '2,11p' "$0" | sed -E 's/^# ?//'
      exit 0
      ;;
    *)
      echo "Unknown option: $1 (see --help)" >&2
      exit 2
      ;;
  esac
  shift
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

# Stops unless /etc/os-release names the distribution $1 (called $2) whose $3 package names this script uses.
require_distribution() {
  local id name
  id=$(. /etc/os-release 2>/dev/null && echo "${ID:-unknown}")
  name=$(. /etc/os-release 2>/dev/null && echo "${PRETTY_NAME:-another distribution}")
  if [ "$id" != "$1" ]; then
    echo "The $3 packages this script installs are $2's, and this system is $name." >&2
    echo "Install everything into one folder instead: scripts/install-deps.sh --prefix ./deps" >&2
    exit 1
  fi
}

# TeX Live package:file pairs for circuit diagrams, checked where the script installs TeX Live's basic scheme.
latex_packages=(quantikz:quantikz.sty standalone:standalone.cls pgf:tikz.sty xcolor:xcolor.sty amsmath:amsmath.sty
  amsfonts:cmr10.pfb xargs:xargs.sty xstring:xstring.sty l3packages:xparse.sty mathtools:mathtools.sty
  environ:environ.sty trimspaces:trimspaces.sty tikz-cd:tikzlibrarycd.code.tex)
# Doxygen's formula images load newunicodechar, which the basic scheme lacks.
if [ "$docs" = 1 ]; then
  latex_packages+=(newunicodechar:newunicodechar.sty)
fi

# Sets missing to the TeX Live packages whose files kpsewhich in the bin folder $1 cannot find.
find_missing_latex() {
  missing=()
  for pair in "${latex_packages[@]}"; do
    if [ ! -x "$1/kpsewhich" ] || [ -z "$("$1/kpsewhich" "${pair#*:}" 2>/dev/null)" ]; then
      missing+=("${pair%%:*}")
    fi
  done
}

notes=()

if [ -n "$prefix" ]; then
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) platform=linux-64 ;;
    Linux-aarch64) platform=linux-aarch64 ;;
    *)
      echo "--prefix supports Linux on x86-64 or ARM64 only." >&2
      exit 1
      ;;
  esac
  case "$prefix" in
    /*) ;;
    *) prefix="$PWD/${prefix#./}" ;;
  esac
  mamba="$prefix/bin/micromamba"
  if [ ! -x "$mamba" ]; then
    run mkdir -p "$prefix/bin"
    run curl -fsSL -o "$prefix/bin/micromamba.tar.bz2" "https://micro.mamba.pm/api/micromamba/$platform/latest"
    run tar -xjf "$prefix/bin/micromamba.tar.bz2" -C "$prefix" bin/micromamba
  fi
  # binutils supplies ar under its plain name, which CMake looks for. expat and xorg-xorgproto supply the pkg-config
  # files that Cairo, Pango and Poppler refer to.
  packages=(gxx binutils cmake ninja make git pkg-config eigen tbb-devel coin-or-clp nlopt glpk zlib zstd poppler cairo
    pango libpng libboost-headers gmp mpfr expat xorg-xorgproto ffmpeg gnuplot perl)
  # Doxygen converts formulas to images with Ghostscript.
  if [ "$docs" = 1 ]; then
    packages+=(doxygen graphviz ghostscript)
  fi
  action=create
  if [ -d "$prefix/env/conda-meta" ]; then
    action=install
  fi
  run "$mamba" "$action" --yes --root-prefix "$prefix/micromamba" --prefix "$prefix/env" \
    --override-channels --channel conda-forge "${packages[@]}"
  texbin="$prefix/texlive/bin/$(uname -m)-linux"
  if [ ! -x "$texbin/pdflatex" ]; then
    # CTAN's redirector can choose a mirror that is part-way through a sync, which fails the signature check.
    for repository in https://mirror.ctan.org/systems/texlive/tlnet https://mirrors.mit.edu/CTAN/systems/texlive/tlnet; do
      run rm -rf "$prefix/texlive" "$prefix/texlive-installer"
      run mkdir -p "$prefix/texlive-installer"
      run curl -fsSL -o "$prefix/texlive-installer.tar.gz" "$repository/install-tl-unx.tar.gz" || continue
      run tar -xzf "$prefix/texlive-installer.tar.gz" -C "$prefix/texlive-installer" --strip-components=1
      if [ "$print" = 1 ]; then
        echo "write the TeX Live profile $prefix/texlive-installer/faultsim.profile"
      else
        printf '%s\n' "selected_scheme scheme-basic" "TEXDIR $prefix/texlive" \
          "TEXMFLOCAL $prefix/texlive/texmf-local" "TEXMFSYSVAR $prefix/texlive/texmf-var" \
          "TEXMFSYSCONFIG $prefix/texlive/texmf-config" "instopt_adjustpath 0" "tlpdbopt_install_docfiles 0" \
          "tlpdbopt_install_srcfiles 0" >"$prefix/texlive-installer/faultsim.profile"
      fi
      if run env PATH="$prefix/env/bin:$PATH" perl "$prefix/texlive-installer/install-tl" \
        -profile "$prefix/texlive-installer/faultsim.profile" -repository "$repository"; then
        break
      fi
    done
    if [ "$print" = 0 ] && [ ! -x "$texbin/pdflatex" ]; then
      echo "TeX Live could not be installed from any mirror. Run the script again later." >&2
      exit 1
    fi
  fi
  find_missing_latex "$texbin"
  if [ "${#missing[@]}" -gt 0 ]; then
    run env PATH="$prefix/env/bin:$PATH" "$texbin/tlmgr" install "${missing[@]}"
  fi
  # The rpath lets programs find the folder's libraries without LD_LIBRARY_PATH. conda-forge's iconv.h is GNU
  # libiconv's, which gnuplot does not link itself; --copy-dt-needed-entries takes it from libraries that need it.
  if [ "$print" = 1 ]; then
    echo "write $prefix/env.sh"
  else
    printf '%s\n' "# Written by scripts/install-deps.sh --prefix. Source it before building or running FaultSim." \
      "export PATH=\"$prefix/env/bin:$texbin:\$PATH\"" \
      "export CMAKE_PREFIX_PATH=\"$prefix/env\${CMAKE_PREFIX_PATH:+:\$CMAKE_PREFIX_PATH}\"" \
      "export CC=\"$prefix/env/bin/gcc\" CXX=\"$prefix/env/bin/g++\"" \
      "export LDFLAGS=\"-Wl,-rpath,$prefix/env/lib -Wl,--copy-dt-needed-entries\${LDFLAGS:+ \$LDFLAGS}\"" \
      >"$prefix/env.sh"
  fi
  export PATH="$prefix/env/bin:$PATH"
elif [ "$(uname -s)" = Darwin ]; then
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
  find_missing_latex "$texbin"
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
    packages+=(doxygen graphviz ghostscript)
  fi
  as_root apt-get update
  as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${packages[@]}"
elif command -v dnf >/dev/null 2>&1; then
  require_distribution fedora Fedora dnf
  packages=(gcc gcc-c++ make cmake ninja-build git pkgconf-pkg-config
    eigen3-devel tbb-devel coin-or-Clp-devel NLopt-devel glpk-devel libzstd-devel
    poppler-glib-devel cairo-devel pango-devel libpng-devel boost-devel gmp-devel mpfr-devel
    texlive-latex texlive-standalone texlive-pgf texlive-quantikz texlive-amsmath texlive-amsfonts texlive-xcolor
    texlive-xargs texlive-xstring texlive-l3packages texlive-mathtools texlive-environ texlive-tikz-cd gnuplot)
  if [ "$docs" = 1 ]; then
    packages+=(doxygen graphviz)
  fi
  # Fedora's own ffmpeg-free has no libx264 for the topology videos; RPM Fusion's ffmpeg does.
  if ! dnf repolist --enabled 2>/dev/null | grep -q rpmfusion-free; then
    as_root dnf install -y "https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm"
  fi
  as_root dnf install -y --allowerasing "${packages[@]}" ffmpeg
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
  require_distribution opensuse-tumbleweed "openSUSE Tumbleweed" zypper
  packages=(gcc-c++ make cmake ninja git pkgconf
    eigen3-devel tbb-devel coin-or-Clp-devel coin-or-CoinUtils-devel nlopt-devel glpk-devel libzstd-devel
    libpoppler-glib-devel cairo-devel pango-devel libpng16-devel libboost_headers-devel gmp-devel mpfr-devel
    texlive-latex-bin texlive-standalone texlive-pgf texlive-quantikz texlive-amsmath texlive-xcolor
    texlive-xargs texlive-mathtools texlive-tikz-cd gnuplot)
  if [ "$docs" = 1 ]; then
    packages+=(doxygen graphviz)
  fi
  as_root zypper --non-interactive install "${packages[@]}"
  # openSUSE's own ffmpeg has no libx264 for the topology videos; Packman's ffmpeg does.
  packman=""
  while IFS='|' read -r _ alias _ _ _ _ uri; do
    if [ -z "$packman" ] && [[ "${uri,,}" == *packman* ]]; then
      packman=${alias// /}
    fi
  done < <(zypper --non-interactive repos --uri 2>/dev/null || true)
  if [ -z "$packman" ]; then
    packman=packman-essentials
    as_root zypper --non-interactive addrepo --refresh --priority 90 \
      https://ftp.gwdg.de/pub/linux/misc/packman/suse/openSUSE_Tumbleweed/Essentials/ "$packman"
  fi
  as_root zypper --non-interactive --gpg-auto-import-keys refresh "$packman"
  as_root zypper --non-interactive install --from "$packman" --allow-vendor-change ffmpeg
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
if [ -n "$prefix" ]; then
  echo "Next: source $prefix/env.sh && cmake -S . -B build -G Ninja && cmake --build build"
else
  echo "Next: cmake -S . -B build -G Ninja && cmake --build build"
fi
