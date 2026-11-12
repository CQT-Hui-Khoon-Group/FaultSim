////////////////////////////////////////////////////////////
/// @file test_circuit_pdf.cpp
/// @brief Direct vector composition, symbol reuse, and conservative TikZ fallback tests.
///
/// Checks native Portable Document Format (PDF) composition against generated circuit drawing commands.
/// Fixtures cover symbol atlases, repeated artwork, page geometry and fallback
/// behavior when a drawing cannot use the direct vector path.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Utility/Process.hpp>
#include <Simulation/Visualization/CircuitVisualization.hpp>
#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <cmath>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <sstream>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
/// @brief Wraps generated body commands in the coordinate system and wire layer under test.
///
/// @param content Generated drawing commands placed in the foreground.
/// @param wire Wire-layer commands.
/// @return Complete test TikZ picture.
////////////////////////////////////////////////////////////
static std::string TestCircuitPdfPage(
    const std::string& content,
    const std::string& wire = "\\draw[fsWire] (0,0) -- (2,0) ;\n") {
  return CIRCUIT_PICTURE_START + "\n" + content + "\\begin{pgfonlayer}{wires}\n" + wire +
      "\\end{pgfonlayer}\n\\end{tikzpicture}";
}

////////////////////////////////////////////////////////////
/// @brief Normalizes generated node names without altering unrelated text.
////////////////////////////////////////////////////////////
TEST(CircuitPdfTest, NormalizesOnlyCompleteGeneratedNamesAndTheirAnchors) {
  EXPECT_EQ(
      NormalizeCircuitPage("(g12q9) -- (g12q9.north) (g2q0.east)"),
      "(cachedGate0) -- (cachedGate0.north) (cachedGate1.east)");
  EXPECT_EQ(NormalizeCircuitPage("(gq1) (g1q) (g12q3x) (gg4q2) (g"), "(gq1) (g1q) (g12q3x) (gg4q2) (g");
  EXPECT_EQ(NormalizeCircuitPage("(g(g1q2) (g1q2)"), "(g(cachedGate0) (cachedGate0)");
}

////////////////////////////////////////////////////////////
/// @brief Shares equivalent symbols while preserving style and label distinctions.
////////////////////////////////////////////////////////////
TEST(CircuitPdfTest, SharesSymbolsWithoutMergingDifferentStylesOrLabels) {
  const auto first =
      TestCircuitPdfPage("\\node[draw=fsMuted,dashed,fill=fsPanel,inner sep=1.5pt] (g0q0) at (1,0) {X};\n");
  const auto second = TestCircuitPdfPage(
      "\\node[draw=fsMuted,dashed,fill=fsPanel,inner sep=1.5pt] (g9q0) at (2,0) {X};\n"
      "\\node[draw=fsForeground,fill=fsBackground,inner sep=1.5pt] at (1,1) {X};\n"
      "\\node[draw=fsForeground,fill=fsBackground,inner sep=1.5pt] at (1,2) {Z};\n");
  std::ostringstream out;
  EXPECT_EQ(WriteCircuitPdfBatch(out, "HEADER\n", {first, second}), 2U);
  const auto text = out.str();
  EXPECT_NE(text.find("\\FSPlace{0}{31.29820251pt}"), std::string::npos);
  EXPECT_NE(text.find("\\FSPlace{0}{62.59640503pt}"), std::string::npos);
  EXPECT_NE(text.find("sf2\\endcsname"), std::string::npos);
  EXPECT_EQ(text.find("sf3\\endcsname"), std::string::npos);
  EXPECT_LT(text.find("\\FSLine{fsWire}{q"), text.find("\\FSPlace{0}{31."));
}

////////////////////////////////////////////////////////////
/// @brief Preserves unsupported pages for exact TeX fallback.
////////////////////////////////////////////////////////////
TEST(CircuitPdfTest, RetainsComplexPagesVerbatim) {
  for (const auto& command :
       {"\\coordinate (m0) at (g0q0.east);\n",
        "\\draw[fsForeground] (m0) -- (g0q0.north);\n",
        "\\begin{scope}[shift={(1,2)}]\\end{scope}\n",
        "\\draw[unknown] (0,0) -- (1,0);\n",
        "\\draw[fsForeground] (0,0) to[bend left] (2,0);\n"}) {
    const auto page = TestCircuitPdfPage(command);
    std::ostringstream out;
    EXPECT_EQ(WriteCircuitPdfBatch(out, "HEADER\n", {page}), 0U);
    EXPECT_NE(out.str().find(page), std::string::npos);
  }
}

////////////////////////////////////////////////////////////
/// @brief Reuses recovery artwork without changing translated placement.
////////////////////////////////////////////////////////////
TEST(CircuitPdfTest, SharesExactRecoveryFlowchartAcrossTranslations) {
  const std::string body =
      "\\node (m) at (0,0) {Measurement\\\\register};\n"
      "\\node (s) at (4,0) {Syndrome /\\\\detector processing};\n"
      "\\node (d) at (8,0) {Decoder};\n"
      "\\node[dashed,draw=fsMuted] (r) at (12,0) {R(s)};\n"
      "\\draw[double=fsBackground,->] (m.east)--(s.west);\\draw[double=fsBackground,->] "
      "(s.east)--(d.west);\\draw[double=fsBackground,->] (d.east)--(r.west);\n\\end{scope}\n";
  const auto Page = [&](const std::string& y) {
    return TestCircuitPdfPage(
        "\\begin{scope}[shift={(0," + y + ")},every node/.style={draw,align=center,font=\\small,anchor=west}]\n" +
        body);
  };
  const auto first = Page("3.5"), second = Page("12.5");
  std::ostringstream out;
  EXPECT_EQ(WriteCircuitPdfBatch(out, "HEADER\n", {first, second}), 2U);
  EXPECT_NE(out.str().find("\\FSPlace{0}{0pt}"), std::string::npos);
  EXPECT_EQ(out.str().find("sf1\\endcsname"), std::string::npos);
  auto changed = first;
  changed.replace(changed.find("{Decoder}"), 9, "{Different decoder}");
  std::ostringstream fallback;
  EXPECT_EQ(WriteCircuitPdfBatch(fallback, "HEADER\n", {changed}), 0U);
}

////////////////////////////////////////////////////////////
/// @brief Preserves virtual connections and separated live-wire segments.
////////////////////////////////////////////////////////////
TEST(CircuitPdfTest, SupportsVirtualConnectionsAndDisjointLiveWires) {
  const auto page = TestCircuitPdfPage(
      "\\draw[fsMuted,dashed] (1,0) -- (1,1);\n"
      "\\draw[densely dashed,fsGrid] (0.5,-0.5) -- (0.5,1.6);\n",
      "\\draw[fsWire] (0,0) -- (1,0) (2,0) -- (3,0) ;\n");
  std::ostringstream out;
  EXPECT_EQ(WriteCircuitPdfBatch(out, "HEADER\n", {page}), 1U);
  EXPECT_NE(out.str().find("[2.98879203 2.98879203]"), std::string::npos);
  EXPECT_NE(out.str().find("[2.98879203 1.99252802]"), std::string::npos);
  EXPECT_NE(out.str().find("\\FSLine{fsMuted}"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief A page with 3000 merged wire paths composes directly; unsupported path syntax falls back to TeX.
////////////////////////////////////////////////////////////
TEST(CircuitPdfTest, LongMergedPathsComposeAndUnknownSyntaxFallsBack) {
  std::string wires;
  for (int i = 0; i < 3000; ++i) {
    wires += "\\draw[fsWire] (0," + std::to_string(i) + ") -- (2," + std::to_string(i) + ");\n";
  }
  const auto page = TestCircuitPdfPage("\\node[draw=fsForeground] at (1,0) {H};\n", wires);
  std::ostringstream out;
  EXPECT_EQ(WriteCircuitPdfBatch(out, "HEADER\n", {page}), 1U);
  EXPECT_NE(out.str().find("\\FSLine{fsWire}"), std::string::npos);
  for (const auto& path : {"(0,0) -- nope (1,1)", "(0,0) -- (1,1", "(bad.anchor) -- (0,0)"}) {
    std::ostringstream fallback;
    const auto invalid = TestCircuitPdfPage("\\draw[fsForeground] " + std::string(path) + ";\n");
    EXPECT_EQ(WriteCircuitPdfBatch(fallback, "HEADER\n", {invalid}), 0U);
    EXPECT_NE(fallback.str().find(invalid), std::string::npos);
  }
}

////////////////////////////////////////////////////////////
/// @brief Reuses label artwork while resolving classical-control anchors.
////////////////////////////////////////////////////////////
TEST(CircuitPdfTest, ReusesLabelColumnAndResolvesClassicalControlAnchors) {
  const auto page = TestCircuitPdfPage(
      "\\node[anchor=east] at (0,0) {(0)};\n"
      "\\node[anchor=east] at (0,1) {(1)};\n"
      "\\node[draw=fsForeground,fill=fsBackground,inner sep=1.5pt] (g0q0) at (1,0) {MZ};\n"
      "\\coordinate (m0) at (g0q0.east);\n"
      "\\node[draw=fsMuted,dashed,fill=fsPanel,inner sep=1.5pt] (g1q0) at (2,1) {X};\n"
      "\\draw[double=fsBackground,double distance=0.6pt,line "
      "width=0.6pt,blue!60!black,preaction={draw=fsBackground,line width=2.6pt}] (m0) -- (2,0) -- (g1q0.north);\n");
  std::ostringstream out;
  EXPECT_EQ(WriteCircuitPdfBatch(out, "HEADER\n", {page, page}), 2U);
  EXPECT_NE(out.str().find("\\FSPlace{0}{0pt}{0pt}"), std::string::npos);
  EXPECT_NE(out.str().find("\\csname sa1eastx"), std::string::npos);
  EXPECT_NE(out.str().find("\\csname sa2northx"), std::string::npos);
  EXPECT_NE(out.str().find("2.59028643 w"), std::string::npos);
  EXPECT_NE(out.str().find("\\FSLine{blue!60!black}"), std::string::npos);
  EXPECT_EQ(out.str().find("sf3\\endcsname"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Preserves gates inside reused decorated fault enclosures.
////////////////////////////////////////////////////////////
TEST(CircuitPdfTest, ReusesDecoratedFaultEnclosuresWithoutDroppingPrimitiveGates) {
  const auto page = TestCircuitPdfPage(
      "\\draw[draw=red!80!black,fill=red!8!fsBackground,decorate,decoration={zigzag,segment "
      "length=3pt,amplitude=0.6pt}] (0.5,-0.35) rectangle (1.5,1.35);\n"
      "\\draw (1,0) -- (1,1);\n"
      "\\node at (1,0) {$\\times$};\n");
  std::ostringstream out;
  EXPECT_EQ(WriteCircuitPdfBatch(out, "HEADER\n", {page}), 1U);
  EXPECT_EQ(out.str().find("decoration={zigzag"), std::string::npos);
  EXPECT_NE(out.str().find("\\pgfpathlineto{\\pgfqpoint{39322sp}{-49152sp}}"), std::string::npos);
  EXPECT_NE(out.str().find("{$\\times$}"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief A failed unrelated atlas must not prevent publishing a ready document.
////////////////////////////////////////////////////////////
TEST(CircuitPdfTest, PublishesReadyDocumentBeforeUnrelatedAtlasFailure) {
  RenderScratch scratch;
  std::ostringstream header;
  std::ostringstream source;
  header << "\\documentclass[multi=circuitpage,border=0pt]{standalone}\n\\usepackage{tikz}\n"
         << "\\pgfdeclarelayer{wires}\\pgfsetlayers{wires,main}\n\\newenvironment{circuitpage}{}{}\n";
  WriteLatexTheme(header, false);
  header << "\\begin{document}\n";
  WriteCircuitPdfBatch(
      source,
      header.str(),
      {TestCircuitPdfPage("\\node[draw=fsForeground] at (1,0) {Ready independent PDF};\n"),
       TestCircuitPdfPage("\\begin{scope}\\UndefinedAtlasCommandForFailureTest\\end{scope}\n")});
  std::vector<std::size_t> published;
  EXPECT_THROW(
      RenderNativeCircuitBatch(
          scratch.directory,
          {{scratch.directory / "ready.pdf", {0}}, {scratch.directory / "failed.pdf", {1}}},
          source.str(),
          [&](std::size_t index) { published.push_back(index); }),
      std::runtime_error);
  EXPECT_EQ(published, std::vector<std::size_t>{0});
  EXPECT_GT(std::filesystem::file_size(scratch.directory / "ready.pdf"), 100U);
  EXPECT_FALSE(std::filesystem::exists(scratch.directory / "failed.pdf"));
}

////////////////////////////////////////////////////////////
/// @brief Generated zigzags match PGF's complete path, including corner phase and tall boxes.
////////////////////////////////////////////////////////////
TEST(CircuitPdfTest, FaultOutlineMatchesPgfScaledPointGeometry) {
  RenderScratch scratch;
  std::ostringstream source;
  source << "\\documentclass{standalone}\n\\usepackage{tikz}\n\\usetikzlibrary{decorations.pathmorphing}\n"
         << "\\newwrite\\reference\\newwrite\\candidate\n"
         << "\\immediate\\openout\\reference=reference.points\n\\immediate\\openout\\candidate=candidate.points\n"
         << "\\makeatletter\\let\\originalDecoration\\tikz@lib@dec@decorate@path\n"
         << "\\def\\tikz@lib@dec@decorate@path{\\originalDecoration\\pgfgetpath\\outline\\immediate\\write\\reference{"
            "\\meaning\\outline}}\\makeatother\n";
  WriteLatexTheme(source, false);
  source << "\\begin{document}\n";
  for (const auto& [width, height] : std::vector<std::pair<std::string, std::string>>{
           {"0.7", "0.7"}, {"1.42", "1.7"}, {"2.86", "53.7"}, {"0.7", "53.7"}, {"-0.7", "-1.7"}}) {
    const auto rectangle =
        "\\draw[draw=red!80!black,fill=red!8!fsBackground,decorate,decoration={zigzag,segment "
        "length=3pt,amplitude=0.6pt}] (0,0) rectangle (" +
        width + "," + height + ");\n";
    std::ostringstream generated;
    ASSERT_EQ(WriteCircuitPdfBatch(generated, "HEADER\n", {TestCircuitPdfPage(rectangle)}), 1U);
    const auto text = generated.str();
    const auto start = text.find("\\draw[draw=red!80!black,fill=red!8!fsBackground]");
    ASSERT_NE(start, std::string::npos);
    const auto end = text.find("};\n", start);
    ASSERT_NE(end, std::string::npos);
    // Compare dimensions after the compositor's fixed-point normalization.
    const auto Scaled = [](const std::string& value, double basis) {
      return static_cast<long long>(std::round(std::round(std::stod(value) * 65536) * basis / 65536));
    };
    source << CIRCUIT_PICTURE_START << '\n'
           << "\\draw[decorate,decoration={zigzag,segment length=3pt,amplitude=0.6pt}] (0pt,0pt) rectangle ("
           << Scaled(width, 2051159) << "sp," << Scaled(height, -1771440) << "sp);\n"
           << text.substr(start, end - start)
           << "\\pgfgetpath\\outline\\immediate\\write\\candidate{\\meaning\\outline}};\n\\end{tikzpicture}\n";
  }
  source << "\\immediate\\closeout\\reference\\immediate\\closeout\\candidate\\end{document}\n";
  std::ofstream(scratch.directory / "outline.tex") << source.str();
  ASSERT_EQ(
      RunShellCommand(
          "cd '" + scratch.directory.string() +
          "' && pdflatex -interaction=nonstopmode -halt-on-error outline.tex >outline.log 2>&1"),
      0);
  const auto ReadContents = [](const auto& path) {
    std::ifstream input(path);
    return std::string(std::istreambuf_iterator<char>(input), {});
  };
  EXPECT_TRUE(
      ReadContents(scratch.directory / "reference.points") == ReadContents(scratch.directory / "candidate.points"))
      << "Precomputed enclosure path differs from the normalized PGF reference";
}

////////////////////////////////////////////////////////////
/// @brief A batch of one direct and one fallback page assembles natively into a nonempty PDF with resolved metrics,
///        leaves no atlas or partial files, and rejects an output that names a missing page.
////////////////////////////////////////////////////////////
TEST(CircuitPdfTest, NativeBatchPreservesMixedPagesAndAssembles) {
  const auto root = std::filesystem::absolute(GetTestResultsPath() / "NativeCircuitPdfTemporaryAtlas");
  for (const bool dark : {false, true}) {
    const auto directory = root / (dark ? "dark" : "light");
    std::filesystem::create_directories(directory);
    const auto numeric = TestCircuitPdfPage(
        "\\node[anchor=east] at (0,0) {(0)};\n"
        "\\node[draw=fsForeground,fill=fsBackground] at (1,0) {H};\n");
    const auto complex = TestCircuitPdfPage("\\begin{scope}\\node at (1,0) {Control};\\end{scope}\n");
    std::ostringstream header;
    header << "\\documentclass[multi=circuitpage,border=0pt]{standalone}\n\\usepackage{tikz}\n"
           << "\\pgfdeclarelayer{wires}\\pgfsetlayers{wires,main}\n\\newenvironment{circuitpage}{}{}\n";
    WriteLatexTheme(header, dark);
    header << "\\begin{document}\n";
    std::ofstream out(directory / "pages.tex");
    EXPECT_EQ(WriteCircuitPdfBatch(out, header.str(), {numeric, complex}), 1U);
    out.close();
    ASSERT_TRUE(RenderNativeCircuitBatch(directory, {{directory / "assembled.pdf", {1, 0}}}));
    EXPECT_FALSE(std::filesystem::exists(directory / "atlas.pdf"));
    EXPECT_FALSE(std::filesystem::exists(directory / "atlas.tex"));
    EXPECT_GT(std::filesystem::file_size(directory / "resolved.metrics"), 0U);
    EXPECT_GT(std::filesystem::file_size(directory / "assembled.pdf"), 100U);
    EXPECT_FALSE(std::filesystem::exists(directory / "assembled.pdf.part"));
    EXPECT_THROW(RenderNativeCircuitBatch(directory, {{directory / "invalid.pdf", {99}}}), std::runtime_error);
  }
}

////////////////////////////////////////////////////////////
/// @brief Concurrent batches that request the same symbols in different orders share artwork: each theme's symbol
///        widths agree across batches, and the short label is narrower than the long one.
////////////////////////////////////////////////////////////
TEST(CircuitPdfTest, NativeSymbolsShareArtworkAcrossConcurrentReorderedBatches) {
  const auto root = std::filesystem::absolute(GetTestResultsPath() / "NativeSharedSymbolsMemory");
  std::vector<std::future<double>> jobs;
  for (std::size_t i = 0; i < 8; ++i) {
    jobs.push_back(std::async(std::launch::async, [&, i] {
      const auto directory = root / std::to_string(i);
      std::filesystem::create_directories(directory);
      const std::string shortLabel = "H", longLabel = "Long label";
      std::string drawing = "\\node[draw=fsForeground] at (1,0) {" + ((i % 2 == 0) ? shortLabel : longLabel) +
          "};\n"
          "\\node[draw=fsForeground] at (2,0) {" +
          ((i % 2 == 0) ? longLabel : shortLabel) + "};\n";
      // More than one atlas chunk, requested in different orders concurrently.
      for (std::size_t symbol = 0; symbol < 33; ++symbol) {
        const auto label = ((i % 2 == 0) ? symbol : 32 - symbol);
        drawing +=
            "\\node[draw=fsForeground] at (3," + std::to_string(symbol) + ") {Chunk " + std::to_string(label) + "};\n";
      }
      const auto page = TestCircuitPdfPage(drawing);
      std::ostringstream header;
      header << "\\documentclass[multi=circuitpage,border=0pt]{standalone}\n\\usepackage{tikz}\n"
             << "\\pgfdeclarelayer{wires}\\pgfsetlayers{wires,main}\n\\newenvironment{circuitpage}{}{}\n";
      WriteLatexTheme(header, i >= 4);
      header << "\\begin{document}\n";
      std::ostringstream source;
      const auto first = TestCircuitPdfPage("\\begin{scope}\\node at (1,0) {First fallback};\\end{scope}\n");
      const auto second = TestCircuitPdfPage("\\begin{scope}\\node at (1,0) {Second fallback};\\end{scope}\n");
      WriteCircuitPdfBatch(
          source, header.str(), {page, ((i % 2 == 0) ? first : second), ((i % 2 == 0) ? second : first)});
      if (!RenderNativeCircuitBatch(directory, {{directory / "circuit.pdf", {0, 1, 2, 0}}}, source.str())) {
        throw std::runtime_error("Native test unexpectedly fell back.");
      }
      if (std::filesystem::exists(directory / "pages.tex")) {
        throw std::runtime_error("In-memory rendering unexpectedly requires a page source file.");
      }
      std::ifstream dimensions(directory / "resolved.metrics");
      std::string name;
      double value;
      while (dimensions >> name >> value) {
        if (name == "sw0") {
          return value;
        }
      }
      throw std::runtime_error("Missing remapped symbol width.");
    }));
  }
  std::vector<double> widths;
  for (auto& job : jobs) {
    widths.push_back(job.get());
  }
  for (std::size_t i = 0; i < widths.size(); i += 2) {
    EXPECT_LT(widths[i], widths[i + 1]);
    EXPECT_DOUBLE_EQ(widths[0], widths[i]);
    EXPECT_DOUBLE_EQ(widths[1], widths[i + 1]);
  }
}

////////////////////////////////////////////////////////////
/// @brief The fallback-page cache reuses a compiled page only for identical content and theme: a repeated request
///        compiles nothing, while changed content or a changed theme compiles one page.
////////////////////////////////////////////////////////////
TEST(CircuitPdfTest, NativeFallbackCacheReusesOnlyMatchingContentAndTheme) {
  const auto root = std::filesystem::absolute(GetTestResultsPath() / "NativeSharedFallback");
  std::filesystem::remove_all(root);
  // Compiled fallback pages are cached for the whole process and keyed by their source, so a run-specific comment in
  // the preamble keeps earlier runs in this process from supplying the first compilation.
  static std::size_t invocation = 0;
  const std::string runComment = "% Fallback cache test " + std::to_string(++invocation) + "\n";
  for (std::size_t i = 0; i < 4; ++i) {
    const auto directory = root / std::to_string(i);
    std::filesystem::create_directories(directory);
    std::ostringstream header;
    header << "\\documentclass[multi=circuitpage,border=0pt]{standalone}\n\\usepackage{tikz}\n"
           << "\\pgfdeclarelayer{wires}\\pgfsetlayers{wires,main}\n\\newenvironment{circuitpage}{}{}\n"
           << runComment;
    WriteLatexTheme(header, i == 3);
    header << "\\begin{document}\n";
    const auto numeric = TestCircuitPdfPage("\\node[draw=fsForeground] at (1,0) {H};\n");
    const auto fallback = TestCircuitPdfPage(
        "\\begin{scope}\\node at (1,0) {" + std::string((i == 2) ? "Changed content" : "Original content") +
        "};\\end{scope}\n");
    std::ostringstream source;
    ASSERT_EQ(WriteCircuitPdfBatch(source, header.str(), {numeric, fallback, fallback}), 1U);
    // The second request has identical artwork. Content and theme changes must
    // instead compile a new page; duplicates within each request still share it.
    LOGGING = Logging::INFO;
    testing::internal::CaptureStdout();
    EXPECT_NO_THROW(EXPECT_TRUE(RenderNativeCircuitBatch(directory, {}, source.str())));
    const auto log = testing::internal::GetCapturedStdout();
    EXPECT_NE(
        log.find("2 fallback pages (" + std::string((i == 1) ? "0" : "1") + " newly compiled)"), std::string::npos)
        << log;
    if (i == 1) {
      EXPECT_NE(log.find("atlas worker 0 s"), std::string::npos) << log;
    }
    EXPECT_GT(std::filesystem::file_size(directory / "pages.pdf"), 100U);
  }
}

////////////////////////////////////////////////////////////
/// @brief A repeated page reproduces the first copy's PDF artwork streams in both themes; a page with other offsets
///        and styles does not.
////////////////////////////////////////////////////////////
TEST(CircuitPdfTest, NativeGeometryRetainsOffsetsStylesAndTheme) {
  const auto root = std::filesystem::absolute(GetTestResultsPath() / "NativeGeometryReuse");
  for (const bool dark : {false, true}) {
    std::ostringstream header;
    header << "\\documentclass[multi=circuitpage,border=0pt]{standalone}\n\\usepackage{tikz}\n"
           << "\\pgfdeclarelayer{wires}\\pgfsetlayers{wires,main}\n\\newenvironment{circuitpage}{}{}\n";
    WriteLatexTheme(header, dark);
    header << "\\begin{document}\n";
    const std::string repeated = TestCircuitPdfPage(
        "\\node[draw=fsForeground,fill=fsBackground] at (1,0) {H};\n"
        "\\draw[densely dashed,fsGrid] (0.5,-1) -- (0.5,1);\n");
    const std::string shifted = TestCircuitPdfPage(
        "\\node[draw=fsForeground,fill=fsBackground] at (-2,-1) {X};\n"
        "\\draw[fsWire,dashed] (0.5,-1) -- (0.5,1);\n");
    std::ostringstream source;
    ASSERT_EQ(WriteCircuitPdfBatch(source, header.str(), {repeated, shifted, repeated}), 3U);
    const auto directory = root / (dark ? "dark" : "light");
    std::filesystem::create_directories(directory);
    ASSERT_TRUE(RenderNativeCircuitBatch(
        directory,
        {{directory / "first.pdf", {0}}, {directory / "shifted.pdf", {1}}, {directory / "reused.pdf", {2}}},
        source.str()));
    const auto ReadContents = [](const auto& path) {
      std::ifstream file(path, std::ios::binary);
      return std::string(std::istreambuf_iterator<char>(file), {});
    };
    // Both copies share resolved geometry, but each page retains its own transform.
    // Compare artwork streams, excluding packed metadata and cross-reference
    // streams whose timestamps/offsets can differ across a second boundary.
    const auto Streams = [](const std::string& pdf) {
      std::vector<std::string> result;
      std::size_t pos = 0;
      while ((pos = pdf.find("stream\n", pos)) != std::string::npos) {
        const auto object = pdf.rfind(" obj", pos);
        const auto dictionary = pdf.substr(object, pos - object);
        pos += 7;
        const auto end = pdf.find("endstream", pos);
        if (end == std::string::npos) {
          break;
        }
        if ((dictionary.find("/Type /ObjStm") == std::string::npos) &&
            (dictionary.find("/Type /XRef") == std::string::npos)) {
          result.push_back(pdf.substr(pos, end - pos));
        }
        pos = end + 9;
      }
      return result;
    };
    const auto first = Streams(ReadContents(directory / "first.pdf"));
    ASSERT_FALSE(first.empty());
    EXPECT_EQ(first, Streams(ReadContents(directory / "reused.pdf")));
    EXPECT_NE(first, Streams(ReadContents(directory / "shifted.pdf")));
  }
}

////////////////////////////////////////////////////////////
/// @brief Keeps diagnostic artifacts when native atlas generation fails.
////////////////////////////////////////////////////////////
TEST(CircuitPdfTest, NativeFailureRetainsAtlasDiagnostics) {
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "NativeCircuitPdfFailure");
  std::filesystem::create_directories(directory);
  std::ostringstream header;
  header << "\\documentclass[multi=circuitpage,border=0pt]{standalone}\n\\usepackage{tikz}\n"
         << "\\pgfdeclarelayer{wires}\\pgfsetlayers{wires,main}\n\\newenvironment{circuitpage}{}{}\n";
  WriteLatexTheme(header, false);
  header << "\\begin{document}\n";
  std::ostringstream source;
  ASSERT_EQ(
      WriteCircuitPdfBatch(
          source,
          header.str(),
          {TestCircuitPdfPage("\\node[draw=fsForeground] at (1,0) {\\UndefinedFaultSimTestCommand};\n")}),
      1U);
  EXPECT_THROW(RenderNativeCircuitBatch(directory, {}, source.str()), std::runtime_error);
  EXPECT_GT(std::filesystem::file_size(directory / "atlas.tex"), 0U);
  EXPECT_GT(std::filesystem::file_size(directory / "renderer.log"), 0U);
  EXPECT_FALSE(std::filesystem::exists(directory / "pages.pdf"));
  std::ostringstream fallback;
  ASSERT_EQ(
      WriteCircuitPdfBatch(
          fallback,
          header.str(),
          {TestCircuitPdfPage("\\node[draw=fsForeground] at (1,0) {H};\n"),
           TestCircuitPdfPage("\\begin{scope}\\UndefinedFaultSimFallbackCommand\\end{scope}\n")}),
      1U);
  // Remove failed producers so subsequent requests can retry compilation.
  for (int attempt = 0; attempt < 2; ++attempt) {
    std::filesystem::remove(directory / "atlas.tex");
    EXPECT_THROW(RenderNativeCircuitBatch(directory, {}, fallback.str()), std::runtime_error);
    EXPECT_GT(std::filesystem::file_size(directory / "atlas.tex"), 0U);
  }
}
