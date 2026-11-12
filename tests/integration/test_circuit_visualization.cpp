////////////////////////////////////////////////////////////
/// @file test_circuit_visualization.cpp
/// @brief Bell circuit and spacetime export and conceptual noise-label integration tests.
///
/// Bell examples use GetTestResultsPath()/BellPair. Outputs persist for inspection;
/// tests check that the files exist. Visual appearance requires separate review.
/// Conceptual noise labels are checked on localized two-wire fixtures.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/CircuitTrace.hpp>
#include <Simulation/Visualization/CircuitVisualization.hpp>

#include <filesystem>
#include <gtest/gtest.h>
#include <set>
#include <sstream>
#include <string>
#include <test_paths.hpp>
#include <unordered_map>

////////////////////////////////////////////////////////////
/// @brief Exports Bell conceptual and surface-spacetime diagrams through the public circuit application programming
///        interface (API).
///
/// Checks a None Portable Document Format (PDF) and surface d=3 mesh, PDF, Portable Network Graphics (PNG) and
/// USDA (Universal Scene Description, text form) outputs using CodeCapacity with ideal preparation and fidelity
/// readout.
////////////////////////////////////////////////////////////
TEST(BellPairVisualization, ConceptualAndSurfaceSpacetimeExports) {
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "BellPair");
  std::filesystem::create_directories(directory);
  for (const std::string encoding : {"None", "RotatedSurfaceCode(3)"}) {
    Circuit circuit(
        "BellPair(Phi+)",
        "Depolarizing[CodeCapacity]",
        {0, 0, 1},
        "ChannelInfidelity(WRST)",
        encoding,
        {(encoding == "None") ? NATIVE_DECODER_IDENTIFIER : "MWPM"},
        "StabilizerState",
        false);
    const auto description =
        circuit().encoding().DescribeCircuit(circuit().GetCircuitIdentifier(), circuit().noise, "StabilizerState");
    if (encoding == "None") {
      RenderConceptualCircuit(description, directory / "None", false);
      EXPECT_TRUE(std::filesystem::exists(directory / "None" / "circuit.pdf"));
    } else {
      const auto prefix = directory / "SurfaceBell";
      EXPECT_FALSE(BuildCircuitSpacetimeMesh(description).empty());
      RenderCircuitSpacetime(description, prefix, false);
      for (const std::string extension : {".pdf", ".png", ".usda"}) {
        ASSERT_TRUE(std::filesystem::exists(prefix.string() + extension));
        EXPECT_GT(std::filesystem::file_size(prefix.string() + extension), 0U);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Conceptual noise labels reflect only meaningful channel and strength differences.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, ConceptualNoiseLabelsReflectOnlyMeaningfulChannelAndStrengthDifferences) {
  ////////////////////////////////////////////////////////////
  /// @brief Writes a localization fixture with separate H and I noise choices.
  ///
  /// Writes `filename` with `hChannel`/`hStrength` for H locations and
  /// `iChannel`/`iStrength` for I locations. Strengths are relative physical-metric
  /// multipliers. Returns the written fixture path.
  ////////////////////////////////////////////////////////////
  const auto WriteNoiseFile = [](const std::string& filename,
                                 const std::string& hChannel,
                                 double hStrength,
                                 const std::string& iChannel,
                                 double iStrength) {
    std::ostringstream config;
    config << "{\n"
           << "  \"useTwoQubitChannels\": false,\n"
           << "  \"relativePhysicalMetricValues\": true,\n"
           << "  \"logicalNoise\": {\n"
           << "    \"gates\": \"NONE\",\n"
           << "    \"initialization\": false,\n"
           << "    \"measurement\": false\n"
           << "  },\n"
           << "  \"physicalNoise\": [\n"
           << "    { \"gateType\": \"H\", \"channel\": \"" << hChannel << "\", \"channelInfidelity\": " << hStrength
           << " },\n"
           << "    { \"gateType\": \"I\", \"channel\": \"" << iChannel << "\", \"channelInfidelity\": " << iStrength
           << " }\n"
           << "  ]\n"
           << "}\n";
    return WriteTestNoiseConfigFile(filename, config.str());
  };

  ////////////////////////////////////////////////////////////
  /// @brief Initializes a two-wire fixture and derives its conceptual noise labels.
  ///
  /// Reads the localization fixture at `noiseFile` and returns conceptual noise
  /// sites for the H and I operations.
  ////////////////////////////////////////////////////////////
  const auto BuildSites = [](const std::string& noiseFile) {
    const CircuitLayout layout = {{{"H", {{0}}}, {"I", {{1}}}}};
    const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"ConceptualLabels", layout}};
    const CircuitConfigurationMap initializationObservableConfigs = {
        {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "ConceptualLabels"}}}};
    Noise noise(noiseFile, {1e-3, 1e-3, 1});
    Encoding encoding("None");
    encoding().Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false);
    noise.localization().Initialize(encoding, noise);
    return BuildConceptualNoiseSites(noise);
  };

  const std::string uniformFile =
      WriteNoiseFile("conceptual_uniform_channel.json", "Depolarizing", 1.0, "Depolarizing", 1.0);
  const std::string multiChannelFile =
      WriteNoiseFile("conceptual_multiple_channels.json", "Depolarizing", 1.0, "Unitary(X)", 1.0);
  const std::string relativeStrengthFile =
      WriteNoiseFile("conceptual_relative_strengths.json", "Depolarizing", 1.0, "Depolarizing", 0.5);
  const std::string combinedFile =
      WriteNoiseFile("conceptual_channels_and_strengths.json", "Depolarizing", 1.0, "Unitary(X)", 0.5);

  const auto uniformSites = BuildSites(uniformFile);
  const auto multiChannelSites = BuildSites(multiChannelFile);
  const auto relativeStrengthSites = BuildSites(relativeStrengthFile);
  const auto combinedSites = BuildSites(combinedFile);
  std::filesystem::remove(uniformFile);
  std::filesystem::remove(multiChannelFile);
  std::filesystem::remove(relativeStrengthFile);
  std::filesystem::remove(combinedFile);

  ASSERT_EQ(uniformSites.size(), 2u);
  for (const ConceptualNoiseSite& site : uniformSites) {
    EXPECT_EQ(site.label, "\\mathcal{N}");
  }

  ASSERT_EQ(multiChannelSites.size(), 2u);
  std::set<std::string> multiChannelLabels;
  for (const ConceptualNoiseSite& site : multiChannelSites) {
    multiChannelLabels.insert(site.label);
    EXPECT_EQ(site.label.find("r="), std::string::npos);
  }
  const std::set<std::string> expectedChannelLabels = {"\\mathcal{N}_{0}", "\\mathcal{N}_{1}"};
  EXPECT_EQ(multiChannelLabels, expectedChannelLabels);

  ASSERT_EQ(relativeStrengthSites.size(), 2u);
  std::unordered_map<std::string, std::string> relativeLabelByOperation;
  for (const ConceptualNoiseSite& site : relativeStrengthSites) {
    relativeLabelByOperation[site.location.operationType] = site.label;
    EXPECT_EQ(site.label.find("_{"), std::string::npos);
  }
  EXPECT_EQ(relativeLabelByOperation.at("H"), "\\mathcal{N}^{(r=1)}");
  EXPECT_EQ(relativeLabelByOperation.at("I"), "\\mathcal{N}^{(r=0.5)}");

  std::set<std::string> combinedLabels;
  for (const ConceptualNoiseSite& site : combinedSites) {
    combinedLabels.insert(site.label);
  }
  const std::set<std::string> expectedCombinedLabels = {"\\mathcal{N}_{0}^{(r=1)}", "\\mathcal{N}_{1}^{(r=0.5)}"};
  EXPECT_EQ(combinedLabels, expectedCombinedLabels);
}
