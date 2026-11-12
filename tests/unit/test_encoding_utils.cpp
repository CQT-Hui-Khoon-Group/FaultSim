////////////////////////////////////////////////////////////
/// @file test_encoding_utils.cpp
/// @brief Checks Encoding identifier utilities and the Encoding wrapper's copy and access behavior.
///
/// This test file checks the dynamic Encoding interface and utilities, including:
/// - ConstructEncodingIdentifier normalization and error paths for unknown types
/// - Parent encoding expansion over subcircuit counts and stabilizer indices
/// - Code-distance sweep grouping by code family
/// - Access to copied encodings through const and non-const operator() overloads
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Encoding/CliNR.hpp>
#include <Simulation/Encoding/Encoding.hpp>

#include <gtest/gtest.h>
#include <string>

////////////////////////////////////////////////////////////
/// @brief ConstructEncodingIdentifier keeps None, expands a Clifford Noise Reduction (CliNR) subcircuit factor without
///        stabilizer indices to every random stabilizer set, and rejects an unknown encoding type.
////////////////////////////////////////////////////////////
TEST(EncodingUtils, ConstructIdentifierAndErrors) {
  EXPECT_EQ(Encoding::ConstructEncodingIdentifier("None"), "None");
  EXPECT_EQ(
      Encoding::ConstructEncodingIdentifier("CliNR(1.0)"),
      "CliNR(1.0|1:" + std::to_string(NUM_RAND_STABILIZER_SETS) + ")");

  EXPECT_THROW({ (void)Encoding::ConstructEncodingIdentifier("Unknown(1)"); }, std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Parent CliNR identifiers expand to their concrete components, and concrete identifiers are kept.
////////////////////////////////////////////////////////////
TEST(EncodingUtils, GetComponentEncodingSchemesCliNR) {
  const std::tuple<double, double, std::size_t> noiseRange{1e-4, 1e-2, 3};
  const auto a = Encoding::GetComponentEncodingSchemes("CliNR(2.0)", "Memory(+Z|+Z)", noiseRange);
  ASSERT_EQ(a.size(), NUM_RAND_STABILIZER_SETS);
  EXPECT_EQ(a.front(), Encoding::ConstructEncodingIdentifier("CliNR(1|1)"));
  const auto b = Encoding::GetComponentEncodingSchemes("CliNR(2.0|2:3)", "Memory(+Z|+Z)", noiseRange);
  ASSERT_EQ(b.size(), 2u);
  const auto c = Encoding::GetComponentEncodingSchemes("CliNR(2|1)", "Memory(+Z|+Z)", noiseRange);
  ASSERT_EQ(c.size(), 1u);
  EXPECT_EQ(c.front(), "CliNR(2|1)");
  const auto overlappingParent = Encoding::GetComponentEncodingSchemes("CliNR(4.0|1:5)", "Memory(+Z|+Z)", noiseRange);
  EXPECT_EQ(a, overlappingParent);

  const auto endpointResolved = CliNR::GetComponentEncodingSchemes("2.0|1:2", 2, 120, {0.1, 0.3, 2});
  EXPECT_EQ(
      endpointResolved,
      (std::vector<std::string>{"CliNR(1|1)", "CliNR(1|2)", "CliNR(2|1)", "CliNR(2|2)", "CliNR(3|1)", "CliNR(3|2)"}));
}

////////////////////////////////////////////////////////////
/// @brief CliNR identifiers are normalized, and invalid subcircuit factors or stabilizer ranges are rejected.
////////////////////////////////////////////////////////////
TEST(EncodingUtils, ConstructEncodingIdentifierCliNRNormalizesAndRejectsInvalidAttributes) {
  EXPECT_EQ(Encoding::ConstructEncodingIdentifier("CliNR(1.0|1:2)"), "CliNR(1.0|1:2)");
  EXPECT_EQ(Encoding::ConstructEncodingIdentifier("CliNR(1.0|1:1)"), "CliNR(1.0|1:1)");
  EXPECT_EQ(Encoding::ConstructEncodingIdentifier("CliNR(1.0|1)"), "CliNR(1|1)");
  EXPECT_EQ(
      Encoding::ConstructEncodingIdentifier("CliNR(2.0)"),
      "CliNR(2.0|1:" + std::to_string(NUM_RAND_STABILIZER_SETS) + ")");
  EXPECT_THROW(Encoding::ConstructEncodingIdentifier("CliNR(2.5|1)"), std::invalid_argument);
  EXPECT_THROW(Encoding::ConstructEncodingIdentifier("CliNR(0|1)"), std::invalid_argument);
  EXPECT_THROW(Encoding::ConstructEncodingIdentifier("CliNR(2|3:2)"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Code-distance sweeps group encodings by code family, including a written round count equal to the
///        distance, and reject encodings without a distance or an unsupported attribute.
////////////////////////////////////////////////////////////
TEST(EncodingUtils, GetRelevantEncodingInfoGroupsCodeFamiliesByDistance) {
  const std::vector<std::string> schemes = {
      "RotatedSurfaceCode(3)",
      "RotatedSurfaceCode(5)",
      "RepetitionCode(X|3)",
      "RepetitionCode(X|5)",
      "RepetitionCode(Z|3|4)",
      "RepetitionCode(Z|4|4)",
      "SteaneCode(1|3)",
      "FourTwoTwoCode(1)"};
  const auto [attribute, info] = Encoding::GetRelevantEncodingInfo(schemes, "Distance");
  const auto Id = [](const std::string& scheme) { return Encoding::ConstructEncodingIdentifier(scheme); };

  EXPECT_EQ(attribute, "Code Distance");
  ASSERT_EQ(info.size(), 5u);
  EXPECT_EQ(info.at("RotatedSurfaceCode").size(), 2u);
  EXPECT_DOUBLE_EQ(info.at("RotatedSurfaceCode").at(Id("RotatedSurfaceCode(3)")), 3.0);
  EXPECT_DOUBLE_EQ(info.at("RotatedSurfaceCode").at(Id("RotatedSurfaceCode(5)")), 5.0);
  EXPECT_EQ(info.at("RepetitionCode(X)").size(), 2u);
  EXPECT_DOUBLE_EQ(info.at("RepetitionCode(X)").at(Id("RepetitionCode(X|5)")), 5.0);
  EXPECT_EQ(info.at("RepetitionCode(Z|4)").size(), 2u);
  EXPECT_DOUBLE_EQ(info.at("RepetitionCode(Z|4)").at(Id("RepetitionCode(Z|3|4)")), 3.0);
  EXPECT_DOUBLE_EQ(info.at("RepetitionCode(Z|4)").at(Id("RepetitionCode(Z|4|4)")), 4.0);
  EXPECT_DOUBLE_EQ(info.at(Id("SteaneCode(1|3)")).at(Id("SteaneCode(1|3)")), 3.0);
  EXPECT_DOUBLE_EQ(info.at(Id("FourTwoTwoCode(1)")).at(Id("FourTwoTwoCode(1)")), 2.0);

  EXPECT_THROW((void)Encoding::GetRelevantEncodingInfo({"None"}, "Distance"), std::invalid_argument);
  EXPECT_THROW((void)Encoding::GetRelevantEncodingInfo(schemes, "QubitCount"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Copy construction and copy assignment give independent encodings of the copied type and identifier,
///        reached through the const and non-const operator() overloads.
////////////////////////////////////////////////////////////
TEST(EncodingUtils, CopyAndOperatorAccess) {
  Encoding encA("CliNR(2|1)");
  Encoding encB(encA);
  Encoding encC("None");
  encC = encA;

  for (const Encoding* copy : {&encB, &encC}) {
    const EncodingBase& copied = (*copy)();
    EXPECT_NE(&copied, &encA());
    EXPECT_NE(dynamic_cast<const CliNR*>(&copied), nullptr);
    EXPECT_EQ(copied.GetEncodingIdentifier(), "CliNR(2|1)");
  }

  const Encoding encConst("None");
  EXPECT_EQ(encConst().GetEncodingIdentifier(), "None");
}
