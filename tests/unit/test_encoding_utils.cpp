////////////////////////////////////////////////////////////
/// @file test_encoding_utils.cpp
/// @brief Tests for Encoding utilities and interface behavior in FaultSim
///
/// This test file checks the dynamic Encoding interface and utilities, including:
/// - ConstructEncodingIdentifier normalization and error paths for unknown types
/// - Parent encoding expansion over subcircuit counts and stabilizer indices
/// - Access to copied encodings through const and non-const operator() overloads
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Encoding/CliNR.hpp>
#include <Simulation/Encoding/Encoding.hpp>

///////////////////////////////////////////
/// @brief Test Encoding identifier construction and errors
///////////////////////////////////////////
TEST(EncodingUtils, ConstructIdentifierAndErrors) {
  // Known encodings
  EXPECT_NO_THROW({ (void)Encoding::ConstructEncodingIdentifier("None"); });
  EXPECT_NO_THROW({ (void)Encoding::ConstructEncodingIdentifier("CliNR(1.0)"); });

  // Unknown encoding should throw
  EXPECT_THROW({ (void)Encoding::ConstructEncodingIdentifier("Unknown(1)"); }, std::invalid_argument);
}

///////////////////////////////////////////
/// @brief Verify parent CliNR expansion and preservation of concrete identifiers.
///////////////////////////////////////////
TEST(EncodingUtils, GetComponentEncodingSchemesCliNR) {
  const std::tuple<double, double, std::size_t> noiseRange{1e-4, 1e-2, 3};
  const auto a = Encoding::GetComponentEncodingSchemes(
      "CliNR(2.0)",
      "Memory(+Z|+Z)",
      noiseRange);
  ASSERT_EQ(a.size(), NUM_RAND_STABILIZER_SETS);
  EXPECT_EQ(a.front(), Encoding::ConstructEncodingIdentifier("CliNR(1|1)"));
  const auto b = Encoding::GetComponentEncodingSchemes(
      "CliNR(2.0|2:3)",
      "Memory(+Z|+Z)",
      noiseRange);
  ASSERT_EQ(b.size(), 2u);
  const auto c = Encoding::GetComponentEncodingSchemes(
      "CliNR(2|1)",
      "Memory(+Z|+Z)",
      noiseRange);
  ASSERT_EQ(c.size(), 1u);
  EXPECT_EQ(c.front(), "CliNR(2|1)");
  const auto overlappingParent = Encoding::GetComponentEncodingSchemes(
      "CliNR(4.0|1:5)",
      "Memory(+Z|+Z)",
      noiseRange);
  EXPECT_EQ(a, overlappingParent);

  const auto endpointResolved = CliNR::GetComponentEncodingSchemes(
      "2.0|1:2",
      2,
      120,
      {0.1, 0.3, 2});
  EXPECT_EQ(
      endpointResolved,
      (std::vector<std::string>{
          "CliNR(1|1)", "CliNR(1|2)",
          "CliNR(2|1)", "CliNR(2|2)",
          "CliNR(3|1)", "CliNR(3|2)"}));
}

////////////////////////////////////////////////////////////
/// @brief Verify CliNR identifier normalization and invalid-attribute rejection.
////////////////////////////////////////////////////////////
TEST(EncodingUtils, ConstructEncodingIdentifierCliNRNormalizesAndRejectsInvalidAttributes) {
  EXPECT_EQ(Encoding::ConstructEncodingIdentifier("CliNR(1.0|1:2)"), "CliNR(1.0|1:2)");
  EXPECT_EQ(Encoding::ConstructEncodingIdentifier("CliNR(1.0|1:1)"), "CliNR(1.0|1:1)");
  EXPECT_EQ(Encoding::ConstructEncodingIdentifier("CliNR(1.0|1)"), "CliNR(1|1)");
  EXPECT_EQ(Encoding::ConstructEncodingIdentifier("CliNR(2.0)"), "CliNR(2.0|1:" + std::to_string(NUM_RAND_STABILIZER_SETS) + ")");
  EXPECT_THROW(
      Encoding::ConstructEncodingIdentifier("CliNR(2.5|1)"),
      std::invalid_argument);
  EXPECT_THROW(
      Encoding::ConstructEncodingIdentifier("CliNR(0|1)"),
      std::invalid_argument);
  EXPECT_THROW(
      Encoding::ConstructEncodingIdentifier("CliNR(2|3:2)"),
      std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verify copy and operator access.
////////////////////////////////////////////////////////////
TEST(EncodingUtils, CopyAndOperatorAccess) {
  // Construct a concrete encoding to allow operator() access
  Encoding encA("None");

  // Copy construct and assign
  Encoding encB(encA);
  Encoding encC("None");
  encC = encA;

  // operator() access works for both
  EXPECT_NO_THROW({ (void)encA(); });
  EXPECT_NO_THROW({ (void)encB(); });
  EXPECT_NO_THROW({ (void)encC(); });

  // const operator() access
  const Encoding encConst("None");
  EXPECT_NO_THROW({ (void)encConst(); });
}
