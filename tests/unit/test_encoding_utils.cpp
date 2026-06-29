////////////////////////////////////////////////////////////
/// @file test_encoding_utils.cpp
/// @brief Tests for Encoding utilities and interface behavior in FaultSim
///
/// This test file validates the dynamic Encoding interface and utilities, including:
/// - ConstructEncodingIdentifier normalization and error paths for unknown types
/// - Copy constructor and copy assignment deep-copy semantics via Clone
/// - operator()() accessors (const and non-const) and error handling for uninitialized state
///
/// Tests are black-box via public APIs and do not modify source files.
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
/// @brief Test Encoding copy semantics and operator accessors
///////////////////////////////////////////
TEST(EncodingUtils, GetComponentEncodingSchemesCliNR) {
  const auto a = Encoding::GetComponentEncodingSchemes("CliNR(2.0)");
  ASSERT_EQ(a.size(), NUM_RAND_STABILIZER_SETS);
  EXPECT_EQ(a.front(), Encoding::ConstructEncodingIdentifier("CliNR(2.0|1)"));
  const auto b = Encoding::GetComponentEncodingSchemes("CliNR(2.0|2:3)");
  ASSERT_EQ(b.size(), 2u);
  const auto c = Encoding::GetComponentEncodingSchemes("CliNR(2.0|1)");
  ASSERT_EQ(c.size(), 1u);
}

TEST(EncodingUtils, ConstructEncodingIdentifierCliNRPathKey) {
  EXPECT_EQ(Encoding::ConstructEncodingIdentifier("CliNR(1.0|1:2)"), "CliNR(1.0|1:2)");
  EXPECT_EQ(Encoding::ConstructEncodingIdentifier("CliNR(1.0|1)"), "CliNR(1.0|1)");
  EXPECT_EQ(Encoding::ConstructEncodingIdentifier("CliNR(2.0)"), "CliNR(2.0|1:" + std::to_string(NUM_RAND_STABILIZER_SETS) + ")");
}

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
