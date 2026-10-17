////////////////////////////////////////////////////////////
/// @file test_encoding_sample_helpers.cpp
/// @brief Tests for sample fidelity and unsigned-observable outcome products.
///
/// Checks the conversion of measured outcomes into fidelity and unsigned
/// projector products. The cases exercise signs and multi-qubit products rather
/// than treating every random measurement as a single one-half contribution.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Encoding/None.hpp>

#include <gtest/gtest.h>
#include <unordered_map>

////////////////////////////////////////////////////////////
/// @brief Verify compute sample fidelity all match.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleFidelity_allMatch) {
  None encoding("", "StabilizerState");
  const QubitCoordinates q0{0};
  const QubitCoordinates q1{1};

  PauliEigenstate initialization;
  initialization[q0] = {'Z', true};
  initialization[q1] = {'Z', false};

  const std::vector<QubitCoordinates> qubitsToCheck{q0, q1};
  const std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>> measurementRegister{
      {q0, 1},
      {q1, -1},
  };

  EXPECT_DOUBLE_EQ(encoding.ComputeSampleFidelity(initialization, qubitsToCheck, measurementRegister), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verify compute sample fidelity mismatch.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleFidelity_mismatch) {
  None encoding("", "StabilizerState");
  const QubitCoordinates q0{0};

  PauliEigenstate initialization;
  initialization[q0] = {'Z', true};

  const std::vector<QubitCoordinates> qubitsToCheck{q0};
  const std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>> measurementRegister{{q0, -1}};

  EXPECT_DOUBLE_EQ(encoding.ComputeSampleFidelity(initialization, qubitsToCheck, measurementRegister), 0.0);
}

////////////////////////////////////////////////////////////
/// @brief Random measurements contribute their sampled sign to joint survival.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleFidelity_randomOutcomeUsesSign) {
  None encoding("", "StabilizerState");
  const QubitCoordinates q0{0};
  const QubitCoordinates q1{1};

  PauliEigenstate initialization;
  initialization[q0] = {'Z', true};
  initialization[q1] = {'Z', true};

  const std::vector<QubitCoordinates> qubitsToCheck{q0, q1};
  const std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>> measurementRegister{
      {q0, 2},
      {q1, 1},
  };

  EXPECT_DOUBLE_EQ(encoding.ComputeSampleFidelity(initialization, qubitsToCheck, measurementRegister), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verify compute sample fidelity missing qubit throws.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleFidelity_missingQubitThrows) {
  None encoding("", "StabilizerState");
  const QubitCoordinates q0{0};
  const QubitCoordinates qMissing{9};

  const PauliEigenstate initialization;
  const std::vector<QubitCoordinates> qubitsToCheck{qMissing};
  const std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>> measurementRegister{{q0, 1}};

  EXPECT_THROW(
      (void)encoding.ComputeSampleFidelity(initialization, qubitsToCheck, measurementRegister), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Verify compute sample observable expectation positive product sample.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleObservableExpectation_positiveProductSample) {
  None encoding("", "StabilizerState");
  const QubitCoordinates q0{0};
  const QubitCoordinates q1{1};

  const PauliOperator observable{false, {{q0, 'Z'}, {q1, 'Z'}}};
  const std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>> measurementRegister{
      {q0, 1},
      {q1, 1},
  };

  EXPECT_DOUBLE_EQ(encoding.ComputeSampleObservableExpectation(observable, measurementRegister), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verify compute sample observable expectation positive product sample ignores observable sign.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleObservableExpectation_positiveProductSampleIgnoresObservableSign) {
  None encoding("", "StabilizerState");
  const QubitCoordinates q0{0};
  const QubitCoordinates q1{1};

  const PauliOperator observable{true, {{q0, 'Z'}, {q1, 'Z'}}};
  const std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>> measurementRegister{
      {q0, 1},
      {q1, 1},
  };

  EXPECT_DOUBLE_EQ(encoding.ComputeSampleObservableExpectation(observable, measurementRegister), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verify compute sample observable expectation negative product sample ignores random magnitude.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleObservableExpectation_negativeProductSampleIgnoresRandomMagnitude) {
  None encoding("", "StabilizerState");
  const QubitCoordinates q0{0};
  const QubitCoordinates q1{1};

  const PauliOperator observable{false, {{q0, 'Z'}, {q1, 'Z'}}};
  const std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>> measurementRegister{
      {q0, 2},
      {q1, -1},
  };

  EXPECT_DOUBLE_EQ(encoding.ComputeSampleObservableExpectation(observable, measurementRegister), -1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verify compute sample observable expectation missing support qubit throws.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleObservableExpectation_missingSupportQubitThrows) {
  None encoding("", "StabilizerState");
  const QubitCoordinates q0{0};
  const QubitCoordinates q1{1};

  const PauliOperator observable{false, {{q0, 'Z'}, {q1, 'Z'}}};
  const std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>> measurementRegister{{q0, 1}};

  EXPECT_THROW((void)encoding.ComputeSampleObservableExpectation(observable, measurementRegister), std::runtime_error);
}
