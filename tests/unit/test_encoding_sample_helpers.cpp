////////////////////////////////////////////////////////////
/// @file test_encoding_sample_helpers.cpp
/// @brief Tests for sample fidelity and unsigned-observable outcome products.
///
/// Checks the conversion of measured outcomes into fidelity indicators and Pauli outcome products,
/// including signs, random (±2) outcomes and multi-qubit products.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Encoding/None.hpp>

#include <gtest/gtest.h>

////////////////////////////////////////////////////////////
/// @brief Verifies compute sample fidelity all match.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleFidelityAllMatch) {
  None encoding("");
  const QubitCoordinates q0{0};
  const QubitCoordinates q1{1};

  PauliEigenstate initialization;
  initialization[q0] = {'Z', true};
  initialization[q1] = {'Z', false};

  const std::vector<QubitCoordinates> qubitsToCheck{q0, q1};
  const QubitOutcomes measurementRegister{
      {q0, 1},
      {q1, -1},
  };

  EXPECT_DOUBLE_EQ(encoding.ComputeSampleFidelity(initialization, qubitsToCheck, measurementRegister), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verifies compute sample fidelity mismatch.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleFidelityMismatch) {
  None encoding("");
  const QubitCoordinates q0{0};

  PauliEigenstate initialization;
  initialization[q0] = {'Z', true};

  const std::vector<QubitCoordinates> qubitsToCheck{q0};
  const QubitOutcomes measurementRegister{{q0, -1}};

  EXPECT_DOUBLE_EQ(encoding.ComputeSampleFidelity(initialization, qubitsToCheck, measurementRegister), 0.0);
}

////////////////////////////////////////////////////////////
/// @brief Random measurements contribute their sampled sign to joint survival.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleFidelityRandomOutcomeUsesSign) {
  None encoding("");
  const QubitCoordinates q0{0};
  const QubitCoordinates q1{1};

  PauliEigenstate initialization;
  initialization[q0] = {'Z', true};
  initialization[q1] = {'Z', true};

  const std::vector<QubitCoordinates> qubitsToCheck{q0, q1};
  const QubitOutcomes measurementRegister{
      {q0, 2},
      {q1, 1},
  };

  EXPECT_DOUBLE_EQ(encoding.ComputeSampleFidelity(initialization, qubitsToCheck, measurementRegister), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verifies compute sample fidelity missing qubit throws.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleFidelityMissingQubitThrows) {
  None encoding("");
  const QubitCoordinates q0{0};
  const QubitCoordinates qMissing{9};

  const PauliEigenstate initialization;
  const std::vector<QubitCoordinates> qubitsToCheck{qMissing};
  const QubitOutcomes measurementRegister{{q0, 1}};

  EXPECT_THROW(
      (void)encoding.ComputeSampleFidelity(initialization, qubitsToCheck, measurementRegister), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Verifies compute sample observable expectation positive product sample.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleObservableExpectationPositiveProductSample) {
  None encoding("");
  const QubitCoordinates q0{0};
  const QubitCoordinates q1{1};

  const PauliOperator observable{false, {{q0, 'Z'}, {q1, 'Z'}}};
  const QubitOutcomes measurementRegister{
      {q0, 1},
      {q1, 1},
  };

  EXPECT_DOUBLE_EQ(encoding.ComputeSampleObservableExpectation(observable, measurementRegister), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verifies compute sample observable expectation positive product sample ignores observable sign.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleObservableExpectationPositiveProductSampleIgnoresObservableSign) {
  None encoding("");
  const QubitCoordinates q0{0};
  const QubitCoordinates q1{1};

  const PauliOperator observable{true, {{q0, 'Z'}, {q1, 'Z'}}};
  const QubitOutcomes measurementRegister{
      {q0, 1},
      {q1, 1},
  };

  EXPECT_DOUBLE_EQ(encoding.ComputeSampleObservableExpectation(observable, measurementRegister), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verifies compute sample observable expectation negative product sample ignores random magnitude.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleObservableExpectationNegativeProductSampleIgnoresRandomMagnitude) {
  None encoding("");
  const QubitCoordinates q0{0};
  const QubitCoordinates q1{1};

  const PauliOperator observable{false, {{q0, 'Z'}, {q1, 'Z'}}};
  const QubitOutcomes measurementRegister{
      {q0, 2},
      {q1, -1},
  };

  EXPECT_DOUBLE_EQ(encoding.ComputeSampleObservableExpectation(observable, measurementRegister), -1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verifies compute sample observable expectation missing support qubit throws.
////////////////////////////////////////////////////////////
TEST(EncodingSampleHelpers, ComputeSampleObservableExpectationMissingSupportQubitThrows) {
  None encoding("");
  const QubitCoordinates q0{0};
  const QubitCoordinates q1{1};

  const PauliOperator observable{false, {{q0, 'Z'}, {q1, 'Z'}}};
  const QubitOutcomes measurementRegister{{q0, 1}};

  EXPECT_THROW((void)encoding.ComputeSampleObservableExpectation(observable, measurementRegister), std::runtime_error);
}
