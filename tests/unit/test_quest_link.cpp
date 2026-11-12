////////////////////////////////////////////////////////////
/// @file test_quest_link.cpp
/// @brief Smoke test that FaultSim links against the Quantum Exact Simulation Toolkit (QuEST), fetched with
///        FetchContent.
///
/// Creates a small QuEST-backed state to verify that the configured dependency
/// links and runs through the test executable. Detailed backend behavior is
/// covered by the statevector and density-matrix suites.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <quest.h>

////////////////////////////////////////////////////////////
/// @brief QuEST environment initialises and supports a minimal register.
////////////////////////////////////////////////////////////
TEST(QuestLinkTest, InitAndCreateQureg) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  EXPECT_EQ(isQuESTEnvInit(), 1);
  Qureg qureg = createQureg(1);
  EXPECT_EQ(qureg.numQubits, 1);
  destroyQureg(qureg);
  EXPECT_EQ(isQuESTEnvInit(), 1);
}
