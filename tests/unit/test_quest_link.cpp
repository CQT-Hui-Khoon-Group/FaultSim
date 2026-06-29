////////////////////////////////////////////////////////////
/// @file test_quest_link.cpp
/// @brief Smoke test that FaultSim links against QuEST (FetchContent).
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>

#include <quest.h>

////////////////////////////////////////////////////////////
/// @test QuEST environment initialises and supports a minimal register.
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
