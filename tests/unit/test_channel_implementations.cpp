////////////////////////////////////////////////////////////
/// @file test_channel_implementations.cpp
/// @brief Tests for concrete noise channel implementations in FaultSim.
///
/// This test file checks the specific channel implementations including:
/// - Depolarizing channel with various parameter configurations
/// - Amplitude damping channel
/// - Unitary channel with different rotation axes
/// - Nonunitary channel with different parameters
/// - NonunitaryWithFixedRatios channel
/// - Channel parameter parsing and validation
/// - Channel-specific mathematical properties
///
/// The tests check parsing, Kraus/PTM construction, distribution generation, and selected
/// numerical properties through the public channel APIs.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Noise/Channel/Depolarizing.hpp>
#include <Simulation/Noise/Channel/AmplitudeDamping.hpp>
#include <Simulation/Noise/Channel/Channel.hpp>
#include <Simulation/Noise/Channel/Unitary.hpp>
#include <Simulation/Noise/Channel/Nonunitary.hpp>
#include <Simulation/Noise/Channel/NonunitaryWithFixedRatios.hpp>
#include <Simulation/Noise/Channel/PauliTwirling.hpp>
#include <Simulation/Noise/Channel/ChannelBase.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Eigen/Dense>
#include <algorithm>
#include <complex>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <cmath>

namespace {

class ScopedResourcesPath {
 public:
    explicit ScopedResourcesPath(
        std::filesystem::path resourcesPath)
        : priorResourcesPath(RESOURCES_PATH),
          resourcesPath(std::move(resourcesPath)) {
        std::error_code ec;
        std::filesystem::remove_all(this->resourcesPath, ec);
        std::filesystem::create_directories(this->resourcesPath);
        RESOURCES_PATH = this->resourcesPath;
    }

    ~ScopedResourcesPath() {
        RESOURCES_PATH = priorResourcesPath;
        std::error_code ec;
        std::filesystem::remove_all(resourcesPath, ec);
    }

 private:
    std::filesystem::path priorResourcesPath;
    std::filesystem::path resourcesPath;
};

std::unordered_map<std::string, double> ReadNonidentityRatios(
    const std::filesystem::path& filePath) {
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open ratio file: " + filePath.string());
    }

    std::unordered_map<std::string, double> ratios;
    file.seekg(0, std::ios::end);
    const std::streamsize fileSize = file.tellg();
    file.seekg(0, std::ios::beg);

    std::streamsize bytesRead = 0;
    while (bytesRead < fileSize) {
        std::size_t keyLength = 0;
        file.read(reinterpret_cast<char*>(&keyLength), sizeof(keyLength));
        bytesRead += sizeof(keyLength);

        std::string key(keyLength, '\0');
        file.read(key.data(), static_cast<std::streamsize>(keyLength));
        bytesRead += static_cast<std::streamsize>(keyLength);

        double value = 0.0;
        file.read(reinterpret_cast<char*>(&value), sizeof(value));
        bytesRead += sizeof(value);

        ratios.emplace(std::move(key), value);
    }
    return ratios;
}

std::unordered_map<std::string, std::string> ReadTwoQubitCorrelatedLabels(
    const std::filesystem::path& filePath) {
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open correlated-label file: " + filePath.string());
    }

    std::unordered_map<std::string, std::string> labels;
    file.seekg(0, std::ios::end);
    const std::streamsize fileSize = file.tellg();
    file.seekg(0, std::ios::beg);

    std::streamsize bytesRead = 0;
    while (bytesRead < fileSize) {
        std::size_t keyLength = 0;
        file.read(reinterpret_cast<char*>(&keyLength), sizeof(keyLength));
        bytesRead += sizeof(keyLength);

        std::string key(keyLength, '\0');
        file.read(key.data(), static_cast<std::streamsize>(keyLength));
        bytesRead += static_cast<std::streamsize>(keyLength);

        std::size_t valueLength = 0;
        file.read(reinterpret_cast<char*>(&valueLength), sizeof(valueLength));
        bytesRead += sizeof(valueLength);

        std::string value(valueLength, '\0');
        file.read(value.data(), static_cast<std::streamsize>(valueLength));
        bytesRead += static_cast<std::streamsize>(valueLength);

        labels.emplace(std::move(key), std::move(value));
    }
    return labels;
}

std::vector<char> ReadBinaryFile(
    const std::filesystem::path& filePath) {
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open binary file: " + filePath.string());
    }
    file.seekg(0, std::ios::end);
    const std::streamsize fileSize = file.tellg();
    if (fileSize < 0) {
        throw std::runtime_error("Failed to determine binary file size: " + filePath.string());
    }
    file.seekg(0, std::ios::beg);
    const std::size_t byteCount = static_cast<std::size_t>(fileSize);
    std::vector<char> bytes(byteCount);
    file.read(bytes.data(), fileSize);
    return bytes;
}

void WriteDistributionFile(
    const std::filesystem::path& filePath,
    const std::unordered_map<std::string, double>& distribution) {
    std::ofstream file(filePath, std::ios::binary | std::ios::trunc);
    const std::size_t mapSize = distribution.size();
    file.write(reinterpret_cast<const char*>(&mapSize), sizeof(mapSize));
    for (const auto& [label, weight] : distribution) {
        const std::size_t labelSize = label.size();
        file.write(reinterpret_cast<const char*>(&labelSize), sizeof(labelSize));
        file.write(label.data(), static_cast<std::streamsize>(labelSize));
        file.write(reinterpret_cast<const char*>(&weight), sizeof(weight));
    }
}

struct RatioSummary {
    int negativeCount = 0;
    int positiveCount = 0;
    double sum = 0.0;
    double negativeMass = 0.0;
};

RatioSummary SummarizeRatios(
    const std::unordered_map<std::string, double>& ratios) {
    RatioSummary summary;
    for (const auto& [_, value] : ratios) {
        summary.sum += value;
        if (value < 0.0) {
            summary.negativeCount++;
            summary.negativeMass += std::abs(value);
        } else if (value > 0.0) {
            summary.positiveCount++;
        }
    }
    return summary;
}

std::unordered_map<std::string, double> GenerateFreshFixedRatios(
    const std::string& channelArgs,
    const std::filesystem::path& resourcesPath) {
    ScopedResourcesPath scopedResources(resourcesPath);
    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 3};
    NonunitaryWithFixedRatios channel(channelArgs, noiseRange);
    const std::filesystem::path ratioFile =
        GetChannelDir() / channel.GetChannelIdentifier(true) / "NonidentityRatios.bin";
    return ReadNonidentityRatios(ratioFile);
}

class StableDistributionConstructionProbe : public ChannelBase {
 public:
    StableDistributionConstructionProbe()
        : ChannelBase(
              "StableDistributionConstructionProbe",
              {1e-8, 1e-1, 33}) {}

    std::unique_ptr<ChannelBase> Clone() const override {
        return std::make_unique<StableDistributionConstructionProbe>(*this);
    }

    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(
        double channelStrength,
        std::size_t numQubits) const override {
        if (numQubits != 1) {
            throw std::invalid_argument(
                "StableDistributionConstructionProbe supports one qubit.");
        }
        ++generationCount;
        return {
            std::sqrt(1.0 - channelStrength) * I,
            std::sqrt(channelStrength) * X};
    }

    double ComputeChannelStrengthAtTargetInfidelity(
        double targetInfidelity,
        std::size_t numQubits) const override {
        if (numQubits != 1) {
            throw std::invalid_argument(
                "StableDistributionConstructionProbe supports one qubit.");
        }
        return targetInfidelity;
    }

    std::vector<StableChannelDistributionRegion>
    ConstructStableRegions() const {
        return ConstructStableChannelDistributionRegions(1);
    }

    void ResetGenerationCount() const {
        generationCount = 0;
    }

    std::size_t GenerationCount() const {
        return generationCount;
    }

 private:
    mutable std::size_t generationCount = 0;
};

}  // namespace

///////////////////////////////////////////
/// @brief Test fixture for channel implementation tests
///
/// This fixture provides a controlled testing environment with:
/// - Standardized test parameters and ranges
/// - Helper functions for channel validation
/// - Proper cleanup to prevent test interference
///
/// The fixture ensures each test starts with a clean state and has access
/// to consistent test data, making tests reproducible and isolated.
///////////////////////////////////////////
class ChannelImplementationsTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Create test noise range
        testNoiseRange = {0.001, 0.1, 10};
        
        // Create test channels with different parameters
        CreateTestChannels();
    }
    
    void TearDown() override {
        // Clean up any test resources
    }
    
    ///////////////////////////////////////////
    /// @brief Creates standardized test channels for validation
    ///
    /// This method generates various test channels including:
    /// - Depolarizing channels with different parameter configurations
    /// - Amplitude damping channels
    /// - Unitary channels with different rotation axes
    /// - Nonunitary channels with different parameters
    ///////////////////////////////////////////
    void CreateTestChannels() {
        // Depolarizing channels with different parameter configurations
        balancedDepolarizing = std::make_unique<Depolarizing>("X:1|Y:1|Z:1", testNoiseRange);
        unbalancedDepolarizing = std::make_unique<Depolarizing>("X:2|Y:1|Z:1", testNoiseRange);
        xOnlyDepolarizing = std::make_unique<Depolarizing>("X:1", testNoiseRange);
        yOnlyDepolarizing = std::make_unique<Depolarizing>("Y:1", testNoiseRange);
        zOnlyDepolarizing = std::make_unique<Depolarizing>("Z:1", testNoiseRange);
        defaultDepolarizing = std::make_unique<Depolarizing>("", testNoiseRange);
        
        // Amplitude damping channel
        amplitudeDamping = std::make_unique<AmplitudeDamping>("", testNoiseRange);
        
        // Unitary channels with different rotation axes (numeric identifier selects axis encoding / seed as elsewhere)
        xRotation = std::make_unique<Unitary>("X", testNoiseRange);
        yRotation = std::make_unique<Unitary>("Y", testNoiseRange);
        zRotation = std::make_unique<Unitary>("Z", testNoiseRange);
        
        // Nonunitary channels with different parameters (using integer identifiers)
        nonunitary2 = std::make_unique<Nonunitary>("2|0", testNoiseRange);
        nonunitary5 = std::make_unique<Nonunitary>("5|1", testNoiseRange);
        
        // NonunitaryWithFixedRatios channels (using integer identifiers)
        fixedRatios10 = std::make_unique<NonunitaryWithFixedRatios>("10|0", testNoiseRange);
        fixedRatios3 = std::make_unique<NonunitaryWithFixedRatios>("3|1", testNoiseRange);
    }
    
    // Test channels
    std::unique_ptr<Depolarizing> balancedDepolarizing;
    std::unique_ptr<Depolarizing> unbalancedDepolarizing;
    std::unique_ptr<Depolarizing> xOnlyDepolarizing;
    std::unique_ptr<Depolarizing> yOnlyDepolarizing;
    std::unique_ptr<Depolarizing> zOnlyDepolarizing;
    std::unique_ptr<Depolarizing> defaultDepolarizing;
    
    std::unique_ptr<AmplitudeDamping> amplitudeDamping;
    
    std::unique_ptr<Unitary> xRotation;
    std::unique_ptr<Unitary> yRotation;
    std::unique_ptr<Unitary> zRotation;
    
    std::unique_ptr<Nonunitary> nonunitary2;
    std::unique_ptr<Nonunitary> nonunitary5;
    
    std::unique_ptr<NonunitaryWithFixedRatios> fixedRatios3;
    std::unique_ptr<NonunitaryWithFixedRatios> fixedRatios10;
    
    // Test parameters
    std::tuple<double, double, std::size_t> testNoiseRange;
    
    // Helper function to check if two matrices are approximately equal
    bool MatricesApproximatelyEqual(const Eigen::MatrixXcd& A, const Eigen::MatrixXcd& B, double tolerance = 1e-10) {
        return A.isApprox(B, tolerance);
    }
    
    bool MatricesApproximatelyEqual(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B, double tolerance = 1e-10) {
        return A.isApprox(B, tolerance);
    }
    
    // Helper function to check if two vectors of matrices are approximately equal
    bool KrausOperatorsApproximatelyEqual(const std::vector<Eigen::MatrixXcd>& A, const std::vector<Eigen::MatrixXcd>& B, double tolerance = 1e-10) {
        if (A.size() != B.size()) return false;
        for (std::size_t i = 0; i < A.size(); ++i) {
            if (!A[i].isApprox(B[i], tolerance)) return false;
        }
        return true;
    }

    ///////////////////////////////////////////
    /// @brief Computes @f$\sum_i K_i^\dagger K_i@f$ for a Kraus list (identity for trace-preserving maps).
    ///
    /// @param krausOperators Kraus operators whose conjugate products are summed.
    /// @return Matrix sum @f$\sum_i K_i^\dagger K_i@f$; empty matrix for an empty input list.
    ///////////////////////////////////////////
    Eigen::MatrixXcd SumKrausConjugateProducts(
        const std::vector<Eigen::MatrixXcd>& krausOperators) const {
        if (krausOperators.empty()) {
            return Eigen::MatrixXcd();
        }
        const int dim = krausOperators[0].rows();
        Eigen::MatrixXcd sum = Eigen::MatrixXcd::Zero(dim, dim);
        for (const auto& K : krausOperators) {
            sum += K.adjoint() * K;
        }
        return sum;
    }

    ///////////////////////////////////////////
    /// @brief Verifies CPTP trace-preservation completeness @f$\sum_i K_i^\dagger K_i = I@f$.
    ///
    /// @param krausOperators Kraus operators checked for trace preservation.
    /// @param contextLabel Label included in assertion output.
    /// @param tolerance Absolute matrix-comparison tolerance.
    ///////////////////////////////////////////
    void ExpectKrausCompletenessIdentity(
        const std::vector<Eigen::MatrixXcd>& krausOperators,
        const std::string& contextLabel,
        double tolerance) const {
        ASSERT_FALSE(krausOperators.empty()) << contextLabel << ": Kraus list is empty";
        const int dim = krausOperators[0].rows();
        const Eigen::MatrixXcd id = Eigen::MatrixXcd::Identity(dim, dim);
        const Eigen::MatrixXcd sum = SumKrausConjugateProducts(krausOperators);
        EXPECT_TRUE(sum.isApprox(id, tolerance))
            << contextLabel << ": expected sum_i K_i^dag K_i = I_dim, ||sum - I||_max = "
            << (sum - id).cwiseAbs().maxCoeff();
    }

    ///////////////////////////////////////////
    /// @brief Verifies the codebase PTM convention for trace-preserving maps: row 0 is \(e_0^T\) (identity Pauli coefficient preserved).
    ///
    /// @param channelPtm Pauli transfer matrix checked for the trace-preserving first-row convention.
    /// @param contextLabel Label included in assertion output.
    /// @param tolerance Absolute row-comparison tolerance.
    ///////////////////////////////////////////
    void ExpectTracePreservingPtmFirstRow(
        const Eigen::MatrixXd& channelPtm,
        const std::string& contextLabel,
        double tolerance) const {
        Eigen::RowVectorXd expected = Eigen::RowVectorXd::Zero(channelPtm.cols());
        expected(0) = 1.0;
        EXPECT_TRUE(channelPtm.row(0).isApprox(expected, tolerance))
            << contextLabel << ": TP map PTM first row should be [1,0,...,0]; row0 = " << channelPtm.row(0);
    }

    ///////////////////////////////////////////
    /// @brief Verifies `GetPauliTransferMatrix` matches `ComputePauliTransferMatrix` on the same Kraus list.
    ///
    /// @param channelPtm PTM returned by the channel implementation.
    /// @param krausOperators Kraus operators used to recompute the reference PTM.
    /// @param contextLabel Label included in assertion output.
    /// @param tolerance Absolute matrix-comparison tolerance.
    ///////////////////////////////////////////
    void ExpectPtmConsistentWithKraus(
        const Eigen::MatrixXd& channelPtm,
        const std::vector<Eigen::MatrixXcd>& krausOperators,
        const std::string& contextLabel,
        double tolerance) const {
        const Eigen::MatrixXd fromKraus = ComputePauliTransferMatrix(krausOperators);
        EXPECT_TRUE(channelPtm.isApprox(fromKraus, tolerance))
            << contextLabel << ": PTM must match ComputePauliTransferMatrix(Kraus); max |diff| = "
            << (channelPtm - fromKraus).cwiseAbs().maxCoeff();
    }

    ///////////////////////////////////////////
    /// @brief Runs completeness, TP first row, and PTM–Kraus consistency for one channel / qubit count.
    ///
    /// @param channel Channel implementation queried for Kraus operators and PTMs.
    /// @param caseLabel Label included in assertion output.
    /// @param channelInfidelity Channel infidelity passed to the channel.
    /// @param numQubits Channel arity passed to the channel.
    /// @param krausTol Tolerance for Kraus trace-preservation checks.
    /// @param ptmTol Tolerance for PTM first-row checks.
    /// @param matchTol Tolerance for PTM-vs-Kraus consistency checks.
    ///////////////////////////////////////////
    void ExpectValidKrausAndPtmRepresentations(
        ChannelBase& channel,
        const std::string& caseLabel,
        double channelInfidelity,
        int numQubits,
        double krausTol,
        double ptmTol,
        double matchTol) const {
        const std::string prefix = caseLabel + " nQ=" + std::to_string(numQubits);
        const auto kraus = channel.GetKrausOperators(channelInfidelity, numQubits);
        const auto ptm = channel.GetPauliTransferMatrix(channelInfidelity, numQubits);

        ASSERT_EQ(ptm.rows(), ptm.cols());
        ASSERT_EQ(ptm.rows(), (1LL << (2 * numQubits)));
        for (const auto& K : kraus) {
            ASSERT_EQ(K.rows(), 1 << numQubits);
            ASSERT_EQ(K.cols(), 1 << numQubits);
        }

        ExpectKrausCompletenessIdentity(kraus, prefix, krausTol);
        ExpectTracePreservingPtmFirstRow(ptm, prefix, ptmTol);
        ExpectPtmConsistentWithKraus(ptm, kraus, prefix, matchTol);
    }

    ///////////////////////////////////////////
    /// @brief Reference single-qubit amplitude-damping Kraus operators at strength @p gamma.
    ///
    /// @param gamma Damping probability in `[0, 1]`.
    /// @return Reference Kraus operators for one-qubit amplitude damping.
    ///////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> BuildReferenceSingleQubitAmplitudeDampingKraus(double gamma) const {
        if (gamma < 0.0 || gamma > 1.0) {
            throw std::invalid_argument(
                "BuildReferenceSingleQubitAmplitudeDampingKraus: gamma must be in [0, 1].");
        }
        const double noJumpExcitedAmplitude = std::sqrt(1.0 - gamma);
        const double jumpAmplitude = std::sqrt(gamma);
        const Eigen::MatrixXcd K0 = PROJ_00 + noJumpExcitedAmplitude * (I - PROJ_00);
        const Eigen::MatrixXcd K1 = jumpAmplitude * LOWER_01;
        return {K0, K1};
    }

    ///////////////////////////////////////////
    /// @brief Reference @f$E_\gamma \otimes E_{a\gamma}@f$ Kraus operators (qubit 1 then qubit 2).
    ///
    /// @param gamma Base damping probability for the first qubit.
    /// @param modifier Multiplier applied to @p gamma for the second qubit.
    /// @return Tensor-product two-qubit amplitude-damping Kraus operators.
    ///////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> BuildReferenceTensorTwoQubitAmplitudeDampingKraus(
        double gamma,
        double modifier) const {
        const auto firstQubitKraus = BuildReferenceSingleQubitAmplitudeDampingKraus(gamma);
        const auto secondQubitKraus =
            BuildReferenceSingleQubitAmplitudeDampingKraus(modifier * gamma);
        std::vector<Eigen::MatrixXcd> krausOperators;
        krausOperators.reserve(firstQubitKraus.size() * secondQubitKraus.size());
        for (const auto& firstKraus : firstQubitKraus) {
            for (const auto& secondKraus : secondQubitKraus) {
                krausOperators.emplace_back(
                    Eigen::kroneckerProduct(firstKraus, secondKraus).eval());
            }
        }
        return krausOperators;
    }

    ///////////////////////////////////////////
    /// @brief Returns true when two Kraus sets induce the same channel (PTM match).
    ///
    /// @param krausA First Kraus set.
    /// @param krausB Second Kraus set.
    /// @param tolerance Absolute PTM-comparison tolerance.
    /// @return True if both non-empty Kraus sets produce approximately equal PTMs.
    ///////////////////////////////////////////
    bool KrausSetsInduceSameChannel(
        const std::vector<Eigen::MatrixXcd>& krausA,
        const std::vector<Eigen::MatrixXcd>& krausB,
        double tolerance) const {
        if (krausA.empty() || krausB.empty()) {
            return false;
        }
        const Eigen::MatrixXd ptmA = ComputePauliTransferMatrix(krausA);
        const Eigen::MatrixXd ptmB = ComputePauliTransferMatrix(krausB);
        return ptmA.isApprox(ptmB, tolerance);
    }

    ///////////////////////////////////////////
    /// @brief Reference general two-qubit amplitude-damping Kraus (mirrors production CPTP checks).
    ///
    /// @param gamma Base damping probability applied to each listed transition rate.
    /// @param rate01to00 Relative rate for @f$|01\rangle \to |00\rangle@f$.
    /// @param rate10to00 Relative rate for @f$|10\rangle \to |00\rangle@f$.
    /// @param rate11to10 Relative rate for @f$|11\rangle \to |10\rangle@f$.
    /// @param rate11to01 Relative rate for @f$|11\rangle \to |01\rangle@f$.
    /// @param rate11to00 Relative rate for @f$|11\rangle \to |00\rangle@f$.
    /// @return Reference Kraus operators for the configured two-qubit damping process.
    ///////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> BuildReferenceGeneralTwoQubitAmplitudeDampingKraus(
        double gamma,
        double rate01to00,
        double rate10to00,
        double rate11to10,
        double rate11to01,
        double rate11to00) const {
        const double probability01to00 = gamma * rate01to00;
        const double probability10to00 = gamma * rate10to00;
        const double probability11to10 = gamma * rate11to10;
        const double probability11to01 = gamma * rate11to01;
        const double probability11to00 = gamma * rate11to00;
        const double probability11Total =
            probability11to10 + probability11to01 + probability11to00;

        if (probability01to00 > 1.0 || probability10to00 > 1.0 || probability11Total > 1.0) {
            throw std::invalid_argument(
                "BuildReferenceGeneralTwoQubitAmplitudeDampingKraus: "
                "channel strength violates CPTP bounds for the specified rates.");
        }

        std::vector<Eigen::MatrixXcd> krausOperators;
        krausOperators.reserve(6);

        krausOperators.push_back(
            PROJ_00_2Q +
            std::sqrt(1.0 - probability01to00) * PROJ_01_2Q +
            std::sqrt(1.0 - probability10to00) * PROJ_10_2Q +
            std::sqrt(1.0 - probability11Total) * PROJ_11_2Q);

        if (rate01to00 > 0.0) {
            krausOperators.push_back(std::sqrt(probability01to00) * JUMP_01_TO_00);
        }
        if (rate10to00 > 0.0) {
            krausOperators.push_back(std::sqrt(probability10to00) * JUMP_10_TO_00);
        }
        if (rate11to10 > 0.0) {
            krausOperators.push_back(std::sqrt(probability11to10) * JUMP_11_TO_10);
        }
        if (rate11to01 > 0.0) {
            krausOperators.push_back(std::sqrt(probability11to01) * JUMP_11_TO_01);
        }
        if (rate11to00 > 0.0) {
            krausOperators.push_back(std::sqrt(probability11to00) * JUMP_11_TO_00);
        }

        return krausOperators;
    }
};

class ChannelImplementationsStandaloneTest : public ChannelImplementationsTest {
protected:
    void SetUp() override {}
};

///////////////////////////////////////////
/// @brief Test for depolarizing channel parameter parsing
///
/// This test checks that depolarizing channel parameters are parsed correctly
/// from various input formats.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, DepolarizingParameterParsing) {
    // Test balanced depolarizing channel
    auto balancedRatios = Depolarizing::ParsePauliRatios("X:1|Y:1|Z:1");
    EXPECT_EQ(balancedRatios["X"], 1) << "X ratio should be 1 for balanced channel";
    EXPECT_EQ(balancedRatios["Y"], 1) << "Y ratio should be 1 for balanced channel";
    EXPECT_EQ(balancedRatios["Z"], 1) << "Z ratio should be 1 for balanced channel";
    
    // Test unbalanced depolarizing channel
    auto unbalancedRatios = Depolarizing::ParsePauliRatios("X:2|Y:1|Z:1");
    EXPECT_EQ(unbalancedRatios["X"], 2) << "X ratio should be 2 for unbalanced channel";
    EXPECT_EQ(unbalancedRatios["Y"], 1) << "Y ratio should be 1 for unbalanced channel";
    EXPECT_EQ(unbalancedRatios["Z"], 1) << "Z ratio should be 1 for unbalanced channel";
    
    // Test single parameter channel
    auto xOnlyRatios = Depolarizing::ParsePauliRatios("X:1");
    EXPECT_EQ(xOnlyRatios["X"], 1) << "X ratio should be 1 for X-only channel";
    EXPECT_EQ(xOnlyRatios["Y"], 0) << "Y ratio should be 0 for X-only channel";
    EXPECT_EQ(xOnlyRatios["Z"], 0) << "Z ratio should be 0 for X-only channel";
    
    // Test empty parameter string (should default to balanced)
    auto defaultRatios = Depolarizing::ParsePauliRatios("");
    EXPECT_EQ(defaultRatios["X"], 1) << "X ratio should default to 1";
    EXPECT_EQ(defaultRatios["Y"], 1) << "Y ratio should default to 1";
    EXPECT_EQ(defaultRatios["Z"], 1) << "Z ratio should default to 1";
}

///////////////////////////////////////////
/// @brief Test for depolarizing channel argument normalization
///
/// This test checks that depolarizing channel arguments are normalized correctly
/// to check consistent channel identification.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, DepolarizingArgumentNormalization) {
    // Test normalization of balanced channel
    auto normalized1 = Depolarizing::NormalizeArgumentFormat("X:1|Y:1|Z:1");
    EXPECT_EQ(normalized1, "X:1|Y:1|Z:1") << "Already normalized arguments should remain unchanged";
    
    // Test normalization with different ordering
    auto normalized2 = Depolarizing::NormalizeArgumentFormat("Z:1|X:1|Y:1");
    EXPECT_EQ(normalized2, "X:1|Y:1|Z:1") << "Arguments should be normalized to standard order";
    
    // Test normalization with extra whitespace
    auto normalized3 = Depolarizing::NormalizeArgumentFormat(" X:1 | Y:1 | Z:1 ");
    EXPECT_EQ(normalized3, "X:1|Y:1|Z:1") << "Whitespace should be removed";
    
    // Test normalization with different delimiters
    auto normalized4 = Depolarizing::NormalizeArgumentFormat("");
    EXPECT_EQ(normalized4, "X:1|Y:1|Z:1") << "Commas should be converted to pipes";
    
    // Test normalization of single parameter
    auto normalized5 = Depolarizing::NormalizeArgumentFormat("X:1");
    EXPECT_EQ(normalized5, "X:1") << "Single parameter should be normalized correctly";
}

///////////////////////////////////////////
/// @brief Test for depolarizing channel Kraus operator generation
///
/// This test checks that depolarizing channels generate correct Kraus operators
/// for different parameter configurations.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, DepolarizingKrausOperatorGeneration) {
    double testInfidelity = 0.1;
    int numQubits = 1;
    
    // Test balanced depolarizing channel
    auto balancedKraus = balancedDepolarizing->GetKrausOperators(testInfidelity, numQubits);
    auto testStrength = balancedDepolarizing->GetStrength(testInfidelity, numQubits);
    EXPECT_EQ(balancedKraus.size(), 4) << "Balanced depolarizing should have 4 Kraus operators";
    
    // Check that the first operator is the identity component
    EXPECT_TRUE(MatricesApproximatelyEqual(balancedKraus[0], std::sqrt(1 - testStrength) * I, 1e-4)) 
        << "First Kraus operator should be identity component";
    
    // Check that the other operators are Pauli components
    EXPECT_TRUE(MatricesApproximatelyEqual(balancedKraus[1], std::sqrt(testStrength/3) * X, 1e-4)) 
        << "Second Kraus operator should be X component";
    EXPECT_TRUE(MatricesApproximatelyEqual(balancedKraus[2], std::sqrt(testStrength/3) * Y, 1e-4)) 
        << "Third Kraus operator should be Y component";
    EXPECT_TRUE(MatricesApproximatelyEqual(balancedKraus[3], std::sqrt(testStrength/3) * Z, 1e-4)) 
        << "Fourth Kraus operator should be Z component";
    
    // Test unbalanced depolarizing channel
    auto unbalancedKraus = unbalancedDepolarizing->GetKrausOperators(testInfidelity, numQubits);
    testStrength = unbalancedDepolarizing->GetStrength(testInfidelity, numQubits);
    EXPECT_EQ(unbalancedKraus.size(), 4) << "Unbalanced depolarizing should have 4 Kraus operators";
    
    // Check that the X component has different weight
    double totalWeight = 2 + 1 + 1; // X:2, Y:1, Z:1
    EXPECT_TRUE(MatricesApproximatelyEqual(unbalancedKraus[1], std::sqrt(2*testStrength/totalWeight) * X, 1e-4)) 
        << "X component should have correct weight for unbalanced channel";
    
    // Test X-only depolarizing channel
    auto xOnlyKraus = xOnlyDepolarizing->GetKrausOperators(testInfidelity, numQubits);
    testStrength = xOnlyDepolarizing->GetStrength(testInfidelity, numQubits);
    EXPECT_EQ(xOnlyKraus.size(), 2) << "X-only depolarizing should have 2 Kraus operators";
    
    // Check that only X component is present
    EXPECT_TRUE(MatricesApproximatelyEqual(xOnlyKraus[0], std::sqrt(1 - testStrength) * I, 1e-4)) 
        << "First Kraus operator should be identity component";
    EXPECT_TRUE(MatricesApproximatelyEqual(xOnlyKraus[1], std::sqrt(testStrength) * X, 1e-4)) 
        << "Second Kraus operator should be X component";
}

///////////////////////////////////////////
/// @brief Test for amplitude damping channel
///
/// This test checks that amplitude damping channels match expected behavior
/// and generate appropriate Kraus operators.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingChannel) {
    double testInfidelity = 0.1;
    int numQubits = 1;
    
    // Test amplitude damping channel Kraus operators
    auto krausOps = amplitudeDamping->GetKrausOperators(testInfidelity, numQubits);
    EXPECT_EQ(krausOps.size(), 2) << "Amplitude damping should have 2 Kraus operators";
    
    // Check that the first operator is the identity component
    auto testStrength = amplitudeDamping->GetStrength(testInfidelity, numQubits);
    Eigen::MatrixXcd expectedE0 = (Eigen::MatrixXcd(2, 2) << 1, 0, 0, std::sqrt(1-testStrength)).finished();
    EXPECT_TRUE(MatricesApproximatelyEqual(krausOps[0], expectedE0, 1e-4)) 
        << "First Kraus operator should be identity component";
    
    // Check that the second operator is the damping component
    Eigen::MatrixXcd expectedE1 = (Eigen::MatrixXcd(2, 2) << 0, std::sqrt(testStrength), 0, 0).finished();
    EXPECT_TRUE(MatricesApproximatelyEqual(krausOps[1], expectedE1, 1e-4)) 
        << "Second Kraus operator should be damping component";
    
    // Test that channel preserves trace
    Eigen::MatrixXcd testState = (Eigen::MatrixXcd(2, 2) << 0.5, 0.5, 0.5, 0.5).finished();
    auto result = ApplyChannel(krausOps, testState);
    EXPECT_NEAR(result.trace().real(), 1.0, 1e-10) << "Amplitude damping should preserve trace";
}

///////////////////////////////////////////
/// @brief Normalization and identifier strings for parameterized amplitude damping.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingArgumentNormalization) {
    EXPECT_EQ(AmplitudeDamping::NormalizeArgumentFormat(""), "");
    EXPECT_EQ(AmplitudeDamping::NormalizeArgumentFormat("2"), "2");
    EXPECT_EQ(AmplitudeDamping::NormalizeArgumentFormat("2.0"), "2");
    EXPECT_EQ(AmplitudeDamping::NormalizeArgumentFormat("2|4|2|4|2"), "0.5|1|0.5|1|0.5");

    EXPECT_EQ(
        Channel::ConstructChannelIdentifier("AmplitudeDamping(2|4|2|4|2)"),
        "AmplitudeDamping(0.5|1|0.5|1|0.5)");
    EXPECT_EQ(
        Channel::ConstructChannelIdentifier("AmplitudeDamping(2)"),
        "AmplitudeDamping(2)");
}

///////////////////////////////////////////
/// @brief Distinct cache identifiers for each amplitude-damping argument mode.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingDistinctChannelIdentifiers) {
    AmplitudeDamping defaultChannel("", testNoiseRange);
    AmplitudeDamping tensorChannel("2", testNoiseRange);
    AmplitudeDamping generalChannel("1|1|1|1|1", testNoiseRange);

    const std::string defaultId = defaultChannel.GetChannelIdentifier();
    const std::string tensorId = tensorChannel.GetChannelIdentifier();
    const std::string generalId = generalChannel.GetChannelIdentifier();

    EXPECT_EQ(defaultId, "AmplitudeDamping");
    EXPECT_EQ(tensorId, "AmplitudeDamping(2)");
    EXPECT_EQ(generalId, "AmplitudeDamping(1|1|1|1|1)");

    EXPECT_NE(defaultId, tensorId);
    EXPECT_NE(defaultId, generalId);
    EXPECT_NE(tensorId, generalId);
}

///////////////////////////////////////////
/// @brief Two-qubit tensor modifier @f$E_\gamma \otimes E_{2\gamma}@f$ matches reference Kraus/PTM.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingTensorModifierTwoQubit) {
    const double testInfidelity = 0.05;
    const std::size_t numQubits = 2;
    const double modifier = 2.0;

    AmplitudeDamping tensorChannel("2", testNoiseRange);
    AmplitudeDamping symmetricChannel("", testNoiseRange);

    const double gamma = tensorChannel.GetStrength(testInfidelity, numQubits);
    ASSERT_GE(gamma, 0.0);
    ASSERT_LE(gamma, 1.0);
    ASSERT_LE(modifier * gamma, 1.0) << "Test requires modifier*gamma in [0,1] for reference builders";

    const auto kraus = tensorChannel.GetKrausOperators(testInfidelity, numQubits);
    const auto referenceKraus = BuildReferenceTensorTwoQubitAmplitudeDampingKraus(gamma, modifier);

    ASSERT_EQ(kraus.size(), referenceKraus.size()) << "Tensor modifier channel should have 4 Kraus operators";
    ExpectKrausCompletenessIdentity(kraus, "AmplitudeDamping tensor modifier", 1e-10);
    EXPECT_TRUE(KrausSetsInduceSameChannel(kraus, referenceKraus, 1e-10))
        << "Tensor-modifier Kraus should match E_gamma (x) E_{2*gamma}";

    const auto symmetricKraus = symmetricChannel.GetKrausOperators(testInfidelity, numQubits);
    EXPECT_FALSE(KrausSetsInduceSameChannel(kraus, symmetricKraus, 1e-8))
        << "Tensor modifier channel should differ from symmetric E_gamma (x) E_gamma";

    ExpectValidKrausAndPtmRepresentations(
        tensorChannel,
        "AmplitudeDamping tensor modifier",
        testInfidelity,
        numQubits,
        1e-10,
        1e-10,
        1e-10);
}

TEST_F(ChannelImplementationsStandaloneTest, TwoQubitAmplitudeDampingTensorAverageDistributionReconstructsPtm) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimAmplitudeDampingTensorAverageDistribution");
    AmplitudeDamping channel("2", {1e-5, 1e-3, 3});
    constexpr double targetAverageInfidelity = 7.499e-4;
    const double resolvedWrstInfidelity =
        channel.ResolveChannelInfidelity(
            targetAverageInfidelity,
            2,
            "ChannelInfidelity(AVG)");
    const Eigen::MatrixXd channelPTM =
        channel.GetPauliTransferMatrix(
            resolvedWrstInfidelity,
            2);
    const auto distribution =
        channel.GetExactDistribution(
            resolvedWrstInfidelity,
            2);
    const auto& stabilizerPTMs =
        GetStabilizerChannelPTMs(2);

    Eigen::MatrixXd reconstructedPTM =
        Eigen::MatrixXd::Zero(16, 16);
    double weightSum = 0.0;
    for (const auto& [label, weight] : distribution) {
        ASSERT_TRUE(stabilizerPTMs.contains(label));
        reconstructedPTM += weight * stabilizerPTMs.at(label);
        weightSum += weight;
    }

    EXPECT_NEAR(weightSum, 1.0, 1e-8);
    EXPECT_TRUE(
        channelPTM.isApprox(
            reconstructedPTM,
            1e-8));

    const std::filesystem::path stableCachePath =
        GetChannelDir() /
        channel.GetChannelIdentifier(true) /
        "StableDistributionRegions" /
        "2q.bin";
    ASSERT_TRUE(std::filesystem::exists(stableCachePath));

    const auto& stableRegions =
        channel.GetStableChannelDistributionRegions(2);
    ASSERT_GT(stableRegions.size(), 1u);
    for (const double infidelity : {1e-5, 1e-3}) {
        const std::int64_t lane =
            QuantizeDouble(infidelity);
        const auto regionIt = std::find_if(
            stableRegions.begin(),
            stableRegions.end(),
            [lane](const StableChannelDistributionRegion& region) {
              return lane >= region.minimumChannelInfidelityLane &&
                  lane < region.maximumChannelInfidelityLaneExclusive;
            });
        ASSERT_NE(regionIt, stableRegions.end());
        const auto distribution =
            channel.GetExactDistribution(infidelity, 2);
        ASSERT_EQ(
            distribution.size(),
            regionIt->referenceDistribution.size());
        Eigen::MatrixXd targetReconstructedPTM =
            Eigen::MatrixXd::Zero(16, 16);
        double targetWeightSum = 0.0;
        for (const auto& [label, weight] : distribution) {
            EXPECT_TRUE(
                regionIt->referenceDistribution.contains(label));
            EXPECT_TRUE(std::isfinite(weight));
            targetReconstructedPTM +=
                weight * stabilizerPTMs.at(label);
            targetWeightSum += weight;
        }
        EXPECT_NEAR(targetWeightSum, 1.0, 1e-8);
        EXPECT_TRUE(
            channel.GetPauliTransferMatrix(
                infidelity,
                2)
                .isApprox(
                    targetReconstructedPTM,
                    1e-8));
    }

    AmplitudeDamping freshChannel("2", {1e-5, 1e-3, 3});
    EXPECT_EQ(
        freshChannel.GetExactDistribution(1e-3, 2),
        channel.GetExactDistribution(1e-3, 2));
}

TEST_F(ChannelImplementationsStandaloneTest, StableGenericDistributionCacheRegeneratesInvalidFiles) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimStableGenericDistributionCache");
    const std::tuple<double, double, std::size_t> noiseRange = {1e-8, 1e-1, 33};
    AmplitudeDamping channel("", noiseRange);

    const auto stableDistribution =
        channel.GetExactDistribution(1e-3, 1);
    const std::filesystem::path stableCachePath =
        GetChannelDir() /
        channel.GetChannelIdentifier(true) /
        "StableDistributionRegions" /
        "1q.bin";
    ASSERT_TRUE(std::filesystem::exists(stableCachePath));
    const auto initialWriteTime =
        std::filesystem::last_write_time(stableCachePath);
    EXPECT_EQ(
        channel.GetExactDistribution(1e-3, 1),
        stableDistribution);
    EXPECT_EQ(
        std::filesystem::last_write_time(stableCachePath),
        initialWriteTime);

    AmplitudeDamping loadedChannel("", noiseRange);
    EXPECT_EQ(
        loadedChannel.GetExactDistribution(1e-3, 1),
        stableDistribution);

    {
        std::ofstream truncatedFile(
            stableCachePath,
            std::ios::binary |
                std::ios::trunc);
        truncatedFile.write("bad", 3);
    }
    AmplitudeDamping truncatedChannel("", noiseRange);
    EXPECT_EQ(
        truncatedChannel.GetExactDistribution(1e-3, 1),
        stableDistribution);

    WriteDistributionFile(
        stableCachePath,
        {{"I", std::numeric_limits<double>::quiet_NaN()}});
    AmplitudeDamping nonfiniteChannel("", noiseRange);
    EXPECT_EQ(
        nonfiniteChannel.GetExactDistribution(1e-3, 1),
        stableDistribution);

    WriteDistributionFile(
        stableCachePath,
        {{"I", 1.0}});
    AmplitudeDamping invalidReconstructionChannel("", noiseRange);
    EXPECT_EQ(
        invalidReconstructionChannel.GetExactDistribution(1e-3, 1),
        stableDistribution);
}

TEST_F(ChannelImplementationsStandaloneTest, DirectStableConstructionIgnoresChannelRepresentationCaches) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimDirectStableDistributionConstruction");
    StableDistributionConstructionProbe channel;

    std::vector<double> infidelities =
        GenerateRange(1e-8, 1e-1, 33, true);
    infidelities.push_back(1e-3);
    for (const double infidelity : infidelities) {
        channel.GetPauliTransferMatrix(infidelity, 1);
    }

    channel.ResetGenerationCount();
    const auto stableRegions = channel.ConstructStableRegions();

    EXPECT_GT(channel.GenerationCount(), 0u);
    ASSERT_FALSE(stableRegions.empty());
    EXPECT_TRUE(
        stableRegions.front()
            .referenceDistribution
            .contains("I"));
    EXPECT_FALSE(
        std::filesystem::exists(
            GetChannelDir() /
            channel.GetChannelIdentifier(true) /
            "StableDistributionRegions" /
            "1q.bin"));
}

///////////////////////////////////////////
/// @brief General five-rate two-qubit amplitude damping: CPTP, PTM, and |11> population decay.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingGeneralRatesTwoQubit) {
    const double testInfidelity = 0.04;
    const std::size_t numQubits = 2;

    AmplitudeDamping generalChannel("1|1|1|1|1", testNoiseRange);
    const double gamma = generalChannel.GetStrength(testInfidelity, numQubits);
    ASSERT_GE(gamma, 0.0);
    ASSERT_LE(gamma, 1.0);

    const auto kraus = generalChannel.GetKrausOperators(testInfidelity, numQubits);
    const auto referenceKraus = BuildReferenceGeneralTwoQubitAmplitudeDampingKraus(
        gamma, 1.0, 1.0, 1.0, 1.0, 1.0);
    ASSERT_EQ(kraus.size(), 6u) << "General two-qubit channel has K0 plus five jump operators";
    ASSERT_EQ(referenceKraus.size(), kraus.size());
    ExpectKrausCompletenessIdentity(kraus, "AmplitudeDamping general rates", 1e-10);
    EXPECT_TRUE(KrausSetsInduceSameChannel(kraus, referenceKraus, 1e-10))
        << "General-rate Kraus should match reference construction at optimized gamma";

    Eigen::MatrixXcd rho11 = Eigen::MatrixXcd::Zero(4, 4);
    rho11(3, 3) = 1.0;
    const Eigen::MatrixXcd evolved = ApplyChannel(kraus, rho11);
    const double expectedSurvival = 1.0 - 3.0 * gamma;
    EXPECT_NEAR(evolved(3, 3).real(), expectedSurvival, 1e-10)
        << "|11> survival should be 1 - gamma*(r_11->10 + r_11->01 + r_11->00)";
    EXPECT_NEAR(evolved(2, 2).real(), gamma, 1e-10) << "|10> population from |11>->|10>";
    EXPECT_NEAR(evolved(1, 1).real(), gamma, 1e-10) << "|01> population from |11>->|01>";
    EXPECT_NEAR(evolved(0, 0).real(), gamma, 1e-10) << "|00> population from |11>->|00>";
    EXPECT_NEAR(evolved.trace().real(), 1.0, 1e-10);

    ExpectValidKrausAndPtmRepresentations(
        generalChannel,
        "AmplitudeDamping general rates",
        testInfidelity,
        numQubits,
        1e-10,
        1e-10,
        1e-10);
}

///////////////////////////////////////////
/// @brief Single-qubit Kraus are unchanged for parameterized two-qubit argument modes.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingOneQubitIgnoresTwoQubitArgumentModes) {
    const double testInfidelity = 0.08;
    const std::size_t numQubits = 1;

    AmplitudeDamping defaultChannel("", testNoiseRange);
    AmplitudeDamping tensorChannel("2", testNoiseRange);
    AmplitudeDamping generalChannel("1|1|1|1|1", testNoiseRange);

    const auto defaultKraus = defaultChannel.GetKrausOperators(testInfidelity, numQubits);
    const auto tensorKraus = tensorChannel.GetKrausOperators(testInfidelity, numQubits);
    const auto generalKraus = generalChannel.GetKrausOperators(testInfidelity, numQubits);

    ASSERT_EQ(defaultKraus.size(), 2u);
    EXPECT_TRUE(KrausSetsInduceSameChannel(defaultKraus, tensorKraus, 1e-12));
    EXPECT_TRUE(KrausSetsInduceSameChannel(defaultKraus, generalKraus, 1e-12));
}

///////////////////////////////////////////
/// @brief Invalid amplitude-damping argument strings and CPTP bounds are rejected.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingInvalidArguments) {
    EXPECT_THROW(AmplitudeDamping::NormalizeArgumentFormat("1|2|3"), std::invalid_argument);
    EXPECT_THROW(AmplitudeDamping::NormalizeArgumentFormat("-1"), std::invalid_argument);
    EXPECT_THROW(AmplitudeDamping::NormalizeArgumentFormat("0|0|0|0|0"), std::invalid_argument);
    EXPECT_THROW(AmplitudeDamping::NormalizeArgumentFormat("not_a_number"), std::invalid_argument);

    EXPECT_THROW(
        BuildReferenceGeneralTwoQubitAmplitudeDampingKraus(0.4, 1.0, 1.0, 1.0, 1.0, 1.0),
        std::invalid_argument)
        << "Three |11> jumps at gamma=0.4 with unit rates violate CPTP (sum > 1)";

    EXPECT_NO_THROW(
        BuildReferenceGeneralTwoQubitAmplitudeDampingKraus(0.3, 1.0, 1.0, 1.0, 1.0, 1.0))
        << "Three |11> jumps at gamma=0.3 with unit rates remain CPTP";

    EXPECT_THROW(
        BuildReferenceSingleQubitAmplitudeDampingKraus(1.01),
        std::invalid_argument);
}

///////////////////////////////////////////
/// @brief Two-qubit amplitude-damping parameterizations produce distinct channels.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingQubitCountBehavior) {
    const double testInfidelity = 0.05;
    const int twoQubits = 2;

    AmplitudeDamping defaultChannel("", testNoiseRange);
    AmplitudeDamping tensorChannel("2", testNoiseRange);
    AmplitudeDamping generalChannel("1|1|1|1|1", testNoiseRange);

    const auto tensorTwoQubitKraus = tensorChannel.GetKrausOperators(testInfidelity, twoQubits);
    const auto generalTwoQubitKraus = generalChannel.GetKrausOperators(testInfidelity, twoQubits);
    ASSERT_EQ(tensorTwoQubitKraus.size(), 4u);
    ASSERT_EQ(generalTwoQubitKraus.size(), 6u);

    const auto defaultTwoQubitKraus = defaultChannel.GetKrausOperators(testInfidelity, twoQubits);
    EXPECT_FALSE(KrausSetsInduceSameChannel(defaultTwoQubitKraus, tensorTwoQubitKraus, 1e-8))
        << "Default symmetric 2q AD should differ from tensor-modifier 2q AD";
    EXPECT_FALSE(KrausSetsInduceSameChannel(defaultTwoQubitKraus, generalTwoQubitKraus, 1e-8))
        << "Default symmetric 2q AD should differ from general-rate 2q AD";
}

///////////////////////////////////////////
/// @brief Canonicalization for two-qubit-only channel parameters.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, TwoQubitChannelArgumentNormalization) {
    EXPECT_EQ(Unitary::NormalizeArgumentFormat("Z|0|0|1"), "Z");
    EXPECT_EQ(Unitary::NormalizeArgumentFormat("Z|0|0|2"), "Z");
    EXPECT_EQ(Unitary::NormalizeArgumentFormat("0|0|0|1"), "0");
    EXPECT_EQ(Unitary::NormalizeArgumentFormat("Z|1|2|3"), "Z|1|2|3");
    EXPECT_EQ(Unitary::NormalizeArgumentFormat("Z|2|4|6"), "Z|1|2|3");
    EXPECT_THROW(Unitary::NormalizeArgumentFormat("Z|1|2"), std::invalid_argument);
    EXPECT_THROW(Unitary::NormalizeArgumentFormat("Z|1.0|2|3"), std::invalid_argument);
    EXPECT_THROW(Unitary::NormalizeArgumentFormat("Z|-1|0|1"), std::invalid_argument);
    EXPECT_THROW(Unitary::NormalizeArgumentFormat("Z|0|0|0"), std::invalid_argument);
    EXPECT_THROW(Unitary::NormalizeArgumentFormat("Z|nan|0|1"), std::invalid_argument);
    EXPECT_THROW(Unitary::NormalizeArgumentFormat("Z|inf|0|1"), std::invalid_argument);

    EXPECT_EQ(Nonunitary::NormalizeArgumentFormat("2|0|1|1|1"), "2|0");
    EXPECT_EQ(Nonunitary::NormalizeArgumentFormat("2|0|2|2|2"), "2|0");
    EXPECT_EQ(
        Nonunitary::NormalizeArgumentFormat("2|0|2|1|4"),
        "2|0|2|1|4");
    EXPECT_EQ(Nonunitary::NormalizeArgumentFormat("2|0|4|2|8"), "2|0|2|1|4");
    EXPECT_THROW(Nonunitary::NormalizeArgumentFormat("2|0|2.0|1|4"), std::invalid_argument);
    EXPECT_THROW(Nonunitary::NormalizeArgumentFormat("2|0|-1|1|1"), std::invalid_argument);
    EXPECT_THROW(Nonunitary::NormalizeArgumentFormat("2|0|0|0|0"), std::invalid_argument);
    EXPECT_THROW(Nonunitary::NormalizeArgumentFormat("2|0|nan|1|1"), std::invalid_argument);
    EXPECT_THROW(Nonunitary::NormalizeArgumentFormat("2|0|inf|1|1"), std::invalid_argument);

    EXPECT_EQ(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|1|1|1"), "3|0");
    EXPECT_EQ(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|2|2|2"), "3|0");
    EXPECT_EQ(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|1|2|3"), "3|0|1|2|3");
    EXPECT_EQ(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|2|4|6"), "3|0|1|2|3");
    EXPECT_THROW(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|1.0|2|3"), std::invalid_argument);
    EXPECT_THROW(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|-1|1|1"), std::invalid_argument);
    EXPECT_THROW(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|0|0|0"), std::invalid_argument);
    EXPECT_THROW(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|nan|1|1"), std::invalid_argument);
    EXPECT_THROW(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|inf|1|1"), std::invalid_argument);
}

///////////////////////////////////////////
/// @brief Channel factory wiring for parameterized amplitude damping.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingChannelFactoryWiring) {
    const double testInfidelity = 0.03;
    const std::size_t numQubits = 2;

    Channel tensorWrapped("AmplitudeDamping(2)", testNoiseRange);
    AmplitudeDamping tensorDirect("2", testNoiseRange);

    const auto wrappedKraus = tensorWrapped().GetKrausOperators(testInfidelity, numQubits);
    const auto directKraus = tensorDirect.GetKrausOperators(testInfidelity, numQubits);

    EXPECT_EQ(tensorWrapped().GetChannelIdentifier(), tensorDirect.GetChannelIdentifier());
    EXPECT_TRUE(KrausSetsInduceSameChannel(wrappedKraus, directKraus, 1e-12));
}

///////////////////////////////////////////
/// @brief PauliTwirling canonicalizes the wrapped channel through the inner channel normalizer.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, PauliTwirlingArgumentNormalization) {
    EXPECT_EQ(
        PauliTwirling::NormalizeArgumentFormat(" AmplitudeDamping(2|4|2|4|2) "),
        "AmplitudeDamping(0.5|1|0.5|1|0.5)");
    EXPECT_EQ(
        Channel::ConstructChannelIdentifier("PauliTwirling(AmplitudeDamping(2))"),
        "PauliTwirling(AmplitudeDamping(2))");
    EXPECT_THROW(PauliTwirling::NormalizeArgumentFormat("   "), std::invalid_argument);
}

///////////////////////////////////////////
/// @brief PauliTwirling exact distribution matches the closed-form single-qubit AD twirl.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, PauliTwirlingAmplitudeDampingExactDistribution) {
    const double testInfidelity = 0.04;
    const std::size_t numQubits = 1;

    AmplitudeDamping innerChannel("", testNoiseRange);
    Channel twirledChannel("PauliTwirling(AmplitudeDamping)", testNoiseRange);

    const double gamma = innerChannel.GetStrength(testInfidelity, numQubits);
    const double noJumpExcitedAmplitude = std::sqrt(1.0 - gamma);
    const std::unordered_map<std::string, double> expected = {
        {"I", std::pow(1.0 + noJumpExcitedAmplitude, 2) / 4.0},
        {"X", gamma / 4.0},
        {"Y", gamma / 4.0},
        {"Z", std::pow(1.0 - noJumpExcitedAmplitude, 2) / 4.0},
    };

    const auto distribution = twirledChannel().GetExactDistribution(testInfidelity, numQubits);
    ASSERT_EQ(distribution.size(), expected.size());
    double probabilitySum = 0.0;
    for (const auto& [label, expectedProbability] : expected) {
        ASSERT_TRUE(distribution.contains(label));
        EXPECT_NEAR(distribution.at(label), expectedProbability, 1e-10);
        probabilitySum += distribution.at(label);
    }
    EXPECT_NEAR(probabilitySum, 1.0, 1e-12);
}

///////////////////////////////////////////
/// @brief PauliTwirling Kraus operators are Pauli operators scaled by square-root probabilities.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, PauliTwirlingKrausAndInheritedPtmArePauliDiagonal) {
    const double testInfidelity = 0.04;
    const std::size_t numQubits = 1;

    Channel twirledChannel("PauliTwirling(AmplitudeDamping)", testNoiseRange);
    const auto distribution = twirledChannel().GetExactDistribution(testInfidelity, numQubits);
    const auto krausOperators = twirledChannel().GetKrausOperators(testInfidelity, numQubits);

    ASSERT_EQ(krausOperators.size(), distribution.size());
    ExpectKrausCompletenessIdentity(krausOperators, "PauliTwirling(AmplitudeDamping)", 1e-10);

    const auto paulis = GetPauliOperators(numQubits);
    for (const auto& kraus : krausOperators) {
        bool matchedPauli = false;
        for (const auto& [label, probability] : distribution) {
            if (probability <= PAULI_TWIRLING_ZERO_TOLERANCE) {
                continue;
            }
            const Eigen::MatrixXcd expectedKraus = std::sqrt(probability) * paulis.at(label);
            matchedPauli = matchedPauli || kraus.isApprox(expectedKraus, 1e-10);
        }
        EXPECT_TRUE(matchedPauli) << "Each twirled Kraus operator should equal sqrt(p_P) P";
    }

    const auto ptm = twirledChannel().GetPauliTransferMatrix(testInfidelity, numQubits);
    EXPECT_TRUE(ptm.isApprox(ComputePauliTransferMatrix(krausOperators), 1e-12));
    for (Eigen::Index row = 0; row < ptm.rows(); ++row) {
        for (Eigen::Index col = 0; col < ptm.cols(); ++col) {
            if (row != col) {
                EXPECT_NEAR(ptm(row, col), 0.0, 1e-12);
            }
        }
    }

    const auto& samplingDistribution = twirledChannel().GetSamplingDistribution(testInfidelity, numQubits);
    EXPECT_EQ(samplingDistribution, distribution);
}

///////////////////////////////////////////
/// @brief PauliTwirling preserves average infidelity for a raw strength.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, PauliTwirlingReferenceStrengthPreservesAverageInfidelity) {
    const double referenceStrength = 0.1;
    const std::size_t numQubits = 1;
    const double averageTolerance = 1e-12;

    Channel trueChannel("Unitary(Z)", testNoiseRange);
    Channel twirledChannel("PauliTwirling(Unitary(Z))", testNoiseRange);

    const auto trueKraus = trueChannel().GenerateKrausOperators(referenceStrength, numQubits);
    const auto twirledKraus = twirledChannel().GenerateKrausOperators(referenceStrength, numQubits);

    const double trueAverageInfidelity = CalculateAverageChannelInfidelity(trueKraus);
    const double twirledAverageInfidelity = CalculateAverageChannelInfidelity(twirledKraus);
    EXPECT_NEAR(twirledAverageInfidelity, trueAverageInfidelity, averageTolerance)
        << "Pauli twirling should preserve average channel infidelity at fixed strength";
}

///////////////////////////////////////////
/// @brief Test for unitary channel with different rotation axes
///
/// This test checks that unitary channels match expected behavior
/// for different rotation axes.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, UnitaryChannelRotations) {
    double testStrength = 0.1;
    int numQubits = 1;
    
    // Test X rotation
    auto xKraus = xRotation->GetKrausOperators(testStrength, numQubits);
    EXPECT_EQ(xKraus.size(), 1) << "Unitary channel should have 1 Kraus operator";
    
    // Check that the operator is unitary
    auto xOperator = xKraus[0];
    auto xProduct = xOperator * xOperator.adjoint();
    EXPECT_TRUE(MatricesApproximatelyEqual(xProduct, I)) << "X rotation operator should be unitary";
    
    // Test Y rotation
    auto yKraus = yRotation->GetKrausOperators(testStrength, numQubits);
    EXPECT_EQ(yKraus.size(), 1) << "Unitary channel should have 1 Kraus operator";
    
    auto yOperator = yKraus[0];
    auto yProduct = yOperator * yOperator.adjoint();
    EXPECT_TRUE(MatricesApproximatelyEqual(yProduct, I)) << "Y rotation operator should be unitary";
    
    // Test Z rotation
    auto zKraus = zRotation->GetKrausOperators(testStrength, numQubits);
    EXPECT_EQ(zKraus.size(), 1) << "Unitary channel should have 1 Kraus operator";
    
    auto zOperator = zKraus[0];
    auto zProduct = zOperator * zOperator.adjoint();
    EXPECT_TRUE(MatricesApproximatelyEqual(zProduct, I)) << "Z rotation operator should be unitary";
    
    // Test that all operators are different
    EXPECT_FALSE(MatricesApproximatelyEqual(xOperator, yOperator)) 
        << "X and Y rotation operators should be different";
    EXPECT_FALSE(MatricesApproximatelyEqual(xOperator, zOperator)) 
        << "X and Z rotation operators should be different";
    EXPECT_FALSE(MatricesApproximatelyEqual(yOperator, zOperator)) 
        << "Y and Z rotation operators should be different";
}

///////////////////////////////////////////
/// @brief Unitary two-qubit defaults use the direct A tensor A generator.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryTwoQubitDefaultUsesPauliPairGenerator) {
    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    const double testInfidelity = 0.02;
    const std::size_t numQubits = 2;
    Unitary zRotation("Z", noiseRange);

    const double strength = zRotation.GetStrength(testInfidelity, numQubits);
    const auto kraus = zRotation.GetKrausOperators(testInfidelity, numQubits);
    ASSERT_EQ(kraus.size(), 1u);

    const Eigen::MatrixXcd expected =
        (-std::complex<double>(0, strength) * Eigen::kroneckerProduct(Z, Z).eval() / 2.0).exp();
    EXPECT_TRUE(MatricesApproximatelyEqual(kraus.front(), expected, 1e-8))
        << "Unitary(Z) should default to exp[-i theta/2 Z tensor Z]";
}

TEST_F(ChannelImplementationsStandaloneTest, DISABLED_FreshRandomUnitaryTwoQubitSeedPassesDecompositionValidation) {
    const std::string testSeed = "92006";
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        ("FaultSimRandomUnitaryTwoQubitValidation_" + testSeed));
    const std::tuple<double, double, std::size_t> noiseRange = {1e-9, 1e-1, 9};
    Unitary randomUnitary(testSeed, noiseRange);

    EXPECT_NO_THROW(
        randomUnitary.GetKrausOperators(1e-3, 2));

    const std::filesystem::path stableDistributionDirectory =
        GetChannelDir() /
        randomUnitary.GetChannelIdentifier(true) /
        "StableDistributionRegions";
    const std::filesystem::path oneQubitStableDistributionFile =
        stableDistributionDirectory / "1q.bin";
    const std::filesystem::path twoQubitStableDistributionFile =
        stableDistributionDirectory / "2q.bin";
    ASSERT_TRUE(std::filesystem::exists(oneQubitStableDistributionFile));
    ASSERT_TRUE(std::filesystem::exists(twoQubitStableDistributionFile));

    const auto oneQubitDistribution =
        randomUnitary.GetExactDistribution(1e-3, 1);
    const auto twoQubitDistribution =
        randomUnitary.GetExactDistribution(1e-3, 2);
    const auto oneQubitWriteTime =
        std::filesystem::last_write_time(oneQubitStableDistributionFile);
    const auto twoQubitWriteTime =
        std::filesystem::last_write_time(twoQubitStableDistributionFile);

    const std::filesystem::path channelDirectory =
        GetChannelDir() /
        randomUnitary.GetChannelIdentifier(true);
    std::filesystem::remove_all(
        channelDirectory /
        "ExactDistributions");
    std::filesystem::remove(
        channelDirectory /
        "exact_dist_cache.bin");

    Unitary loadedRandomUnitary(testSeed, noiseRange);
    EXPECT_EQ(
        loadedRandomUnitary.GetExactDistribution(1e-3, 1),
        oneQubitDistribution);
    EXPECT_EQ(
        loadedRandomUnitary.GetExactDistribution(1e-3, 2),
        twoQubitDistribution);
    EXPECT_EQ(
        std::filesystem::last_write_time(oneQubitStableDistributionFile),
        oneQubitWriteTime);
    EXPECT_EQ(
        std::filesystem::last_write_time(twoQubitStableDistributionFile),
        twoQubitWriteTime);
}

///////////////////////////////////////////
/// @brief Weighted unitary two-qubit arguments normalize into the requested generator.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryTwoQubitWeightedGenerator) {
    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    const double testInfidelity = 0.02;
    const std::size_t numQubits = 2;
    Unitary zRotation("Z|1|2|3", noiseRange);

    const double strength = zRotation.GetStrength(testInfidelity, numQubits);
    const auto kraus = zRotation.GetKrausOperators(testInfidelity, numQubits);
    ASSERT_EQ(kraus.size(), 1u);

    const Eigen::MatrixXcd generator =
        (1.0 / 6.0) * Eigen::kroneckerProduct(Z, I).eval() +
        (2.0 / 6.0) * Eigen::kroneckerProduct(I, Z).eval() +
        (3.0 / 6.0) * Eigen::kroneckerProduct(Z, Z).eval();
    const Eigen::MatrixXcd expected =
        (-std::complex<double>(0, strength) * generator / 2.0).exp();
    EXPECT_TRUE(MatricesApproximatelyEqual(kraus.front(), expected, 1e-8));
}

///////////////////////////////////////////
/// @brief Unitary two-qubit parameters leave the single-qubit channel unchanged.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryOneQubitIgnoresTwoQubitWeights) {
    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    const double testInfidelity = 0.02;
    Unitary defaultZ("Z", noiseRange);
    Unitary weightedZ("Z|1|2|3", noiseRange);

    const auto defaultKraus = defaultZ.GetKrausOperators(testInfidelity, 1);
    const auto weightedKraus = weightedZ.GetKrausOperators(testInfidelity, 1);
    ASSERT_EQ(defaultKraus.size(), 1u);
    ASSERT_EQ(weightedKraus.size(), 1u);
    EXPECT_TRUE(KrausSetsInduceSameChannel(defaultKraus, weightedKraus, 1e-12));
}

///////////////////////////////////////////
/// @brief Two-qubit unitary generators remain Hermitian with spectral norm one.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryTwoQubitGeneratorIsHermitianAndSpectralNormOne) {
    const std::filesystem::path resourcesPath =
        std::filesystem::temp_directory_path() / "faultsim_unitary_two_qubit_generator_norm_test";
    ScopedResourcesPath scopedResources(resourcesPath);

    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    struct Case {
        std::string args;
        const Eigen::MatrixXcd* sigma;
        double aiWeight;
        double iaWeight;
        double aaWeight;
    };
    const std::vector<Case> cases = {
        {"X", &X, 0.0, 0.0, 1.0},
        {"Y|1|0|1", &Y, 0.5, 0.0, 0.5},
        {"Z|1|2|3", &Z, 1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0},
        {"X|2|1|0", &X, 2.0 / 3.0, 1.0 / 3.0, 0.0},
    };

    for (const auto& testCase : cases) {
        const Eigen::MatrixXcd& sigma = *testCase.sigma;
        ASSERT_TRUE(sigma.isApprox(sigma.adjoint(), 1e-14))
            << testCase.args << ": single-qubit axis must be Hermitian";
        const double sigmaFrobeniusPerDim =
            std::sqrt((sigma.adjoint() * sigma).trace().real() / 2.0);
        EXPECT_NEAR(sigmaFrobeniusPerDim, 1.0, 1e-14)
            << testCase.args << ": single-qubit axis should have normalized Frobenius norm one";

        const Eigen::MatrixXcd generator =
            testCase.aiWeight * Eigen::kroneckerProduct(sigma, I).eval() +
            testCase.iaWeight * Eigen::kroneckerProduct(I, sigma).eval() +
            testCase.aaWeight * Eigen::kroneckerProduct(sigma, sigma).eval();

        EXPECT_TRUE(generator.isApprox(generator.adjoint(), 1e-14))
            << testCase.args << ": two-qubit generator must be Hermitian";

        const double generatorFrobeniusPerDim =
            std::sqrt((generator.adjoint() * generator).trace().real() / 4.0);
        const double expectedFrobeniusPerDim =
            std::sqrt(
                testCase.aiWeight * testCase.aiWeight +
                testCase.iaWeight * testCase.iaWeight +
                testCase.aaWeight * testCase.aaWeight);
        EXPECT_NEAR(generatorFrobeniusPerDim, expectedFrobeniusPerDim, 1e-14)
            << testCase.args << ": Pauli-product terms should remain Hilbert-Schmidt orthogonal";

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eigensolver(generator);
        ASSERT_EQ(eigensolver.info(), Eigen::Success)
            << testCase.args << ": generator eigendecomposition failed";
        const double spectralNorm = eigensolver.eigenvalues().cwiseAbs().maxCoeff();
        EXPECT_NEAR(spectralNorm, 1.0, 1e-14)
            << testCase.args << ": positive normalized weights should give ||G||_2 = 1";

        Unitary unitaryChannel(testCase.args, noiseRange);
        const ChannelBase& channelBase = unitaryChannel;
        const auto kraus =
            channelBase.GenerateKrausOperators(
                M_PI,
                2);
        ASSERT_EQ(kraus.size(), 1u);

        const Eigen::MatrixXcd expectedUnitary =
            (-std::complex<double>(0, M_PI) * generator / 2.0).exp();
        EXPECT_TRUE(kraus.front().isApprox(expectedUnitary, 1e-10))
            << testCase.args << ": production Kraus operator should equal exp[-i pi G / 2]";

        const Eigen::MatrixXcd id4 = Eigen::MatrixXcd::Identity(4, 4);
        EXPECT_TRUE((kraus.front().adjoint() * kraus.front()).isApprox(id4, 1e-12))
            << testCase.args << ": generated Kraus operator must be unitary";
    }
}

///////////////////////////////////////////
/// @brief Exact unitary metric formulas and inverses agree for supported 1Q axes.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryOneQubitMetricsUseExactInverses) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "faultsim_exact_unitary_one_qubit_metrics");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-9, 1.0, 9};

    for (const std::string axis : {"X", "Y", "Z"}) {
        Unitary channel(axis, noiseRange);
        const ChannelBase& channelBase = channel;
        for (const double strength :
             {0.0, 1e-4, 0.2, 1.0, M_PI}) {
            const double wrstInfidelity =
                std::pow(std::sin(strength / 2.0), 2);
            const double averageInfidelity =
                (2.0 / 3.0) * wrstInfidelity;

            EXPECT_NEAR(
                channel.GetStrength(wrstInfidelity, 1),
                strength,
                1e-10)
                << axis;
            const double resolvedWrstInfidelity =
                channelBase.ResolveChannelInfidelity(
                    averageInfidelity,
                    1,
                    "ChannelInfidelity(AVG)");
            EXPECT_NEAR(
                resolvedWrstInfidelity,
                wrstInfidelity,
                1e-10)
                << axis;

            const auto krausOperators =
                channelBase.GenerateKrausOperators(
                    strength,
                    1);
            EXPECT_NEAR(
                CalculateAverageChannelInfidelity(
                    krausOperators),
                averageInfidelity,
                1e-12)
                << axis;
            EXPECT_TRUE(
                (krausOperators.front().adjoint() *
                 krausOperators.front())
                    .isApprox(
                        Eigen::MatrixXcd::Identity(2, 2),
                        1e-12));
        }
        EXPECT_THROW(
            channelBase.ResolveChannelInfidelity(
                0.8,
                1,
                "ChannelInfidelity(AVG)"),
            std::runtime_error);
    }
}

///////////////////////////////////////////
/// @brief Exact weighted 2Q unitary metrics invert the analytical spectrum.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryTwoQubitMetricsUseExactSpectrum) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "faultsim_exact_unitary_two_qubit_metrics");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-9, 1.0, 9};
    struct Case {
        std::string args;
        double aiWeight;
        double iaWeight;
        double aaWeight;
    };
    const std::vector<Case> cases = {
        {"Z", 0.0, 0.0, 1.0},
        {"Z|1|0|0", 1.0, 0.0, 0.0},
        {"Z|0|1|0", 0.0, 1.0, 0.0},
        {"Z|1|1|1", 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0},
        {"Z|1|2|3", 1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0},
    };

    for (const auto& testCase : cases) {
        Unitary channel(testCase.args, noiseRange);
        const ChannelBase& channelBase = channel;
        std::vector<double> eigenvalues;
        for (const double firstEigenvalue : {-1.0, 1.0}) {
            for (const double secondEigenvalue : {-1.0, 1.0}) {
                eigenvalues.push_back(
                    testCase.aiWeight * firstEigenvalue +
                    testCase.iaWeight * secondEigenvalue +
                    testCase.aaWeight * firstEigenvalue * secondEigenvalue);
            }
        }
        const auto [minimumIt, maximumIt] =
            std::minmax_element(
                eigenvalues.begin(),
                eigenvalues.end());
        const double spectralDiameter =
            *maximumIt - *minimumIt;

        double priorWrstInfidelity = -1.0;
        double priorAverageInfidelity = -1.0;
        for (const double strength :
             {0.0, 1e-4, 0.2, 1.0, M_PI}) {
            const double wrstInfidelity =
                std::pow(
                    std::sin(
                        strength * spectralDiameter / 4.0),
                    2);
            std::complex<double> trace = 0.0;
            for (const double eigenvalue : eigenvalues) {
                trace += std::exp(
                    std::complex<double>(
                        0.0,
                        -0.5 * strength * eigenvalue));
            }
            const double averageInfidelity =
                (16.0 - std::norm(trace)) / 20.0;

            EXPECT_GE(wrstInfidelity + 1e-14, priorWrstInfidelity);
            EXPECT_GE(averageInfidelity + 1e-14, priorAverageInfidelity);
            priorWrstInfidelity = wrstInfidelity;
            priorAverageInfidelity = averageInfidelity;

            EXPECT_NEAR(
                channel.GetStrength(wrstInfidelity, 2),
                strength,
                1e-9)
                << testCase.args;
            const double resolvedWrstInfidelity =
                channelBase.ResolveChannelInfidelity(
                    averageInfidelity,
                    2,
                    "ChannelInfidelity(AVG)");
            const double resolvedStrength =
                channel.GetStrength(
                    resolvedWrstInfidelity,
                    2);
            const auto resolvedKrausOperators =
                channelBase.GenerateKrausOperators(
                    resolvedStrength,
                    2);
            EXPECT_NEAR(
                CalculateAverageChannelInfidelity(
                    resolvedKrausOperators),
                averageInfidelity,
                std::max(
                    1e-10,
                    averageInfidelity * 1e-3))
                << testCase.args;

            const auto krausOperators =
                channelBase.GenerateKrausOperators(
                    strength,
                    2);
            EXPECT_NEAR(
                CalculateAverageChannelInfidelity(
                    krausOperators),
                averageInfidelity,
                1e-12)
                << testCase.args;
            EXPECT_TRUE(
                (krausOperators.front().adjoint() *
                 krausOperators.front())
                    .isApprox(
                        Eigen::MatrixXcd::Identity(4, 4),
                        1e-12));
        }

        const double maximumWrstInfidelity =
            std::pow(
                std::sin(
                    M_PI * spectralDiameter / 4.0),
                2);
        if (maximumWrstInfidelity + 0.02 <= 1.0) {
            EXPECT_THROW(
                channel.GetStrength(
                    maximumWrstInfidelity + 0.02,
                    2),
                std::runtime_error);
        }
        std::complex<double> maximumTrace = 0.0;
        for (const double eigenvalue : eigenvalues) {
            maximumTrace += std::exp(
                std::complex<double>(
                    0.0,
                    -0.5 * M_PI * eigenvalue));
        }
        const double maximumAverageInfidelity =
            (16.0 - std::norm(maximumTrace)) / 20.0;
        if (maximumAverageInfidelity + 0.02 <= 1.0) {
            EXPECT_THROW(
                channelBase.ResolveChannelInfidelity(
                    maximumAverageInfidelity + 0.02,
                    2,
                    "ChannelInfidelity(AVG)"),
                std::runtime_error);
        }
    }
}

///////////////////////////////////////////
/// @brief Test for nonunitary channel
///
/// This test checks that nonunitary channels match expected behavior
/// and generate appropriate Kraus operators.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, NonunitaryChannel) {
    double testStrength = 0.1;
    int numQubits = 1;
    
    // Test nonunitary channel with 2 operators
    auto nonunitary2Kraus = nonunitary2->GetKrausOperators(testStrength, numQubits);
    EXPECT_EQ(nonunitary2Kraus.size(), 2) << "Nonunitary(2) should have 2 Kraus operators";
    
    // Test nonunitary channel with 5 operators
    auto nonunitary5Kraus = nonunitary5->GetKrausOperators(testStrength, numQubits);
    EXPECT_EQ(nonunitary5Kraus.size(), 5) << "Nonunitary(5) should have 5 Kraus operators";
    
    // Check that all operators are 2x2 for single qubit
    for (const auto& op : nonunitary2Kraus) {
        EXPECT_EQ(op.rows(), 2) << "Single qubit Kraus operators should be 2x2";
        EXPECT_EQ(op.cols(), 2) << "Single qubit Kraus operators should be 2x2";
    }
    
    for (const auto& op : nonunitary5Kraus) {
        EXPECT_EQ(op.rows(), 2) << "Single qubit Kraus operators should be 2x2";
        EXPECT_EQ(op.cols(), 2) << "Single qubit Kraus operators should be 2x2";
    }
    
    // Test that channel preserves trace
    Eigen::MatrixXcd testState = (Eigen::MatrixXcd(2, 2) << 0.5, 0.5, 0.5, 0.5).finished();
    auto result2 = ApplyChannel(nonunitary2Kraus, testState);
    auto result5 = ApplyChannel(nonunitary5Kraus, testState);
    
    EXPECT_NEAR(result2.trace().real(), 1.0, 1e-10) << "Nonunitary(2) should preserve trace";
    EXPECT_NEAR(result5.trace().real(), 1.0, 1e-10) << "Nonunitary(5) should preserve trace";
}

///////////////////////////////////////////
/// @brief Nonunitary alpha variants share the base single-qubit seed behavior.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, NonunitaryOneQubitIgnoresTwoQubitAlphas) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() / "FaultSimNonunitaryAlphaOneQubit");
    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.05, 3};
    Nonunitary baseChannel("2|92001", noiseRange);
    Nonunitary alphaChannel("2|92001|2|1|4", noiseRange);

    const double testInfidelity = 0.02;
    const auto baseKraus = baseChannel.GetKrausOperators(testInfidelity, 1);
    const auto alphaKraus = alphaChannel.GetKrausOperators(testInfidelity, 1);
    EXPECT_TRUE(KrausSetsInduceSameChannel(baseKraus, alphaKraus, 1e-12))
        << "Two-qubit alpha parameters must not alter the single-qubit channel";
}

///////////////////////////////////////////
/// @brief Nonunitary two-qubit construction includes local, correlated, and completion families.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, DISABLED_NonunitaryTwoQubitUsesLocalCorrelatedCompletionFamilies) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() / "FaultSimNonunitaryTwoQubitFamilies");
    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.05, 3};
    const double testInfidelity = 0.02;
    const std::filesystem::path seedDir =
        GetChannelDir() / ConstructParameterizedIdentifier("Nonunitary", "2|92003", "()", true);
    const std::filesystem::path singleQubitSeedPath = seedDir / "KrausSeed.bin";
    const std::filesystem::path defaultTwoQubitSeedPath =
        seedDir / "TwoQubitSeeds" / "TwoQubitKrausSeed_1_1_1.bin";
    const std::filesystem::path weightedTwoQubitSeedPath =
        seedDir / "TwoQubitSeeds" / "TwoQubitKrausSeed_2_1_4.bin";
    const std::filesystem::path rightOnlyTwoQubitSeedPath =
        seedDir / "TwoQubitSeeds" / "TwoQubitKrausSeed_0_1_0.bin";

    Nonunitary baseChannel("2|92003", noiseRange);
    const auto baseKraus = baseChannel.GetKrausOperators(testInfidelity, 2);
    ASSERT_EQ(baseKraus.size(), 4u)
        << "Nonunitary(2|id) should produce K tensor I, I tensor K, C, and completion";
    ExpectKrausCompletenessIdentity(baseKraus, "Nonunitary default two-qubit", 1e-8);
    ASSERT_TRUE(std::filesystem::exists(singleQubitSeedPath));
    ASSERT_TRUE(std::filesystem::exists(defaultTwoQubitSeedPath));
    const std::filesystem::path stableDistributionDirectory =
        GetChannelDir() /
        baseChannel.GetChannelIdentifier(true) /
        "StableDistributionRegions";
    ASSERT_TRUE(
        std::filesystem::exists(
            stableDistributionDirectory /
            "1q.bin"));
    ASSERT_TRUE(
        std::filesystem::exists(
            stableDistributionDirectory /
            "2q.bin"));
    constexpr double adjacentInfidelity = 1.2e-5;
    constexpr double adjacentInfidelityScale = 1.0 + 1e-6;
    const auto adjacentReferenceDistribution =
        baseChannel.GetExactDistribution(
            adjacentInfidelity,
            2);
    const auto adjacentTargetDistribution =
        baseChannel.GetExactDistribution(
            adjacentInfidelity *
                adjacentInfidelityScale,
            2);
    ASSERT_EQ(
        adjacentReferenceDistribution.size(),
        adjacentTargetDistribution.size());
    const double adjacentReferenceGamma =
        1.0 -
        adjacentReferenceDistribution.at("I");
    const double adjacentTargetGamma =
        1.0 -
        adjacentTargetDistribution.at("I");
    for (const auto& [label, referenceWeight] :
         adjacentReferenceDistribution) {
        ASSERT_TRUE(
            adjacentTargetDistribution.contains(
                label));
        if (label == "I") {
            continue;
        }
        const double referenceProxyWeight =
            referenceWeight /
            adjacentReferenceGamma;
        const double targetProxyWeight =
            adjacentTargetDistribution.at(label) /
            adjacentTargetGamma;
        EXPECT_GT(
            referenceProxyWeight *
                targetProxyWeight,
            0.0)
            << label;
        EXPECT_LT(
            std::max(
                std::abs(
                    targetProxyWeight /
                    referenceProxyWeight),
                std::abs(
                    referenceProxyWeight /
                    targetProxyWeight)),
            1e4)
            << label;
    }
    const auto singleQubitSeedBytes = ReadBinaryFile(singleQubitSeedPath);

    Nonunitary scaledDefaultChannel("2|92003|2|2|2", noiseRange);
    const auto scaledDefaultKraus = scaledDefaultChannel.GetKrausOperators(testInfidelity, 2);
    EXPECT_TRUE(KrausSetsInduceSameChannel(baseKraus, scaledDefaultKraus, 1e-10))
        << "Equal alpha triples should canonicalize to the same default two-qubit channel";
    EXPECT_EQ(ReadBinaryFile(singleQubitSeedPath), singleQubitSeedBytes)
        << "Equal alpha triples should reuse the base single-qubit Kraus seed";

    Nonunitary weightedChannel("2|92003|2|1|4", noiseRange);
    const auto weightedKraus = weightedChannel.GetKrausOperators(testInfidelity, 2);
    ExpectKrausCompletenessIdentity(weightedKraus, "Nonunitary weighted two-qubit", 1e-8);
    ASSERT_TRUE(std::filesystem::exists(weightedTwoQubitSeedPath));
    EXPECT_NE(defaultTwoQubitSeedPath, weightedTwoQubitSeedPath)
        << "Different reduced alpha triples should be keyed to different two-qubit seed files";
    EXPECT_EQ(ReadBinaryFile(singleQubitSeedPath), singleQubitSeedBytes)
        << "Alpha variants should still share the base single-qubit Kraus seed";

    Nonunitary proportionalWeightedChannel("2|92003|4|2|8", noiseRange);
    EXPECT_EQ(
        proportionalWeightedChannel.GetChannelIdentifier(),
        weightedChannel.GetChannelIdentifier());
    const auto proportionalWeightedKraus =
        proportionalWeightedChannel.GetKrausOperators(testInfidelity, 2);
    EXPECT_TRUE(KrausSetsInduceSameChannel(weightedKraus, proportionalWeightedKraus, 1e-10))
        << "Proportional alpha triples should reuse the same reduced two-qubit seed";

    Nonunitary rightOnlyChannel("2|92003|0|1|0", noiseRange);
    const auto rightOnlyKraus = rightOnlyChannel.GetKrausOperators(testInfidelity, 2);
    ASSERT_EQ(rightOnlyKraus.size(), 2u)
        << "Zero alphas should omit the corresponding Kraus families and keep completion";
    ExpectKrausCompletenessIdentity(rightOnlyKraus, "Nonunitary right-only two-qubit", 1e-8);
    EXPECT_FALSE(std::filesystem::exists(rightOnlyTwoQubitSeedPath))
        << "A zero correlated multiplier should not generate an unused two-qubit seed";
    EXPECT_EQ(ReadBinaryFile(singleQubitSeedPath), singleQubitSeedBytes)
        << "Zero-alpha variants should still share the base single-qubit Kraus seed";
}

///////////////////////////////////////////
/// @brief Two-qubit nonunitary strength resolution reaches each requested WRST infidelity.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, DISABLED_NonunitaryTwoQubitStrengthResolutionReachesTargets) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() / "FaultSimNonunitaryTwoQubitStrengthResolution");
    const std::vector<double> targetInfidelities = {1e-5, 1e-4, 1e-3, 1e-2, 1e-1};
    const std::tuple<double, double, std::size_t> noiseRange = {
        targetInfidelities.front(),
        targetInfidelities.back(),
        targetInfidelities.size()};
    Nonunitary channel("5|1", noiseRange);

    for (const double targetInfidelity : targetInfidelities) {
        SCOPED_TRACE("target infidelity=" + ToScientificString(targetInfidelity));
        const Eigen::MatrixXd channelPTM = channel.GetPauliTransferMatrix(targetInfidelity, 2);
        const double achievedInfidelity = CalculateChannelInfidelity(channelPTM);
        EXPECT_NEAR(
            achievedInfidelity,
            targetInfidelity,
            std::max(1e-10, targetInfidelity * 5e-3));
    }
}

///////////////////////////////////////////
/// @brief Test for nonunitary with fixed ratios channel
///
/// This test checks that nonunitary with fixed ratios channels match expected behavior
/// and generate appropriate Kraus operators.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, NonunitaryWithFixedRatiosChannel) {
    double testInfidelity = 0.1;
    int numQubits = 1;
    
    // Test nonunitary with fixed ratios channel with 3 operators
    auto samplingDistribution3NIT = fixedRatios3->GetExactDistribution(testInfidelity, numQubits);
    EXPECT_EQ(samplingDistribution3NIT.size(), 3 + 1) << "NonunitaryWithFixedRatios(3) should have 3 non-identity channels and 1 identity channel in the single qubit decomposition";
    
    // Test nonunitary with fixed ratios channel with 10 operators
    auto samplingDistribution10NIT = fixedRatios10->GetExactDistribution(testInfidelity, numQubits);
    EXPECT_EQ(samplingDistribution10NIT.size(), 10 + 1) << "NonunitaryWithFixedRatios(10) should have 10 non-identity channels and 1 identity channel in the single qubit decomposition";
    
    // Test that channel preserves trace
    Eigen::MatrixXcd testState = (Eigen::MatrixXcd(2, 2) << 0.5, 0.5, 0.5, 0.5).finished();
    auto krausOps3 = fixedRatios3->GetKrausOperators(testInfidelity, numQubits);
    auto krausOps10 = fixedRatios10->GetKrausOperators(testInfidelity, numQubits);
    auto result3 = ApplyChannel(krausOps3, testState);
    auto result10 = ApplyChannel(krausOps10, testState);
    
    EXPECT_NEAR(result3.trace().real(), 1.0, 1e-3) << "NonunitaryWithFixedRatios(3) should preserve trace";
    EXPECT_NEAR(result10.trace().real(), 1.0, 1e-3) << "NonunitaryWithFixedRatios(10) should preserve trace";
}

///////////////////////////////////////////
/// @brief Channels expose only mathematically parameter-independent conditional distributions.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ConditionalDistributionInvarianceClassification) {
    EXPECT_TRUE(balancedDepolarizing->HasParameterIndependentConditionalDistribution(1));
    EXPECT_TRUE(unbalancedDepolarizing->HasParameterIndependentConditionalDistribution(1));
    EXPECT_TRUE(balancedDepolarizing->HasParameterIndependentConditionalDistribution(2));
    EXPECT_FALSE(unbalancedDepolarizing->HasParameterIndependentConditionalDistribution(2));
    EXPECT_TRUE(fixedRatios3->HasParameterIndependentConditionalDistribution(1));
    EXPECT_TRUE(fixedRatios3->HasParameterIndependentConditionalDistribution(2));
    EXPECT_FALSE(amplitudeDamping->HasParameterIndependentConditionalDistribution(1));
    EXPECT_FALSE(zRotation->HasParameterIndependentConditionalDistribution(1));
    EXPECT_FALSE(nonunitary2->HasParameterIndependentConditionalDistribution(1));
}

///////////////////////////////////////////
/// @brief Balanced depolarizing strength and AVG-to-WRST conversion use the exact dimension formula.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, BalancedDepolarizingUsesAnalyticPhysicalMetricMapping) {
    constexpr double targetInfidelity = 0.1;
    EXPECT_NEAR(
        balancedDepolarizing->GetStrength(targetInfidelity, 1),
        0.15,
        1e-12);
    EXPECT_NEAR(
        balancedDepolarizing->GetStrength(targetInfidelity, 2),
        0.125,
        1e-12);
    EXPECT_DOUBLE_EQ(
        balancedDepolarizing->ResolveChannelInfidelity(
            targetInfidelity,
            1,
            "ChannelInfidelity(AVG)"),
        targetInfidelity);
    EXPECT_DOUBLE_EQ(
        balancedDepolarizing->ResolveChannelInfidelity(
            targetInfidelity,
            2,
            "ChannelInfidelity(AVG)"),
        targetInfidelity);
}

///////////////////////////////////////////
/// @brief Fresh fixed-ratio generation should avoid deterministic [-1, 2] ratios.
///////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, TwoTermRatiosHaveBoundedNonzeroNegativity) {
    const auto ratios = GenerateFreshFixedRatios(
        "2|90001",
        std::filesystem::temp_directory_path() / "FaultSimFixedRatiosTwoTermGeneration");
    const RatioSummary summary = SummarizeRatios(ratios);

    ASSERT_EQ(ratios.size(), 2u);
    EXPECT_EQ(summary.negativeCount, 1);
    EXPECT_EQ(summary.positiveCount, 1);
    EXPECT_NEAR(summary.sum, 1.0, 1e-12);
    EXPECT_GE(summary.negativeMass, 1e-2 * (1.0 - 1e-12));
    EXPECT_LE(summary.negativeMass, 0.99 * (1.0 + 1e-12));

    bool hasOldNegativeCoefficient = false;
    bool hasOldPositiveCoefficient = false;
    for (const auto& [_, value] : ratios) {
        hasOldNegativeCoefficient = hasOldNegativeCoefficient || std::abs(value + 1.0) < 1e-12;
        hasOldPositiveCoefficient = hasOldPositiveCoefficient || std::abs(value - 2.0) < 1e-12;
    }
    EXPECT_FALSE(hasOldNegativeCoefficient && hasOldPositiveCoefficient)
        << "Two-term generation should not be forced to [-1, 2].";
}

///////////////////////////////////////////
/// @brief Higher-term fixed-ratio generation should split bounded negativity.
///////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, HigherTermRatiosHaveMixedSignsAndBoundedNegativity) {
    const auto ratios = GenerateFreshFixedRatios(
        "5|90002",
        std::filesystem::temp_directory_path() / "FaultSimFixedRatiosHigherTermGeneration");
    const RatioSummary summary = SummarizeRatios(ratios);

    ASSERT_EQ(ratios.size(), 5u);
    EXPECT_GE(summary.negativeCount, 1);
    EXPECT_GE(summary.positiveCount, 1);
    EXPECT_NEAR(summary.sum, 1.0, 1e-12);
    EXPECT_GE(summary.negativeMass, 1e-2 * (1.0 - 1e-12));
    EXPECT_LE(summary.negativeMass, 0.99 * (1.0 + 1e-12));
}

///////////////////////////////////////////
/// @brief Fixed-ratio correlated labels use only selected single-qubit stabilizer labels.
///////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, TwoQubitCorrelatedLabelsRespectSelectedSingleQubitSet) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() / "FaultSimFixedRatiosCorrelatedLabels");
    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.05, 3};
    const double testInfidelity = 0.02;
    NonunitaryWithFixedRatios channel("3|92002", noiseRange);

    const std::filesystem::path seedDir =
        GetChannelDir() / channel.GetChannelIdentifier(true);
    const std::filesystem::path ratioPath = seedDir / "NonidentityRatios.bin";
    const std::filesystem::path defaultCorrelatedPath =
        seedDir / "TwoQubitSeeds" / "TwoQubitCorrelatedLabels_1_1_1.bin";
    const std::filesystem::path weightedCorrelatedPath =
        seedDir / "TwoQubitSeeds" / "TwoQubitCorrelatedLabels_2_1_5.bin";
    const auto ratios = ReadNonidentityRatios(ratioPath);
    const auto correlatedLabels = ReadTwoQubitCorrelatedLabels(defaultCorrelatedPath);
    ASSERT_EQ(correlatedLabels.size(), ratios.size());

    NonunitaryWithFixedRatios weightedChannel("3|92002|2|1|5", noiseRange);
    const auto weightedKraus = weightedChannel.GetKrausOperators(testInfidelity, 2);
    ASSERT_FALSE(weightedKraus.empty());
    const int weightedKrausDim = weightedKraus[0].rows();
    Eigen::MatrixXcd weightedKrausSum =
        Eigen::MatrixXcd::Zero(weightedKrausDim, weightedKrausDim);
    for (const auto& K : weightedKraus) {
        weightedKrausSum += K.adjoint() * K;
    }
    EXPECT_TRUE(weightedKrausSum.isApprox(
        Eigen::MatrixXcd::Identity(weightedKrausDim, weightedKrausDim), 1e-8));
    ASSERT_TRUE(std::filesystem::exists(defaultCorrelatedPath));
    ASSERT_TRUE(std::filesystem::exists(weightedCorrelatedPath));
    EXPECT_EQ(ReadNonidentityRatios(ratioPath), ratios)
        << "Optional fixed-ratio weights should not change the selected S_i set";
    EXPECT_NE(defaultCorrelatedPath, weightedCorrelatedPath)
        << "Different reduced fixed-ratio triples should be keyed to different two-qubit D_i files";

    const auto weightedCorrelatedBytes = ReadBinaryFile(weightedCorrelatedPath);
    NonunitaryWithFixedRatios proportionalWeightedChannel("3|92002|4|2|10", noiseRange);
    EXPECT_EQ(
        proportionalWeightedChannel.GetChannelIdentifier(),
        weightedChannel.GetChannelIdentifier());
    const auto weightedCorrelatedLabels = ReadTwoQubitCorrelatedLabels(weightedCorrelatedPath);
    EXPECT_EQ(
        ReadBinaryFile(weightedCorrelatedPath),
        weightedCorrelatedBytes)
        << "Proportional fixed-ratio triples should reuse the same reduced D_i map";

    std::unordered_set<std::string> selectedLabels;
    for (const auto& [label, _] : ratios) {
        selectedLabels.insert(label);
    }

    const auto& layouts = GetStabilizerChannelCircuitLayouts(2);
    const auto ExpectAllowedCorrelatedLabels =
        [&](const std::unordered_map<std::string, std::string>& labels) {
            ASSERT_EQ(labels.size(), ratios.size());
            for (const auto& [singleQubitLabel, twoQubitLabel] : labels) {
                ASSERT_TRUE(ratios.contains(singleQubitLabel));
                ASSERT_TRUE(layouts.contains(twoQubitLabel));

                bool containsMatchingLabel = false;
                for (const auto& cycle : layouts.at(twoQubitLabel)) {
                    for (const auto& [operation, qubits] : cycle) {
                        (void)(qubits);
                        if (operation == "I" ||
                            operation == "CNOT" ||
                            operation == "iSWAP" ||
                            operation == "SWAP") {
                            continue;
                        }
                        EXPECT_TRUE(selectedLabels.contains(operation))
                            << "Two-qubit label " << twoQubitLabel
                            << " contains operation outside selected S_set: " << operation;
                        if (operation == singleQubitLabel) {
                            containsMatchingLabel = true;
                        }
                    }
                }
                EXPECT_TRUE(containsMatchingLabel)
                    << "Selected D_i " << twoQubitLabel
                    << " must contain matching S_i " << singleQubitLabel;
            }
        };
    ExpectAllowedCorrelatedLabels(correlatedLabels);
    ExpectAllowedCorrelatedLabels(weightedCorrelatedLabels);
}

///////////////////////////////////////////
/// @brief Fixed-ratio two-qubit exact distribution reconstructs the direct PTM.
///////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, TwoQubitExactDistributionReconstructsGeneratedPtm) {
    const auto& stabilizerChannelPTMs = GetStabilizerChannelPTMs(2);
    const std::vector<double> targetInfidelities = {1e-5, 1e-4, 1e-3, 1e-2, 1e-1};
    const std::tuple<double, double, std::size_t> noiseRange = {
        targetInfidelities.front(),
        targetInfidelities.back(),
        targetInfidelities.size()};

    for (std::size_t attempt = 0; attempt < 2; ++attempt) {
        ScopedResourcesPath scopedResources(
            std::filesystem::temp_directory_path() /
            ("FaultSimFixedRatiosExactDistribution_" + std::to_string(attempt)));
        NonunitaryWithFixedRatios channel("3|92004|2|1|5", noiseRange);
        double wrstStrengthPerInfidelity = 0.0;

        for (const double targetInfidelity : targetInfidelities) {
            SCOPED_TRACE(
                "attempt=" + std::to_string(attempt) +
                ", target infidelity=" + ToScientificString(targetInfidelity));
            const double channelStrength =
                channel.ComputeChannelStrengthAtTargetInfidelity(
                    targetInfidelity,
                    2);
            if (wrstStrengthPerInfidelity == 0.0) {
                wrstStrengthPerInfidelity =
                    channelStrength / targetInfidelity;
            } else {
                EXPECT_NEAR(
                    channelStrength / targetInfidelity,
                    wrstStrengthPerInfidelity,
                    wrstStrengthPerInfidelity * 1e-12);
            }

            const auto distribution = channel.GetExactDistribution(targetInfidelity, 2);
            Eigen::MatrixXd reconstructedPTM = Eigen::MatrixXd::Zero(16, 16);
            double probabilitySum = 0.0;
            for (const auto& [label, probability] : distribution) {
                ASSERT_TRUE(stabilizerChannelPTMs.contains(label)) << "Missing stabilizer PTM for " << label;
                reconstructedPTM += probability * stabilizerChannelPTMs.at(label);
                probabilitySum += probability;
            }

            const Eigen::MatrixXd channelPTM = channel.GetPauliTransferMatrix(targetInfidelity, 2);
            EXPECT_NEAR(probabilitySum, 1.0, 1e-8);
            EXPECT_TRUE(channelPTM.isApprox(reconstructedPTM, 1e-8))
                << "Two-qubit fixed-ratio exact distribution should reconstruct the generated PTM";

            if (targetInfidelity >= 1e-2) {
                double achievedInfidelity = 0.0;
                for (std::size_t evaluation = 0; evaluation < 20; ++evaluation) {
                    achievedInfidelity = std::max(
                        achievedInfidelity,
                        CalculateChannelInfidelity(
                            channel.GetKrausOperators(
                                targetInfidelity,
                                2)));
                }
                EXPECT_NEAR(
                    achievedInfidelity,
                    targetInfidelity,
                    targetInfidelity * 5e-2);
            }
        }

        for (const double targetAverageInfidelity :
             targetInfidelities) {
            SCOPED_TRACE(
                "attempt=" + std::to_string(attempt) +
                ", target average infidelity=" +
                ToScientificString(
                    targetAverageInfidelity));
            const double resolvedWrstInfidelity =
                channel.ResolveChannelInfidelity(
                    targetAverageInfidelity,
                    2,
                    "ChannelInfidelity(AVG)");
            const double achievedAverageInfidelity =
                CalculateAverageChannelInfidelity(
                    channel.GetKrausOperators(
                        resolvedWrstInfidelity,
                        2));
            EXPECT_NEAR(
                achievedAverageInfidelity,
                targetAverageInfidelity,
                std::max(
                    1e-12,
                    targetAverageInfidelity * 1e-9));
        }
    }
}

///////////////////////////////////////////
/// @brief Fixed-ratio strength mappings remain linear for multiple 1Q and 2Q channels.
///////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, OneAndTwoQubitMetricMappingsAreLinear) {
    const std::vector<double> targetInfidelities = {1e-5, 1e-4, 1e-3, 1e-2, 1e-1};
    const std::tuple<double, double, std::size_t> noiseRange = {
        targetInfidelities.front(),
        targetInfidelities.back(),
        targetInfidelities.size()};
    const std::vector<std::string> channelArguments = {
        "3|92005",
        "4|92006|1|3|2",
        "5|92007|4|1|3"};

    for (std::size_t channelIndex = 0;
         channelIndex < channelArguments.size();
         ++channelIndex) {
        ScopedResourcesPath scopedResources(
            std::filesystem::temp_directory_path() /
            ("FaultSimFixedRatioLinearMapping_" +
             std::to_string(channelIndex)));
        NonunitaryWithFixedRatios channel(
            channelArguments[channelIndex],
            noiseRange);

        for (const std::size_t numQubits :
             std::vector<std::size_t>{1, 2}) {
            double wrstStrengthPerInfidelity = 0.0;
            double averageStrengthPerInfidelity = 0.0;

            for (const double targetInfidelity :
                 targetInfidelities) {
                SCOPED_TRACE(
                    "channel=" +
                    channelArguments[channelIndex] +
                    ", arity=" +
                    std::to_string(numQubits) +
                    ", target=" +
                    ToScientificString(targetInfidelity));
                const double wrstStrength =
                    channel.ComputeChannelStrengthAtTargetInfidelity(
                        targetInfidelity,
                        numQubits);
                if (wrstStrengthPerInfidelity == 0.0) {
                    wrstStrengthPerInfidelity =
                        wrstStrength / targetInfidelity;
                } else {
                    EXPECT_NEAR(
                        wrstStrength / targetInfidelity,
                        wrstStrengthPerInfidelity,
                        wrstStrengthPerInfidelity * 1e-12);
                }

                const double averageStrength =
                    channel.ComputeChannelStrengthAtTargetAverageInfidelity(
                        targetInfidelity,
                        numQubits);
                if (averageStrengthPerInfidelity == 0.0) {
                    averageStrengthPerInfidelity =
                        averageStrength /
                        targetInfidelity;
                } else {
                    EXPECT_NEAR(
                        averageStrength /
                            targetInfidelity,
                        averageStrengthPerInfidelity,
                        averageStrengthPerInfidelity *
                            1e-12);
                }

                const double resolvedWrstInfidelity =
                    channel.ResolveChannelInfidelity(
                        targetInfidelity,
                        numQubits,
                        "ChannelInfidelity(AVG)");
                EXPECT_NEAR(
                    CalculateAverageChannelInfidelity(
                        channel.GetKrausOperators(
                            resolvedWrstInfidelity,
                            numQubits)),
                    targetInfidelity,
                    std::max(
                        1e-12,
                        targetInfidelity * 1e-9));
            }
        }
    }
}

///////////////////////////////////////////
/// @brief Test for channel exact distributions
///
/// This test checks that different channel types generate
/// appropriate exact distributions.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ChannelExactDistributions) {
    // Note: GetExactDistribution is protected in derived classes, so we test through
    // the public interface by testing the Kraus operators and PTM functionality instead
    
    double testInfidelity = 0.05;
    int numQubits = 1;
    
    // Test that we can get Kraus operators (which is public)
    auto balancedKraus = balancedDepolarizing->GetKrausOperators(testInfidelity, numQubits);
    EXPECT_FALSE(balancedKraus.empty()) << "Should be able to get Kraus operators";
    
    auto amplitudeKraus = amplitudeDamping->GetKrausOperators(testInfidelity, numQubits);
    EXPECT_FALSE(amplitudeKraus.empty()) << "Should be able to get Kraus operators";
    
    auto unitaryKraus = xRotation->GetKrausOperators(testInfidelity, numQubits);
    EXPECT_FALSE(unitaryKraus.empty()) << "Should be able to get Kraus operators";
    
    auto nonunitaryKraus = nonunitary2->GetKrausOperators(testInfidelity, numQubits);
    EXPECT_FALSE(nonunitaryKraus.empty()) << "Should be able to get Kraus operators";
    
    // Test that we can get PTM (which is public)
    auto balancedPTM = balancedDepolarizing->GetPauliTransferMatrix(testInfidelity, numQubits);
    EXPECT_GT(balancedPTM.rows(), 0) << "Should be able to get PTM";
    EXPECT_GT(balancedPTM.cols(), 0) << "Should be able to get PTM";
    
    auto amplitudePTM = amplitudeDamping->GetPauliTransferMatrix(testInfidelity, numQubits);
    EXPECT_GT(amplitudePTM.rows(), 0) << "Should be able to get PTM";
    EXPECT_GT(amplitudePTM.cols(), 0) << "Should be able to get PTM";
    
    auto unitaryPTM = xRotation->GetPauliTransferMatrix(testInfidelity, numQubits);
    EXPECT_GT(unitaryPTM.rows(), 0) << "Should be able to get PTM";
    EXPECT_GT(unitaryPTM.cols(), 0) << "Should be able to get PTM";
    
    auto nonunitaryPTM = nonunitary2->GetPauliTransferMatrix(testInfidelity, numQubits);
    EXPECT_GT(nonunitaryPTM.rows(), 0) << "Should be able to get PTM";
    EXPECT_GT(nonunitaryPTM.cols(), 0) << "Should be able to get PTM";
}

///////////////////////////////////////////
/// @brief Test for channel sampling distributions
///
/// This test checks that different channel types generate
/// appropriate sampling distributions.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ChannelSamplingDistributions) {
    double testInfidelity = 0.05;
    int numQubits = 1;
    
    // Test depolarizing channel sampling distribution
    const auto& depolarizingSampling = balancedDepolarizing->GetSamplingDistribution(testInfidelity, numQubits);
    EXPECT_FALSE(depolarizingSampling.empty()) << "Depolarizing sampling distribution should not be empty";
    
    // Check that distribution sums to 1
    double sum = 0.0;
    for (const auto& [operation, weight] : depolarizingSampling) {
        sum += weight;
    }
    EXPECT_NEAR(sum, 1.0, 1e-10) << "Depolarizing sampling distribution should sum to 1";
    
    // Test amplitude damping channel sampling distribution
    const auto& amplitudeSampling = amplitudeDamping->GetSamplingDistribution(testInfidelity, numQubits);
    EXPECT_FALSE(amplitudeSampling.empty()) << "Amplitude damping sampling distribution should not be empty";
    
    sum = 0.0;
    for (const auto& [operation, weight] : amplitudeSampling) {
        sum += weight;
    }
    EXPECT_NEAR(sum, 1.0, 1e-10) << "Amplitude damping sampling distribution should sum to 1";
    
    // Test unitary channel sampling distribution
    const auto& unitarySampling = xRotation->GetSamplingDistribution(testInfidelity, numQubits);
    EXPECT_FALSE(unitarySampling.empty()) << "Unitary sampling distribution should not be empty";
    
    sum = 0.0;
    for (const auto& [operation, weight] : unitarySampling) {
        sum += weight;
    }
    EXPECT_NEAR(sum, 1.0, 1e-10) << "Unitary sampling distribution should sum to 1";
    
    // Test nonunitary channel sampling distribution
    const auto& nonunitarySampling = nonunitary2->GetSamplingDistribution(testInfidelity, numQubits);
    EXPECT_FALSE(nonunitarySampling.empty()) << "Nonunitary sampling distribution should not be empty";
    
    sum = 0.0;
    for (const auto& [operation, weight] : nonunitarySampling) {
        sum += weight;
    }
    EXPECT_NEAR(sum, 1.0, 1e-10) << "Nonunitary sampling distribution should sum to 1";
}

TEST_F(ChannelImplementationsTest, GenericSingleQubitStableDistributionsRetainSupport) {
    const std::vector<std::pair<std::string, ChannelBase*>> channels = {
        {"AmplitudeDamping", amplitudeDamping.get()},
        {"Unitary(X)", xRotation.get()},
        {"Nonunitary(5|1)", nonunitary5.get()}};
    const std::vector<double> targetInfidelities = {
        1e-8,
        1e-5,
        1e-3,
        1e-1,
        2e-1};
    const auto& stabilizerPTMs =
        GetStabilizerChannelPTMs(1);

    for (const auto& [channelIdentifier, channel] : channels) {
        SCOPED_TRACE(channelIdentifier);
        const std::vector<StableChannelDistributionRegion>* regionsPtr = nullptr;
        ASSERT_NO_THROW(
            regionsPtr =
                &channel->GetStableChannelDistributionRegions(1));
        const auto& regions = *regionsPtr;
        ASSERT_FALSE(regions.empty()) << channelIdentifier;
        EXPECT_EQ(
            regions.front().minimumChannelInfidelityLane,
            QuantizeDouble(1e-8));
        EXPECT_GT(
            regions.back().maximumChannelInfidelityLaneExclusive,
            QuantizeDouble(1e-1));
        for (std::size_t regionIndex = 1;
             regionIndex < regions.size();
             ++regionIndex) {
            EXPECT_EQ(
                regions[regionIndex - 1]
                    .maximumChannelInfidelityLaneExclusive,
                regions[regionIndex]
                    .minimumChannelInfidelityLane);
        }

        for (const double targetInfidelity : targetInfidelities) {
            SCOPED_TRACE(
                channelIdentifier +
                ", infidelity=" +
                ToScientificString(targetInfidelity));
            const auto distribution =
                channel->GetExactDistribution(
                    targetInfidelity,
                    1);
            const std::int64_t targetLane =
                QuantizeDouble(targetInfidelity);
            const auto regionIt = std::find_if(
                regions.begin(),
                regions.end(),
                [targetLane](
                    const StableChannelDistributionRegion& region) {
                  return targetLane >=
                             region.minimumChannelInfidelityLane &&
                      targetLane <
                             region.maximumChannelInfidelityLaneExclusive;
                });
            ASSERT_NE(regionIt, regions.end());
            const auto& stableDistribution =
                regionIt->referenceDistribution;
            ASSERT_EQ(
                distribution.size(),
                stableDistribution.size());

            Eigen::MatrixXd reconstructedPTM =
                Eigen::MatrixXd::Zero(4, 4);
            double weightSum = 0.0;
            for (const auto& [label, weight] : distribution) {
                ASSERT_TRUE(stableDistribution.contains(label));
                reconstructedPTM +=
                    weight *
                    stabilizerPTMs.at(label);
                weightSum += weight;
            }
            EXPECT_NEAR(weightSum, 1.0, 1e-8);
            EXPECT_TRUE(
                channel->GetPauliTransferMatrix(
                    targetInfidelity,
                    1)
                    .isApprox(
                        reconstructedPTM,
                        1e-8));

            const auto& samplingDistribution =
                channel->GetSamplingDistribution(
                    targetInfidelity,
                    1);
            double samplingWeightSum = 0.0;
            for (const auto& [label, weight] :
                 samplingDistribution) {
                EXPECT_TRUE(distribution.contains(label));
                EXPECT_TRUE(std::isfinite(weight));
                EXPECT_GE(weight, 0.0);
                samplingWeightSum += weight;
            }
            EXPECT_NEAR(samplingWeightSum, 1.0, 1e-8);
        }
        EXPECT_GT(
            regions.back().maximumChannelInfidelityLaneExclusive,
            QuantizeDouble(targetInfidelities.back()));
    }
}

///////////////////////////////////////////
/// @brief Test for multi-qubit channel operations
///
/// This test checks that channels match expected behavior for multi-qubit systems.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, MultiQubitChannelOperations) {
    double testStrength = 0.1;
    int numQubits = 2;
    
    // Test depolarizing channel for 2 qubits
    auto depolarizingKraus = balancedDepolarizing->GetKrausOperators(testStrength, numQubits);
    EXPECT_FALSE(depolarizingKraus.empty()) << "2-qubit depolarizing Kraus operators should not be empty";
    
    // Check that all Kraus operators are 4x4 for 2 qubits
    for (const auto& op : depolarizingKraus) {
        EXPECT_EQ(op.rows(), 4) << "2-qubit Kraus operators should be 4x4";
        EXPECT_EQ(op.cols(), 4) << "2-qubit Kraus operators should be 4x4";
    }
    
    // Test amplitude damping channel for 2 qubits
    auto amplitudeKraus = amplitudeDamping->GetKrausOperators(testStrength, numQubits);
    EXPECT_FALSE(amplitudeKraus.empty()) << "2-qubit amplitude damping Kraus operators should not be empty";
    
    // Check that all Kraus operators are 4x4 for 2 qubits
    for (const auto& op : amplitudeKraus) {
        EXPECT_EQ(op.rows(), 4) << "2-qubit Kraus operators should be 4x4";
        EXPECT_EQ(op.cols(), 4) << "2-qubit Kraus operators should be 4x4";
    }
    
    // Test unitary channel for 2 qubits
    auto unitaryKraus = xRotation->GetKrausOperators(testStrength, numQubits);
    EXPECT_FALSE(unitaryKraus.empty()) << "2-qubit unitary Kraus operators should not be empty";
    
    // Check that all Kraus operators are 4x4 for 2 qubits
    for (const auto& op : unitaryKraus) {
        EXPECT_EQ(op.rows(), 4) << "2-qubit Kraus operators should be 4x4";
        EXPECT_EQ(op.cols(), 4) << "2-qubit Kraus operators should be 4x4";
    }
    
    // Test nonunitary channel for 2 qubits
    auto nonunitaryKraus = nonunitary2->GetKrausOperators(testStrength, numQubits);
    EXPECT_FALSE(nonunitaryKraus.empty()) << "2-qubit nonunitary Kraus operators should not be empty";
    
    // Check that all Kraus operators are 4x4 for 2 qubits
    for (const auto& op : nonunitaryKraus) {
        EXPECT_EQ(op.rows(), 4) << "2-qubit Kraus operators should be 4x4";
        EXPECT_EQ(op.cols(), 4) << "2-qubit Kraus operators should be 4x4";
    }
}

///////////////////////////////////////////
/// @brief Test for channel strength optimization
///
/// This test checks that channel strength is optimized correctly
/// for different channel types.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ChannelStrengthOptimization) {
    double targetInfidelity = 0.05;
    int numQubits = 1;
    
    // Test depolarizing channel strength optimization
    auto depolarizingStrength = balancedDepolarizing->GetStrength(targetInfidelity, numQubits);
    EXPECT_GT(depolarizingStrength, 0.0) << "Depolarizing channel strength should be positive";
    EXPECT_LT(depolarizingStrength, 1.0) << "Depolarizing channel strength should be less than 1";
    
    // Test amplitude damping channel strength optimization
    auto amplitudeStrength = amplitudeDamping->GetStrength(targetInfidelity, numQubits);
    EXPECT_GT(amplitudeStrength, 0.0) << "Amplitude damping channel strength should be positive";
    EXPECT_LT(amplitudeStrength, 1.0) << "Amplitude damping channel strength should be less than 1";
    
    // Test unitary channel strength optimization
    auto unitaryStrength = xRotation->GetStrength(targetInfidelity, numQubits);
    EXPECT_GT(unitaryStrength, 0.0) << "Unitary channel strength should be positive";
    EXPECT_LT(unitaryStrength, 1.0) << "Unitary channel strength should be less than 1";
    
    // Test nonunitary channel strength optimization
    auto nonunitaryStrength = nonunitary2->GetStrength(targetInfidelity, numQubits);
    EXPECT_GT(nonunitaryStrength, 0.0) << "Nonunitary channel strength should be positive";
    EXPECT_LT(nonunitaryStrength, 1.0) << "Nonunitary channel strength should be less than 1";
    
    // Test nonunitary with fixed ratios channel strength optimization
    auto fixedRatiosStrength = fixedRatios3->GetStrength(targetInfidelity, numQubits);
    EXPECT_GT(fixedRatiosStrength, 0.0) << "NonunitaryWithFixedRatios channel strength should be positive";
    EXPECT_LT(fixedRatiosStrength, 1.0) << "NonunitaryWithFixedRatios channel strength should be less than 1";
}

///////////////////////////////////////////
/// @brief Test for zero-target infidelity optimization stability.
///
/// This test checks that optimization-based channels can evaluate
/// strength at zero target infidelity without division-by-zero behavior.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ZeroTargetInfidelityOptimizationStability) {
    const std::size_t numQubits = 1;
    const double zeroTargetInfidelity = 0.0;

    const double nonunitaryStrength = nonunitary2->GetStrength(zeroTargetInfidelity, numQubits);
    EXPECT_TRUE(std::isfinite(nonunitaryStrength))
        << "Nonunitary zero-target strength should be finite";

    const double fixedRatiosStrength = fixedRatios3->GetStrength(zeroTargetInfidelity, numQubits);
    EXPECT_TRUE(std::isfinite(fixedRatiosStrength))
        << "NonunitaryWithFixedRatios zero-target strength should be finite";
}

///////////////////////////////////////////
/// @brief Test boundary validation for nonunitary argument normalization.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, NonunitaryNormalizationRejectsSingleOperator) {
    EXPECT_THROW(
        Nonunitary::NormalizeArgumentFormat("1|0"),
        std::invalid_argument);
    EXPECT_THROW(
        NonunitaryWithFixedRatios::NormalizeArgumentFormat("1|0"),
        std::invalid_argument);
}

///////////////////////////////////////////
/// @brief Test for numerical stability
///
/// This test checks that the functions are numerically stable
/// for various input ranges and edge cases.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, NumericalStability) {
    // Test with a very small target infidelity
    double smallInfidelity = 1e-10;
    auto smallKraus = balancedDepolarizing->GetKrausOperators(smallInfidelity, 1);
    EXPECT_FALSE(smallKraus.empty()) << "Should handle very small target infidelities";
    
    // Test that all Kraus operators are finite
    for (const auto& op : smallKraus) {
        EXPECT_TRUE(op.allFinite()) << "Kraus operators should be finite for small target infidelity";
    }
    
    // Test with a large reachable target infidelity
    double largeReachableInfidelity = 0.6;
    auto largeKraus = balancedDepolarizing->GetKrausOperators(largeReachableInfidelity, 1);
    EXPECT_FALSE(largeKraus.empty()) << "Should handle large reachable target infidelities";
    
    // Test that all Kraus operators are finite
    for (const auto& op : largeKraus) {
        EXPECT_TRUE(op.allFinite()) << "Kraus operators should be finite for large reachable target infidelity";
    }
    
    // Test that channel preserves trace for extreme values
    Eigen::MatrixXcd testState = (Eigen::MatrixXcd(2, 2) << 0.5, 0.5, 0.5, 0.5).finished();
    auto smallResult = ApplyChannel(smallKraus, testState);
    auto largeResult = ApplyChannel(largeKraus, testState);
    
    EXPECT_NEAR(smallResult.trace().real(), 1.0, 1e-10) << "Channel should preserve trace for small strength";
    EXPECT_NEAR(largeResult.trace().real(), 1.0, 1e-10) << "Channel should preserve trace for large strength";
}

TEST_F(ChannelImplementationsTest, BalancedDepolarizingRejectsUnreachableTargetInfidelity) {
    EXPECT_THROW(
        balancedDepolarizing->GetKrausOperators(0.99, 1),
        std::runtime_error);
}

///////////////////////////////////////////
/// @brief Single-qubit Kraus completeness, TP PTM first row, and PTM vs Kraus for every concrete channel fixture.
///
/// Uses a moderate target infidelity; tolerances are tighter for analytic Kraus channels than for Kraus-from-Choi paths.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ChannelConstructionValiditySingleQubitAllTypes) {
    // Values chosen to reduce collisions with stale on-disk Kraus/PTM caches from older builds.
    const double infidelity = 0.047293847291;
    const std::size_t numQubits = 1;

    const std::vector<std::pair<std::string, ChannelBase*>> cases = {
        {"Depolarizing_balanced_X1Y1Z1", balancedDepolarizing.get()},
        {"Depolarizing_unbalanced_X2Y1Z1", unbalancedDepolarizing.get()},
        {"Depolarizing_X_only", xOnlyDepolarizing.get()},
        {"Depolarizing_Y_only", yOnlyDepolarizing.get()},
        {"Depolarizing_Z_only", zOnlyDepolarizing.get()},
        {"Depolarizing_default", defaultDepolarizing.get()},
        {"AmplitudeDamping", amplitudeDamping.get()},
        {"Unitary_X", xRotation.get()},
        {"Unitary_Y", yRotation.get()},
        {"Unitary_Z", zRotation.get()},
        {"Nonunitary_2_0", nonunitary2.get()},
        {"Nonunitary_5_1", nonunitary5.get()},
        {"NonunitaryWithFixedRatios_3_1", fixedRatios3.get()},
        {"NonunitaryWithFixedRatios_10_0", fixedRatios10.get()},
    };

    for (const auto& [label, ptr] : cases) {
        ExpectValidKrausAndPtmRepresentations(
            *ptr,
            label,
            infidelity,
            numQubits,
            /*krausTol*/ 5e-9,
            /*ptmTol*/ 2e-9,
            /*matchTol*/ 1e-10);
    }
}

///////////////////////////////////////////
/// @brief Same structural checks as `ChannelConstructionValiditySingleQubitAllTypes` on two qubits (tensor-extended channels).
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, DISABLED_ChannelConstructionValidityTwoQubitsAllTypes) {
    const double infidelity = 0.047293847291;
    const std::size_t numQubits = 2;

    const std::vector<std::pair<std::string, ChannelBase*>> cases = {
        {"Depolarizing_balanced_X1Y1Z1", balancedDepolarizing.get()},
        {"Depolarizing_unbalanced_X2Y1Z1", unbalancedDepolarizing.get()},
        {"Depolarizing_X_only", xOnlyDepolarizing.get()},
        {"Depolarizing_Y_only", yOnlyDepolarizing.get()},
        {"Depolarizing_Z_only", zOnlyDepolarizing.get()},
        {"Depolarizing_default", defaultDepolarizing.get()},
        {"AmplitudeDamping", amplitudeDamping.get()},
        {"Unitary_X", xRotation.get()},
        {"Unitary_Y", yRotation.get()},
        {"Unitary_Z", zRotation.get()},
        {"Nonunitary_2_0", nonunitary2.get()},
        {"Nonunitary_5_1", nonunitary5.get()},
        {"NonunitaryWithFixedRatios_3_1", fixedRatios3.get()},
        {"NonunitaryWithFixedRatios_10_0", fixedRatios10.get()},
    };

    for (const auto& [label, ptr] : cases) {
        ExpectValidKrausAndPtmRepresentations(
            *ptr,
            label,
            infidelity,
            numQubits,
            /*krausTol*/ 2e-8,
            /*ptmTol*/ 2e-8,
            /*matchTol*/ 5e-9);
    }
}

///////////////////////////////////////////
/// @brief Diagnostic: for fixed single-qubit Kraus/PTM, Kronecker-extended PTM must match PTM rebuilt from tensor-extended Kraus.
///
/// If this fails, `ExtendChannel` for PTMs disagrees with tensor products of Kraus operators under `ComputePauliTransferMatrix`.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, TensorExtensionPtmVsKrausPtmDiagnosticTwoQubits) {
    const double dampingStrength = 0.07;
    Eigen::MatrixXcd K0(2, 2), K1(2, 2);
    K0 << 1.0, 0.0,
        0.0, std::sqrt(1.0 - dampingStrength);
    K1 << 0.0, std::sqrt(dampingStrength),
        0.0, 0.0;
    const std::vector<Eigen::MatrixXcd> ampOneQ = {K0, K1};
    const Eigen::MatrixXd ptmAmp1 = ComputePauliTransferMatrix(ampOneQ);
    const Eigen::MatrixXd ptmAmpKron = ExtendChannel(ptmAmp1, 2);
    const std::vector<Eigen::MatrixXcd> ampTwoQ = ExtendChannel(ampOneQ, 2);
    const Eigen::MatrixXd ptmAmpFromKraus = ComputePauliTransferMatrix(ampTwoQ);
    EXPECT_TRUE(ptmAmpKron.isApprox(ptmAmpFromKraus, 1e-10))
        << "Amplitude damping: ExtendChannel(PTM)^⊗2 should match ComputePauliTransferMatrix(ExtendChannel(Kraus))";

    const double p = 0.08;
    const std::vector<Eigen::MatrixXcd> depOneQ = {
        std::sqrt(1 - p) * I,
        std::sqrt(p / 3.0) * X,
        std::sqrt(p / 3.0) * Y,
        std::sqrt(p / 3.0) * Z};
    const Eigen::MatrixXd ptmDep1 = ComputePauliTransferMatrix(depOneQ);
    const Eigen::MatrixXd ptmDepKron = ExtendChannel(ptmDep1, 2);
    const std::vector<Eigen::MatrixXcd> depTwoQ = ExtendChannel(depOneQ, 2);
    const Eigen::MatrixXd ptmDepFromKraus = ComputePauliTransferMatrix(depTwoQ);
    EXPECT_TRUE(ptmDepKron.isApprox(ptmDepFromKraus, 1e-10))
        << "Balanced depolarizing tensor check: Kronecker PTM vs Kraus-derived PTM";

    const Eigen::MatrixXcd phaseGate =
        (-std::complex<double>(0, 1) * Z / 4.0).exp();
    const std::vector<Eigen::MatrixXcd> uniOneQ = {phaseGate};
    const Eigen::MatrixXd ptmUni1 = ComputePauliTransferMatrix(uniOneQ);
    const Eigen::MatrixXd ptmUniKron = ExtendChannel(ptmUni1, 2);
    const std::vector<Eigen::MatrixXcd> uniTwoQ = ExtendChannel(uniOneQ, 2);
    const Eigen::MatrixXd ptmUniFromKraus = ComputePauliTransferMatrix(uniTwoQ);
    EXPECT_TRUE(ptmUniKron.isApprox(ptmUniFromKraus, 1e-10))
        << "Unitary tensor check: Kronecker PTM vs Kraus-derived PTM";
}
