////////////////////////////////////////////////////////////
/// @file ChannelCalculations.hpp
/// @brief Utility functions for quantum channel calculations and manipulations.
///
/// PTM is the Pauli transfer matrix, WRST the worst-case channel infidelity, CPTP completely positive and
/// trace-preserving, TP trace-preserving, and GHZ the Greenberger-Horne-Zeilinger state.
///
/// This file contains utility functions for quantum channel calculations including
/// Pauli Transfer Matrix computations, Choi matrix constructions, Kraus operator
/// manipulations and coherent Pauli expansions, stabilizer channel calculations,
/// distribution computations, and channel infidelity calculations. Fidelity optimization callbacks receive the
/// Kraus operators defining the channel.
///
/// @note Developer maintenance: changes to numerical semantics can leave persisted results valid
/// in format but stale in meaning. For decomposition, support, negativity, or certification changes,
/// follow ChannelBase::GetQuasiDistribution() cache invalidation; for sampling-law changes, follow
/// ChannelBase::GetSamplingDistribution(). PTM/basis changes follow ChannelBase::GetPauliTransferMatrix();
/// infidelity/calibration changes follow ChannelBase::GetStrength(). These apply to affected cached
/// results when implementation changes, not to routine use of these functions.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CHANNEL_CALCULATIONS_HPP
#define CHANNEL_CALCULATIONS_HPP

#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <ClpSimplex.hpp>
#include <CoinPackedMatrix.hpp>
#include <CoinPackedVector.hpp>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <nlopt.hpp>
#include <optional>
#include <quest.h>
#include <random>
#include <scip/scip.h>
#include <scip/scipdefplugins.h>
#include <scs.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unsupported/Eigen/KroneckerProduct>
#include <unsupported/Eigen/MatrixFunctions>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Forward declaration of `ChannelBase` (full definition included where implementations require it).
////////////////////////////////////////////////////////////
class ChannelBase;

////////////////////////////////////////////////////////////
/// @struct KrausPauliTerm
/// @brief One coherent Pauli term; bit zero denotes the rightmost tensor factor.
////////////////////////////////////////////////////////////
struct KrausPauliTerm {
    ////////////////////////////////////////////////////////////
    /// @brief X-support mask of the Hermitian Pauli string.
    ////////////////////////////////////////////////////////////
    std::size_t x = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Z-support mask; overlapping X/Z bits denote Y.
    ////////////////////////////////////////////////////////////
    std::size_t z = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Complex coefficient in the channel expansion.
    ////////////////////////////////////////////////////////////
    std::complex<double> coefficient = 0.0;
};

////////////////////////////////////////////////////////////
/// @struct KrausPauliOperator
/// @brief Coherent terms and certified small-operator structure for one Kraus branch.
////////////////////////////////////////////////////////////
struct KrausPauliOperator {
    ////////////////////////////////////////////////////////////
    /// @brief Complex Pauli terms, with no nonzero-coefficient pruning.
    ////////////////////////////////////////////////////////////
    std::vector<KrausPauliTerm> terms;

    ////////////////////////////////////////////////////////////
    /// @brief Images under the inverse Clifford, ordered X0,Z0,X1,Z1 by target; empty if uncertified.
    ////////////////////////////////////////////////////////////
    std::vector<KrausPauliTerm> inverseCliffordImages;

    ////////////////////////////////////////////////////////////
    /// @brief Branch probability when a scalar Clifford is certified.
    ////////////////////////////////////////////////////////////
    double cliffordProbability = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Signed Pauli fixing every output of a certified rank-half branch.
    ////////////////////////////////////////////////////////////
    std::optional<KrausPauliTerm> outputStabilizer;
};

////////////////////////////////////////////////////////////
/// @brief Original ordered Kraus branches and their immutable derived metadata.
////////////////////////////////////////////////////////////
using KrausPauliExpansion = std::vector<KrausPauliOperator>;

////////////////////////////////////////////////////////////
/// @brief Validates finite, consistently sized, trace-preserving Kraus operators.
///
/// @param operators Ordered channel matrices.
/// @param numQubits Positive channel arity defining matrix dimension @f$2^{\mathtt{numQubits}}@f$.
/// @throws std::runtime_error If @p numQubits is zero or at least the bit width of `Eigen::Index`, @p operators
///         is empty, an operator is not @f$2^{\mathtt{numQubits}}@f$ square or has a nonfinite entry, or the
///         completeness residual exceeds the tolerance.
////////////////////////////////////////////////////////////
void ValidateKrausOperators(const std::vector<Eigen::MatrixXcd>& operators, std::size_t numQubits);

////////////////////////////////////////////////////////////
/// @brief Certifies small Clifford/projector structures using exact Gaussian-integer algebra.
///
/// @param op Coherent branch; metadata is filled only when algebraic checks succeed.
/// @param arity Local target count; larger operators retain the general path.
////////////////////////////////////////////////////////////
void ClassifyKrausPauliOperator(KrausPauliOperator& op, std::size_t arity);

////////////////////////////////////////////////////////////
/// @brief Validates and expands a channel coherently using binary Walsh transforms.
///
/// One/two-qubit branches also receive exact Clifford or output-stabilizer
/// certificates where possible. Uncertified branches retain the general coherent path.
///
/// @param operators Ordered channel matrices; no nonzero coefficients are pruned.
/// @param numQubits Channel arity; first target is the leftmost tensor factor.
/// @return Complex Pauli expansions in the original Kraus order.
/// @throws std::runtime_error If ValidateKrausOperators() rejects the channel.
////////////////////////////////////////////////////////////
KrausPauliExpansion ExpandKrausOperators(const std::vector<Eigen::MatrixXcd>& operators, std::size_t numQubits);

////////////////////////////////////////////////////////////
/// @brief String labels for single-qubit stabilizer channels used when constructing channels.
////////////////////////////////////////////////////////////
inline const std::vector<std::string> SINGLE_QUBIT_STABILIZER_CHANNELS = {
    "I",  "X",  "Y",   "Z",   "H",   "HX", "HY",  "HZ",  "V",   "VX", "VY", "VZ", "W",   "WX",  "WY",
    "WZ", "HW", "HWX", "HWY", "HWZ", "HV", "HVX", "HVY", "HVZ", "RX", "RY", "RZ", "R_X", "R_Y", "R_Z"};

////////////////////////////////////////////////////////////
/// @brief One-qubit identity matrix in the computational basis.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd I = (Eigen::Matrix<std::complex<double>, 2, 2>() << 1, 0, 0, 1).finished();

////////////////////////////////////////////////////////////
/// @brief One-qubit Pauli-X matrix in the computational basis.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd X = (Eigen::Matrix<std::complex<double>, 2, 2>() << 0, 1, 1, 0).finished();

////////////////////////////////////////////////////////////
/// @brief One-qubit Pauli-Y matrix in the computational basis.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd Y =
    (Eigen::Matrix<std::complex<double>, 2, 2>() << 0, -std::complex<double>(0, 1), std::complex<double>(0, 1), 0)
        .finished();

////////////////////////////////////////////////////////////
/// @brief One-qubit Pauli-Z matrix in the computational basis.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd Z = (Eigen::Matrix<std::complex<double>, 2, 2>() << 1, 0, 0, -1).finished();

////////////////////////////////////////////////////////////
/// @brief One-qubit Hadamard matrix used in channel decompositions.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd H =
    (Eigen::Matrix<std::complex<double>, 2, 2>() << 1, 1, 1, -1).finished() / std::sqrt(2);

////////////////////////////////////////////////////////////
/// @brief One-qubit phase matrix used in channel decompositions.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd S =
    (Eigen::Matrix<std::complex<double>, 2, 2>() << 1, 0, 0, std::complex<double>(0, 1)).finished();

////////////////////////////////////////////////////////////
/// @brief Derived one-qubit Clifford matrix @f$V=(HS)^2@f$.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd V = (H * S) * (H * S);

////////////////////////////////////////////////////////////
/// @brief Derived one-qubit Clifford matrix @f$W=HS@f$.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd W = (H * S);

////////////////////////////////////////////////////////////
/// @brief Controlled-NOT (CNOT) matrix with qubit 0 controlling qubit 1.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd CNOT_01 =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0).finished();

////////////////////////////////////////////////////////////
/// @brief CNOT matrix with qubit 1 controlling qubit 0.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd CNOT_10 =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0).finished();

////////////////////////////////////////////////////////////
/// @brief SWAP matrix assembled from three CNOTs.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd SWAP = CNOT_01 * CNOT_10 * CNOT_01;

////////////////////////////////////////////////////////////
/// @brief Kraus pair for projective reset to @f$+Z@f$.
////////////////////////////////////////////////////////////
inline const std::vector<Eigen::MatrixXcd> RESET_Z_PLUS = {0.5 * (I + Z), 0.5 * X*(I - Z)};

////////////////////////////////////////////////////////////
/// @brief Kraus pair for projective reset to @f$-Z@f$.
////////////////////////////////////////////////////////////
inline const std::vector<Eigen::MatrixXcd> RESET_Z_MINUS = {0.5 * (I - Z), 0.5 * X*(I + Z)};

////////////////////////////////////////////////////////////
/// @brief Kraus pair for projective reset to @f$+X@f$.
////////////////////////////////////////////////////////////
inline const std::vector<Eigen::MatrixXcd> RESET_X_PLUS = {0.5 * (I + X), 0.5 * Z*(I - X)};

////////////////////////////////////////////////////////////
/// @brief Kraus pair for projective reset to @f$-X@f$.
////////////////////////////////////////////////////////////
inline const std::vector<Eigen::MatrixXcd> RESET_X_MINUS = {0.5 * (I - X), 0.5 * Z*(I + X)};

////////////////////////////////////////////////////////////
/// @brief Kraus pair for projective reset to @f$+Y@f$.
////////////////////////////////////////////////////////////
inline const std::vector<Eigen::MatrixXcd> RESET_Y_PLUS = {0.5 * (I + Y), 0.5 * X*(I - Y)};

////////////////////////////////////////////////////////////
/// @brief Kraus pair for projective reset to @f$-Y@f$.
////////////////////////////////////////////////////////////
inline const std::vector<Eigen::MatrixXcd> RESET_Y_MINUS = {0.5 * (I - Y), 0.5 * X*(I + Y)};

////////////////////////////////////////////////////////////
/// @brief Lookup from reset direction labels to the corresponding Kraus operator lists.
////////////////////////////////////////////////////////////
inline const std::unordered_map<std::string, std::vector<Eigen::MatrixXcd>> RESET_CHANNELS = {
    {"+Z", RESET_Z_PLUS},
    {"-Z", RESET_Z_MINUS},
    {"+X", RESET_X_PLUS},
    {"-X", RESET_X_MINUS},
    {"+Y", RESET_Y_PLUS},
    {"-Y", RESET_Y_MINUS}};

////////////////////////////////////////////////////////////
/// @brief Removes near-zero entries from a Pauli-string probability distribution.
///
/// @param[in,out] distribution Distribution keyed by Pauli-string label.
/// @param threshold Absolute value cutoff; entries at or below this value are erased.
////////////////////////////////////////////////////////////
void PruneDistributionByThreshold(std::unordered_map<std::string, double>& distribution, double threshold);

////////////////////////////////////////////////////////////
/// @brief Returns the cached stabilizer-channel circuit layouts for 1 or 2 qubits.
///
/// Unlike `ConstructStabilizerChannelCircuitLayouts`, this returns a reference to a
/// process-lifetime map built once per supported `numQubits`.
///
/// @param numQubits Number of qubits (1 or 2).
/// @return Reference to the map from stabilizer operation label to circuit layout.
/// @throws std::invalid_argument If @p numQubits is not 1 or 2.
////////////////////////////////////////////////////////////
const std::unordered_map<std::string, CircuitLayout>& GetStabilizerChannelCircuitLayouts(std::size_t numQubits);

////////////////////////////////////////////////////////////
/// @brief Constructs an uncached Clifford circuit layout that prepares an n-qubit GHZ state.
///
/// The layout uses relative qubit indices `{0}` through `{n-1}` and the standard
/// doubling-round construction used by `GetGhzCircuitLayout`.
///
/// @param n Number of qubits in the GHZ block (supported range 2-9).
/// @return Circuit layout that prepares the GHZ state from computational zero state.
/// @throws std::invalid_argument If @p n is outside the supported range.
////////////////////////////////////////////////////////////
CircuitLayout ConstructGHZCircuit(std::size_t n);

////////////////////////////////////////////////////////////
/// @brief Returns the cached Clifford circuit layout that prepares an n-qubit GHZ state.
///
/// The layout uses relative qubit indices `{0}` through `{n-1}` and the standard
/// doubling-round construction (H on qubit 0, then layered CNOTs).
///
/// @param n Number of qubits in the GHZ block (supported range 2-9).
/// @return Reference to a process-lifetime cached circuit layout.
/// @throws std::invalid_argument If @p n is outside the supported range.
////////////////////////////////////////////////////////////
const CircuitLayout& GetGhzCircuitLayout(std::size_t n);

////////////////////////////////////////////////////////////
/// @brief Generates the named Pauli operator basis for a given number of qubits.
///
/// Uses the labels from GetOrderedPauliBasis, with tensor factors separated by
/// `|` and all-identity prefixes collapsed to `I`.
///
/// @param numQubits The number of qubits in the system.
/// @return A map from Pauli operator label to its d x d matrix, where d = 2^numQubits.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, Eigen::MatrixXcd> GetPauliOperators(std::size_t numQubits);

////////////////////////////////////////////////////////////
/// @brief Generates the ordered Pauli operator basis for deterministic PTM indexing.
///
/// This function returns Pauli labels and matrices in canonical tensor-product order
/// (I, X, Y, Z per qubit expansion), ensuring stable row/column indexing across
/// PTM construction, application, and channel conversions.
///
/// @param numQubits The number of qubits in the system.
/// @return Ordered labels and matrices for the full Pauli basis.
/// @throws std::invalid_argument If @p numQubits is zero.
////////////////////////////////////////////////////////////
std::vector<std::pair<std::string, Eigen::MatrixXcd>> GetOrderedPauliBasis(std::size_t numQubits);

////////////////////////////////////////////////////////////
/// @brief Retrieves the 24 single-qubit Clifford operators as matrices.
///
/// Reset channels are intentionally excluded. The returned matrices are unitary
/// Kraus operators indexed by the same labels used elsewhere in the codebase.
///
/// @return Reference to a process-lifetime map from single-qubit Clifford label to its 2 x 2 matrix.
/// @throws std::runtime_error If the constructed dictionary does not hold 24 operators.
////////////////////////////////////////////////////////////
const std::unordered_map<std::string, Eigen::MatrixXcd>& GetSingleQubitCliffordOperators();

////////////////////////////////////////////////////////////
/// @brief Retrieves the 11520 two-qubit Clifford operators as matrices.
///
/// Reset channels are intentionally excluded. The labels follow the
/// ConstructStabilizerChannelCircuitLayouts() naming. Matrices follow the circuit
/// templates' execution order: each subsequent gate multiplies on the left.
///
/// @return Reference to a process-lifetime map from two-qubit Clifford label to its 4 x 4 matrix.
/// @throws std::invalid_argument If a circuit template applies a single-qubit gate to a qubit other than 0 or 1.
/// @throws std::runtime_error If the constructed dictionary does not hold 11520 operators.
////////////////////////////////////////////////////////////
const std::unordered_map<std::string, Eigen::MatrixXcd>& GetTwoQubitCliffordOperators();

////////////////////////////////////////////////////////////
/// @brief Retrieves the Clifford operator dictionary for a supported qubit count.
///
/// Only one- and two-qubit Clifford dictionaries are supported.
///
/// @param numQubits The number of qubits acted on by the operators.
/// @return Reference to a process-lifetime map from Clifford label to its corresponding unitary matrix.
/// @throws std::invalid_argument If @p numQubits is not 1 or 2.
////////////////////////////////////////////////////////////
const std::unordered_map<std::string, Eigen::MatrixXcd>& GetCliffordOperators(std::size_t numQubits);

////////////////////////////////////////////////////////////
/// @brief Constructs the circuit layouts for the stabilizer channels.
///
/// Supports the one- and two-qubit dictionaries; other arities are rejected.
///
/// @param numQubits The number of qubits in the circuit.
/// @return A map of stabilizer channel names to their corresponding circuit layouts.
/// @throws std::invalid_argument If @p numQubits is not 1 or 2.
/// @throws std::runtime_error If two two-qubit templates produce the same label.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, CircuitLayout> ConstructStabilizerChannelCircuitLayouts(std::size_t numQubits);

////////////////////////////////////////////////////////////
/// @brief Applies a quantum channel in Pauli Transfer Matrix (PTM) form to a quantum state.
///
/// This function applies a quantum channel represented as a real-valued Pauli Transfer Matrix
/// (PTM) to the input density matrix \f$\rho\f$. It uses the decomposition of \f$\rho\f$ into the Pauli basis:
/// \f[
///   \rho = \sum_i r_i P_i
/// \f]
///
/// and maps it as:
/// \f[
///   \rho' = \sum_i \left(\sum_j \mathrm{PTM}_{ij} r_j\right) P_i
/// \f]
///
/// where {P_0, ..., P_{d^2-1}} is the Pauli basis for d-dimensional systems.
///
/// @param channelPTM A real matrix representing the Pauli Transfer Matrix of the channel with dimension d^2 x d^2.
/// @param rho The input quantum state represented as a complex density matrix with dimension d x d.
/// @return The resulting quantum state after applying the channel with dimension d x d.
/// @throws std::invalid_argument If the dimension of @p rho is not a power of two.
////////////////////////////////////////////////////////////
Eigen::MatrixXcd ApplyChannel(const Eigen::MatrixXd& channelPTM, const Eigen::MatrixXcd& rho);

////////////////////////////////////////////////////////////
/// @brief Applies a quantum channel to a given quantum state.
///
/// This function applies a quantum channel represented by a set of Kraus operators
/// to the input quantum state \f$\rho\f$. The channel is applied as:
/// \f[
///   \rho' = \sum_k K_k \rho K_k^\dagger
/// \f]
///
/// @param krausOperators A vector of complex Kraus operators defining the channel with dimension d x d.
/// @param rho The input quantum state represented as a complex density matrix with dimension d x d.
/// @return The resulting quantum state after applying the channel with dimension d x d.
////////////////////////////////////////////////////////////
Eigen::MatrixXcd ApplyChannel(const std::vector<Eigen::MatrixXcd>& krausOperators, const Eigen::MatrixXcd& rho);

////////////////////////////////////////////////////////////
/// @brief Computes the Pauli Transfer Matrix (PTM) from Kraus operators.
///
/// This function converts a quantum channel specified by its Kraus operator representation
/// into the corresponding real Pauli Transfer Matrix (PTM). The PTM expresses the action
/// of the channel in the Pauli basis, mapping input Pauli operators to output Pauli operators.
///
/// The PTM is computed by evaluating the conjugation action of each Kraus operator on the
/// full Pauli basis and accumulating the resulting real-valued coefficients.
/// Preserves small physical entries, including products of weak two-qubit noise strengths.
/// Numerical reconstruction tolerances are applied by decomposition validation, not entry pruning.
/// @note Changes to this mapping require clearing affected PTM and dependent decomposition caches
/// as documented by ChannelBase::GetPauliTransferMatrix().
///
/// @param krausOperators The set of Kraus operators defining the channel with dimension d x d.
/// @return A real matrix representing the channel's Pauli Transfer Matrix with dimension d^2 x d^2.
/// @throws std::invalid_argument If @p krausOperators is empty, or its matrices are nonsquare, unequal in
///         dimension, or of a dimension that is not a positive power of two.
////////////////////////////////////////////////////////////
Eigen::MatrixXd ComputePauliTransferMatrix(const std::vector<Eigen::MatrixXcd>& krausOperators);

////////////////////////////////////////////////////////////
/// @brief Default magnitude below which DecomposeOperatorInPauliBasis() drops coefficients.
////////////////////////////////////////////////////////////
inline constexpr double PAULI_DECOMPOSITION_COEFFICIENT_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Default magnitude below which Clifford-dictionary and Kraus decompositions drop coefficients.
////////////////////////////////////////////////////////////
inline constexpr double CLIFFORD_DECOMPOSITION_COEFFICIENT_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Default residual allowed when validating a Clifford-dictionary decomposition.
////////////////////////////////////////////////////////////
inline constexpr double CLIFFORD_DECOMPOSITION_SOLVER_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Default relative Frobenius reconstruction error of CalculateSparseApproximateChannelDistribution().
////////////////////////////////////////////////////////////
inline constexpr double SPARSE_APPROXIMATION_DEFAULT_FRACTION = 0.05;

////////////////////////////////////////////////////////////
/// @brief Default relative rank and residual tolerance of CheckChannelsSpanChannel().
////////////////////////////////////////////////////////////
inline constexpr double CHANNEL_SPAN_DEFAULT_RELATIVE_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Decomposes a nonzero operator in the Pauli basis within the coefficient tolerance.
///
/// Coefficients refer to the Hilbert-Schmidt-normalized operator
///   @f$A' = A / \sqrt{w}@f$, @f$w = \mathrm{Tr}(A^\dagger A) / d@f$,
/// where d is the Hilbert space dimension (matrix size). The same weight w appears
/// as the second component of the returned pair.
///
/// For CPTP channels with Kraus operators @f$\{K_i\}@f$, @f$w_i = \mathrm{Tr}(K_i^\dagger K_i) / d@f$
/// satisfies sum_i w_i = 1.
///
/// For Pauli operators, the decomposition is unique and computed directly from
/// Hilbert-Schmidt inner products.
///
/// @param quantumOperator Nonzero square operator on one or more qubits.
/// @param coefficientTolerance Coefficients smaller than this magnitude are dropped.
/// @return First: sparse map from Pauli label to complex coefficient. Second: weight
///         @f$w = \mathrm{Tr}(A^\dagger A) / d@f$ for the input operator A.
/// @throws std::invalid_argument If the operator is nonsquare or its dimension is not a positive power of two.
/// @throws std::runtime_error If the retained coefficients do not reconstruct the normalized operator within ten
///         times @p coefficientTolerance.
////////////////////////////////////////////////////////////
std::pair<std::unordered_map<std::string, std::complex<double>>, double> DecomposeOperatorInPauliBasis(
    const Eigen::MatrixXcd& quantumOperator,
    double coefficientTolerance = PAULI_DECOMPOSITION_COEFFICIENT_TOLERANCE);

////////////////////////////////////////////////////////////
/// @brief Decomposes an operator in the Clifford dictionary via a second-order cone program (SOCP).
///
/// The solver minimizes the sum of coefficient magnitudes subject to exact
/// reconstruction. Only one- and two-qubit operators are supported.
///
/// Coefficients reconstruct the same normalized operator as @ref DecomposeOperatorInPauliBasis,
/// with weight @f$w = \mathrm{Tr}(A^\dagger A) / d@f$ returned as the pair's second element.
///
/// @param quantumOperator Nonzero one- or two-qubit operator to decompose.
/// @param coefficientTolerance Coefficients smaller than this magnitude are dropped.
/// @param solverTolerance Residual tolerance used when validating the recovered solution.
/// @return First: sparse map from Clifford label to complex coefficient. Second:
///         @f$w = \mathrm{Tr}(A^\dagger A) / d@f$ for the input operator A.
/// @throws std::invalid_argument If the operator is nonsquare, its dimension is not a positive power of two, or it
///         acts on more than two qubits.
/// @throws std::runtime_error If the retained coefficients do not reconstruct the normalized operator within
///         @p solverTolerance.
////////////////////////////////////////////////////////////
std::pair<std::unordered_map<std::string, std::complex<double>>, double> DecomposeOperatorInCliffordBasis(
    const Eigen::MatrixXcd& quantumOperator,
    double coefficientTolerance = CLIFFORD_DECOMPOSITION_COEFFICIENT_TOLERANCE,
    double solverTolerance = CLIFFORD_DECOMPOSITION_SOLVER_TOLERANCE);

////////////////////////////////////////////////////////////
/// @brief Decomposes each Kraus operator after Hilbert-Schmidt normalization.
///
/// For each nonzero Kraus operator K_i, this routine computes
///   @f$p_i = \mathrm{Tr}(K_i^\dagger K_i) / 2^n@f$
/// and decomposes the normalized operator
///   E_i = K_i / sqrt(p_i).
///
/// Each element pairs the coefficient map with @f$p_i = \mathrm{Tr}(K_i^\dagger K_i) / d@f$ (same second
/// component as @ref DecomposeOperatorInPauliBasis / @ref DecomposeOperatorInCliffordBasis on raw K_i).
///
/// Operators whose weight is at or below coefficientTolerance yield an empty
/// coefficient map while retaining that weight.
///
/// @param krausOperators The Kraus operators to decompose.
/// @param basisType Either `Pauli` or `Clifford` (case-insensitive).
/// @param coefficientTolerance Coefficients smaller than this magnitude are dropped.
/// @param solverTolerance Residual tolerance used when validating Clifford solutions.
/// @return One (coefficient map, weight) pair per input Kraus operator, in order.
/// @throws std::invalid_argument If @p krausOperators is empty, its matrices are nonsquare, unequal in dimension,
///         or of a dimension that is not a positive power of two, or @p basisType is neither `Pauli` nor
///         `Clifford`.
////////////////////////////////////////////////////////////
std::vector<std::pair<std::unordered_map<std::string, std::complex<double>>, double>> DecomposeKrausOperators(
    const std::vector<Eigen::MatrixXcd>& krausOperators,
    const std::string& basisType,
    double coefficientTolerance = CLIFFORD_DECOMPOSITION_COEFFICIENT_TOLERANCE,
    double solverTolerance = CLIFFORD_DECOMPOSITION_SOLVER_TOLERANCE);

////////////////////////////////////////////////////////////
/// @brief Retrieves the Pauli Transfer Matrix (PTM) for each single-qubit stabilizer channel.
///
/// This function returns a map of stabilizer channel names to their corresponding Pauli Transfer Matrix (PTM).
/// The PTM is computed by evaluating the conjugation action of each Kraus operator on the full Pauli basis
/// and accumulating the resulting real-valued coefficients. Known stabilizer-basis zeros are canonicalized
/// within a machine-roundoff allowance to retain sparse solver matrices. Physical target PTMs retain their small
/// entries.
///
/// @return Reference to a process-lifetime map of stabilizer channel names to their PTM.
/// @throws std::runtime_error If the dictionary does not hold 24 Clifford and 6 reset channels.
////////////////////////////////////////////////////////////
const std::unordered_map<std::string, Eigen::MatrixXd>& GetSingleQubitStabilizerChannelPTMs();

////////////////////////////////////////////////////////////
/// @brief Retrieves the Pauli Transfer Matrix (PTM) for each two-qubit stabilizer channel.
///
/// This function returns a map of stabilizer channel names to their corresponding Pauli Transfer Matrix (PTM).
/// The PTM is computed by evaluating the conjugation action of each Kraus operator on the full Pauli basis
/// and accumulating the resulting real-valued coefficients.
///
/// Contains 11520 two-qubit Clifford channels and 30 tensor-product reset channels.
///
/// Reference for Clifford group:
/// https://github.com/qiskit-community/qiskit-community-tutorials/blob/master/terra/qis_adv/Clifford_Group.ipynb
/// For each nonidentity Pauli pair, identity factors are left unchanged. A lone
/// nonidentity factor is reset to either sign. When both factors are nonidentity,
/// the first is reset to its positive eigenstate and the second to either sign.
/// These local resets do not preserve a joint parity eigenspace. Known stabilizer-basis zeros are canonicalized
/// within a machine-roundoff allowance to retain sparse solver matrices. Physical target PTMs retain their small
/// entries.
///
/// @return Reference to a process-lifetime map of stabilizer channel names to their PTM.
/// @throws std::runtime_error If the dictionary does not hold 11520 Clifford and 30 reset channels.
////////////////////////////////////////////////////////////
const std::unordered_map<std::string, Eigen::MatrixXd>& GetTwoQubitStabilizerChannelPTMs();

////////////////////////////////////////////////////////////
/// @brief Retrieves the Pauli Transfer Matrix (PTM) for each stabilizer channel.
///
/// This function returns a map of stabilizer channel names to their corresponding Pauli Transfer Matrix (PTM).
/// The PTM is computed by evaluating the conjugation action of each Kraus operator on the full Pauli basis
/// and accumulating the resulting real-valued coefficients.
///
/// @param numQubits The number of qubits that the channel acts on.
/// @return Reference to a process-lifetime map of stabilizer channel names to their PTM.
/// @throws std::invalid_argument If @p numQubits is not 1 or 2.
////////////////////////////////////////////////////////////
const std::unordered_map<std::string, Eigen::MatrixXd>& GetStabilizerChannelPTMs(std::size_t numQubits);

////////////////////////////////////////////////////////////
/// @brief Constructs the Choi matrix from a Pauli Transfer Matrix.
///
/// Generates the normalized Choi matrix representation of a channel given its PTM.
/// The Choi matrix is useful for canonical channel representation, Kraus reconstruction,
/// and analytical fidelity computations.
///
/// @param channelPTM The Pauli Transfer Matrix.
/// @return A complex matrix containing the normalized Choi matrix.
/// @throws std::invalid_argument If the PTM dimension is not a power of two.
////////////////////////////////////////////////////////////
Eigen::MatrixXcd ConstructChoiFromPTM(const Eigen::MatrixXd& channelPTM);

////////////////////////////////////////////////////////////
/// @brief Recovers Kraus operators from a Choi matrix.
///
/// Computes Kraus operators for a channel by performing eigendecomposition
/// of its Choi matrix. Each eigenvector is reshaped into a Kraus operator proportional
/// to the square root of its eigenvalue.
///
/// Preconditions (checked within floating-point tolerance): `choi` must be Hermitian and
/// positive semidefinite up to normalization convention consistent with `ConstructChoiFromKraus`
/// / `ConstructChoiFromPTM`. Inputs failing Hermiticity or positive semidefiniteness are rejected so callers cannot
/// silently misuse Kraus reconstruction on indefinite or asymmetric matrices.
///
/// Eigenvalues below 1e-12 are omitted; an input with no retained eigenvalue is
/// rejected. Trace preservation is not checked here.
///
/// @param choi Normalized Choi matrix of a qubit channel, with dimension d^2 x d^2.
/// @return A vector of Kraus operators reconstructing the channel.
/// @throws std::invalid_argument If @p choi is empty, nonsquare, not of power-of-two dimension, or not Hermitian or
///         positive semidefinite within tolerance.
/// @throws std::runtime_error If no eigenvalue reaches the 1e-12 cutoff.
////////////////////////////////////////////////////////////
std::vector<Eigen::MatrixXcd> ConstructKrausFromChoi(const Eigen::MatrixXcd& choi);

////////////////////////////////////////////////////////////
/// @brief Constructs the Choi matrix from Kraus operators.
///
/// Generates the Choi matrix representation of a channel directly from its Kraus decomposition.
/// This provides an alternative path for building Choi operators when Kraus operators are known.
///
/// @param krausOperators Nonempty vector of consistently sized square Kraus operators.
/// @return A complex matrix representing the channel's normalized Choi matrix.
////////////////////////////////////////////////////////////
Eigen::MatrixXcd ConstructChoiFromKraus(const std::vector<Eigen::MatrixXcd>& krausOperators);

////////////////////////////////////////////////////////////
/// @brief Constructs the Pauli Transfer Matrix (PTM) from a Choi matrix.
///
/// Generates the Pauli Transfer Matrix (PTM) representation of a channel from its Choi matrix.
///
/// @param choi Normalized Choi matrix of a qubit channel, with dimension d^2 x d^2.
/// @return A real matrix representing the channel's Pauli Transfer Matrix.
/// @throws std::invalid_argument If the Choi dimension is not a power of two.
////////////////////////////////////////////////////////////
Eigen::MatrixXd ConstructPTMFromChoi(const Eigen::MatrixXcd& choi);

////////////////////////////////////////////////////////////
/// @brief Decomposes a given PTM into a distribution over a basis of channels.
///
/// This function uses Linear Programming (LP) with CLP, the linear-programming solver of the Computational
/// Infrastructure for Operations Research (COIN-OR) project, to represent
/// the input PTM as a linear combination of PTMs of basis channels, ensuring
/// reconstruction within numerical tolerances while minimizing proxy negativity.
/// Failed LP attempts are restarted with solver scaling disabled and then with
/// equilibrium scaling; the allowed channel labels do not change. If identity
/// is the dominant anchor outside the proxy and the residual columns S_i - I
/// have full column rank, a rank-revealing solve may recover their unique
/// coefficients. Underdetermined bases retain LP optimization. Recovery requires
/// finite coefficients, positive gamma within the existing solver bounds, raw
/// reconstruction error within the primal tolerance, and normalized nonidentity
/// reconstruction error at most 1e-7. Final normalization and reconstruction
/// checks still apply; retries do not enlarge validation tolerances.
/// A validated LP solution may be accepted without optimal status when the
/// dominant channel is outside the proxy and its distance from the target is
/// no larger than the primal tolerance.
///
/// By default, the function uses the identity channel as the dominant anchor
/// when it is present in the basis and keeps it outside the proxy terms.
/// Otherwise, it dynamically selects the dominant stabilizer channel S_k by
/// finding the channel in the basis that is closest to the input channel PTM
/// as measured by the Frobenius norm.
/// The generalized LP formulation is:
/// \f[
///   E = (1-\gamma)S_k + \gamma\sum_i r_i S_i
/// \f]
/// where the proxy coefficients r_i may be negative; this is not generally a
/// convex mixture of the basis channels.
///
/// The function minimizes proxy negativity \f$\nu = (\sum_i |r_i| - 1) / 2\f$, which measures
/// the required negativity in the channel decomposition.
///
/// Input trace preservation permits absolute roundoff of at most 1e-10 in each
/// entry of the first PTM row; reconstruction and solver tolerances are unchanged.
///
/// @param channelPTM The Pauli Transfer Matrix (PTM) for the channel.
/// @param targetInfidelity The target infidelity for the channel.
/// @param basisChannelPTMs An unordered map of basis channel labels (string) to their corresponding Pauli Transfer
///        Matrix (PTM) representations.
/// @param forceIdentityDominantChannel Whether to prefer "I" as the dominant anchor when available.
/// @return Signed quasi-probability coefficients reconstructing the target within numerical tolerances.
/// @throws std::invalid_argument If the PTM dimension is not a power of two, the PTM is not trace preserving within
///         1e-10 per first-row entry, or the basis PTMs differ from it in dimension.
/// @throws std::runtime_error If neither LP nor recovery yields a valid
///         decomposition, or final normalization or reconstruction checks fail.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, double> CalculateChannelDistribution(
    const Eigen::MatrixXd& channelPTM,
    const double targetInfidelity,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs = {},
    bool forceIdentityDominantChannel = true);

////////////////////////////////////////////////////////////
/// @brief Decomposes a PTM into a sparse basis-channel distribution via a mixed-integer linear program (MILP).
///
/// This function mirrors `CalculateChannelDistribution` but solves the MILP with SCIP (Solving Constraint
/// Integer Programs, a mixed-integer solver) to minimize the number of nonzero channel
/// coefficients while enforcing exact PTM reconstruction and normalization.
/// It warm-starts from the standard LP decomposition and also constrains support
/// size and conditional negativity to at most 1.05 times the standard result.
/// For the conditional sum of absolute nonidentity coefficients (L1 norm), the ceiling is
/// 1 + 1.05 * (minimumL1 - 1).
/// A PTM that matches a nonidentity basis channel within a target-relative
/// fraction of the solver's per-entry primal tolerance returns that basis
/// channel directly with coefficient one. A positive-infidelity channel is
/// never collapsed to the identity by this endpoint shortcut.
///
/// Input trace preservation uses the same 1e-10 per-entry tolerance as the
/// standard decomposition; the remaining solver and reconstruction checks still apply.
///
/// @param channelPTM The Pauli Transfer Matrix (PTM) for the channel.
/// @param targetInfidelity The target infidelity for the channel.
/// @param basisChannelPTMs An unordered map of basis channel labels (string) to their corresponding Pauli Transfer
///        Matrix (PTM) representations.
/// @param forceIdentityDominantChannel Whether to prefer "I" as the dominant anchor when available.
/// @return Signed quasi-probability coefficients keyed by stabilizer operation.
/// @throws std::invalid_argument If the PTM dimension is not a power of two, the PTM is not trace preserving within
///         1e-10 per first-row entry, or the basis PTMs differ from it in dimension.
/// @throws std::logic_error If the dominant channel is missing from the optimized basis.
/// @throws std::runtime_error If the standard LP has no validated solution, SCIP fails or finds no solution, or the
///         sparse result exceeds the proxy L1 bound or fails the normalization or reconstruction check.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, double> CalculateSparseChannelDistribution(
    const Eigen::MatrixXd& channelPTM,
    const double targetInfidelity,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs = {},
    bool forceIdentityDominantChannel = true);

////////////////////////////////////////////////////////////
/// @brief Finds a validated low-negativity approximate channel.
///
/// Retains the exact incumbent when no improvement is certified. A stochastic
/// candidate establishes zero negativity; otherwise a normalized continuous LP
/// directly minimizes conditional proxy negativity with Choi positivity cuts.
/// The variables divide the identity-centered coefficients by gamma; the linear
/// objective is twice the proxy negativity. Physical certification and WRST
/// calibration remain independent checks, so global physical optimality is not claimed.
/// Trace-preservation rows are imposed exactly to avoid amplifying redundant-row
/// roundoff. Certified blends with the incumbent recover improvements when direct
/// WRST calibration fails.
/// The continuous solve has a fixed simplex iteration limit; failure retains the incumbent.
/// It does not reduce support; CalculateSparseApproximateChannelDistribution() does, within a fixed
/// branch-and-bound node limit, so both give the same result on every machine.
///
/// @param channelPTM Target channel PTM.
/// @param targetInfidelity Required WRST channel infidelity.
/// @param approximationFraction Maximum relative Frobenius reconstruction error.
/// @param basisChannelPTMs Allowed stabilizer dictionary; empty uses the full dictionary.
/// @return Validated approximate coefficients or the exact incumbent.
/// @throws std::invalid_argument If @p approximationFraction is nonfinite or outside [0, 1].
////////////////////////////////////////////////////////////
std::unordered_map<std::string, double> CalculateApproximateChannelDistribution(
    const Eigen::MatrixXd& channelPTM,
    double targetInfidelity,
    double approximationFraction,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs = {});

////////////////////////////////////////////////////////////
/// @brief Finds an approximate channel on a region's allowed basis at a fixed negativity ceiling.
///
/// The allowed basis need not represent the original channel exactly. The unrestricted
/// incumbent supplies solver bounds, but is never returned unless it satisfies the basis.
///
/// @param channelPTM Original physical channel PTM.
/// @param targetInfidelity Required WRST infidelity.
/// @param approximationFraction Positive relative PTM allowance.
/// @param incumbent Unrestricted certified distribution used to initialize the search.
/// @param maximumProxyNegativity Allowed conditional nonidentity negativity.
/// @param basisChannelPTMs Region's allowed basis, including identity.
/// @return Certified distribution using only the allowed basis.
/// @throws std::invalid_argument If @p approximationFraction is not in (0, 1], @p maximumProxyNegativity is
///         negative or nonfinite, or the basis lacks the identity.
/// @throws std::runtime_error If no restricted approximation passes certification.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, double> CalculateRestrictedApproximateChannelDistribution(
    const Eigen::MatrixXd& channelPTM,
    double targetInfidelity,
    double approximationFraction,
    const std::unordered_map<std::string, double>& incumbent,
    double maximumProxyNegativity,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs);

////////////////////////////////////////////////////////////
/// @brief Reduces support within five percent of the approximate negativity found first.
///
/// Uses CalculateApproximateChannelDistribution as its incumbent. The conditional
/// negativity ceiling also cannot exceed the exact baseline. Retains the incumbent
/// if support reduction or independent physical certification fails. One-qubit
/// support indicators are binary; two-qubit indicators are relaxed to continuous values in [0, 1].
///
/// @param channelPTM Target channel PTM.
/// @param targetInfidelity Required WRST infidelity.
/// @param approximationFraction Maximum relative Frobenius reconstruction error.
/// @param basisChannelPTMs Allowed stabilizer dictionary; empty uses the full dictionary.
/// @return Validated sparse approximation, the approximate incumbent, or exact fallback.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, double> CalculateSparseApproximateChannelDistribution(
    const Eigen::MatrixXd& channelPTM,
    const double targetInfidelity,
    double approximationFraction = SPARSE_APPROXIMATION_DEFAULT_FRACTION,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs = {});

////////////////////////////////////////////////////////////
/// @brief Checks if the given trace-preserving channel PTMs span the TP channel space.
///
/// The function checks that each PTM is square, dimension-consistent, and
/// trace-preserving (first PTM row `[1, 0, ..., 0]`). It then stacks flattened PTMs
/// as columns and compares the measured numerical rank (with the affine TP offset
/// removed by subtracting one rank unit) against the expected TP-space dimension
/// `d^2(d^2-1)`.
///
/// @param basisChannelPTMs An unordered map of basis channel labels (string) to their corresponding Pauli Transfer
///        Matrix (PTM) representations.
/// @return True if the channels span the TP space; linear independence is not required.
/// @throws std::invalid_argument If the PTMs are nonsquare, not of dimension @f$4^n@f$, unequal in dimension, or not
///         trace preserving within 1e-10 per first-row entry.
////////////////////////////////////////////////////////////
bool CheckChannelsFormBasis(const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs);

////////////////////////////////////////////////////////////
/// @brief Checks whether a target PTM lies in the linear span of a set of channel PTMs.
///
/// Each PTM is flattened in column-major order. The target is considered spanned if its
/// flattened vector equals (within tolerance) some linear combination of the flattened
/// spanning PTMs. This is a purely linear test; it does not enforce complete positivity,
/// trace preservation, or coefficients that would correspond to a convex mixture of channels.
///
/// If `spanningChannelPTMs` is empty, the span is treated as the zero subspace: the function
/// returns true only when `channelPTM` has Frobenius norm below `relativeTolerance`.
///
/// @param channelPTM Target Pauli transfer matrix to test.
/// @param spanningChannelPTMs Map of labels to generator PTMs (labels appear only in error strings).
/// @param relativeTolerance QR rank threshold and inclusive residual bound factor times max(1, ||vec(channelPTM)||_2).
/// @return True if `channelPTM` lies in the span of the listed PTMs within the tolerance.
/// @throws std::invalid_argument If @p spanningChannelPTMs is nonempty and @p channelPTM is nonsquare or differs
///         from a spanning PTM in dimension.
////////////////////////////////////////////////////////////
bool CheckChannelsSpanChannel(
    const Eigen::MatrixXd& channelPTM,
    const std::unordered_map<std::string, Eigen::MatrixXd>& spanningChannelPTMs,
    double relativeTolerance = CHANNEL_SPAN_DEFAULT_RELATIVE_TOLERANCE);

////////////////////////////////////////////////////////////
/// @brief Decomposes a given PTM into a distribution over stabilizer operations
///        using only stabilizer channels listed in the initial distribution.
///
/// Builds a basis from the keys of @p initialDistribution, obtains the
/// minimum-negativity decomposition through CalculateChannelDistribution(),
/// and continues it toward the normalized coefficients in @p initialDistribution with
/// ChannelCalculationsStabilizeRestrictedDistributionByContinuation(): a sampling-envelope fit first, then,
/// unless the basis fixes the coefficients uniquely, a minimax relative-change LP, then the validated
/// restricted minimum with missing reference labels at zero. It throws only if none passes validation.
/// Channels within 1e-5 relative distance of identity are solved on an amplified residual and rescaled.
/// The supplied labels remain the complete allowed basis. Target coefficients may reach zero or change sign because the
/// region represents a reusable exact basis; rejection compatibility later
/// requires target sampling support to be contained in the selected reference
/// support. Stored region references are separately required to contain no
/// numerically zero nonidentity coefficient.
///
/// @param channelPTM The Pauli Transfer Matrix (PTM) for the channel.
/// @param targetInfidelity The channel infidelity of the channel from the channelPTM.
/// @param initialDistribution An unordered map of stabilizer operation
///        (string) to quasi-probability (double), defining the allowed stabilizer
///        channels for the decomposition.
/// @param basisChannelPTMs An unordered map of basis channel labels (string) to their corresponding Pauli Transfer
///        Matrix (PTM) representations.
/// @return Signed quasi-probability coefficients over the restricted basis.
/// @throws std::invalid_argument If the PTM dimension is not a power of two, @p initialDistribution is empty, the
///         basis PTMs differ from the PTM in dimension, or a label of @p initialDistribution is not in the basis.
/// @throws std::runtime_error If decomposition, continuation validation, or
///         final reconstruction and sampling-distribution checks fail.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, double> CalculateRestrictedChannelDistribution(
    const Eigen::MatrixXd& channelPTM,
    const double targetInfidelity,
    const std::unordered_map<std::string, double>& initialDistribution,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs = {});

////////////////////////////////////////////////////////////
/// @brief Converts a quasi-probability channel decomposition into a
///        non-negative sampling distribution.
///
/// If the quasi-distribution is already non-negative, the mapping is returned
/// unchanged. Otherwise, the identity weight is preserved by magnitude and the
/// non-identity terms are reweighted proportionally to absolute value so the
/// final sampling probabilities remain normalized.
/// Inputs must be finite and normalized. In the signed case, the identity
/// magnitude must not exceed one and the absolute nonidentity sum must be positive.
/// These preconditions are not validated by this function.
///
/// @param quasiDistribution An unordered map containing the quasi-distribution of
///        operations, mapping operation names (as strings) to their probabilities.
/// @return An unordered map representing a normalized non-negative sampling
///         distribution over operation names.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, double> CalculateSamplingDistribution(
    const std::unordered_map<std::string, double>& quasiDistribution);

////////////////////////////////////////////////////////////
/// @brief Extends a single-qubit channel to an n-qubit channel using tensor products.
///
/// This function takes a single-qubit channel represented as a Pauli Transfer Matrix (PTM)
/// and extends it to an n-qubit channel by applying the tensor product operation n times.
/// The resulting channel \f$E^{\otimes n}\f$ represents the n-fold tensor product of the original channel E.
///
/// @param singleQubitChannelPTM The single-qubit channel PTM with dimension 4x4.
/// @param numQubits The number of qubits to extend the channel to (n).
/// @return The n-qubit channel PTM with dimension 4^n x 4^n.
/// @throws std::invalid_argument If @p singleQubitChannelPTM is not 4 x 4 or @p numQubits is zero.
////////////////////////////////////////////////////////////
Eigen::MatrixXd ExtendChannel(const Eigen::MatrixXd& singleQubitChannelPTM, std::size_t numQubits);

////////////////////////////////////////////////////////////
/// @brief Extends a single-qubit channel to an n-qubit channel using tensor products.
///
/// This function takes a single-qubit channel represented as Kraus operators
/// and extends it to an n-qubit channel by applying the tensor product operation n times.
/// The resulting channel \f$E^{\otimes n}\f$ represents the n-fold tensor product of the original channel E.
///
/// @param singleQubitKrausOperators The single-qubit channel Kraus operators with dimension 2x2.
/// @param numQubits The number of qubits to extend the channel to (n).
/// @return The n-qubit channel Kraus operators with dimension 2^n x 2^n.
/// @throws std::invalid_argument If @p singleQubitKrausOperators is empty or its first operator is not 2 x 2, or
///         @p numQubits is zero.
////////////////////////////////////////////////////////////
std::vector<Eigen::MatrixXcd> ExtendChannel(
    const std::vector<Eigen::MatrixXcd>& singleQubitKrausOperators,
    std::size_t numQubits);

////////////////////////////////////////////////////////////
/// @brief Calculates the channel infidelity for a given channel in pauli transfer matrix form.
///
/// This function converts PTM -> Choi -> Kraus and then computes the worst-case
/// pure-state channel fidelity over a hyperspherical parameterization using a
/// deterministic global search followed by fixed multistart local refinement.
/// The numerical estimate is clamped to [0, 1]; global optimality is not certified.
///
/// @param channelPTM A matrix representing the channel in pauli transfer matrix form with dimension d^2 x d^2.
/// @return The computed channel infidelity as a double.
/// @throws std::invalid_argument If the PTM dimension is not a power of two.
////////////////////////////////////////////////////////////
double CalculateChannelInfidelity(const Eigen::MatrixXd& channelPTM);

////////////////////////////////////////////////////////////
/// @brief Calculates the channel infidelity for a given set of Kraus operators.
///
/// This function estimates worst-case pure-state channel fidelity for the given
/// Kraus map using deterministic global exploration and multistart analytic-gradient
/// refinement. Computational, Bell (dimension four), and 16 general states cover distinct starting points; the
/// general states are drawn with DrawStandardNormal() from a std::mt19937_64 engine seeded with DeriveSeed() of
/// `WorstCaseFidelityStarts(<dimension>)`, so the starts are the same on every platform. Weak-noise objectives
/// are scaled for optimization; budget-limited local searches are retried, with derivative-free fallback and
/// polishing. The result is `1 - min_fidelity`, clamped to [0, 1], without a
/// global-optimality certificate. Callers must supply a trace-preserving input; this is unchecked.
///
/// @param krausOperators A vector of Kraus operators as complex matrices with dimension d x d.
/// @return The computed channel infidelity as a double.
/// @throws std::invalid_argument If the Kraus list is empty or its matrices are
///         nonfinite, nonsquare, empty, or inconsistent in dimension.
/// @throws std::runtime_error If the best finite candidate cannot be matched by a
///         locally converged refinement within the internal agreement tolerance.
////////////////////////////////////////////////////////////
double CalculateChannelInfidelity(const std::vector<Eigen::MatrixXcd>& krausOperators);

////////////////////////////////////////////////////////////
/// @brief Calculates average channel infidelity from Kraus operators.
///
/// Uses @f$F_{avg} = (d + \sum_a |\mathrm{Tr}(K_a)|^2) / (d(d+1))@f$ and returns
/// @f$1 - F_{avg}@f$.
/// The formula assumes a trace-preserving map; completeness is not checked here.
///
/// @param krausOperators A non-empty vector of square Kraus operators with identical dimension.
/// @return Average channel infidelity, with tiny numerical negatives clamped to zero.
/// @throws std::invalid_argument If @p krausOperators is empty or its matrices are empty, nonsquare, or unequal in
///         dimension.
////////////////////////////////////////////////////////////
double CalculateAverageChannelInfidelity(const std::vector<Eigen::MatrixXcd>& krausOperators);

////////////////////////////////////////////////////////////
/// @brief Evaluates pure-state channel fidelity and its optional analytic gradient.
///
/// Uses @f$\sum_k |\langle\psi|K_k|\psi\rangle|^2@f$ without forming a density
/// matrix. Polar angles enter as `angle/4`; the remaining angles specify relative
/// phases. Product-rule derivatives remain defined at basis states and angular seams.
///
/// @param angles The 2(d-1) hyperspherical parameters for a d-dimensional pure state.
/// @param grad Filled with derivatives when nonempty; empty requests only the value.
/// @param data Non-null pointer to a nonempty vector of finite, equally sized square Kraus matrices.
/// @return The computed channel fidelity as a double.
/// @throws std::invalid_argument If the matrix is empty or the number of angles is inconsistent.
////////////////////////////////////////////////////////////
double ObjectiveChannelFidelityKraus(const std::vector<double>& angles, std::vector<double>& grad, void* data);

////////////////////////////////////////////////////////////
/// @brief Solves a conic linear program with SCS (Splitting Conic Solver; no quadratic term) and returns the
///        primal solution vector.
///
/// Builds the SCS problem data from the column-compressed `constraintMatrix` and the dense
/// vectors: primal minimize c^T x subject to A x + s = b, with s in a product cone: a zero cone
/// of size `zeroConeSize` and second-order (Lorentz) cones with dimensions listed in
/// `secondOrderConeSizes` in order. Here `objectiveVector` is c and `constraintVector` is b.
///
/// @param constraintMatrix Sparse A in column-compressed (Eigen default) form, converted
///        internally to SCS `ScsMatrix` (values, row indices, column pointers).
/// @param constraintVector Right-hand side b; length must equal the number of rows of A.
/// @param objectiveVector Objective c; length must equal the number of columns of A.
/// @param zeroConeSize Size of the zero cone in the SCS cone specification (leading slack rows).
/// @param secondOrderConeSizes Dimensionalities of each second-order (Lorentz) cone block, in
///        order, after the zero-cone part.
/// @param solverTolerance Absolute, relative, and infeasibility tolerances for SCS
///        (`eps_abs`, `eps_rel`, `eps_infeas`).
/// @param context String prefix for exception messages so callers are identifiable in errors.
/// @return The primal solution x as a dense `Eigen::VectorXd` of length n (number of columns of A).
/// @throws std::invalid_argument If A is inconsistent with b or c dimensions.
/// @throws std::overflow_error If a dimension cannot be represented as `scs_int`.
/// @throws std::runtime_error If SCS does not return `SCS_SOLVED` or `SCS_SOLVED_INACCURATE`.
////////////////////////////////////////////////////////////
Eigen::VectorXd SolveConicProblemWithSCS(
    const Eigen::SparseMatrix<double>& constraintMatrix,
    const Eigen::VectorXd& constraintVector,
    const Eigen::VectorXd& objectiveVector,
    scs_int zeroConeSize,
    const std::vector<scs_int>& secondOrderConeSizes,
    double solverTolerance,
    const std::string& context);

////////////////////////////////////////////////////////////
/// @brief Converts Eigen Kraus operators into a QuEST (Quantum Exact Simulation Toolkit) KrausMap.
///
/// This function converts dense Eigen complex matrices into the nested matrix format expected by
/// QuEST's createInlineKrausMap function. The input Kraus operators are assumed to all have the
/// same square dimension, equal to 2^numQubits by 2^numQubits.
///
/// @param krausOperators The Kraus operators stored as Eigen complex matrices.
/// @param numQubits The number of qubits acted on by the Kraus operators.
/// @return The corresponding QuEST KrausMap (caller must call @c destroyKrausMap).
/// @throws std::invalid_argument If @p krausOperators is empty, @p numQubits is zero, or any
///         operator dimension does not match @f$2^{\mathrm{numQubits}}@f$.
/// @throws std::overflow_error If @p numQubits is at least the bit width of `int`.
////////////////////////////////////////////////////////////
KrausMap ConvertEigenKrausOperatorsToQuestKrausMap(
    const std::vector<Eigen::MatrixXcd>& krausOperators,
    std::size_t numQubits);

////////////////////////////////////////////////////////////
/// @brief Tests finiteness without relying on fast-math floating-point predicates.
///
/// @param value Value to inspect.
/// @return True unless the exponent denotes infinity or NaN.
////////////////////////////////////////////////////////////
bool IsFiniteDistributionDouble(double value);

////////////////////////////////////////////////////////////
/// @brief Reconstructs a PTM from labeled basis-channel coefficients.
///
/// @param distribution Signed coefficients keyed by basis label.
/// @param basisChannelPTMs Basis matrices matching the requested dimension.
/// @param dimension Number of rows and columns of the returned PTM.
/// @return Weighted sum of the basis matrices.
/// @throws std::invalid_argument If a coefficient label is absent from the basis.
////////////////////////////////////////////////////////////
Eigen::MatrixXd ReconstructDistributionPTM(
    const std::unordered_map<std::string, double>& distribution,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs,
    Eigen::Index dimension);

////////////////////////////////////////////////////////////
/// @brief Calculates conditional quasiprobability negativity after removing identity dilution.
///
/// For nonidentity mass @f$\gamma=1-c_I@f$, this returns
/// @f$\max(0,(\sum_{j\ne I}|c_j/\gamma|-1)/2)@f$. A purely identity
/// distribution has zero proxy negativity. Sums negative conditional coefficients directly, avoiding cancellation
/// in L1 - 1 for weak stochastic channels.
///
/// @param distribution Labeled basis-channel coefficients.
/// @return Conditional nonidentity negativity proxy.
////////////////////////////////////////////////////////////
double CalculateDistributionProxyNegativity(const std::unordered_map<std::string, double>& distribution);

////////////////////////////////////////////////////////////
/// @brief Independently certifies a proposed approximate CPTP reconstruction.
///
/// Certification checks finite known coefficients, normalization, relative PTM error,
/// Hermiticity, complete positivity, trace preservation, Kraus completeness, target
/// infidelity, identity coefficient in [0, 1], the reconstructed PTM-distance gamma
/// band, and the supplied conditional-negativity ceiling.
///
/// @param candidate Approximate labeled channel distribution to certify.
/// @param maximumProxyNegativity Maximum permitted conditional nonidentity negativity.
/// @param basisChannelPTMs PTM representation of every supported basis label.
/// @param targetPTM Channel PTM being approximated.
/// @param targetInfidelity Required worst-case channel infidelity.
/// @param approximationTolerance Maximum permitted relative PTM error.
/// @return True only when every independent validity check passes.
////////////////////////////////////////////////////////////
bool CertifyApproximateDistribution(
    const std::unordered_map<std::string, double>& candidate,
    double maximumProxyNegativity,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs,
    const Eigen::MatrixXd& targetPTM,
    double targetInfidelity,
    double approximationTolerance);

////////////////////////////////////////////////////////////
/// @brief Finds a certified zero-proxy-negativity sparse CPTP candidate.
///
/// Identity dilution of a fixed CPTP conditional channel scales its WRST
/// infidelity linearly.  This permits direct calibration of one- and two-term
/// stochastic stabilizer mixtures without assuming a channel-family metric
/// formula.  Every candidate is still checked by the independent certifier.
///
/// @param targetPTM Channel PTM being approximated.
/// @param targetInfidelity Required worst-case channel infidelity.
/// @param approximationTolerance Maximum permitted relative PTM error.
/// @param numQubits Channel arity used to restrict the candidate basis search.
/// @param exactIncumbent Exact decomposition used as the allowed-negativity baseline.
/// @param basisChannelPTMs PTM representation of every supported basis label.
/// @return Best certified candidate in the searched set, preferring one term to
///         two. Pair weights are searched on a fixed 0.1 grid.
///         Numerically tied reconstruction errors retain sorted-label order, using a
///         matrix-scale roundoff allowance. Returns @c std::nullopt if no candidate passes.
////////////////////////////////////////////////////////////
std::optional<std::unordered_map<std::string, double>> FindCertifiedStochasticApproximation(
    const Eigen::MatrixXd& targetPTM,
    double targetInfidelity,
    double approximationTolerance,
    std::size_t numQubits,
    const std::unordered_map<std::string, double>& exactIncumbent,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs);

////////////////////////////////////////////////////////////
/// @brief Recalibrates identity dilution while preserving conditional nonidentity ratios.
///
/// The nonidentity coefficients are normalized into a fixed conditional channel. Its
/// identity dilution is then chosen to reproduce @p targetInfidelity, after which the
/// resulting distribution must pass the independent approximation certifier.
///
/// @param candidate Approximate distribution whose conditional ratios are retained.
/// @param maximumProxyNegativity Maximum permitted conditional nonidentity negativity.
/// @param basisChannelPTMs PTM representation of every supported basis label.
/// @param targetPTM Channel PTM being approximated.
/// @param targetInfidelity Required worst-case channel infidelity.
/// @param approximationTolerance Maximum permitted relative PTM error.
/// @return Certified recalibrated distribution, or @c std::nullopt.
////////////////////////////////////////////////////////////
std::optional<std::unordered_map<std::string, double>> CalibrateApproximateDistributionInfidelity(
    const std::unordered_map<std::string, double>& candidate,
    double maximumProxyNegativity,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs,
    const Eigen::MatrixXd& targetPTM,
    double targetInfidelity,
    double approximationTolerance);

////////////////////////////////////////////////////////////
/// @brief Selects a restricted reconstruction close to the normalized reference coefficients.
///
/// Prefers the reference sign pattern whenever it admits a certified fit. Within that
/// pattern, first maximizes the minimum relative weight of active reference labels,
/// then minimizes the conditional sampling envelope while retaining that margin,
/// and finally minimizes weighted absolute distance to the reference probabilities.
/// Successive objectives retain preceding optima within 1e-8. Reconstruction,
/// conditional-negativity and PTM-distance gamma bounds remain active; gamma is fitted
/// jointly with the coefficients. The final linear solve is limited to 2000 iterations.
/// Alternative signs and signed coefficient continuation are validated recovery paths.
/// Target coefficients may become zero when a positive shared-support margin is infeasible.
/// If the LP fails to solve or certify, returns the restricted minimum only if it
/// passes the same normalized reconstruction, normalization, and negativity checks.
/// Missing reference labels are retained with zero coefficients. Region construction
/// and runtime decomposition use this same recovery path.
///
/// @param channelPTM Target channel PTM.
/// @param minimumNegativityDistribution Restricted minimum establishing numerical scale and negativity bound.
/// @param referenceDistribution Signed support and normalized coefficients to continue from.
/// @param restrictedBasis PTMs for all retained labels, including identity.
/// @return Validated signed reconstruction on the retained support.
/// @throws std::runtime_error If inputs or the resulting reconstruction fail validation.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, double> ChannelCalculationsStabilizeRestrictedDistributionByContinuation(
    const Eigen::MatrixXd& channelPTM,
    const std::unordered_map<std::string, double>& minimumNegativityDistribution,
    const std::unordered_map<std::string, double>& referenceDistribution,
    const std::unordered_map<std::string, Eigen::MatrixXd>& restrictedBasis);

////////////////////////////////////////////////////////////
/// @brief Removes only machine-precision components outside a restricted weak-channel span.
///
/// Keeping the residual separate from identity avoids renewed cancellation and amplifying roundoff
/// into new fault labels when resolving very weak localized strengths.
///
/// @param channelPTM Physical PTM; when its Frobenius distance from identity is at least 1e-8 times
///        max(1, identity norm), the residual is returned without projection.
/// @param basis Allowed dictionary including identity.
/// @return Channel-minus-identity residual, projected only when its change is at most
///         eight machine epsilons times the PTM norm; otherwise the original residual.
////////////////////////////////////////////////////////////
Eigen::MatrixXd ProjectNumericalChannelResidual(
    const Eigen::MatrixXd& channelPTM,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basis);

////////////////////////////////////////////////////////////
/// @brief Fits a reference to the active operation probabilities of regional targets.
///
/// A bounded null-space perturbation of @p initialDistribution exposes otherwise inactive redundant labels
/// without changing the represented PTM; the perturbed distribution is kept only if it still reconstructs
/// @p referencePTM and respects @p maximumProxyNegativity. A linear sampling-envelope fit follows. It fits
/// proposed coefficient signs and retains allowed zero coefficients; callers select references positive on the
/// targets' union.
///
/// @param referencePTM Physical or certified approximate PTM represented at the reference.
/// @param initialDistribution Valid decomposition establishing the reference identity coefficient.
/// @param targetDistributions Signed target decompositions; target coefficients may be zero.
/// @param maximumProxyNegativity Fixed conditional-negativity ceiling for this reference.
/// @param allowedBasis Shared allowed operation PTMs, including identity.
/// @return The envelope fit when it succeeds and its sampling envelope over the targets is no larger than the
///         perturbed distribution's; otherwise the perturbed distribution, or @p initialDistribution when the
///         perturbation was rejected.
/// @throws std::invalid_argument If the ceiling is negative or nonfinite, identity is missing from either input,
///         the initial identity coefficient is outside [0, 1), or no targets are given.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, double> CalculateRestrictedReferenceChannelDistribution(
    const Eigen::MatrixXd& referencePTM,
    const std::unordered_map<std::string, double>& initialDistribution,
    const std::vector<std::unordered_map<std::string, double>>& targetDistributions,
    double maximumProxyNegativity,
    const std::unordered_map<std::string, Eigen::MatrixXd>& allowedBasis);

////////////////////////////////////////////////////////////
/// @brief Reuses WRST infidelity for target-independent stochastic candidate PTMs.
///
/// @param conditionalPTM Fixed stabilizer channel or mixture before identity dilution.
/// @return Its WRST infidelity, keyed by complete PTM values to support restricted dictionaries.
/// @throws std::invalid_argument If @p conditionalPTM has a nonfinite entry.
////////////////////////////////////////////////////////////
double CalculateStochasticCandidateInfidelity(const Eigen::MatrixXd& conditionalPTM);

////////////////////////////////////////////////////////////
/// @brief Minimizes conditional negativity or support using the shared CPTP model.
///
/// In support mode the count of nonzero nonidentity coefficients is constrained to at most the incumbent's
/// (@p standardDistribution) count; otherwise every basis channel may be used.
///
/// @param channelPTM Target channel PTM.
/// @param targetInfidelity Required WRST channel infidelity.
/// @param approximationFraction Maximum relative Frobenius reconstruction error.
/// @param basisChannelPTMs Allowed stabilizer dictionary; empty uses the full dictionary.
/// @param standardDistribution Feasible incumbent retained if search or certification fails.
/// @param maximumProxyNegativity Conditional nonidentity negativity ceiling.
/// @param minimizeSupport Selects cardinality minimization instead of continuous negativity minimization.
/// @return Validated approximate coefficients or the incumbent.
/// @throws std::invalid_argument If @p approximationFraction is nonfinite or outside [0, 1], the PTM is nonsquare,
///         not of power-of-two dimension, or not trace preserving within 1e-10 per first-row entry, or the basis
///         PTMs differ from it in dimension.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, double> SolveApproximateChannelDistribution(
    const Eigen::MatrixXd& channelPTM,
    double targetInfidelity,
    double approximationFraction,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs,
    const std::unordered_map<std::string, double>& standardDistribution,
    double maximumProxyNegativity,
    bool minimizeSupport);

////////////////////////////////////////////////////////////
/// @brief Fits conditional sampling probabilities on a fixed signed basis.
///
/// Target fits prefer reference signs and a positive shared-support margin before
/// minimizing the envelope; reference fits maximize common acceptance against
/// the supplied target distributions. Target refinements bound the margin and envelope
/// by the ratios the solved coefficients attain. An unsolved refinement relaxes the margin
/// or keeps the previous stage, so a feasible sign choice is never discarded.
/// Signs are proposed by certified decompositions and zeros remain permitted.
/// With A = sum(abs(c_i)), q_i = abs(c_i)/A and t = initialGamma/A,
/// sum(sign_i*q_i*(B_i-I)) = t*(C-I)/initialGamma. The signed sum
/// determines gamma and bounds negativity, allowing gamma to vary inside its PTM band.
/// Each supplied distribution's non-identity magnitude total, which normalizes the sampling
/// envelope, is summed in label order, so the fit does not depend on map iteration order.
///
/// @param channelPTM Target channel PTM.
/// @param minimumDistribution Minimum-negativity decomposition; its identity weight sets gamma = 1 - c_I.
/// @param distributions Distributions whose signs are proposed: references for a target fit, targets for a
///        reference fit.
/// @param basis Signed stabilizer basis PTMs keyed by label, including "I".
/// @param maximumNegativity Proxy-negativity ceiling; at most 1e-10 requires a nonnegative signed sum.
/// @param fitReference True to fit a reference that maximizes common acceptance; false to fit a target that
///        minimizes the envelope.
/// @return Fitted coefficients, or no value when gamma is not positive or no sign choice is feasible.
////////////////////////////////////////////////////////////
std::optional<std::unordered_map<std::string, double>> FitSamplingEnvelope(
    const Eigen::MatrixXd& channelPTM,
    const std::unordered_map<std::string, double>& minimumDistribution,
    const std::vector<std::unordered_map<std::string, double>>& distributions,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basis,
    double maximumNegativity,
    bool fitReference);

#endif  // CHANNEL_CALCULATIONS_HPP
