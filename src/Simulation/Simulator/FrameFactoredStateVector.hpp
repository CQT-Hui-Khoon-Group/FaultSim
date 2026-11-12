////////////////////////////////////////////////////////////
/// @file FrameFactoredStateVector.hpp
/// @brief Exact trajectory simulator with a Clifford frame and active amplitudes.
///
/// Provides online Clifford evolution, measurements, observables, and localized
/// Kraus trajectories through the common simulator interface.
///
/// @par Approach and references
/// Based on the frame-factorization approach described by Bradley A. Chase and
/// Farrokh Labib in "Clifft: Fast Exact Simulation of Near-Clifford Quantum Circuits"
/// (2026), and the accompanying Clifft implementation. This backend adapts the
/// approach to FaultSim's online evolution, intermediate state inspection, and
/// localized Kraus-noise interface independently of Clifft's compiled sampler.
///
/// - Paper: https://arxiv.org/abs/2604.27058
/// - Reference implementation: https://github.com/unitaryfoundation/clifft
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef FRAME_FACTORED_STATE_VECTOR_HPP
#define FRAME_FACTORED_STATE_VECTOR_HPP

#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Simulator/SimulatorBase.hpp>

#include <array>
#include <complex>
#include <random>
#include <stim/stabilizers/tableau.h>

////////////////////////////////////////////////////////////
/// @brief Exact powers of i for Hermitian Pauli monomial phases.
////////////////////////////////////////////////////////////
inline constexpr std::array<std::complex<double>, 4> PAULI_PHASES = {{{1, 0}, {0, 1}, {-1, 0}, {0, -1}}};

////////////////////////////////////////////////////////////
/// @class StableSum
/// @brief Bounds long reductions with short blocks and compensated block totals.
///
/// Avoids width-dependent accumulation drift without allocating a reduction
/// buffer or imposing compensated arithmetic on every amplitude operation.
////////////////////////////////////////////////////////////
class StableSum {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Adds one signed contribution to the current block.
    ///
    /// @param value Contribution to the reduction.
    ////////////////////////////////////////////////////////////
    void Add(double value);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the compensated total, including the unfinished block.
    ///
    /// @return Sum of all contributions without changing the accumulator.
    ////////////////////////////////////////////////////////////
    double Value() const;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Accumulated complete blocks.
    ////////////////////////////////////////////////////////////
    double sum = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Roundoff recovered while merging complete blocks.
    ////////////////////////////////////////////////////////////
    double correction = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Short ordinary sum awaiting a compensated merge.
    ////////////////////////////////////////////////////////////
    double block = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Contributions in the unfinished block.
    ////////////////////////////////////////////////////////////
    unsigned count = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Merges the current block using Neumaier compensation.
    ////////////////////////////////////////////////////////////
    void Flush();
};

////////////////////////////////////////////////////////////
/// @class FrameFactoredStateVector
/// @brief Mutable pure-state backend storing only active virtual amplitudes.
///
/// Represents @f$F(|\phi\rangle\otimes|0\rangle)@f$, where @f$F@f$ is a signed
/// Clifford frame and @f$|\phi\rangle@f$ contains the active amplitudes. Pauli
/// frame signs store corrections without a second coordinate map.
/// Physical Clifford gates update the frame; general channels act coherently
/// on promoted virtual coordinates. Inherited composite gates and resets use
/// these same primitives; direct noise follows the existing localization schedule.
/// Kraus sampling preserves the channel up to floating-point error.
/// Storage is exponential in active width, which can reach physical width.
////////////////////////////////////////////////////////////
class FrameFactoredStateVector : public SimulatorBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a dormant zero register.
    ///
    /// @param numQubits Physical register size.
    /// @param rng Engine for measurement and Kraus outcomes.
    ////////////////////////////////////////////////////////////
    FrameFactoredStateVector(std::uint64_t numQubits = 1, std::mt19937 rng = std::mt19937(std::random_device{}()));

    ////////////////////////////////////////////////////////////
    /// @brief Copies physical state and random number generator (RNG) without copying disposable workspaces.
    ///
    /// Call @c ReseedMeasurementRNG when the copy represents an independent trial.
    ///
    /// @param other Source state and bookkeeping.
    ////////////////////////////////////////////////////////////
    FrameFactoredStateVector(const FrameFactoredStateVector& other);

    ////////////////////////////////////////////////////////////
    /// @brief Assigns an independent state and RNG, retaining reusable workspace capacity.
    ///
    /// @param other Source state and bookkeeping.
    /// @return This backend after assignment.
    ////////////////////////////////////////////////////////////
    FrameFactoredStateVector& operator=(const FrameFactoredStateVector& other);

    ////////////////////////////////////////////////////////////
    /// @brief Copies the state, RNG, and bookkeeping without mutable aliasing.
    ///
    /// @return Independent backend copy.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<SimulatorBase> Clone() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Reseeds both measurement and channel sampling.
    ///
    /// Both kinds of stochastic decisions share one stream in execution order.
    /// Single-operator channels consume no draws.
    ///
    /// @param seed Explicit seed, or fresh entropy when absent.
    ////////////////////////////////////////////////////////////
    void ReseedMeasurementRNG(std::optional<std::uint64_t> seed = std::nullopt) override;

    ////////////////////////////////////////////////////////////
    /// @brief Returns physical register size.
    ///
    /// @return Number of physical qubits, including dormant coordinates.
    ////////////////////////////////////////////////////////////
    std::uint64_t GetNumQubits() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Returns current amplitude-vector width for resource diagnostics.
    ///
    /// @return Number of active virtual coordinates; physical register size is tracked separately.
    ////////////////////////////////////////////////////////////
    std::size_t GetNumActiveQubits() const;

    // Expose inherited overloads; their contracts are documented in SimulatorBase.
    using SimulatorBase::AddQubits;
    using SimulatorBase::Evolve;

    ////////////////////////////////////////////////////////////
    /// @brief Executes prepared cycles with localized direct channels.
    ///
    /// @param circuit Compatible prepared instructions.
    /// @param faults Ignored; this backend uses direct channel trajectories.
    /// @param noise Channels and pre/post-cycle localization schedule; each cycle
    ///        advances both execution and noise-schedule indices once.
    ////////////////////////////////////////////////////////////
    void Evolve(const PreparedCircuit& circuit, const SampledFaultConfiguration& faults, const Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Executes a readable layout with direct noise.
    ///
    /// Prepares the layout before execution, so every coordinate it names must already be registered; the other
    /// backends' noisy readable-layout overloads instead register new layout coordinates as they execute. Coordinates
    /// that only direct channels target are registered when those channels apply.
    ///
    /// @param circuit Readable circuit layout.
    /// @param faults Ignored by direct channel evolution.
    /// @param noise Localized direct channels.
    /// @throws std::invalid_argument If the layout names an unregistered or out-of-range coordinate.
    ////////////////////////////////////////////////////////////
    void Evolve(const CircuitLayout& circuit, const SampledFaultConfiguration& faults, const Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Executes interleaved layouts with direct noise.
    ///
    /// Prepares the layouts before execution, so every coordinate they name must already be registered; the other
    /// backends' noisy readable-layout overloads instead register new layout coordinates as they execute. Coordinates
    /// that only direct channels target are registered when those channels apply.
    ///
    /// @param circuits Layouts sharing an instruction-cycle clock.
    /// @param faults Ignored by direct channel evolution.
    /// @param noise Localized direct channels.
    /// @throws std::invalid_argument If a layout names an unregistered or out-of-range coordinate.
    ////////////////////////////////////////////////////////////
    void Evolve(const std::vector<CircuitLayout>& circuits, const SampledFaultConfiguration& faults, const Noise& noise)
        override;

    ////////////////////////////////////////////////////////////
    /// @brief Updates the frame by ordered Hadamard gates.
    ///
    /// @param qubits Physical target identifiers (IDs).
    ////////////////////////////////////////////////////////////
    void H(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Updates the frame by ordered phase gates.
    ///
    /// @param qubits Physical target IDs.
    ////////////////////////////////////////////////////////////
    void S(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Updates the frame by ordered controlled-X gates.
    ///
    /// @param controlTargets Flattened, distinct control/target pairs.
    /// @throws std::invalid_argument If @p controlTargets has odd length or a pair repeats a target.
    ////////////////////////////////////////////////////////////
    void CNOT(const std::vector<std::uint64_t>& controlTargets) override;

    ////////////////////////////////////////////////////////////
    /// @brief Applies ordered physical X corrections to the frame signs.
    ///
    /// @param qubits Physical target IDs.
    ////////////////////////////////////////////////////////////
    void X(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Applies ordered physical Y corrections to the frame signs.
    ///
    /// @param qubits Physical target IDs.
    ////////////////////////////////////////////////////////////
    void Y(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Applies ordered physical Z corrections to the frame signs.
    ///
    /// @param qubits Physical target IDs.
    ////////////////////////////////////////////////////////////
    void Z(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Measures physical Z and contracts the projected active axis.
    ///
    /// @param qubits Ordered physical target IDs.
    /// @return Signed outcomes in target order: +/-1 for deterministic measurements,
    ///         +/-2 when both branches exceed MEASUREMENT_BRANCH_TOLERANCE. Ordinary
    ///         outcomes use Born probabilities; active controls may select a branch.
    ////////////////////////////////////////////////////////////
    std::vector<std::int8_t> MZ(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Evaluates the unsigned physical Pauli without collapse or RNG use.
    ///
    /// @param pauli Coordinate-labelled Pauli; stored sign is handled upstream.
    ///        Unknown nonidentity coordinates may be registered despite const access.
    /// @return Expectation of its Pauli letters.
    /// @throws std::invalid_argument If @p pauli contains a letter other than I, X, Y or Z.
    ////////////////////////////////////////////////////////////
    double PeekPauliExpectation(const PauliOperator& pauli) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Appends dormant zero coordinates without expanding amplitudes.
    ///
    /// @param additionalQubits Number of physical qubits to append.
    /// @throws std::overflow_error If the enlarged register size would not fit in @c std::size_t.
    ////////////////////////////////////////////////////////////
    void AddQubits(std::uint64_t additionalQubits) override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Single-instruction, multiple-data (SIMD) Pauli representation with exact Hermitian sign.
    ////////////////////////////////////////////////////////////
    using Pauli = stim::PauliString<stim::MAX_BITWORD_WIDTH>;

    ////////////////////////////////////////////////////////////
    /// @brief SIMD Clifford coordinate transformation.
    ////////////////////////////////////////////////////////////
    using Tableau = stim::Tableau<stim::MAX_BITWORD_WIDTH>;

    ////////////////////////////////////////////////////////////
    /// @brief Inverse signed frame F^-1, mapping physical Paulis to virtual ones.
    ////////////////////////////////////////////////////////////
    Tableau inverseFrame;

    ////////////////////////////////////////////////////////////
    /// @brief First inactive coordinate; active axes occupy [0, activeQubits).
    ////////////////////////////////////////////////////////////
    std::size_t activeQubits = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Little-endian normalized active amplitudes.
    ////////////////////////////////////////////////////////////
    std::vector<std::complex<double>> amplitudes{1.0};

    ////////////////////////////////////////////////////////////
    /// @brief Reusable candidate branch buffer, never shared between clones.
    ////////////////////////////////////////////////////////////
    std::vector<std::complex<double>> scratch;

    ////////////////////////////////////////////////////////////
    /// @brief Measurement and channel randomness in execution order.
    ////////////////////////////////////////////////////////////
    std::mt19937 rng;

    ////////////////////////////////////////////////////////////
    /// @struct ProbabilityPlan
    /// @brief State-independent Hermitian expansion for one branch probability.
    ////////////////////////////////////////////////////////////
    struct ProbabilityPlan {
        ////////////////////////////////////////////////////////////
        /// @brief Real coefficients of @f$K^\dagger K@f$ in the local Hermitian Pauli basis.
        ////////////////////////////////////////////////////////////
        std::vector<KrausPauliTerm> terms;

        ////////////////////////////////////////////////////////////
        /// @brief Absolute product sum used to guard floating-point cancellation.
        ////////////////////////////////////////////////////////////
        double scale = 0.0;
    };

    ////////////////////////////////////////////////////////////
    /// @struct ChannelPlan
    /// @brief Owned content key and probability plans, independent of frame and state.
    ////////////////////////////////////////////////////////////
    struct ChannelPlan {
        ////////////////////////////////////////////////////////////
        /// @brief Hash of arity and exact ordered branch terms; collisions are checked.
        ////////////////////////////////////////////////////////////
        std::size_t hash = 0;

        ////////////////////////////////////////////////////////////
        /// @brief Local operator arity.
        ////////////////////////////////////////////////////////////
        std::size_t arity = 0;

        ////////////////////////////////////////////////////////////
        /// @brief Original branch terms, retained for collision-safe content comparison.
        ////////////////////////////////////////////////////////////
        std::vector<std::vector<KrausPauliTerm>> key;

        ////////////////////////////////////////////////////////////
        /// @brief Probability plans in unchanged Kraus order.
        ////////////////////////////////////////////////////////////
        std::vector<ProbabilityPlan> branches;
    };

    ////////////////////////////////////////////////////////////
    /// @brief Content-keyed plans retained for this state and omitted when copying states.
    ////////////////////////////////////////////////////////////
    std::vector<ChannelPlan> probabilityPlans;

    ////////////////////////////////////////////////////////////
    /// @brief Finds or compiles a content-keyed one- or two-qubit probability plan.
    ///
    /// @param expansion Original ordered branch decomposition.
    /// @param arity Number of physical targets.
    /// @return Cached plan, or null for more than two targets.
    ////////////////////////////////////////////////////////////
    const ChannelPlan* GetProbabilityPlan(const KrausPauliExpansion& expansion, std::size_t arity);

    ////////////////////////////////////////////////////////////
    /// @brief Maps a local Hermitian Pauli through the current inverse frame.
    ///
    /// @param term Local masks; its scalar coefficient is not included in the result.
    /// @param targets Physical targets in canonical tensor order.
    /// @return Signed virtual Pauli.
    /// @throws std::logic_error If the mapped product carries an odd power of i, so it is not Hermitian.
    ////////////////////////////////////////////////////////////
    Pauli MapPauli(const KrausPauliTerm& term, const std::vector<std::uint64_t>& targets) const;

    ////////////////////////////////////////////////////////////
    /// @brief Evaluates a cached local Hermitian probability expansion on current state.
    ///
    /// @param plan State-independent branch plan.
    /// @param targets Physical targets in canonical tensor order.
    /// @param moments Local Pauli expectations, valid only for this unchanged channel input.
    /// @param validMoments Bit mask identifying populated entries in moments.
    /// @return Unclamped probability; callers guard cancellation and sampling boundaries.
    ////////////////////////////////////////////////////////////
    double EvaluateProbability(
        const ProbabilityPlan& plan,
        const std::vector<std::uint64_t>& targets,
        std::array<double, 16>& moments,
        std::uint16_t& validMoments) const;

    ////////////////////////////////////////////////////////////
    /// @brief Rejects an unallocated physical target.
    ///
    /// @param qubit Physical target ID.
    /// @throws std::out_of_range If @p qubit is not below the physical register size.
    ////////////////////////////////////////////////////////////
    void CheckTarget(std::uint64_t qubit) const;

    ////////////////////////////////////////////////////////////
    /// @brief Applies a physical Pauli term to the frame, ignoring its scalar.
    ///
    /// @param term Local Pauli masks in canonical tensor order.
    /// @param targets Physical targets in the same order.
    ////////////////////////////////////////////////////////////
    void ApplyPhysicalPauli(const KrausPauliTerm& term, const std::vector<std::uint64_t>& targets);

    ////////////////////////////////////////////////////////////
    /// @brief Applies a virtual Clifford to frame, supplied Paulis, and active amplitudes.
    ///
    /// Changes the internal representation without changing the physical state,
    /// logical instructions, or noise sites. Dormant-only operations must preserve
    /// their zero state; promotion materializes new active axes afterward.
    ///
    /// @param gate H, S, D (inverse S), C (CNOT), W (SWAP), or X.
    /// @param first First virtual target.
    /// @param second Second virtual target for C/W; ignored otherwise.
    /// @param paulis Virtual Paulis, conjugated in place into the new coordinates.
    /// @throws std::logic_error If @p gate is not H, S, D, C, W or X.
    ////////////////////////////////////////////////////////////
    void ChangeCoordinates(char gate, std::size_t first, std::size_t second, std::vector<Pauli>& paulis);

    ////////////////////////////////////////////////////////////
    /// @brief Localizes dormant flip directions and promotes their independent axes.
    ///
    /// @param paulis Coherently applied Paulis, updated to the new coordinates.
    /// @throws std::length_error If another active axis would exceed the addressable amplitude-vector size.
    ////////////////////////////////////////////////////////////
    void Promote(std::vector<Pauli>& paulis);

    ////////////////////////////////////////////////////////////
    /// @brief Evaluates a signed virtual Pauli on the factored state.
    ///
    /// @param pauli Virtual Hermitian Pauli.
    /// @return Real expectation, including its sign.
    ////////////////////////////////////////////////////////////
    double Expectation(const Pauli& pauli) const;

    ////////////////////////////////////////////////////////////
    /// @brief Projects, normalizes by surviving mass, and demotes the eigenstate axis.
    ///
    /// @param pauli Signed virtual observable.
    /// @param outcome Required eigenvalue, +1 or -1.
    /// @throws std::runtime_error If the surviving branch has zero or non-finite mass.
    ////////////////////////////////////////////////////////////
    void ProjectPauli(Pauli pauli, std::int8_t outcome);

    ////////////////////////////////////////////////////////////
    /// @brief Contracts a Kraus branch's certified output stabilizer without recording a measurement.
    ///
    /// @param branch Metadata for the selected branch; the current state is normalized.
    /// @param targets Physical targets in canonical tensor order.
    ////////////////////////////////////////////////////////////
    void ContractChannelOutput(const KrausPauliOperator& branch, const std::vector<std::uint64_t>& targets);

    ////////////////////////////////////////////////////////////
    /// @brief Evaluates the active part of a coherent Pauli sum using bounded tiles when possible.
    ///
    /// Writes require promoted flip support. Read-only callers group orthogonal
    /// dormant sectors and include their phases in the supplied coefficients.
    ///
    /// @param paulis Mapped virtual terms; only active masks enter the tile.
    /// @param coefficients Coherent amplitudes parallel to paulis.
    /// @param begin First term of this Kraus branch.
    /// @param end Exclusive final term of this branch.
    /// @param write Replaces amplitudes with the unnormalized output when true.
    /// @return Squared norm of the candidate branch.
    ////////////////////////////////////////////////////////////
    double ApplySum(
        const std::vector<Pauli>& paulis,
        const std::vector<std::complex<double>>& coefficients,
        std::size_t begin,
        std::size_t end,
        bool write = false);

    ////////////////////////////////////////////////////////////
    /// @brief Applies @f$aI+bP@f$ in place and returns its squared norm.
    ///
    /// @param pauli Signed virtual Pauli with promoted flip support.
    /// @param identityCoefficient Coefficient of the identity term.
    /// @param pauliCoefficient Coefficient of the Pauli term.
    /// @return Squared norm before normalization.
    ////////////////////////////////////////////////////////////
    double ApplyPauliPair(
        const Pauli& pauli,
        std::complex<double> identityCoefficient,
        std::complex<double> pauliCoefficient);

    ////////////////////////////////////////////////////////////
    /// @brief Computes a branch norm without promoting unselected dormant coordinates.
    ///
    /// @param paulis Virtual Pauli terms, possibly flipping dormant coordinates.
    /// @param coefficients Coherent amplitudes parallel to paulis.
    /// @param begin First term of the branch.
    /// @param end Exclusive final term of the branch.
    /// @param positiveOnly Bypasses cancellation-prone expectation shortcuts when true.
    /// @return Squared norm, summed over orthogonal dormant-bit sectors.
    ////////////////////////////////////////////////////////////
    double ChannelProbability(
        const std::vector<Pauli>& paulis,
        const std::vector<std::complex<double>>& coefficients,
        std::size_t begin,
        std::size_t end,
        bool positiveOnly = false);

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Applies one validated, cached Kraus expansion on physical targets.
    ///
    /// Samples a complete Kraus branch with coherent Pauli terms. Updates the frame and
    /// normalized active state, preserving coherent interference within the branch.
    ///
    /// @param expansion Original ordered channel decomposition.
    /// @param targets Physical IDs in leftmost-tensor-factor-first order.
    /// @throws std::runtime_error If a branch probability is non-finite or negative, the probabilities exceed one or
    ///         fall short of it by more than SIMULATOR_KRAUS_PROBABILITY_TOLERANCE, or the selected branch has zero
    ///         norm.
    ////////////////////////////////////////////////////////////
    void ApplyChannel(const KrausPauliExpansion& expansion, const std::vector<std::uint64_t>& targets);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Applies the indexed entries of the localized noise schedule.
    ///
    /// @param noise Channel and localization configuration.
    /// @param strength Configured physical noise parameter.
    /// @param indices Ordered pre/post-cycle schedule entries.
    ////////////////////////////////////////////////////////////
    void ApplyLocalizedChannels(const Noise& noise, double strength, const std::vector<std::size_t>& indices);
};

#endif  // FRAME_FACTORED_STATE_VECTOR_HPP
