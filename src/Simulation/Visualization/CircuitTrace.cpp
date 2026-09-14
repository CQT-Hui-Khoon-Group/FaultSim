////////////////////////////////////////////////////////////
/// @file CircuitTrace.cpp
/// @brief Execution-record identity and deferred circuit, topology, and decoder rendering.
////////////////////////////////////////////////////////////

#include "CircuitTrace.hpp"

#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Utility/CircuitLayout.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "CircuitVisualization.hpp"
#include "VisualizationHelpers.hpp"

////////////////////////////////////////////////////////////
/// @brief Retains six significant digits for trajectory deduplication and plot coordinates.
////////////////////////////////////////////////////////////
static std::string VisibleNumber(
    double value) {
  std::ostringstream text;
  text << std::setprecision(6) << value;
  return text.str();
}

////////////////////////////////////////////////////////////
/// @brief Formats a physical coordinate without using encoding-specific assumptions.
////////////////////////////////////////////////////////////
static std::string CoordinateText(
    const QubitCoordinates& qubit) {
  std::ostringstream text;
  for (std::size_t i = 0; i < qubit.size(); ++i) {
    if (i) {
      text << ',';
    }
    text << qubit[i];
  }
  return text.str();
}

////////////////////////////////////////////////////////////
/// @brief Quotes one path for a shell command, including embedded single quotes.
////////////////////////////////////////////////////////////
static std::string ShellPath(
    const std::filesystem::path& path) {
  std::string result = "'";
  for (const char c : path.string()) {
    result += c == '\'' ? "'\\''" : std::string(1, c);
  }
  return result + "'";
}

////////////////////////////////////////////////////////////
/// @brief Quotes a GNUplot string without allowing generated labels to become commands.
////////////////////////////////////////////////////////////
static std::string PlotText(
    const std::string& text) {
  std::string result = "\"";
  for (const char c : text) {
    if (c == '\n') {
      result += "\\n";
      continue;
    }
    if (c == '\\' || c == '"') {
      result += '\\';
    }
    result += c == '\r' ? ' ' : c;
  }
  return result + "\"";
}

std::string CircuitTrajectoryKey(
    const CircuitExecutionTrace& trace) {
  std::ostringstream key;
  key << trace.circuitConfig << '\n'
      << trace.accepted << '|' << trace.execution.firstCycle << '|' << trace.execution.endCycle << '\n';
  for (const auto& op : trace.execution.operations) {
    key << op.cycle << '|' << op.label << '|' << op.ideal << '|' << op.faultSlot;
    for (const auto& qubit : op.qubits) {
      key << '|' << CoordinateText(qubit);
    }
    key << '\n';
  }
  for (const auto& measurement : trace.execution.measurements) {
    key << measurement.cycle << '|' << CoordinateText(measurement.qubit) << '|' << measurement.basis << '|'
        << int(measurement.eigenvalue) << '|' << VisibleNumber(measurement.probability) << '|'
        << measurement.conditioned << '|' << measurement.reset << '\n';
  }
  for (const auto& control : trace.controls) {
    key << control.measurement << '|' << control.cycle << '|' << control.correction.first;
    for (const auto& [qubit, letter] : std::map<QubitCoordinates, char>(control.correction.second.begin(), control.correction.second.end())) {
      key << '|' << CoordinateText(qubit) << letter;
    }
    key << '\n';
  }
  for (const auto& [decoder, expectation] : trace.expectations) {
    key << decoder << '|' << VisibleNumber(expectation) << '\n';
  }
  for (const auto& [decoder, diagnostic] : trace.decoders) {
    key << decoder << '\n';
    for (const auto cycle : diagnostic.executionCycles) {
      key << (cycle ? std::to_string(*cycle) : "unknown") << ',';
    }
    for (const auto& [qubit, letters] : diagnostic.predictedFlips) {
      key << CoordinateText(qubit) << ':';
      for (const auto letter : letters) {
        key << letter;
      }
      key << '\n';
    }
    key << "|singleFaultLift=" << diagnostic.singleFaultLift << '|';
    auto flips = diagnostic.flips;
    std::sort(flips.begin(), flips.end());
    for (const auto flip : flips) {
      key << flip << ',';
    }
    std::vector<std::pair<std::size_t, std::size_t>> selected;
    for (const auto& edge : diagnostic.edges) {
      if (edge.selected) {
        selected.emplace_back(edge.first, edge.second.value_or(SIZE_MAX));
      }
    }
    std::sort(selected.begin(), selected.end());
    for (const auto& [a, b] : selected) {
      key << a << ':' << b << ',';
    }
  }
  for (const auto& note : trace.notes) {
    key << note << '\n';
  }
  return key.str();
}

////////////////////////////////////////////////////////////
/// @brief Formats explicit measurement results with signed eigenvalues and two significant probability digits.
/// Decimal notation always retains a fractional digit, including for deterministic outcomes.
////////////////////////////////////////////////////////////
static std::string MeasurementText(
    const SimulatorBase::ExecutionMeasurement& measurement) {
  const double probability = measurement.probability;
  const int decimals = probability > 0 ? std::max(1, 1 - int(std::floor(std::log10(probability)))) : 1;
  std::ostringstream out;
  out << std::fixed << std::setprecision(decimals) << probability;
  auto text = out.str();
  while (text.size() > 2 && text.back() == '0' && text[text.size() - 2] != '.') {
    text.pop_back();
  }
  return std::string(measurement.eigenvalue < 0 ? "-1" : "+1") + " : " + text;
}

////////////////////////////////////////////////////////////
/// @struct CircuitGlyph
/// @brief One gate, two-qubit pair, or atomic multi-qubit block placed in a display column.
////////////////////////////////////////////////////////////
struct CircuitGlyph {
    ////////////////////////////////////////////////////////////
    /// @brief Index of the original recorded instruction.
    ////////////////////////////////////////////////////////////
    std::size_t operation;
    ////////////////////////////////////////////////////////////
    /// @brief First target in that instruction.
    ////////////////////////////////////////////////////////////
    std::size_t target;
    ////////////////////////////////////////////////////////////
    /// @brief Number of targets represented by this glyph.
    ////////////////////////////////////////////////////////////
    std::size_t count;
    ////////////////////////////////////////////////////////////
    /// @brief Inclusive top row occupied by the gate or its connecting line.
    ////////////////////////////////////////////////////////////
    std::size_t top;
    ////////////////////////////////////////////////////////////
    /// @brief Inclusive bottom row occupied by the gate or its connecting line.
    ////////////////////////////////////////////////////////////
    std::size_t bottom;
    ////////////////////////////////////////////////////////////
    /// @brief Explicit measurement shown at this gate, excluding reset internals.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> measurement;
    ////////////////////////////////////////////////////////////
    /// @brief Recorded classical control responsible for this particular correction occurrence.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> control;
};

////////////////////////////////////////////////////////////
/// @brief Returns the target count of a supported atomic GHZ reset, or zero for other labels.
/// RGHZ2 through RGHZ9 use consecutive target groups, matching their execution templates.
/// @param label Recorded operation label.
/// @return GHZ reset arity, or zero when the operation is not a supported GHZ reset.
////////////////////////////////////////////////////////////
static std::size_t GHZResetArity(const std::string& label) {
  return label.size() == 5 && label.starts_with("RGHZ") && label[4] >= '2' && label[4] <= '9'
      ? static_cast<std::size_t>(label[4] - '0') : 0;
}

////////////////////////////////////////////////////////////
/// @brief Expands a fault's execution template into primitive display layers on relative target indices.
/// Uses the simulator's stabilizer-channel templates and Clifford execution-order expansions.
/// Untouched targets receive an explicit identity inside the inset; unknown templates remain unexpanded.
/// Single-gate faults retain an inset, matching the enclosure used for multi-gate faults.
////////////////////////////////////////////////////////////
static CircuitLayout FaultInsetLayout(
    const SimulatorBase::ExecutionOperation& operation) {
  const auto arity = operation.qubits.size();
  if (!operation.faultSlot || arity == 0 || arity > 2) {
    return {};
  }
  CircuitLayout layout;
  const auto& templates = GetStabilizerChannelCircuitLayouts(arity);
  if (templates.contains(operation.label)) {
    layout = templates.at(operation.label);
  } else if (arity == 2 && TWO_QUBIT_OPERATIONS.contains(operation.label)) {
    layout = {{{operation.label, {{0}, {1}}}}};
  } else {
    return {};
  }
  CircuitLayout expanded;
  std::set<QubitCoordinates> touched;
  for (const auto& cycle : layout) {
    CircuitLayout layers;
    for (const auto& [label, targets] : cycle) {
      const bool expandable = (label != "I" && label != "SWAP" && (CLIFFORD_PRIMITIVE_EXECUTION_EXPANSIONS_ALL_QUBITS.contains(label) || TWO_QUBIT_OPERATIONS.contains(label)));
      const auto primitives = expandable ? ExpandCliffordOperationToPrimitiveExecutionLayout(label, targets) : CircuitLayout{{{label, targets}}};
      layers.resize(std::max(layers.size(), primitives.size()));
      for (std::size_t i = 0; i < primitives.size(); ++i) {
        for (const auto& [primitive, primitiveTargets] : primitives[i]) {
          auto& destination = layers[i][primitive];
          destination.insert(destination.end(), primitiveTargets.begin(), primitiveTargets.end());
        }
      }
      touched.insert(targets.begin(), targets.end());
    }
    expanded.insert(expanded.end(), layers.begin(), layers.end());
  }
  if (expanded.empty()) {
    expanded.emplace_back();
  }
  for (std::size_t q = 0; q < arity; ++q) {
    const QubitCoordinates target{static_cast<std::uint16_t>(q)};
    if (!touched.contains(target)) {
      expanded.front()["I"].push_back(target);
    }
  }
  return expanded;
}

////////////////////////////////////////////////////////////
/// @brief Draws an execution-order fault subcircuit inside a pale-red, zigzag-outlined box without adding clock cycles.
/// Relative template targets map to the original physical target order, including identities and entangling gates.
/// The enclosure keeps approximately equal clearance around the outermost gate boxes.
////////////////////////////////////////////////////////////
static void WriteFaultInset(
    std::ostream& out, const CircuitLayout& layout, const SimulatorBase::ExecutionOperation& operation, const std::map<QubitCoordinates, std::size_t>& rows, const CircuitGlyph& glyph, double x) {
  const double halfWidth = 0.36 * (layout.size() - 1) + 0.35;
  out << "% Fault inset: " << operation.label << '\n'
      << "\\draw[draw=red!80!black,fill=red!8!fsBackground,decorate,decoration={zigzag,segment length=3pt,amplitude=0.6pt}] (" << x - halfWidth << ',' << glyph.top - 0.35 << ") rectangle (" << x + halfWidth << ',' << glyph.bottom + 0.35 << ");\n";
  for (std::size_t row = glyph.top; row <= glyph.bottom; ++row) {
    out << "\\draw[fsWire] (" << x - halfWidth << ',' << row << ") -- (" << x + halfWidth << ',' << row << ");\n";
  }
  for (std::size_t c = 0; c < layout.size(); ++c) {
    const double innerX = x + 0.72 * (double(c) - (layout.size() - 1) / 2.0);
    for (const auto& [label, targets] : layout[c]) {
      const bool paired = TWO_QUBIT_OPERATIONS.contains(label);
      for (std::size_t q = 0; q < targets.size(); ++q) {
        const auto row = rows.at(operation.qubits.at(targets[q].at(0)));
        if (paired && q % 2 == 0) {
          const auto other = rows.at(operation.qubits.at(targets.at(q + 1).at(0)));
          out << "\\draw (" << innerX << ',' << row << ") -- (" << innerX << ',' << other << ");\n";
        }
        if (label == "CNOT" || label == "CX") {
          out << (q % 2 == 0 ? "\\node[circle,fill=fsForeground,inner sep=1.6pt]" : "\\node[circle,draw,fill=fsBackground,inner sep=1pt]")
              << " at (" << innerX << ',' << row << ") {" << (q % 2 == 0 ? "" : "$+$") << "};\n";
        } else if (label == "SWAP") {
          out << "\\node at (" << innerX << ',' << row << ") {$\\times$};\n";
        } else {
          out << "\\node[draw,fill=fsBackground,inner sep=1.5pt] at (" << innerX << ',' << row << ") {" << EscapeLatex(label) << "};\n";
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Writes packed clock cycles separated by dashed boundaries.
///
/// Fits gate text and separates overlapping spans without changing execution order.
/// Page breaks use occupied width; pages share the widest page's width.
/// Explicit measurements end wires, while resets and swaps restore or transfer them.
////////////////////////////////////////////////////////////
static void WriteCircuitTex(
    const CircuitDiagramDescription& description, const CircuitExecutionTrace& trace, const std::filesystem::path& path, const std::string& caption, bool darkMode) {
  std::vector<SimulatorBase::ExecutionOperation> operations;
  for (std::size_t cycle = 0; cycle < description.preparation.size(); ++cycle) {
    std::vector<std::string> labels;
    for (const auto& [label, targets] : description.preparation[cycle]) {
      (void)targets;
      labels.push_back(label);
    }
    std::sort(labels.begin(), labels.end());
    for (const auto& label : labels) {
      operations.push_back({cycle, label, description.preparation[cycle].at(label), true, 0});
    }
  }
  const auto preparationCount = operations.size();
  operations.insert(operations.end(), trace.execution.operations.begin(), trace.execution.operations.end());
  std::set<QubitCoordinates, QubitWireOrderLess> wires(description.wires.begin(), description.wires.end());
  for (const auto& op : operations) {
    wires.insert(op.qubits.begin(), op.qubits.end());
  }
  std::map<QubitCoordinates, std::size_t> rows;
  for (const auto& qubit : wires) {
    rows[qubit] = rows.size();
  }
  std::vector<std::vector<CircuitGlyph>> columns;
  std::map<std::size_t, CircuitLayout> faultInsets;
  std::set<std::size_t> matchedMeasurements;
  std::set<std::pair<std::size_t, QubitCoordinates>> matchedControls;
  std::set<std::size_t> boundaries;
  std::vector<std::size_t> nextColumn(rows.size(), 0);
  std::size_t groupStart = 0;
  for (std::size_t i = 0; i < operations.size(); ++i) {
    const auto& op = operations[i];
    auto inset = FaultInsetLayout(op);
    if (!inset.empty()) {
      faultInsets.emplace(i, std::move(inset));
    }
    if (i == 0 || i == preparationCount || op.cycle != operations[i - 1].cycle) {
      groupStart = columns.size();
      boundaries.insert(groupStart);
      std::fill(nextColumn.begin(), nextColumn.end(), groupStart);
    }
    const auto ghzArity = GHZResetArity(op.label);
    if (ghzArity && op.qubits.size() % ghzArity != 0) {
      throw std::invalid_argument("Circuit trace GHZ reset target count must be a multiple of its arity.");
    }
    const std::size_t count = (faultInsets.contains(i) || op.faultSlot) ? op.qubits.size() : ghzArity ? ghzArity : TWO_QUBIT_OPERATIONS.contains(op.label) && op.qubits.size() % 2 == 0 ? 2
                                                                                                                                                : 1;
    for (std::size_t q = 0; q < op.qubits.size(); q += count) {
      const auto a = rows.at(op.qubits[q]);
      const auto b = rows.at(op.qubits[q + count - 1]);
      CircuitGlyph glyph{i, q, count, std::min(a, b), std::max(a, b), {}, {}};
      for (std::size_t target = q; target < q + count; ++target) {
        glyph.top = std::min(glyph.top, rows.at(op.qubits[target]));
        glyph.bottom = std::max(glyph.bottom, rows.at(op.qubits[target]));
      }
      if (i >= preparationCount && !op.faultSlot && count == 1) {
        for (std::size_t m = 0; m < trace.execution.measurements.size(); ++m) {
          const auto& measurement = trace.execution.measurements[m];
          if (!measurement.reset && !matchedMeasurements.contains(m) && op.label.starts_with('M') && measurement.cycle == op.cycle && measurement.qubit == op.qubits[q] &&
              (op.label.size() == 1 || op.label[1] == measurement.basis)) {
            glyph.measurement = m;
            matchedMeasurements.insert(m);
            break;
          }
        }
        for (std::size_t k = 0; op.ideal && k < trace.controls.size(); ++k) {
          const auto& control = trace.controls[k];
          if (!matchedControls.contains({k, op.qubits[q]}) && !trace.execution.measurements.at(control.measurement).reset && control.cycle == op.cycle &&
              control.correction.second.contains(op.qubits[q]) && op.label == std::string(1, control.correction.second.at(op.qubits[q]))) {
            glyph.control = k;
            matchedControls.insert({k, op.qubits[q]});
            break;
          }
        }
      }
      auto column = std::max({groupStart, nextColumn[a], nextColumn[b]});
      for (std::size_t row = glyph.top; row <= glyph.bottom; ++row) {
        column = std::max(column, nextColumn[row]);
      }
      while (column < columns.size() && std::any_of(columns[column].begin(), columns[column].end(), [&](const auto& existing) { return glyph.control || existing.control || std::max(glyph.top, existing.top) <= std::min(glyph.bottom, existing.bottom); })) {
        ++column;
      }
      if (column == columns.size()) {
        columns.emplace_back();
      }
      columns[column].push_back(glyph);
      for (std::size_t row = glyph.top; row <= glyph.bottom; ++row) {
        nextColumn[row] = column + 1;
      }
    }
  }
  boundaries.insert(columns.size());
  std::vector<bool> active(rows.size(), true), initialized(rows.size(), false);
  for (const auto& op : operations) {
    for (const auto& qubit : op.qubits) {
      const auto row = rows.at(qubit);
      if (!initialized[row] && !op.faultSlot) {
        active[row] = !(op.label == "RX" || op.label == "RY" || op.label == "RZ");
        initialized[row] = true;
      }
    }
  }
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot write circuit diagram: " + path.string());
  }
  auto provenance = caption;
  std::replace(provenance.begin(), provenance.end(), '\n', ' ');
  out << "% " << EscapeLatex(provenance) << "\n"
      << "\\documentclass[multi=circuitpage,border=4mm]{standalone}\n\\usepackage{tikz}\n\\usetikzlibrary{arrows.meta,decorations.pathmorphing}\n"
      << "\\newenvironment{circuitpage}{}{}\n\\newdimen\\circuitwidth\n\\circuitwidth=0pt\n\\InputIfFileExists{circuit-width.tex}{}{}\n\\newdimen\\measuredwidth\n\\measuredwidth=0pt\n\\newbox\\circuitbox\n\\newwrite\\widthfile\n";
  WriteLatexTheme(out, darkMode);
  out << "\\begin{document}\n";
  constexpr double pageContentWidth = 24.0;
  std::set<std::size_t> previousMeasurements;
  for (std::size_t first = 0; first < std::max(std::size_t{1}, columns.size());) {
    auto end = first;
    std::vector<double> positions, edges{0.5};
    double lastHalfWidth = 0.0;
    for (std::size_t c = first; c < columns.size(); ++c) {
      const bool swapOnly = std::all_of(columns[c].begin(), columns[c].end(), [&](const auto& glyph) {
        return glyph.count == 2 && operations[glyph.operation].label == "SWAP" && !operations[glyph.operation].faultSlot;
      });
      double halfWidth = 0.5, innerHalfWidth = swapOnly ? 0.18 : 0.35;
      for (const auto& glyph : columns[c]) {
        if (!faultInsets.contains(glyph.operation) &&
            (GHZResetArity(operations[glyph.operation].label) ||
             operations[glyph.operation].label.size() > 4)) {
          // Conservative scriptsize character half-width in 1.1cm plot units,
          // plus node padding and visible clearance on each side of the block.
          const double blockHalfWidth = 0.11 * operations[glyph.operation].label.size() + 0.20;
          halfWidth = std::max(halfWidth, blockHalfWidth);
          innerHalfWidth = std::max(innerHalfWidth, blockHalfWidth);
        }
        if (glyph.control) {
          halfWidth = std::max(halfWidth, 0.8);
          const auto& control = trace.controls.at(*glyph.control);
          const auto sourceRow = rows.at(trace.execution.measurements.at(control.measurement).qubit);
          innerHalfWidth = std::max(innerHalfWidth, sourceRow < glyph.top ? 0.5 : 0.8);
        }
        if (glyph.measurement) {
          // Conservative scriptsize numeric-character width plus padding on both sides of the label.
          const double labelHalfWidth = 0.065 * MeasurementText(trace.execution.measurements.at(*glyph.measurement)).size() + 0.12;
          halfWidth = std::max(halfWidth, labelHalfWidth);
          innerHalfWidth = std::max(innerHalfWidth, labelHalfWidth);
        }
        if (faultInsets.contains(glyph.operation)) {
          const double insetHalfWidth = 0.36 * (faultInsets.at(glyph.operation).size() - 1) + 0.55;
          halfWidth = std::max(halfWidth, insetHalfWidth);
          innerHalfWidth = std::max(innerHalfWidth, insetHalfWidth);
        }
      }
      const double x = edges.back() + (c == first || boundaries.contains(c) ? halfWidth : innerHalfWidth);
      if (c > first && x + halfWidth > edges.front() + pageContentWidth) {
        break;
      }
      positions.push_back(x);
      edges.push_back(x + (boundaries.contains(c + 1) ? halfWidth : innerHalfWidth));
      lastHalfWidth = halfWidth;
      end = c + 1;
    }
    if (!positions.empty()) {
      edges.back() = positions.back() + lastHalfWidth;
    }
    const std::string box = "\\circuitbox";
    out << "\\setbox" << box << "=\\hbox{\n"
        << "\\begin{tikzpicture}[x=1.1cm,y=-0.95cm,every node/.style={font=\\scriptsize,text=fsForeground},draw=fsForeground]\n";
    for (const auto& [qubit, row] : rows) {
      out << "\\node[anchor=east] at (0," << row << ") {(" << EscapeLatex(CoordinateText(qubit)) << ")};\n";
      if (active[row]) {
        out << "\\draw[fsWire] (0," << row << ") -- (0.5," << row << ");\n";
      }
    }
    for (const auto boundary : boundaries) {
      if (boundary >= first && boundary <= end) {
        out << "\\draw[densely dashed,fsGrid] (" << edges.at(boundary - first) << ",-0.5) -- ("
            << edges.at(boundary - first) << ',' << rows.size() - 0.4 << ");\n";
      }
    }
    std::set<std::size_t> visibleMeasurements;
    for (std::size_t c = first; c < end; ++c) {
      const auto x = positions.at(c - first);
      std::vector<bool> reset(rows.size(), false), measured(rows.size(), false);
      for (const auto& glyph : columns[c]) {
        const auto& op = operations[glyph.operation];
        for (std::size_t q = glyph.target; q < glyph.target + glyph.count; ++q) {
          const auto row = rows.at(op.qubits[q]);
          reset[row] = !op.faultSlot && (op.label == "RX" || op.label == "RY" || op.label == "RZ");
          measured[row] = !op.faultSlot && op.label.starts_with('M');
        }
      }
      auto after = active;
      for (std::size_t row = 0; row < rows.size(); ++row) {
        after[row] = reset[row] || (active[row] && !measured[row]);
      }
      for (const auto& glyph : columns[c]) {
        if (glyph.count == 2 && operations[glyph.operation].label == "SWAP" && !operations[glyph.operation].faultSlot) {
          const bool wasActive = after[glyph.top];
          after[glyph.top] = after[glyph.bottom];
          after[glyph.bottom] = wasActive;
        }
      }
      for (std::size_t row = 0; row < rows.size(); ++row) {
        if (active[row]) {
          out << "\\draw[fsWire] (" << edges.at(c - first) << ',' << row << ") -- (" << x << ',' << row << ");\n";
        }
        active[row] = after[row];
        if (active[row]) {
          out << "\\draw[fsWire] (" << x << ',' << row << ") -- (" << edges.at(c - first + 1) << ',' << row << ");\n";
        }
      }
      for (const auto& glyph : columns[c]) {
        const auto& op = operations[glyph.operation];
        if (faultInsets.contains(glyph.operation)) {
          WriteFaultInset(out, faultInsets.at(glyph.operation), op, rows, glyph, x);
          continue;
        }
        const std::string color = op.faultSlot ? "red!80!black" : op.ideal ? "fsMuted"
                                                                           : "fsForeground";
        const std::string style = "draw=" + color + (op.ideal && !op.faultSlot ? ",dashed,fill=fsPanel" : ",fill=fsBackground");
        if (GHZResetArity(op.label) || (op.faultSlot && glyph.count > 1)) {
          out << (GHZResetArity(op.label) ? "% Atomic GHZ reset block\n" : "% Atomic channel block\n")
              << "\\node[" << style << ",inner sep=1.5pt,minimum height="
              << 0.95 * (glyph.bottom - glyph.top) + 0.32 << "cm] (g" << glyph.operation << "q" << glyph.target
              << ") at (" << x << ',' << (glyph.top + glyph.bottom) / 2.0 << ") {" << EscapeLatex(op.label) << "};\n";
          continue;
        }
        const bool controlled = glyph.count == 2 && (op.label == "CX" || op.label == "CNOT" || op.label == "CY" || op.label == "CZ");
        if (glyph.count == 2) {
          out << "\\draw[" << color << (op.ideal ? ",dashed" : "") << "] (" << x << ',' << glyph.top << ") -- (" << x << ',' << glyph.bottom << ");\n";
        }
        for (std::size_t q = glyph.target; q < glyph.target + glyph.count; ++q) {
          const auto row = rows.at(op.qubits[q]);
          const std::string node = "g" + std::to_string(glyph.operation) + "q" + std::to_string(q);
          if (controlled && q == glyph.target) {
            out << "\\node[circle," << style << ",inner sep=1.6pt,fill=" << color << "] (" << node << ") at (" << x << ',' << row << ") {};\n";
          } else if (controlled && (op.label == "CX" || op.label == "CNOT")) {
            out << "\\node[circle," << style << ",inner sep=1pt] (" << node << ") at (" << x << ',' << row << ") {$+$};\n";
          } else if (glyph.count == 2 && op.label == "SWAP") {
            out << "\\node[text=" << color << "] (" << node << ") at (" << x << ',' << row << ") {$\\times$};\n";
          } else {
            out << "\\node[" << style << ",inner sep=1.5pt] (" << node << ") at (" << x << ',' << row << ") {"
                << (trace.conceptual && op.faultSlot ? "$" + op.label + "$" : EscapeLatex(controlled ? op.label.substr(1) : op.label)) << "};\n";
          }
          if (glyph.operation < preparationCount || op.faultSlot) {
            continue;
          }
          if (glyph.measurement) {
            const auto m = *glyph.measurement;
            const auto& measurement = trace.execution.measurements.at(m);
            out << "\\coordinate (m" << m << ") at (" << node << ".east);\n"
                << "\\node[below=2mm] at (" << x << ',' << row << ") {" << MeasurementText(measurement) << "};\n";
            visibleMeasurements.insert(m);
          }
          if (glyph.control) {
            const auto& control = trace.controls.at(*glyph.control);
            const auto& measurement = trace.execution.measurements.at(control.measurement);
            const auto sourceRow = rows.at(measurement.qubit);
            if (visibleMeasurements.contains(control.measurement) || previousMeasurements.contains(control.measurement)) {
              out << "\\draw[double=fsBackground,double distance=0.6pt,line width=0.6pt,blue!60!black,preaction={draw=fsBackground,line width=2.6pt}] ";
              if (visibleMeasurements.contains(control.measurement)) {
                out << "(m" << control.measurement << ')';
              } else {
                out << "(0.5," << sourceRow << ')';
              }
              if (sourceRow < row) {
                out << " -- (" << x << ',' << sourceRow << ") -- (" << node << ".north);\n";
              } else {
                out << " -- (" << x - 0.55 << ',' << sourceRow << ") -- (" << x - 0.55 << ',' << row - 0.45 << ") -- (" << x << ',' << row - 0.45 << ") -- (" << node << ".north);\n";
              }
            }
          }
          if (trace.conceptual && op.label == "Q(m)" && q == 0) {
            out << "\\node[draw,dashed,fill=fsBackground] (register" << glyph.operation << ") at (" << x << ',' << rows.size() + 1 << ") {Bell register};\n"
                << "\\draw[double=fsBackground,blue!60!black,-{Stealth}] (register" << glyph.operation << ".north) -- (" << node << ".south);\n";
          }
          if (trace.conceptual && op.label.starts_with('M') && q == 0 && description.conceptualConditions.contains(op.cycle)) {
            out << "\\node[draw,dashed,fill=fsBackground,align=left,text width=5cm,anchor=north] at (" << x << ',' << rows.size() + 1
                << ") {" << EscapeLatex(description.conceptualConditions.at(op.cycle)) << "};\n";
          }
        }
      }
    }
    if (!trace.conceptual && !trace.accepted && end == columns.size()) {
      out << "\\node[anchor=west,text=red!80!black] at (" << edges.back() + 0.1 << ',' << rows.size() << ") {Rejected};\n";
    }
    if (end == columns.size() && ((!trace.expectations.empty() && !trace.decoders.empty()) || (trace.conceptual && !description.recoveryWires.empty()))) {
      out << "\\begin{scope}[shift={(0," << rows.size() + 1.5 << ")},every node/.style={draw,align=center,font=\\small,anchor=west}]\n"
          << "\\node (m) at (0,0) {Measurement\\\\register};\n"
          << "\\node (s) at (4,0) {Syndrome /\\\\detector processing};\n"
          << "\\node (d) at (8,0) {Decoder};\n"
          << "\\node[dashed,draw=fsMuted] (r) at (12,0) {R(s)};\n"
          << "\\draw[double=fsBackground,->] (m.east)--(s.west);\\draw[double=fsBackground,->] (s.east)--(d.west);\\draw[double=fsBackground,->] (d.east)--(r.west);\n\\end{scope}\n";
    }
    out << "\\end{tikzpicture}}\n\\ifdim\\wd" << box << ">\\measuredwidth\\measuredwidth=\\wd" << box << "\\fi\n"
        << "\\begin{circuitpage}\\hbox to \\circuitwidth{\\box\\circuitbox\\hfil}\\end{circuitpage}\n";
    previousMeasurements.insert(visibleMeasurements.begin(), visibleMeasurements.end());
    first = std::max(end, first + 1);
  }
  out << "\\immediate\\openout\\widthfile=circuit-width.tex\n"
      << "\\immediate\\write\\widthfile{\\string\\circuitwidth=\\the\\measuredwidth\\string\\relax}\n"
      << "\\immediate\\closeout\\widthfile\n\\end{document}\n";
  out.close();
  if (!out) {
    throw std::runtime_error("Failed writing circuit diagram.");
  }
}

////////////////////////////////////////////////////////////
/// @brief Runs a renderer and requires successful exit and a nonempty output.
////////////////////////////////////////////////////////////
static void RunRenderer(
    const std::string& command, const std::filesystem::path& output) {
  if (std::system(command.c_str()) != 0 || !std::filesystem::exists(output) || std::filesystem::file_size(output) == 0) {
    throw std::runtime_error("Circuit renderer failed; inspect renderer logs beside " + output.string());
  }
}

////////////////////////////////////////////////////////////
/// @brief Builds sparse display-position changes from atomic resets and their recorded data couplings.
/// Ancillas are inset toward the active face centroid; relocation never adds a simulated operation.
/// @param description Static positions and ordered stabilizer faces.
/// @param operations One preparation or execution timeline (with its own cycle numbering).
/// @return Full position snapshots keyed by each resolved ancilla-reset cycle.
////////////////////////////////////////////////////////////
static std::map<std::uint64_t, std::map<QubitCoordinates, std::pair<double, double>>> TopologyPositionChanges(
    const CircuitDiagramDescription& description, const std::vector<SimulatorBase::ExecutionOperation>& operations) {
  std::map<std::uint64_t, std::map<QubitCoordinates, std::pair<double, double>>> changes;
  auto positions = description.positions;
  auto initialPositions = positions;
  std::map<QubitCoordinates, std::uint64_t> firstReset;
  for (std::size_t i = 0; i < operations.size(); ++i) {
    const auto& reset = operations[i];
    if (reset.faultSlot || !GHZResetArity(reset.label)) continue;
    for (const auto& region : description.topologyRegions) {
      if (region.pauliType) continue;
      if (!std::all_of(region.ancillas.begin(), region.ancillas.end(), [&](const auto& q) {
            return std::find(reset.qubits.begin(), reset.qubits.end(), q) != reset.qubits.end(); })) continue;
      std::map<QubitCoordinates, QubitCoordinates> partners;
      for (std::size_t j = i + 1; j < operations.size(); ++j) {
        const auto& op = operations[j];
        if (op.faultSlot) continue;
        if (GHZResetArity(op.label) && std::any_of(region.ancillas.begin(), region.ancillas.end(), [&](const auto& q) {
              return std::find(op.qubits.begin(), op.qubits.end(), q) != op.qubits.end(); })) break;
        if (op.label != "CX" && op.label != "CNOT") continue;
        for (std::size_t q = 0; q + 1 < op.qubits.size(); q += 2) {
          for (std::size_t side = 0; side < 2; ++side) {
            const auto& a = op.qubits[q + side];
            const auto& d = op.qubits[q + 1 - side];
            if (std::find(region.ancillas.begin(), region.ancillas.end(), a) != region.ancillas.end()) partners[a] = d;
          }
        }
        if (partners.size() == region.ancillas.size()) break;
      }
      std::set<QubitCoordinates> support;
      for (const auto& [a,d] : partners) { (void)a; support.insert(d); }
      if (partners.size() != region.ancillas.size() || support != std::set<QubitCoordinates>(region.boundary.begin(), region.boundary.end())) continue;
      std::pair<double,double> center{};
      for (const auto& d : region.boundary) {
        center.first += description.positions.at(d).first / region.boundary.size();
        center.second += description.positions.at(d).second / region.boundary.size();
      }
      for (const auto& [a,d] : partners) {
        const auto vertex = description.positions.at(d);
        positions[a] = {.58 * center.first + .42 * vertex.first, .58 * center.second + .42 * vertex.second};
        if (firstReset.emplace(a, reset.cycle).second) initialPositions[a] = positions[a];
      }
      changes[reset.cycle] = positions;
    }
  }
  for (auto& [cycle, snapshot] : changes) {
    for (const auto& [q, first] : firstReset) if (cycle < first) snapshot[q] = initialPositions.at(q);
  }
  if (!changes.empty()) changes[0] = initialPositions;
  return changes;
}

////////////////////////////////////////////////////////////
/// @brief Emits a gate box with explicit dashed edges for ideal/virtual operations.
/// GNUplot GIF dash types are unreliable, so dashed edges use explicitly separated line segments.
/// @param out GNUplot command stream.
/// @param object Next object identifier, incremented for the box fill.
/// @param arrow Next arrow identifier, incremented for dashed edges.
/// @param x0 Left edge.
/// @param y0 Bottom edge.
/// @param x1 Right edge.
/// @param y1 Top edge.
/// @param color Already-quoted outline color.
/// @param background Already-quoted fill color.
/// @param ideal Whether to draw a dashed rather than solid border.
/// @param filled Whether to mask the box interior; group outlines leave their qubits visible.
////////////////////////////////////////////////////////////
static void WriteTopologyBox(std::ostream& out, int& object, int& arrow,
    double x0, double y0, double x1, double y1, const std::string& color,
    const std::string& background, bool ideal, bool filled = true) {
  out << "set object " << object++ << " rect from " << x0 << ',' << y0 << " to " << x1 << ',' << y1
      << " front fc rgb " << background << (filled ? " fs solid " : " fs empty ") << (ideal ? "noborder" : "border lc rgb " + color) << '\n';
  if (ideal) {
    out << "# dashed ideal/virtual outline\n";
    const std::array<std::pair<double,double>,5> corners = {{{x0,y0},{x1,y0},{x1,y1},{x0,y1},{x0,y0}}};
    for (std::size_t i=0; i<4; ++i) {
      const double dx = corners[i+1].first-corners[i].first, dy = corners[i+1].second-corners[i].second;
      const auto count = std::max(1, static_cast<int>(std::ceil(std::hypot(dx,dy)/.09)));
      for (int dash=0; dash<count; ++dash) {
        const double start = (dash+.15)/count, end = (dash+.75)/count;
        out << "set arrow " << arrow++ << " from " << corners[i].first+start*dx << ',' << corners[i].second+start*dy << " to " << corners[i].first+end*dx << ',' << corners[i].second+end*dy
            << " nohead front lw 1.3 lc rgb " << color << '\n';
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Draws an operation connector using explicit gaps for ideal/virtual operations.
/// @param out GNUplot command stream.
/// @param arrow Next arrow identifier, incremented for each stroke.
/// @param start First endpoint in topology coordinates.
/// @param end Second endpoint in topology coordinates.
/// @param color Already-quoted stroke color.
/// @param ideal Whether to segment the connector instead of drawing a solid line.
/// @param width Stroke width, preserving the caller's physical-operation styling.
////////////////////////////////////////////////////////////
static void WriteTopologyConnector(std::ostream& out, int& arrow,
    std::pair<double,double> start, std::pair<double,double> end,
    const std::string& color, bool ideal, double width = 1.3) {
  out << "# topology connector: " << (ideal ? "ideal" : "physical") << " from " << start.first << ',' << start.second << " to " << end.first << ',' << end.second << '\n';
  const double dx=end.first-start.first, dy=end.second-start.second;
  const int count = ideal ? std::max(1,static_cast<int>(std::ceil(std::hypot(dx,dy)/.13))) : 1;
  for (int dash=0; dash<count; ++dash) {
    const double a = (dash+(ideal ? .1 : 0))/count, b = (dash+(ideal ? .7 : 1))/count;
    out << "set arrow " << arrow++ << " from " << start.first+a*dx << ',' << start.second+a*dy
        << " to " << start.first+b*dx << ',' << start.second+b*dy << " nohead lw " << width << " lc rgb " << color << '\n';
  }
}

////////////////////////////////////////////////////////////
/// @brief Draws a visibly dashed CNOT target circumference without relying on terminal dash support.
/// @param out GNUplot command stream.
/// @param arrow Next arrow identifier, incremented for each arc segment.
/// @param x Target center x coordinate.
/// @param y Target center y coordinate.
/// @param color Already-quoted stroke color.
////////////////////////////////////////////////////////////
static void WriteTopologyDashedTarget(std::ostream& out, int& arrow, double x, double y, const std::string& color) {
  out << "# dashed ideal/virtual target\n";
  const double turn = 2*std::acos(-1.0);
  for (int dash=0; dash<8; ++dash) {
    for (int segment=0; segment<3; ++segment) {
      const double a = turn*(dash+.1+.2*segment)/8, b = turn*(dash+.3+.2*segment)/8;
      out << "set arrow " << arrow++ << " from " << x+.12*std::cos(a) << ',' << y+.12*std::sin(a)
          << " to " << x+.12*std::cos(b) << ',' << y+.12*std::sin(b) << " nohead front lw 1.3 lc rgb " << color << '\n';
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Renders cycle-resolved topology and an all-cycle fault-location overview.
/// Optional FFmpeg export adds a seekable MP4 with the same frame order and timing as the GIF.
/// Recorded operation order is split into ordinary frames and execution-order fault-template substeps.
/// Display substeps retain the original circuit cycle; the frame table maps video time to each step.
////////////////////////////////////////////////////////////
static void RenderTopology(
    const CircuitDiagramDescription& description, const CircuitExecutionTrace& trace, const std::filesystem::path& directory, const std::string& caption, const std::string& extension, bool darkMode) {
  if (description.positions.empty()) {
    return;
  }
  const auto script = directory / "topology.gnuplot";
  std::ofstream out(script);
  if (!out) {
    throw std::runtime_error("Cannot write topology plot source.");
  }
  std::vector<SimulatorBase::ExecutionOperation> preparation;
  std::map<const SimulatorBase::ExecutionOperation*, std::size_t> faultIds;
  std::vector<std::string> faultDescriptions;
  std::map<std::pair<double, double>, std::string> overviewLabels;
  const auto executionPositions = TopologyPositionChanges(description, trace.execution.operations);
  const auto positionsAt = [&](const auto& changes, std::uint64_t cycle) -> const auto& {
    const auto next = changes.upper_bound(cycle);
    return next == changes.begin() ? description.positions : std::prev(next)->second;
  };
  for (const auto& operation : trace.execution.operations) {
    if (!operation.faultSlot) continue;
    const auto id = faultIds.size() + 1;
    faultIds.emplace(&operation, id);
    std::string detail = "F" + std::to_string(id) + ": cycle " + std::to_string(operation.cycle) + ", " + operation.label + " on ";
    for (const auto& qubit : operation.qubits) {
      detail += "(" + CoordinateText(qubit) + ") ";
      if (!description.positions.contains(qubit)) continue;
      auto& labels = overviewLabels[positionsAt(executionPositions, operation.cycle).at(qubit)];
      if (!labels.empty()) labels += ", ";
      labels += "F" + std::to_string(id);
    }
    faultDescriptions.push_back(std::move(detail));
  }
  for (std::size_t cycle = 0; cycle < description.preparation.size(); ++cycle) {
    for (const auto& [label, qubits] : description.preparation[cycle]) {
      preparation.push_back({cycle, label, qubits, true, 0});
    }
  }
  const auto preparationPositions = TopologyPositionChanges(description, preparation);
  const bool antialiasedFrames = std::system("command -v ffmpeg >/dev/null 2>&1") == 0;
  const auto framesDirectory = directory / "topology_frames";
  if (antialiasedFrames) std::filesystem::create_directories(framesDirectory);
  out << "set term " << (antialiasedFrames ? "pngcairo noenhanced" : "gif noenhanced animate delay 100")
      << " size 1100,800 background rgb '" << ThemePlotColor("white", darkMode) << "'\n";
  if (!antialiasedFrames) out << "set output " << PlotText((directory / "topology.gif").string()) << '\n';
  out << "unset key\nset size ratio -1\nset lmargin 7\nset rmargin 7\nset tmargin 4\nset bmargin 7\nset xlabel 'x'\nset ylabel 'y'\n";
  WriteGnuplotTheme(out, darkMode);
  double minX = 0, maxX = 0, minY = 0, maxY = 0;
  for (const auto& [q, xy] : description.positions) {
    (void)q;
    minX = std::min(minX, xy.first);
    maxX = std::max(maxX, xy.first);
    minY = std::min(minY, xy.second);
    maxY = std::max(maxY, xy.second);
  }
  out << "set xrange [" << minX - 0.65 << ':' << maxX + 0.65 << "]\nset yrange [" << minY - 0.65 << ':' << maxY + 0.65 << "]\n";
  std::uint64_t lastCycle = trace.execution.endCycle > trace.execution.firstCycle ? trace.execution.endCycle - 1 : trace.execution.firstCycle;
  for (const auto& op : trace.execution.operations) {
    lastCycle = std::max(lastCycle, op.cycle);
  }
  std::ofstream frameTable(directory / "topology_frames.tsv");
  frameTable << "frame\ttime_seconds\tphase\tcycle\tstep\n";
  std::size_t frameIndex = 0;
  const auto frame = [&](std::uint64_t cycle, bool idealPreparation = false, bool overview = false, bool recovery = false,
                         const std::vector<SimulatorBase::ExecutionOperation>* visible = nullptr, const std::string& stage = "") {
    const auto& positions = positionsAt(idealPreparation ? preparationPositions : executionPositions, cycle);
    if (!overview) {
      if (antialiasedFrames) {
        std::ostringstream filename;
        filename << "frame-" << std::setw(6) << std::setfill('0') << frameIndex << ".png";
        out << "set output " << PlotText((framesDirectory / filename.str()).string()) << '\n';
      }
      frameTable << frameIndex << '\t' << frameIndex << '\t' << (idealPreparation ? "preparation" : recovery ? "recovery" : "execution") << '\t' << cycle << '\t' << stage << '\n';
      ++frameIndex;
    }
    out << "unset label\nunset arrow\nunset object\nunset title\n# " << PlotText(caption) << "\n# cycle " << cycle << '\n';
    out << "set title " << PlotText(overview ? "Injected fault locations - all cycles" : recovery ? "Virtual recovery / readout interpretation" : (idealPreparation ? "Ideal preparation - cycle " : "Execution - cycle ") + std::to_string(cycle) + (stage.empty() ? "" : " | " + stage)) << " textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n";
    out << "set label 900 " << PlotText(description.recoveryWires.empty() ? "Physical qubits    Grey dashed: ideal/virtual" : "Open: data qubits    Filled: ancillas    Grey dashed: ideal/virtual") << " at screen 0.5,0.04 center textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n";
    if (recovery) out << "set label 901 'R denotes the data-register recovery scope, not physical gates' at screen 0.5,0.015 center textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n";
    int label = 1, arrow = 1, object = 1;
    for (std::size_t r = 0; r < description.topologyRegions.size(); ++r) {
      const auto& region = description.topologyRegions[r];
      if (region.boundary.empty()) continue;
      if (region.pauliType) {
        std::vector<std::pair<double,double>> polygon;
        for (const auto& q : region.boundary) polygon.push_back(positions.at(q));
        if (polygon.size() == 2 && region.ancillas.size() == 1) {
          const auto a=polygon[0], b=polygon[1], check=positions.at(region.ancillas.front());
          const double cx=(a.first+b.first)/2, cy=(a.second+b.second)/2;
          const double dx=check.first-cx, dy=check.second-cy, outward=std::hypot(dx,dy);
          const double radius=std::hypot(b.first-a.first,b.second-a.second)/2;
          if (outward > 0) {
            // The data pair is the diameter; the check location selects the outward half.
            polygon.clear();
            for (int step=0; step<=32; ++step) {
              const double angle=std::acos(-1.0)*step/32;
              polygon.push_back({cx+(a.first-cx)*std::cos(angle)+radius*dx/outward*std::sin(angle),
                  cy+(a.second-cy)*std::cos(angle)+radius*dy/outward*std::sin(angle)});
            }
            polygon.front()=a; polygon.back()=b;
          }
        }
        const auto fill = region.pauliType == 'X' ? (darkMode ? "#102b47" : "#d4e7fa") : (darkMode ? "#463d0d" : "#faf1c4");
        out << "# " << region.pauliType << " stabilizer plaquette\nset object " << object++ << " polygon from ";
        for (std::size_t v=0; v<=polygon.size(); ++v) {
          const auto xy=polygon[v%polygon.size()];
          if (v) out << " to ";
          out << xy.first << ',' << xy.second;
        }
        out << " behind fc rgb '" << fill << "' fs solid 1.0 noborder\n";
        continue;
      }
      const char* colors[] = {"#5187c4", "#57a773", "#c98c47"};
      // GIF terminals composite transparency against white; preblend 12% face tint
      // against the selected background so GIF, video, and static output agree.
      const char* fills[] = {darkMode ? "#0a1018" : "#eaf1f8", darkMode ? "#0a140e" : "#ebf4ee", darkMode ? "#181109" : "#f9f1e9"};
      out << "set object " << object++ << " polygon from ";
      for (std::size_t v = 0; v <= region.boundary.size(); ++v) {
        const auto xy = positions.at(region.boundary[v % region.boundary.size()]);
        if (v) out << " to ";
        out << xy.first << ',' << xy.second;
      }
      out << " behind fc rgb '" << fills[r % 3] << "' fs solid 1.0 border lc rgb '" << colors[r % 3] << "' lw 1.5\n";
    }
    const auto& displayedOperations = visible ? *visible : idealPreparation ? preparation : trace.execution.operations;
    const bool schematicFaces = std::any_of(description.topologyRegions.begin(),description.topologyRegions.end(),[](const auto& region){return !region.pauliType;});
    if (!description.topologyRegions.empty() && !schematicFaces && !recovery)
      out << "set label 902 'Plaquettes: blue = X stabilizer; yellow = Z stabilizer' at screen 0.5,0.015 center textcolor rgb '" << ThemePlotColor("black",darkMode) << "'\n";
    if (schematicFaces) {
      if (!recovery) out << "set label 902 'Ancilla relocation is schematic, not a physical SWAP' at screen 0.5,0.015 center textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n";
      for (const auto& [q,xy] : positions) {
        const bool jointReset = !overview && !recovery && std::any_of(displayedOperations.begin(),displayedOperations.end(),[&](const auto& op) {
          return op.cycle == cycle && !op.faultSlot && GHZResetArity(op.label) && std::find(op.qubits.begin(),op.qubits.end(),q) != op.qubits.end();
        });
        // Keep coordinate labels off the vertical spokes of a joint-reset hub.
        out << "set label " << label++ << ' ' << PlotText("(" + CoordinateText(q) + ")") << " at " << xy.first << ',' << xy.second
            << (jointReset ? " offset 3,0" : " offset 0,1.5") << " center front font ',9' textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n";
      }
    }
    if (overview) {
      for (const auto& [xy, labels] : overviewLabels) {
        out << "set label " << label++ << ' ' << PlotText(labels) << " at " << xy.first << ',' << xy.second << " offset 0,-1.3 center front textcolor rgb '#e65c5c'\n";
      }
      for (std::size_t i = 0; i < faultDescriptions.size(); ++i)
        out << "set label " << label++ << ' ' << PlotText(faultDescriptions[i]) << " at screen 0.03," << 0.94 - i * 0.025 << " left front font ',10' textcolor rgb '#e65c5c'\n";
      out << "set title 'Injected fault locations - all cycles' offset 0,2 textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n"
          << "set tmargin at screen " << std::max(0.55, 0.86 - faultDescriptions.size() * 0.025) << "\n";
    }
    for (const auto& op : displayedOperations) {
      if (recovery || overview || op.cycle != cycle) {
        continue;
      }
      const bool jointChannel = op.faultSlot && op.qubits.size() > 1 && FaultInsetLayout(op).empty();
      const auto arity = jointChannel ? op.qubits.size() : GHZResetArity(op.label);
      if (arity && (jointChannel || !op.faultSlot)) {
        for (std::size_t q = 0; q + arity <= op.qubits.size(); q += arity) {
          auto lo = positions.at(op.qubits[q]), hi = lo;
          for (std::size_t j = q; j < q + arity; ++j) {
            const auto xy = positions.at(op.qubits[j]);
            lo.first = std::min(lo.first, xy.first); lo.second = std::min(lo.second, xy.second);
            hi.first = std::max(hi.first, xy.first); hi.second = std::max(hi.second, xy.second);
          }
          // A compact hub denotes one joint operation; spokes identify its complete support.
          const double x = (lo.first+hi.first)/2 + (jointChannel && lo.first == hi.first ? .4 : 0);
          const double y = (lo.second+hi.second)/2 + (jointChannel && lo.second == hi.second ? .4 : 0);
          const double halfWidth = .1 + .05*op.label.size(), halfHeight = .16;
          const auto color = PlotText(ThemePlotColor(jointChannel ? "#c03030" : op.ideal ? "#777777" : "black", darkMode));
          out << (jointChannel ? "# Channel hub: " : "# GHZ hub: ") << op.label << '\n';
          for (std::size_t j = q; j < q + arity; ++j) {
            const auto xy = positions.at(op.qubits[j]);
            const double dx = xy.first-x, dy = xy.second-y;
            const double reach = std::max(std::abs(dx)/halfWidth,std::abs(dy)/halfHeight);
            if (reach <= 1) continue;
            WriteTopologyConnector(out,arrow,{x+dx/reach,y+dy/reach},xy,color,op.ideal);
          }
          WriteTopologyBox(out, object, arrow, x-halfWidth, y-halfHeight, x+halfWidth, y+halfHeight,
              color, PlotText(ThemePlotColor("white", darkMode)), op.ideal);
          out << "set label " << label++ << ' ' << PlotText(op.label) << " at " << x << ',' << y
              << " center offset char 0,-0.05 front font ',9' textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n";
        }
        continue;
      }
      for (std::size_t i = 0; i < op.qubits.size(); ++i) {
        const auto point = positions.find(op.qubits[i]);
        if (point == positions.end()) {
          continue;
        }
        const auto [x, y] = point->second;
        const bool paired = TWO_QUBIT_OPERATIONS.contains(op.label) && op.qubits.size() % 2 == 0;
        const bool controlled = paired && (op.label == "CX" || op.label == "CNOT" || op.label == "CY" || op.label == "CZ");
        const auto color = PlotText(ThemePlotColor(op.faultSlot ? "#c03030" : op.ideal ? "#777777" : "#111111", darkMode));
        if (controlled && i % 2 == 0) {
          out << "set object " << object++ << " circle at " << x << ',' << y << " size 0.045 front fc rgb " << color << " fs solid border lc rgb " << color << '\n';
        } else if (controlled && (op.label == "CX" || op.label == "CNOT")) {
          out << "set object " << object++ << " circle at " << x << ',' << y << " size 0.12 front fc rgb '" << ThemePlotColor("white", darkMode)
              << "' fs solid " << (op.ideal ? "noborder" : "border lc rgb " + color) << '\n';
          if (op.ideal) WriteTopologyDashedTarget(out,arrow,x,y,color);
          // Geometric strokes stay centered independently of the font's plus-sign baseline.
          out << "set arrow " << arrow++ << " from " << x-.07 << ',' << y << " to " << x+.07 << ',' << y
              << " nohead front lw 1.3 lc rgb " << color << '\n';
          out << "set arrow " << arrow++ << " from " << x << ',' << y-.07 << " to " << x << ',' << y+.07
              << " nohead front lw 1.3 lc rgb " << color << '\n';
        } else if (paired && op.label == "SWAP") {
          out << "set label " << label++ << " 'x' at " << x << ',' << y << " center front textcolor rgb " << color << '\n';
        } else {
          const std::string text = controlled ? op.label.substr(1) : op.label;
          const double halfWidth = std::max(.15, .045 * text.size() + .07);
          WriteTopologyBox(out, object, arrow, x-halfWidth, y-.12, x+halfWidth, y+.12,
              color, PlotText(ThemePlotColor("white", darkMode)), op.ideal);
          out << "set label " << label++ << ' ' << PlotText(text) << " at " << x << ',' << y
              // Compensate the font baseline so the visible glyphs center inside the geometric box.
              << " center offset char 0,-0.05 front font ',8' textcolor rgb " << color << '\n';
        }
        if (TWO_QUBIT_OPERATIONS.contains(op.label) && i % 2 == 0 && i + 1 < op.qubits.size() && positions.contains(op.qubits[i + 1])) {
          const auto end = positions.at(op.qubits[i + 1]);
          WriteTopologyConnector(out,arrow,point->second,end,color,op.ideal,2);
        }
      }
    }
    for (const auto& measurement : trace.execution.measurements) {
      if (idealPreparation || overview || recovery || measurement.reset || measurement.cycle != cycle || !description.positions.contains(measurement.qubit)) {
        continue;
      }
      if (visible && !std::any_of(visible->begin(), visible->end(), [&](const auto& op) {
            return !op.faultSlot && op.label.starts_with('M') && std::find(op.qubits.begin(), op.qubits.end(), measurement.qubit) != op.qubits.end(); })) continue;
      const auto xy = positions.at(measurement.qubit);
      out << "set label " << label++ << ' ' << PlotText(MeasurementText(measurement))
          << " at " << xy.first << ',' << xy.second << " center offset 0,-2 font ',10' front textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n";
    }
    if (recovery) {
      for (const auto& qubit : description.recoveryWires) {
        if (!description.positions.contains(qubit)) {
          continue;
        }
        const auto xy = positions.at(qubit);
        WriteTopologyBox(out, object, arrow, xy.first-.15, xy.second-.12, xy.first+.15, xy.second+.12,
            PlotText(ThemePlotColor("#777777",darkMode)), PlotText(ThemePlotColor("white",darkMode)), true);
        out << "set label " << label++ << " 'R' at " << xy.first << ',' << xy.second << " center offset char 0,-0.05 front font ',8' textcolor rgb '" << ThemePlotColor("#777777", darkMode) << "'\n";
      }
    }
    out << "plot '-' using 1:2 with points pt 6 ps 1.8 lw 2 lc rgb '" << ThemePlotColor("black", darkMode)
        << "', '-' using 1:2 with points pt 7 ps 1.2 lc rgb '" << ThemePlotColor("#777777", darkMode) << "'\n";
    for (const bool data : {true, false}) {
      for (const auto& [q, xy] : positions) {
        const bool isData = std::find(description.recoveryWires.begin(), description.recoveryWires.end(), q) != description.recoveryWires.end();
        if (isData == data) out << xy.first << ' ' << xy.second << '\n';
      }
      out << "e\n";
    }
    if (antialiasedFrames && !overview) out << "unset output\n";
  };
  for (std::size_t cycle = 0; cycle < description.preparation.size(); ++cycle) frame(cycle, true);
  for (std::uint64_t cycle = trace.execution.firstCycle; cycle <= lastCycle; ++cycle) {
    std::vector<SimulatorBase::ExecutionOperation> ordinary;
    bool emitted = false;
    const auto flush = [&]() {
      if (ordinary.empty()) return;
      frame(cycle, false, false, false, &ordinary, "Operations");
      ordinary.clear();
      emitted = true;
    };
    for (const auto& op : trace.execution.operations) {
      if (op.cycle != cycle) continue;
      if (!op.faultSlot) { ordinary.push_back(op); continue; }
      flush();
      const auto layout = FaultInsetLayout(op);
      if (layout.empty()) {
        const std::vector<SimulatorBase::ExecutionOperation> atomic{op};
        frame(cycle, false, false, false, &atomic, "Noise: " + op.label + " (atomic)");
      } else {
        for (std::size_t step=0; step<layout.size(); ++step) {
          std::vector<SimulatorBase::ExecutionOperation> primitives;
          for (const auto& [label,targets] : std::map<std::string,std::vector<QubitCoordinates>>(layout[step].begin(),layout[step].end())) {
            std::vector<QubitCoordinates> physical;
            for (const auto& q : targets) physical.push_back(op.qubits.at(q.at(0)));
            primitives.push_back({cycle,label,std::move(physical),false,op.faultSlot});
          }
          frame(cycle, false, false, false, &primitives, "Noise: " + op.label + " step " + std::to_string(step+1) + "/" + std::to_string(layout.size()));
        }
      }
      emitted = true;
    }
    flush();
    if (!emitted) frame(cycle);
  }
  if (trace.accepted && !description.recoveryWires.empty()) {
    frame(lastCycle, false, false, true);
  }
  out << "unset output\nset term " << PLOT_EXTENSIONS.at(extension) << " noenhanced" << (extension == "pdf" ? " size 12in,9in" : " size 1200,900") << " background rgb '" << ThemePlotColor("white", darkMode) << "'\nset output "
      << PlotText((directory / ("topology." + extension)).string()) << '\n';
  WriteGnuplotTheme(out, darkMode);
  frame(lastCycle, false, true);
  frameTable.close();
  if (!frameTable) throw std::runtime_error("Failed writing topology frame table.");
  out << "unset output\n";
  out.close();
  if (!out) {
    throw std::runtime_error("Failed writing topology plot source.");
  }
  RunRenderer("gnuplot " + ShellPath(script) + " >" + ShellPath(directory / "topology.log") + " 2>&1",
      antialiasedFrames ? framesDirectory / "frame-000000.png" : directory / "topology.gif");
  if (antialiasedFrames) {
    // Bound the frame count so a shorter re-render cannot include stale trailing PNGs.
    const auto input = "ffmpeg -nostdin -y -loglevel error -framerate 1 -start_number 0 -i " + ShellPath(framesDirectory / "frame-%06d.png") + " -frames:v " + std::to_string(frameIndex);
    RunRenderer(input + " -an -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart " + ShellPath(directory / "topology.mp4") +
        " >" + ShellPath(directory / "video.log") + " 2>&1", directory / "topology.mp4");
    RunRenderer(input + " -filter_complex 'split[a][b];[a]palettegen=reserve_transparent=0[p];[b][p]paletteuse=dither=none' " + ShellPath(directory / "topology.gif") +
        " >" + ShellPath(directory / "gif.log") + " 2>&1", directory / "topology.gif");
  }
}


////////////////////////////////////////////////////////////
/// @brief Renders detector space-time, selected graph paths, and separately marked injected faults.
/// Detector positions are centroids of their measurement supports. Encoding-resolved execution
/// cycles are used when available; otherwise fault overlays are omitted.
/// Edge labels describe possible physical causes, not a unique sampled-fault identification.
////////////////////////////////////////////////////////////
static void RenderDecodingGraph(
    const CircuitDiagramDescription& description, const CircuitExecutionTrace& trace, const std::filesystem::path& directory, const std::string& caption, const std::string& extension, bool darkMode) {
  for (const auto& [decoder, diagnostic] : trace.decoders) {
    if (diagnostic.detectors.empty()) {
      continue;
    }
    const auto prefix = directory / ("decoding_" + FilesystemPathSanitizer(decoder));
    const bool separated = decoder.ends_with("_XCheck") || decoder.ends_with("_ZCheck");
    const std::string selectedColor = "#65d6a0";
    const bool resolvedCycles = diagnostic.executionCycles.size() == diagnostic.detectors.size() &&
        std::all_of(diagnostic.executionCycles.begin(), diagnostic.executionCycles.end(), [](const auto& cycle) { return cycle.has_value(); });
    std::vector<std::array<double, 3>> points;
    double firstTime = resolvedCycles ? trace.execution.firstCycle : 0;
    double maxTime = 0;
    for (std::size_t index = 0; index < diagnostic.detectors.size(); ++index) {
      std::array<double, 3> point{};
      std::size_t supports = 0;
      const bool hasSupport = index < diagnostic.spatialSupports.size() && !diagnostic.spatialSupports[index].empty();
      for (const auto& [qubit, cycles] : diagnostic.detectors[index]) {
        const auto found = description.positions.find(qubit);
        if (!hasSupport && found != description.positions.end()) {
          point[0] += found->second.first;
          point[1] += found->second.second;
          ++supports;
        }
        for (const auto cycle : cycles) {
          point[2] = std::max(point[2], double(cycle));
        }
      }
      if (hasSupport) {
        for (const auto& qubit : diagnostic.spatialSupports[index]) {
          const auto found = description.positions.find(qubit);
          if (found == description.positions.end()) continue;
          point[0] += found->second.first;
          point[1] += found->second.second;
          ++supports;
        }
      }
      if (supports) {
        point[0] /= supports;
        point[1] /= supports;
      } else {
        point[0] = index;
      }
      if (resolvedCycles) {
        point[2] = *diagnostic.executionCycles[index];
      }
      maxTime = std::max(maxTime, point[2]);
      firstTime = std::min(firstTime, point[2]);
      points.push_back(point);
    }
    if (resolvedCycles) {
      maxTime = std::max(maxTime, double(trace.execution.endCycle));
    }
    double minX = points.front()[0], maxX = minX, minY = points.front()[1], maxY = minY;
    for (const auto& point : points) {
      minX = std::min(minX, point[0]);
      maxX = std::max(maxX, point[0]);
      minY = std::min(minY, point[1]);
      maxY = std::max(maxY, point[1]);
    }
    const std::set<std::uint64_t> flips(diagnostic.flips.begin(), diagnostic.flips.end());
    std::ofstream nodes(prefix.string() + "_nodes.tsv");
    nodes << "detector\tfamily\tx\ty\tcycle\tdefect\n";
    for (std::size_t i = 0; i < points.size(); ++i)
      nodes << i << '\t' << DetectorFamilyToString(diagnostic.detectors[i].family) << '\t'
            << points[i][0] << '\t' << points[i][1] << '\t' << points[i][2] << '\t' << flips.contains(i) << '\n';
    nodes.close();
    if (!nodes) throw std::runtime_error("Cannot write decoder node table.");
    std::ofstream out(prefix.string() + ".gnuplot");
    if (!out) {
      throw std::runtime_error("Cannot write decoding plot source.");
    }
    out << "set term gif noenhanced animate delay 100 size 1200,900 background rgb '" << ThemePlotColor("white", darkMode) << "'\nset output " << PlotText(prefix.string() + ".gif")
        << "\nset lmargin 10\nset rmargin 6\nset tmargin 7\nset bmargin 6\nset xlabel 'x'\nset ylabel 'y'\nset zlabel "
        << PlotText(resolvedCycles ? "execution cycle" : "detector coordinate (not execution time)") << " rotate by 90 offset -1,0\nset view 65,35,0.95,1\n"
        << "set xrange [" << minX - 0.6 << ':' << maxX + 1.1 << "]\nset yrange [" << minY - 0.6 << ':' << maxY + 0.6
        << "]\nset zrange [" << firstTime << ':' << std::max(firstTime + 1.0, maxTime) << "]\n";
    WriteGnuplotTheme(out, darkMode);
    out << "set key textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n";
    std::ofstream edgeTable(prefix.string() + "_edges.tsv");
    edgeTable << "edge\tfirst\tsecond\tselected\tpossible_causes\n";
    for (std::size_t i = 0; i < diagnostic.edges.size(); ++i) {
      const auto& edge = diagnostic.edges[i];
      edgeTable << "E" << i + 1 << '\t' << edge.first << '\t'
                << (edge.second ? std::to_string(*edge.second)
                    : description.encodingIdentifier.starts_with("Steane") ? "matching_boundary" : "boundary")
                << '\t' << edge.selected << '\t';
      for (const auto& label : edge.operationLabels) edgeTable << label << ' ';
      edgeTable << '\n';
    }
    edgeTable.close();
    if (!edgeTable) throw std::runtime_error("Cannot write decoder edge table.");
    const auto frame = [&](double time) {
      out << "unset arrow\nunset label\nunset title\n# " << PlotText(caption + " | " + decoder) << "\n# time " << VisibleNumber(time) << '\n';
      out << "set label 901 " << PlotText(description.encodingIdentifier + " | " + decoder +
          (diagnostic.singleFaultLift ? " | single-fault lift" : "") + " | through cycle " + VisibleNumber(time)) << " at screen 0.5,0.96 center textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n"
          << "set key at screen 0.5,0.90 center horizontal maxrows 2\n"
          << "set label 900 " << PlotText(separated ? "Red: observed defects; colored lines: decoder-selected path; dashed: boundary. Details in node/edge tables."
              : description.encodingIdentifier.starts_with("Steane")
                  ? "E: selected edge ID; F: injected fault; dashed: matching boundary (not physical)"
                  : "E: selected edge ID (possible causes in edge table); F: injected fault; dashed: boundary")
          << " at screen 0.5,0.025 center font ',10' textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n";
      int arrow = 1, label = 1;
      for (const auto& edge : diagnostic.edges) {
        if (edge.first >= points.size()) {
          throw std::runtime_error("Decoder diagnostic edge has an invalid detector.");
        }
        const auto& first = points[edge.first];
        auto second = first;
        if (edge.second) {
          second = points.at(*edge.second);
        } else {
          second[0] += 1;
        }
        if (first[2] > time || second[2] > time) {
          continue;
        }
        out << "set arrow " << arrow++ << " from " << first[0] << ',' << first[1] << ',' << first[2]
            << " to " << second[0] << ',' << second[1] << ',' << second[2] << " nohead lw " << (edge.selected ? 3 : 0.6)
            << " lc rgb " << PlotText(ThemePlotColor(edge.selected ? selectedColor : "#aaaaaa", darkMode)) << " dt " << (edge.selected || edge.second ? 1 : 2) << '\n';
        if (!separated && edge.selected && !edge.operationLabels.empty()) {
          std::string labels;
          for (const auto& operation : edge.operationLabels) {
            if (!labels.empty()) {
              labels += '/';
            }
            labels += operation;
          }
          out << "# Active physical labels for edge " << edge.first << ',' << edge.second.value_or(SIZE_MAX) << ": " << PlotText(labels) << '\n';
          if (labels.size() > 24) {
            labels = labels.substr(0, 21) + "...";
          }
          out << "set label " << label++ << ' ' << PlotText("E" + std::to_string(&edge - diagnostic.edges.data() + 1)) << " at " << (first[0] + second[0]) / 2
              << ',' << (first[1] + second[1]) / 2 << ',' << (first[2] + second[2]) / 2 << " font ',10' textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n";
        }
      }
      std::size_t faultId = 0;
      for (const auto& operation : trace.execution.operations) {
        if (operation.faultSlot) ++faultId;
        if (separated || !resolvedCycles || !operation.faultSlot || operation.cycle > time) {
          continue;
        }
        for (const auto& qubit : operation.qubits) {
          const auto found = description.positions.find(qubit);
          if (found == description.positions.end()) {
            continue;
          }
          out << "set label " << label++ << ' ' << PlotText("F" + std::to_string(faultId)) << " at "
              << found->second.first << ',' << found->second.second << ',' << operation.cycle << " point pt 2 ps 1.7 lw 2 lc rgb '#e65c5c' offset 1,1 front textcolor rgb '#e65c5c'\n";
        }
      }
      out << "splot '-' using 1:2:3 with points pt 6 lc rgb '" << ThemePlotColor("#888888", darkMode) << "' title 'detectors', "
          << "'-' using 1:2:3 with points pt 7 ps 1.5 lc rgb '#ef6464' title 'observed flips', 1/0 with lines lw 3 lc rgb '" << selectedColor << "' title 'selected path'"
          << (separated ? "\n" : ", 1/0 with points pt 2 ps 1.7 lc rgb '#e65c5c' title 'injected fault'\n");
      for (const auto& point : points) {
        if (point[2] <= time) {
          out << point[0] << ' ' << point[1] << ' ' << point[2] << '\n';
        }
      }
      out << "e\n";
      for (const auto index : flips) {
        const auto& point = points.at(index);
        if (point[2] <= time) {
          out << point[0] << ' ' << point[1] << ' ' << point[2] << '\n';
        }
      }
      out << "e\n";
    };
    for (std::uint64_t cycle = firstTime; cycle <= maxTime; ++cycle) {
      frame(cycle);
    }
    const std::string suffix = extension;
    out << "unset output\nset term " << PLOT_EXTENSIONS.at(extension) << " noenhanced" << (extension == "pdf" ? " size 12in,9in" : " size 1200,900") << " background rgb '" << ThemePlotColor("white", darkMode) << "'\nset output "
        << PlotText(prefix.string() + '.' + suffix) << '\n';
    WriteGnuplotTheme(out, darkMode);
    frame(maxTime);
    out << "unset output\n";
    out.close();
    if (!out) {
      throw std::runtime_error("Failed writing decoding plot source.");
    }
    RunRenderer("gnuplot " + ShellPath(prefix.string() + ".gnuplot") + " >" + ShellPath(prefix.string() + ".log") + " 2>&1",
        prefix.string() + ".gif");
  }
}

////////////////////////////////////////////////////////////
/// @brief Shows native check history beside physical recovery marginals, not a fictitious matching graph.
////////////////////////////////////////////////////////////
static void RenderNativeSyndromes(const CircuitDiagramDescription& description,
    const DecoderDiagnostic& diagnostic, const std::filesystem::path& prefix,
    const std::string& title, const std::string& extension, bool darkMode) {
  std::map<std::vector<QubitCoordinates>, unsigned> checks;
  std::vector<unsigned> columns;
  for (std::size_t i = 0; i < diagnostic.detectors.size(); ++i) {
    auto support = i < diagnostic.spatialSupports.size() ? diagnostic.spatialSupports[i] : std::vector<QubitCoordinates>{};
    if (support.empty()) for (const auto& [q, cycles] : diagnostic.detectors[i]) support.push_back(q);
    std::sort(support.begin(), support.end());
    if (!checks.contains(support)) checks[support] = checks.size();
    columns.push_back(checks.at(support));
  }
  const std::set<std::uint64_t> flips(diagnostic.flips.begin(), diagnostic.flips.end());
  std::ofstream table(prefix.string() + "_syndromes.tsv");
  table << "detector\tcheck\tcycle\tdefect\tdata_support\n";
  double last = 1, first = -1;
  for (std::size_t i = 0; i < columns.size(); ++i) {
    const double cycle = i < diagnostic.executionCycles.size() && diagnostic.executionCycles[i]
        ? double(*diagnostic.executionCycles[i]) : double(i);
    last = std::max(last, cycle);
    first = first < 0 ? cycle : std::min(first, cycle);
    table << i << '\t' << columns[i] + 1 << '\t' << cycle << '\t' << flips.contains(i) << '\t';
    if (i < diagnostic.spatialSupports.size())
      for (const auto& q : diagnostic.spatialSupports[i]) table << '(' << CoordinateText(q) << ") ";
    table << '\n';
  }
  std::ofstream branches(prefix.string() + "_recovery.tsv");
  branches << "block\tsyndrome_mask\tprobability\tphysical_correction\n";
  std::map<QubitCoordinates, double> correctionProbability;
  std::map<std::size_t, double> identityProbability;
  const bool analytical = !diagnostic.recoveryBranches.empty();
  for (const auto& branch : diagnostic.recoveryBranches) {
    branches << branch.block << '\t' << branch.syndromeMask << '\t' << std::setprecision(17) << branch.probability << '\t';
    if (branch.correction.second.empty()) {
      branches << 'I';
      identityProbability[branch.block] += branch.probability;
    }
    for (const auto& [q, letter] : branch.correction.second) {
      branches << letter << '(' << CoordinateText(q) << ") ";
      correctionProbability[q] += branch.probability;
    }
    branches << '\n';
  }
  if (!analytical) {
    for (const auto& [q, letters] : diagnostic.predictedFlips)
      if (!letters.empty()) correctionProbability[q] = 1;
  }
  table.close(); branches.close();
  if (!table || !branches) throw std::runtime_error("Cannot write native diagnostic tables.");
  const auto foreground = ThemePlotColor("black", darkMode);
  const bool xChecks = diagnostic.detectors.front().family == DetectorFamily::XCheck;
  const std::string color = xChecks ? "#5599ee" : "#e8c547";
  std::ofstream out(prefix.string() + ".gnuplot");
  out << "set term " << PLOT_EXTENSIONS.at(extension) << " noenhanced"
      << (extension == "pdf" ? " size 14in,8in" : " size 1400,800")
      << " background rgb '" << ThemePlotColor("white", darkMode) << "'\nset output " << PlotText(prefix.string() + '.' + extension) << '\n';
  WriteGnuplotTheme(out, darkMode);
  out << "set multiplot\nset label 900 " << PlotText(title) << " at screen 0.5,0.965 center font ',18' tc rgb '" << foreground << "'\n"
      << "set origin 0,0.10\nset size 0.48,0.81\nset lmargin 10\nset rmargin 3\n"
      << "set title 'Measured syndrome history'\nset xlabel 'Stabilizer check' offset 0,0.7\nset ylabel 'Execution cycle' offset 2,0\n"
      << "set xrange [0.5:" << checks.size() + 0.5 << "]\nset yrange [" << first - 5 << ':' << last + 5 << "]\nset xtics 1\n"
      << "set key bottom outside horizontal textcolor rgb '" << foreground << "'\nset grid xtics lc rgb '" << ThemePlotColor("#cccccc", darkMode) << "' dt 2\n"
      << "plot " << PlotText(prefix.string() + "_syndromes.tsv") << " using 2:3 with points pt 6 ps 1.4 lc rgb '" << color << "' title 'Check readout', '' using 2:($4 == 1 ? $3 : 1/0) with points pt 7 ps 1.5 lc rgb '#ef6464' title 'Defect'\n"
      << "unset label 900\nunset grid\nset origin 0.48,0.10\nset size 0.52,0.81\nset lmargin 3\nset rmargin 3\n"
      << "set title " << PlotText(analytical ? "Terminal native recovery (analytical)" : "Native syndrome-lookup prediction")
      << "\nunset xlabel\nunset ylabel\nunset xtics\nunset ytics\nunset border\nunset key\nset size ratio -1\n";
  std::set<QubitCoordinates> data;
  for (const auto& region : description.topologyRegions) data.insert(region.boundary.begin(), region.boundary.end());
  double minX = 0, maxX = 0, minY = 0, maxY = 0;
  for (const auto& q : data) {
    const auto p = description.positions.at(q);
    minX = std::min(minX, p.first); maxX = std::max(maxX, p.first);
    minY = std::min(minY, p.second); maxY = std::max(maxY, p.second);
  }
  out << "set xrange [" << minX - 1 << ':' << maxX + 1 << "]\nset yrange [" << minY - 1.4 << ':' << maxY + 1 << "]\n";
  int arrow = 1, label = 1;
  for (const auto& [support, index] : checks) {
    std::pair<double, double> center{};
    for (const auto& q : support) {
      if (!description.positions.contains(q)) continue;
      center.first += description.positions.at(q).first / support.size();
      center.second += description.positions.at(q).second / support.size();
    }
    out << "set label " << label++ << ' ' << PlotText("C" + std::to_string(index + 1))
        << " at " << center.first << ',' << center.second << " center tc rgb '" << color << "'\n";
  }
  for (const auto& region : description.topologyRegions) {
    for (std::size_t i = 0; i < region.boundary.size(); ++i) {
      const auto a = description.positions.at(region.boundary[i]);
      const auto b = description.positions.at(region.boundary[(i + 1) % region.boundary.size()]);
      out << "set arrow " << arrow++ << " from " << a.first << ',' << a.second << " to " << b.first << ',' << b.second
          << " nohead lc rgb '" << color << "' lw 1\n";
    }
  }
  for (const auto& q : data) {
    const auto p = description.positions.at(q);
    out << "set label " << label++ << ' ' << PlotText("(" + CoordinateText(q) + ")") << " at " << p.first << ',' << p.second << " center offset 0,1.2 tc rgb '" << foreground << "'\n";
    if (correctionProbability.contains(q))
      out << "set label " << label++ << ' ' << PlotText(std::string(xChecks ? "Z" : "X") + (analytical ? ": " + VisibleNumber(100 * correctionProbability[q]) + "%" : " prediction"))
          << " at " << p.first << ',' << p.second << " center offset 0,-1.3 tc rgb '#65d6ba'\n";
  }
  std::string identity;
  for (const auto& [block, probability] : identityProbability)
    identity += "Block " + std::to_string(block) + ": I = " + VisibleNumber(100 * probability) + "%  ";
  if (!analytical) identity = correctionProbability.empty() ? "No returned correction in this check family." : "Returned Pauli labels; not additional quantum gates.";
  out << "set label 898 " << PlotText(identity) << " at screen 0.74,0.14 center font ',11' tc rgb '" << foreground << "'\n"
      << "set label 899 " << PlotText(analytical ? "Red: observed detector event. Green: terminal correction probability, not an executed gate."
          : description.encodingIdentifier.starts_with("Steane")
              ? "Red: observed detector event. Green: native syndrome-lookup prediction; final readout also uses Hamming correction."
              : "Red: observed detector event. Green: native decoder prediction, not an executed gate.")
      << " at screen 0.5,0.05 center font ',12' tc rgb '" << foreground << "'\n"
      << "set label 897 " << PlotText(analytical ? "The check families show separate marginals, not independent or joint outcomes. No matching edges are implied."
          : "This view reports the syndrome decoder output, not the complete readout-recovery computation. No matching edges are implied.")
      << " at screen 0.5,0.025 center font ',11' tc rgb '" << foreground << "'\n"
      << "plot '-' with points pt 7 ps 1.3 lc rgb '" << foreground << "', '-' with points pt 6 ps 3 lw 2 lc rgb '#65d6ba'\n";
  for (const auto& q : data) out << description.positions.at(q).first << ' ' << description.positions.at(q).second << '\n';
  out << "e\n";
  for (const auto& [q, probability] : correctionProbability) {
    if (description.positions.contains(q)) out << description.positions.at(q).first << ' ' << description.positions.at(q).second << '\n';
  }
  out << "e\nunset multiplot\nunset output\n";
  out.close();
  if (!out) throw std::runtime_error("Cannot write native diagnostic source.");
  RunRenderer("gnuplot " + ShellPath(prefix.string() + ".gnuplot") + " >" + ShellPath(prefix.string() + ".log") + " 2>&1", prefix.string() + '.' + extension);
}

void RenderDetectorLayers(const CircuitDiagramDescription& description,
    const DecoderDiagnostic& diagnostic, const std::filesystem::path& prefix,
    const std::string& title, const std::string& extension, bool darkMode, bool includeAllEdges) {
  if (diagnostic.detectors.empty()) return;
  const bool native = diagnostic.edges.empty();
  const bool steane = description.encodingIdentifier.starts_with("Steane");
  const bool groupRounds = native || steane;
  const bool explicitRounds = diagnostic.syndromeRounds.size() == diagnostic.detectors.size() &&
      std::all_of(diagnostic.syndromeRounds.begin(), diagnostic.syndromeRounds.end(),
          [](const auto& round) { return round.has_value(); });
  std::set<int> rounds;
  if (explicitRounds) for (const auto& round : diagnostic.syndromeRounds) rounds.insert(*round);
  struct Node { double x = 0, y = 0, cycle = 0; std::size_t layer = 0; };
  std::vector<Node> nodes(diagnostic.detectors.size());
  std::map<std::vector<QubitCoordinates>, std::vector<std::size_t>> histories;
  std::set<double> cycles;
  double minX = 0, maxX = 1, minY = 0, maxY = 1;
  for (const auto& [q, p] : description.positions) {
    minX = std::min(minX, p.first); maxX = std::max(maxX, p.first);
    minY = std::min(minY, p.second); maxY = std::max(maxY, p.second);
  }
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    auto support = i < diagnostic.spatialSupports.size() ? diagnostic.spatialSupports[i] : std::vector<QubitCoordinates>{};
    if (support.empty()) for (const auto& [q, times] : diagnostic.detectors[i]) support.push_back(q);
    std::sort(support.begin(), support.end());
    std::size_t count = 0;
    for (const auto& q : support) {
      if (!description.positions.contains(q)) continue;
      nodes[i].x += description.positions.at(q).first;
      nodes[i].y += description.positions.at(q).second;
      ++count;
    }
    if (!count) throw std::runtime_error("Detector layer has no resolved spatial support.");
    nodes[i].x /= count; nodes[i].y /= count;
    if (i >= diagnostic.executionCycles.size() || !diagnostic.executionCycles[i])
      throw std::runtime_error("Detector layers require resolved measurement cycles.");
    nodes[i].cycle = *diagnostic.executionCycles[i];
    cycles.insert(nodes[i].cycle);
    histories[support].push_back(i);
  }
  std::size_t layerCount = explicitRounds ? rounds.size() : groupRounds ? 0 : cycles.size();
  for (auto& [support, history] : histories) {
    std::sort(history.begin(), history.end(), [&](auto a, auto b) { return nodes[a].cycle < nodes[b].cycle; });
    if (groupRounds && !explicitRounds) {
      if (layerCount && layerCount != history.size()) throw std::runtime_error("Check histories have unequal round counts.");
      layerCount = history.size();
    }
    for (std::size_t j = 0; j < history.size(); ++j)
      nodes[history[j]].layer = explicitRounds
          ? std::distance(rounds.begin(), rounds.find(*diagnostic.syndromeRounds[history[j]]))
          : groupRounds ? j : std::distance(cycles.begin(), cycles.find(nodes[history[j]].cycle));
  }
  const double pitch = 4.6;
  const auto project = [&](double x, double y, std::size_t layer) {
    const double u = (x - minX) / (maxX - minX), v = (y - minY) / (maxY - minY);
    return std::pair<double, double>{8 * u + 1.3 * v, pitch * layer + 2.6 * v};
  };
  const auto at = [&](std::size_t i) { return project(nodes[i].x, nodes[i].y, nodes[i].layer); };
  const std::set<std::uint64_t> fired(diagnostic.flips.begin(), diagnostic.flips.end());
  std::ofstream table(prefix.string() + "_layers.tsv");
  table << "detector\tlayer\tcycle\tx\ty\tdefect\n";
  for (std::size_t i = 0; i < nodes.size(); ++i)
    table << i << '\t' << nodes[i].layer + 1 << '\t' << nodes[i].cycle << '\t' << nodes[i].x << '\t' << nodes[i].y << '\t' << fired.contains(i) << '\n';
  table.close();
  if (!table) throw std::runtime_error("Cannot write detector layer table.");
  std::ofstream out(prefix.string() + ".gnuplot");
  const auto fg = ThemePlotColor("black", darkMode);
  const auto faint = ThemePlotColor("#bbbbbb", darkMode);
  const auto edgeColor = ThemePlotColor("#888888", darkMode);
  const bool recovery = native && (!diagnostic.recoveryBranches.empty() || !diagnostic.predictedFlips.empty());
  const auto panels = layerCount + (recovery ? 1 : 0);
  const auto height = 100 + 215 * panels;
  // Size the surrounding canvas to the visible graph without rescaling its geometry.
  const auto boundaryPoint = [&](std::size_t i) {
    const bool xCheck = diagnostic.detectors[i].family == DetectorFamily::XCheck;
    const auto& n = nodes[i];
    const double x = xCheck ? n.x : (n.x < (minX + maxX) / 2 ? minX - .06 * (maxX-minX) : maxX + .06 * (maxX-minX));
    const double y = !xCheck ? n.y : (n.y < (minY + maxY) / 2 ? minY - .06 * (maxY-minY) : maxY + .06 * (maxY-minY));
    return project(x,y,n.layer);
  };
  double graphLeft = at(0).first, graphRight = graphLeft;
  const auto includePoint = [&](const auto& p) {
    graphLeft = std::min(graphLeft, p.first);
    graphRight = std::max(graphRight, p.first);
  };
  for (std::size_t i = 0; i < nodes.size(); ++i) includePoint(at(i));
  for (const auto& region : description.topologyRegions)
    for (const auto& q : region.boundary) {
      const auto p = description.positions.at(q);
      includePoint(project(p.first,p.second,0));
    }
  for (const auto& edge : diagnostic.edges)
    if (!edge.second && (includeAllEdges || edge.selected || !edge.operationLabels.empty())) includePoint(boundaryPoint(edge.first));
  if (recovery) {
    if (diagnostic.recoveryBranches.empty())
      for (const auto& [q, letters] : diagnostic.predictedFlips) if (!letters.empty()) {
        const auto p = description.positions.at(q); includePoint(project(p.first,p.second,0));
      }
    for (const auto& branch : diagnostic.recoveryBranches)
      for (const auto& [q, letter] : branch.correction.second) {
        const auto p = description.positions.at(q); includePoint(project(p.first,p.second,0));
      }
  }
  const double pixelsPerUnit = 1200.0 / 13.2;
  if (graphLeft == graphRight) { graphLeft -= 0.5; graphRight += 0.5; }
  const double sidePadding = 32, labelGap = 24;
  const double graphWidth = (graphRight - graphLeft) * pixelsPerUnit;
  const auto width = static_cast<unsigned>(std::ceil(sidePadding + graphWidth + labelGap + (recovery ? 230 : 150) + 20));
  const double labelX = graphRight + labelGap / pixelsPerUnit;
  out << "set term " << PLOT_EXTENSIONS.at(extension) << " noenhanced"
      << (extension == "pdf" ? " size " + VisibleNumber(width * 12.0 / 1250) + "in," + VisibleNumber(height / 100.0) + "in" : " size " + std::to_string(width) + ',' + std::to_string(height))
      << " background rgb '" << ThemePlotColor("white", darkMode) << "'\nset output " << PlotText(prefix.string() + '.' + extension) << '\n';
  WriteGnuplotTheme(out, darkMode);
  out << "unset border\nunset tics\nunset key\nset lmargin at screen " << sidePadding / width
      << "\nset rmargin at screen " << (sidePadding + graphWidth) / width << "\nset bmargin at screen " << 24.0 / height
      << "\nset tmargin at screen " << 1 - 82.0 / height << '\n'
      << "set xrange [" << graphLeft << ':' << graphRight << "]\nset yrange [-0.6:" << pitch * (panels - 1) + 3.0 << "]\n"
      << "set label 900 " << PlotText(title + (diagnostic.singleFaultLift ? " | single-fault lift" : "")) << " at screen 0.5," << 1 - 25.0 / height << " center tc rgb '" << fg << "' font ',18'\n"
      << "set label 901 " << PlotText(native ? "White: no detector flip | Red: defect | Green: correction"
          : steane ? "White: no detector flip | Red: defect | Green: selected path"
          : "White: no detector flip | Red: defect | Green: correction | Yellow: boundary") << " at screen 0.5," << 1 - 55.0 / height << " center tc rgb '" << fg << "' font ',13'\n";
  int arrow = 1, label = 1;
  const auto line = [&](auto a, auto b, const std::string& color, double width, int dash) {
    out << "set arrow " << arrow++ << " from " << a.first << ',' << a.second << " to " << b.first << ',' << b.second
        << " nohead lc rgb '" << color << "' lw " << width << " dt " << dash << " back\n";
  };
  for (std::size_t layer = 0; layer < panels; ++layer) {
    for (const auto& region : description.topologyRegions)
      for (std::size_t j = 0; j < region.boundary.size(); ++j) {
        const auto a = description.positions.at(region.boundary[j]);
        const auto b = description.positions.at(region.boundary[(j + 1) % region.boundary.size()]);
        line(project(a.first,a.second,layer), project(b.first,b.second,layer), faint, 0.8, 1);
      }
    double first = 1e30, last = -1;
    for (const auto& node : nodes) if (node.layer == layer) { first = std::min(first,node.cycle); last = std::max(last,node.cycle); }
    const int round = explicitRounds && layer < layerCount ? *std::next(rounds.begin(), layer) : int(layer);
    const auto heading = layer == layerCount
        ? (diagnostic.recoveryBranches.empty() ? "Native recovery prediction" : "Terminal recovery marginal")
        : explicitRounds && round < 0 ? "Preparation"
        : (groupRounds ? "Round " : "Detector layer ") + std::to_string(round + 1);
    const auto subheading = layer == layerCount
        ? (diagnostic.recoveryBranches.empty() ? "Sampled syndrome lookup" : "Analytical recovery probability")
        : "cycle " + VisibleNumber(first) + (last == first ? "" : " - " + VisibleNumber(last));
    out << "set label " << label++ << ' ' << PlotText(heading) << " at " << labelX << ',' << pitch * layer + 1.8 << " tc rgb '" << fg << "' font ',13'\n";
    out << "set label " << label++ << ' ' << PlotText(subheading) << " at " << labelX << ',' << pitch * layer + 1.35 << " tc rgb '" << fg << "' font ',10'\n";
    if (layer == layerCount)
      out << "set label " << label++ << " 'Virtual; not a measured layer' at " << labelX << ',' << pitch * layer + 0.95 << " tc rgb '" << fg << "' font ',10'\n";
  }
  if (native) {
    for (const auto& [support, history] : histories)
      for (std::size_t j = 1; j < history.size(); ++j) line(at(history[j-1]), at(history[j]), edgeColor, 1.3, 2);
    for (std::size_t i = 0; i < nodes.size(); ++i)
      for (std::size_t j = i + 1; j < nodes.size(); ++j) {
        if (nodes[i].layer != nodes[j].layer) continue;
        const auto& a = diagnostic.spatialSupports.at(i); const auto& b = diagnostic.spatialSupports.at(j);
        if (std::any_of(a.begin(), a.end(), [&](const auto& q) { return std::find(b.begin(),b.end(),q) != b.end(); }))
          line(at(i), at(j), edgeColor, 1.5, 1);
      }
  } else {
    for (const bool selected : {false, true}) for (const auto& edge : diagnostic.edges) {
      if (edge.selected != selected) continue;
      auto a = at(edge.first), b = a;
      if (edge.second) {
        b = at(*edge.second);
        if (!includeAllEdges && !selected && nodes[edge.first].layer != nodes[*edge.second].layer &&
            (nodes[edge.first].x != nodes[*edge.second].x || nodes[edge.first].y != nodes[*edge.second].y)) continue;
      } else {
        // Artificial fallback edges have no physical cause and need not crowd the
        // overview. A selected fallback is still shown; no decoder decision is hidden.
        if (!includeAllEdges && !selected && edge.operationLabels.empty()) continue;
        b = boundaryPoint(edge.first);
        out << "set label " << label++ << " '' at " << b.first << ',' << b.second
            << " center point pt " << (steane ? 6 : 7) << " ps 1.2 lc rgb '"
            << (steane ? edgeColor : "#e8c547") << "' front\n";
      }
      line(a, b, selected ? "#65d6a0" : edgeColor, selected ? 3.8 : 1.15, selected || edge.second ? 1 : 2);
    }
  }
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const auto p = at(i);
    const std::string coordinate = "(" + VisibleNumber(std::round(nodes[i].x * 100) / 100) + "," + VisibleNumber(std::round(nodes[i].y * 100) / 100) + ")";
    out << "set label " << label++ << ' ' << PlotText(coordinate) << " at " << p.first << ',' << p.second
        << " center offset 0,-1 font ',8' tc rgb '" << fg << "' front\n";
  }
  if (recovery) {
    std::map<QubitCoordinates, double> targets;
    for (const auto& branch : diagnostic.recoveryBranches)
      for (const auto& [q, letter] : branch.correction.second) targets[q] += branch.probability;
    if (diagnostic.recoveryBranches.empty()) for (const auto& [q, letters] : diagnostic.predictedFlips) if (!letters.empty()) targets[q] = 1;
    for (const auto& [q, probability] : targets) {
      const auto physical = description.positions.at(q), p = project(physical.first, physical.second, layerCount);
      out << "set label " << label++ << ' ' << PlotText(std::string(diagnostic.detectors.front().family == DetectorFamily::XCheck ? "Z(" : "X(") + CoordinateText(q) + ")" +
          (diagnostic.recoveryBranches.empty() ? " prediction" : "  " + VisibleNumber(probability * 100) + "%"))
          << " at " << p.first << ',' << p.second << " point pt 7 ps 1.8 lc rgb '#65d6a0' tc rgb '#65d6a0' offset 0,1 front center\n";
    }
    if (targets.empty()) out << "set label " << label++ << " 'Identity recovery (100%)' at 4," << pitch * layerCount + 1 << " center tc rgb '#65d6a0'\n";
  }
  out << "plot '-' with points pt 7 ps " << (native ? 1.75 : 1.15) << " lc rgb '" << fg << "', '-' with points pt 7 ps " << (native ? 1.9 : 1.6) << " lc rgb '#ef6464'\n";
  for (std::size_t i = 0; i < nodes.size(); ++i) out << at(i).first << ' ' << at(i).second << '\n';
  out << "e\n";
  for (const auto i : fired) out << at(i).first << ' ' << at(i).second << '\n';
  out << "e\nunset output\n"; out.close();
  if (!out) throw std::runtime_error("Cannot write detector layer source.");
  RunRenderer("gnuplot " + ShellPath(prefix.string() + ".gnuplot") + " >" + ShellPath(prefix.string() + ".log") + " 2>&1", prefix.string() + '.' + extension);
}

void RenderDecoderDiagnostics(const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace, const std::filesystem::path& directory,
    const std::string& caption, const std::string& extension, bool darkMode) {
  for (const auto& [decoder, original] : trace.decoders) {
    if (original.detectors.empty()) continue;
    // Baseline diagnostics must not masquerade as a selected decoder's recovery.
    if (!trace.expectations.empty() && !trace.expectations.contains(decoder)) continue;
    std::filesystem::create_directories(directory);
    std::ofstream predictions(directory / ("decoding_" + FilesystemPathSanitizer(decoder) + "_predictions.tsv"));
    predictions << (original.edges.empty() ? "physical_coordinate\trecovery_paulis\n"
        : "logical_coordinate\tparity_tags\n");
    for (const auto& [q, letters] : original.predictedFlips) {
      predictions << CoordinateText(q) << '\t';
      for (const auto letter : letters) predictions << letter;
      predictions << '\n';
    }
    predictions.close();
    if (!predictions) throw std::runtime_error("Cannot write decoder prediction table.");
    // Retain the established combined matching export for compatibility.
    if (!original.edges.empty()) {
      auto combined = trace; combined.decoders = {{decoder, original}};
      RenderDecodingGraph(description, combined, directory, caption, extension, darkMode);
    }
    for (const auto family : {DetectorFamily::XCheck, DetectorFamily::ZCheck, DetectorFamily::Generic}) {
      DecoderDiagnostic part;
      part.singleFaultLift = original.singleFaultLift;
      std::map<std::size_t, std::size_t> remap;
      for (std::size_t i = 0; i < original.detectors.size(); ++i) {
        if (original.detectors[i].family != family) continue;
        remap[i] = part.detectors.size();
        part.detectors.push_back(original.detectors[i]);
        part.executionCycles.push_back(i < original.executionCycles.size() ? original.executionCycles[i] : std::nullopt);
        part.syndromeRounds.push_back(i < original.syndromeRounds.size() ? original.syndromeRounds[i] : std::nullopt);
        part.spatialSupports.push_back(i < original.spatialSupports.size() ? original.spatialSupports[i] : std::vector<QubitCoordinates>{});
      }
      if (part.detectors.empty()) continue;
      for (const auto i : original.flips) if (remap.contains(i)) part.flips.push_back(remap.at(i));
      for (const auto& edge : original.edges) {
        if (!remap.contains(edge.first)) continue;
        if (edge.second && !remap.contains(*edge.second))
          throw std::runtime_error("Cannot split a decoder edge spanning different check families.");
        auto copy = edge; copy.first = remap.at(edge.first);
        if (edge.second) copy.second = remap.at(*edge.second);
        part.edges.push_back(copy);
      }
      for (const auto& branch : original.recoveryBranches) if (branch.family == family) part.recoveryBranches.push_back(branch);
      for (const auto& [q, letters] : original.predictedFlips)
        for (const auto letter : letters)
          if (family == DetectorFamily::Generic || letter == 'Y' ||
              (family == DetectorFamily::XCheck && letter == 'Z') ||
              (family == DetectorFamily::ZCheck && letter == 'X')) part.predictedFlips[q].push_back(letter);
      const std::string suffix = family == DetectorFamily::XCheck ? "XCheck" : family == DetectorFamily::ZCheck ? "ZCheck" : "Generic";
      const std::string name = decoder + "_" + suffix;
      if (original.edges.empty()) {
        RenderNativeSyndromes(description, part, directory / ("decoding_" + FilesystemPathSanitizer(name) + "_recovery"),
            description.encodingIdentifier + " | " + decoder + " | " + suffix + (family == DetectorFamily::XCheck ? " (detects Z errors)" : " (detects X errors)"), extension, darkMode);
      }
      if (family != DetectorFamily::Generic)
        RenderDetectorLayers(description, part, directory / ("decoding_" + FilesystemPathSanitizer(name)),
            description.encodingIdentifier + " | " + decoder + " | " + suffix, extension, darkMode);
      if (family != DetectorFamily::Generic && !original.edges.empty())
        RenderDetectorLayers(description, part, directory / ("decoding_" + FilesystemPathSanitizer(name) + "_full"),
            description.encodingIdentifier + " | " + decoder + " | " + suffix + " | full connectivity", extension, darkMode, true);
    }
  }
}

void RenderCircuitTrace(
    const CircuitDiagramDescription& description, const CircuitExecutionTrace& trace, const std::filesystem::path& directory, std::size_t occurrences, std::size_t repetitions, const std::string& source, const std::string& plotExtension, bool darkMode) {
  std::filesystem::create_directories(directory);
  const std::string caption = description.circuitConfig + " | " + description.encodingIdentifier + "\nsource: " + source + " | execution: " +
      (trace.accepted ? "accepted" : "rejected") +
      (trace.configurationAveraged ? " | result: conditional configuration average; pictured history: seeded reference" : "") +
      (trace.seed ? " | seed " + std::to_string(*trace.seed) : "") +
      (repetitions > 1 ? " | occurrences " + std::to_string(occurrences) + "/" + std::to_string(repetitions) : "");
  WriteCircuitTex(description, trace, directory / "circuit.tex", caption, darkMode);
  const auto command = "cd " + ShellPath(directory) + " && pdflatex -interaction=nonstopmode -halt-on-error circuit.tex >renderer.log 2>&1 && pdflatex -interaction=nonstopmode -halt-on-error circuit.tex >>renderer.log 2>&1";
  RunRenderer(command, directory / "circuit.pdf");
  RenderTopology(description, trace, directory, caption, plotExtension, darkMode);
  RenderDecoderDiagnostics(description, trace, directory, caption, plotExtension, darkMode);
}

void RenderConceptualCircuit(
    const CircuitDiagramDescription& description, const std::filesystem::path& directory, bool darkMode) {
  CircuitExecutionTrace trace;
  trace.conceptual = true;
  trace.circuitConfig = description.circuitConfig;
  trace.execution.operations = description.conceptualOperations;
  if (trace.execution.operations.empty()) {
    std::uint64_t firstCycle = 0;
    for (const auto& batch : description.batches) {
      const auto depth = MaxDepth(batch);
      for (std::size_t cycle = 0; cycle < depth; ++cycle) {
        for (const auto& layout : batch) {
          if (cycle >= layout.size()) {
            continue;
          }
          for (const auto& [label, qubits] : layout[cycle]) {
            trace.execution.operations.push_back({firstCycle + cycle, label, qubits, false, 0});
          }
        }
      }
      firstCycle += depth;
    }
  }
  std::uint64_t endCycle = 0;
  for (const auto& operation : trace.execution.operations) {
    endCycle = std::max(endCycle, operation.cycle + 1);
  }
  for (const auto& instruction : description.readout) {
    for (const auto& [label, targets] : instruction) {
      trace.execution.operations.push_back({endCycle, label, targets, true, 0});
    }
    ++endCycle;
  }
  if (!description.recoveryWires.empty()) {
    trace.execution.operations.push_back({endCycle++, "R(s)", description.recoveryWires, true, 0});
    trace.notes.push_back("R(s) is a classical recovery/readout interpretation; no extra physical gate is implied.");
  }
  for (const auto& site : description.noiseSites) {
    auto cycle = site.location.cycleIndex;
    if (!description.noisyCyclePositions.empty()) {
      cycle = description.noisyCyclePositions.at(cycle);
    }
    trace.execution.operations.push_back({cycle, site.label, site.location.qubits, false, site.placement == NoisePlacement::before ? -1 : 1});
  }
  std::stable_sort(trace.execution.operations.begin(), trace.execution.operations.end(), [](const auto& first, const auto& second) {
    return std::tie(first.cycle, first.faultSlot) < std::tie(second.cycle, second.faultSlot);
  });
  trace.execution.endCycle = endCycle;
  std::filesystem::create_directories(directory);
  WriteCircuitTex(description, trace, directory / "circuit.tex", description.circuitConfig + " | " + description.encodingIdentifier + " | conceptual circuit", darkMode);
  RunRenderer("cd " + ShellPath(directory) + " && pdflatex -interaction=nonstopmode -halt-on-error circuit.tex >renderer.log 2>&1 && pdflatex -interaction=nonstopmode -halt-on-error circuit.tex >>renderer.log 2>&1",
      directory / "circuit.pdf");
}
