////////////////////////////////////////////////////////////
/// @file CircuitTrace.cpp
/// @brief Saved-trial replay, execution-record identity, and circuit, topology, and decoder rendering.
///
/// Connects saved-trial selection and seeded replay to circuit visualization
/// bundles. Execution records, shared animation layers and decoder diagnostics
/// preserve trial provenance without rerunning the experiment sampling stage.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "CircuitTrace.hpp"

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Utility/CircuitLayout.hpp>
#include <Simulation/Utility/Process.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <execution>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <syncstream>

#include "CircuitVisualization.hpp"
#include "VisualizationHelpers.hpp"

////////////////////////////////////////////////////////////
/// @brief Significant digits of numbers in trajectory keys and plot coordinates.
////////////////////////////////////////////////////////////
static constexpr int CIRCUIT_TRACE_VISIBLE_DIGITS = 6;

////////////////////////////////////////////////////////////
/// @brief Largest gap, in circuit drawing units, between live-wire intervals that are drawn as one segment.
////////////////////////////////////////////////////////////
static constexpr double CIRCUIT_TRACE_WIRE_JOIN_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Longest gate label drawn in an ordinary gate box; longer labels widen their column like atomic blocks.
////////////////////////////////////////////////////////////
static constexpr std::size_t CIRCUIT_TRACE_GATE_LABEL_LENGTH = 4;

////////////////////////////////////////////////////////////
/// @brief Digits in the zero-padded frame number of topology frame file names.
////////////////////////////////////////////////////////////
static constexpr int CIRCUIT_TRACE_FRAME_NUMBER_DIGITS = 6;

////////////////////////////////////////////////////////////
/// @brief Straight segments that approximate the semicircle drawn for a weight-two boundary face.
////////////////////////////////////////////////////////////
static constexpr int CIRCUIT_TRACE_SEMICIRCLE_SEGMENTS = 32;

////////////////////////////////////////////////////////////
/// @brief Line that separates the setup of a decoder plot source from its frame drawing.
////////////////////////////////////////////////////////////
static constexpr std::string_view CIRCUIT_TRACE_FRAME_MARKER = "# FRAME\n";

////////////////////////////////////////////////////////////
/// @brief Starting value of the earliest-cycle search in a detector layer, above every execution cycle.
////////////////////////////////////////////////////////////
static constexpr double CIRCUIT_TRACE_CYCLE_SEARCH_START = 1e30;

////////////////////////////////////////////////////////////
/// @brief Scale that rounds detector coordinate labels to hundredths.
////////////////////////////////////////////////////////////
static constexpr int CIRCUIT_TRACE_COORDINATE_LABEL_SCALE = 100;

////////////////////////////////////////////////////////////
/// @brief Bytes in the size prefix that starts every stored trial frame; no frame is shorter.
////////////////////////////////////////////////////////////
static constexpr std::uint64_t CIRCUIT_TRACE_FRAME_SIZE_PREFIX_BYTES = 8;

////////////////////////////////////////////////////////////
/// @brief Stream buffer size, in bytes, for reading stored trial files.
////////////////////////////////////////////////////////////
static constexpr std::size_t CIRCUIT_TRACE_RECORD_READ_BUFFER_BYTES = 1024 * 1024;

////////////////////////////////////////////////////////////
/// @brief Largest difference between a replayed and a saved trial expectation that still counts as a match.
////////////////////////////////////////////////////////////
static constexpr double CIRCUIT_TRACE_REPLAY_EXPECTATION_TOLERANCE = 1e-10;

std::string VisibleNumber(double value) {
  std::ostringstream text;
  text << std::setprecision(CIRCUIT_TRACE_VISIBLE_DIGITS) << value;
  return text.str();
}

std::string CoordinateText(const QubitCoordinates& qubit) {
  std::ostringstream text;
  for (std::size_t i = 0; i < qubit.size(); ++i) {
    if (i) {
      text << ',';
    }
    text << qubit[i];
  }
  return text.str();
}

void RequireAnimationEncoder() {
  static const bool available = (RunShellCommand("ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libx264") == 0);
  if (!available) {
    throw std::runtime_error("Circuit animations require FFmpeg with the libx264 encoder for MP4 output.");
  }
}

std::string PlotText(const std::string& text) {
  std::string result = "\"";
  for (const char c : text) {
    if (c == '\n') {
      result += "\\n";
      continue;
    }
    if (c == '\\' || c == '"') {
      result += '\\';
    }
    result += ((c == '\r') ? ' ' : c);
  }
  return result + "\"";
}

std::string CircuitTrajectoryKey(const CircuitExecutionTrace& trace) {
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
    for (const auto& [qubit, letter] :
         std::map<QubitCoordinates, char>(control.correction.second.begin(), control.correction.second.end())) {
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

std::string MeasurementText(const SimulatorBase::ExecutionMeasurement& measurement) {
  const double probability = measurement.probability;
  const int decimals = ((probability > 0) ? std::max(1, 1 - int(std::floor(std::log10(probability)))) : 1);
  std::ostringstream out;
  out << std::fixed << std::setprecision(decimals) << probability;
  auto text = out.str();
  while (text.size() > 2 && text.back() == '0' && text[text.size() - 2] != '.') {
    text.pop_back();
  }
  return std::string((measurement.eigenvalue < 0) ? "-1" : "+1") + " : " + text;
}

std::size_t GHZResetArity(const std::string& label) {
  return (label.size() == 5 && label.starts_with("RGHZ") && label[4] >= '2' && label[4] <= '9')
      ? static_cast<std::size_t>(label[4] - '0')
      : 0;
}

CircuitLayout FaultInsetLayout(const SimulatorBase::ExecutionOperation& operation) {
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
      const bool expandable =
          (label != "I" && label != "SWAP" &&
           (CLIFFORD_PRIMITIVE_EXECUTION_EXPANSIONS_ALL_QUBITS.contains(label) ||
            TWO_QUBIT_OPERATIONS.contains(label)));
      const auto primitives =
          (expandable ? ExpandCliffordOperationToPrimitiveExecutionLayout(label, targets)
                      : CircuitLayout{{{label, targets}}});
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

void WriteFaultInset(
    std::ostream& out,
    const CircuitLayout& layout,
    const SimulatorBase::ExecutionOperation& operation,
    const std::map<QubitCoordinates, std::size_t>& rows,
    const CircuitGlyph& glyph,
    double x) {
  const double halfWidth = 0.36 * (layout.size() - 1) + 0.35;
  out << "% Fault inset: " << operation.label << '\n'
      << "\\draw[draw=red!80!black,fill=red!8!fsBackground,decorate,decoration={zigzag,segment "
         "length=3pt,amplitude=0.6pt}] ("
      << x - halfWidth << ',' << glyph.top - 0.35 << ") rectangle (" << x + halfWidth << ',' << glyph.bottom + 0.35
      << ");\n";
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
          out << ((q % 2 == 0) ? "\\node[circle,fill=fsForeground,inner sep=1.6pt]"
                               : "\\node[circle,draw,fill=fsBackground,inner sep=1pt]")
              << " at (" << innerX << ',' << row << ") {" << ((q % 2 == 0) ? "" : "$+$") << "};\n";
        } else if (label == "SWAP") {
          out << "\\node at (" << innerX << ',' << row << ") {$\\times$};\n";
        } else {
          out << "\\node[draw,fill=fsBackground,inner sep=1.5pt] at (" << innerX << ',' << row << ") {"
              << EscapeLatex(label) << "};\n";
        }
      }
    }
  }
}

std::string WriteCircuitTex(
    const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace,
    const std::filesystem::path& path,
    const std::string& caption,
    bool darkMode) {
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
    const std::size_t count =
        ((faultInsets.contains(i) || op.faultSlot)                                    ? op.qubits.size()
             : ghzArity                                                               ? ghzArity
             : (TWO_QUBIT_OPERATIONS.contains(op.label) && op.qubits.size() % 2 == 0) ? 2
                                                                                      : 1);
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
          if (!measurement.reset && !matchedMeasurements.contains(m) && op.label.starts_with('M') &&
              measurement.cycle == op.cycle && measurement.qubit == op.qubits[q] &&
              (op.label.size() == 1 || op.label[1] == measurement.basis)) {
            glyph.measurement = m;
            matchedMeasurements.insert(m);
            break;
          }
        }
        for (std::size_t k = 0; op.ideal && k < trace.controls.size(); ++k) {
          const auto& control = trace.controls[k];
          if (!matchedControls.contains({k, op.qubits[q]}) &&
              !trace.execution.measurements.at(control.measurement).reset && control.cycle == op.cycle &&
              control.correction.second.contains(op.qubits[q]) &&
              op.label == std::string(1, control.correction.second.at(op.qubits[q]))) {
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
      while (column < columns.size() &&
             std::any_of(
                 columns[column].begin(),
                 columns[column].end(),
                 [&](const auto& existing) {
                   return glyph.control || existing.control ||
                       std::max(glyph.top, existing.top) <= std::min(glyph.bottom, existing.bottom);
                 })) {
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
        active[row] = (!(op.label == "RX" || op.label == "RY" || op.label == "RZ"));
        initialized[row] = true;
      }
    }
  }
  std::ostringstream out;
  auto provenance = caption;
  std::replace(provenance.begin(), provenance.end(), '\n', ' ');
  out << "% " << EscapeLatex(provenance) << "\n"
      << "\\documentclass[multi=circuitpage,border=4mm]{standalone}\n\\usepackage{tikz}\n\\usetikzlibrary{arrows.meta,"
         "decorations.pathmorphing}\n"
      << "\\pgfdeclarelayer{wires}\n\\pgfsetlayers{wires,main}\n"
      << "\\newenvironment{circuitpage}{}{}\n\\newdimen\\circuitwidth\n\\circuitwidth=0pt\n\\newbox\\circuitbox\n";
  WriteLatexTheme(out, darkMode);
  out << "\\begin{document}\n";
  constexpr double pageContentWidth = 24.0;
  std::size_t pageCount = 0;
  std::set<std::size_t> previousMeasurements;
  for (std::size_t first = 0; first < std::max(std::size_t{1}, columns.size());) {
    auto end = first;
    std::vector<double> positions;
    std::vector<double> edges{0.5};
    double lastHalfWidth = 0.0;
    for (std::size_t c = first; c < columns.size(); ++c) {
      const bool swapOnly = std::all_of(columns[c].begin(), columns[c].end(), [&](const auto& glyph) {
        return glyph.count == 2 && operations[glyph.operation].label == "SWAP" &&
            !operations[glyph.operation].faultSlot;
      });
      double halfWidth = 0.5;
      double innerHalfWidth = (swapOnly ? 0.18 : 0.35);
      for (const auto& glyph : columns[c]) {
        if (!faultInsets.contains(glyph.operation) &&
            (GHZResetArity(operations[glyph.operation].label) ||
             operations[glyph.operation].label.size() > CIRCUIT_TRACE_GATE_LABEL_LENGTH)) {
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
          innerHalfWidth = std::max(innerHalfWidth, (sourceRow < glyph.top) ? 0.5 : 0.8);
        }
        if (glyph.measurement) {
          // Conservative scriptsize numeric-character width plus padding on both sides of the label.
          const double labelHalfWidth =
              0.065 * MeasurementText(trace.execution.measurements.at(*glyph.measurement)).size() + 0.12;
          halfWidth = std::max(halfWidth, labelHalfWidth);
          innerHalfWidth = std::max(innerHalfWidth, labelHalfWidth);
        }
        if (faultInsets.contains(glyph.operation)) {
          const double insetHalfWidth = 0.36 * (faultInsets.at(glyph.operation).size() - 1) + 0.55;
          halfWidth = std::max(halfWidth, insetHalfWidth);
          innerHalfWidth = std::max(innerHalfWidth, insetHalfWidth);
        }
      }
      const double x = edges.back() + ((c == first || boundaries.contains(c)) ? halfWidth : innerHalfWidth);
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
    out << "\\setbox" << box << "=\\hbox{\n" << CIRCUIT_PICTURE_START << '\n';
    std::vector<std::vector<std::pair<double, double>>> wireIntervals(rows.size());
    const auto Wire = [&](std::size_t row, double start, double finish) {
      auto& intervals = wireIntervals[row];
      if (!intervals.empty() && std::abs(intervals.back().second - start) < CIRCUIT_TRACE_WIRE_JOIN_TOLERANCE) {
        intervals.back().second = finish;
      } else {
        intervals.emplace_back(start, finish);
      }
    };
    for (const auto& [qubit, row] : rows) {
      out << "\\node[anchor=east] at (0," << row << ") {(" << EscapeLatex(CoordinateText(qubit)) << ")};\n";
      if (active[row]) {
        Wire(row, 0, 0.5);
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
          reset[row] = (!op.faultSlot && (op.label == "RX" || op.label == "RY" || op.label == "RZ"));
          measured[row] = (!op.faultSlot && op.label.starts_with('M'));
        }
      }
      auto after = active;
      for (std::size_t row = 0; row < rows.size(); ++row) {
        after[row] = (reset[row] || (active[row] && !measured[row]));
      }
      for (const auto& glyph : columns[c]) {
        if (glyph.count == 2 && operations[glyph.operation].label == "SWAP" && !operations[glyph.operation].faultSlot) {
          const bool wasActive = after[glyph.top];
          after[glyph.top] = after[glyph.bottom];
          after[glyph.bottom] = wasActive;
        }
      }
      // Merge only touching live-wire intervals; gates remain on the foreground layer.
      for (std::size_t row = 0; row < rows.size(); ++row) {
        if (active[row]) {
          Wire(row, edges.at(c - first), x);
        }
        active[row] = after[row];
        if (active[row]) {
          Wire(row, x, edges.at(c - first + 1));
        }
      }
      for (const auto& glyph : columns[c]) {
        const auto& op = operations[glyph.operation];
        if (faultInsets.contains(glyph.operation)) {
          WriteFaultInset(out, faultInsets.at(glyph.operation), op, rows, glyph, x);
          continue;
        }
        const std::string color = (op.faultSlot ? "red!80!black" : op.ideal ? "fsMuted" : "fsForeground");
        const std::string style =
            "draw=" + color + ((op.ideal && !op.faultSlot) ? ",dashed,fill=fsPanel" : ",fill=fsBackground");
        if (GHZResetArity(op.label) || (op.faultSlot && glyph.count > 1)) {
          out << (GHZResetArity(op.label) ? "% Atomic GHZ reset block\n" : "% Atomic channel block\n") << "\\node["
              << style << ",inner sep=1.5pt,minimum height=" << 0.95 * (glyph.bottom - glyph.top) + 0.32 << "cm] (g"
              << glyph.operation << "q" << glyph.target << ") at (" << x << ',' << (glyph.top + glyph.bottom) / 2.0
              << ") {" << EscapeLatex(op.label) << "};\n";
          continue;
        }
        const bool controlled =
            (glyph.count == 2 && (op.label == "CX" || op.label == "CNOT" || op.label == "CY" || op.label == "CZ"));
        if (glyph.count == 2) {
          out << "\\draw[" << color << (op.ideal ? ",dashed" : "") << "] (" << x << ',' << glyph.top << ") -- (" << x
              << ',' << glyph.bottom << ");\n";
        }
        for (std::size_t q = glyph.target; q < glyph.target + glyph.count; ++q) {
          const auto row = rows.at(op.qubits[q]);
          const std::string node = "g" + std::to_string(glyph.operation) + "q" + std::to_string(q);
          if (controlled && q == glyph.target) {
            out << "\\node[circle," << style << ",inner sep=1.6pt,fill=" << color << "] (" << node << ") at (" << x
                << ',' << row << ") {};\n";
          } else if (controlled && (op.label == "CX" || op.label == "CNOT")) {
            out << "\\node[circle," << style << ",inner sep=1pt] (" << node << ") at (" << x << ',' << row
                << ") {$+$};\n";
          } else if (glyph.count == 2 && op.label == "SWAP") {
            out << "\\node[text=" << color << "] (" << node << ") at (" << x << ',' << row << ") {$\\times$};\n";
          } else {
            out << "\\node[" << style << ",inner sep=1.5pt] (" << node << ") at (" << x << ',' << row << ") {"
                << ((trace.conceptual && op.faultSlot) ? "$" + op.label + "$"
                                                       : EscapeLatex(controlled ? op.label.substr(1) : op.label))
                << "};\n";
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
            if (visibleMeasurements.contains(control.measurement) ||
                previousMeasurements.contains(control.measurement)) {
              out << "\\draw[double=fsBackground,double distance=0.6pt,line "
                     "width=0.6pt,blue!60!black,preaction={draw=fsBackground,line width=2.6pt}] ";
              if (visibleMeasurements.contains(control.measurement)) {
                out << "(m" << control.measurement << ')';
              } else {
                out << "(0.5," << sourceRow << ')';
              }
              if (sourceRow < row) {
                out << " -- (" << x << ',' << sourceRow << ") -- (" << node << ".north);\n";
              } else {
                out << " -- (" << x - 0.55 << ',' << sourceRow << ") -- (" << x - 0.55 << ',' << row - 0.45 << ") -- ("
                    << x << ',' << row - 0.45 << ") -- (" << node << ".north);\n";
              }
            }
          }
          if (trace.conceptual && op.label == "Q(m)" && q == 0) {
            out << "\\node[draw,dashed,fill=fsBackground] (register" << glyph.operation << ") at (" << x << ','
                << rows.size() + 1 << ") {Bell register};\n"
                << "\\draw[double=fsBackground,blue!60!black,-{Stealth}] (register" << glyph.operation << ".north) -- ("
                << node << ".south);\n";
          }
          if (trace.conceptual && op.label.starts_with('M') && q == 0 &&
              description.conceptualConditions.contains(op.cycle)) {
            out << "\\node[draw,dashed,fill=fsBackground,align=left,text width=5cm,anchor=north] at (" << x << ','
                << rows.size() + 1 << ") {" << EscapeLatex(description.conceptualConditions.at(op.cycle)) << "};\n";
          }
        }
      }
    }
    if (!trace.conceptual && !trace.accepted && end == columns.size()) {
      out << "\\node[anchor=west,text=red!80!black] at (" << edges.back() + 0.1 << ',' << rows.size()
          << ") {Rejected};\n";
    }
    if (end == columns.size() &&
        ((!trace.expectations.empty() && !trace.decoders.empty()) ||
         (trace.conceptual && !description.recoveryWires.empty()))) {
      out << "\\begin{scope}[shift={(0," << rows.size() + 1.5
          << ")},every node/.style={draw,align=center,font=\\small,anchor=west}]\n"
          << "\\node (m) at (0,0) {Measurement\\\\register};\n"
          << "\\node (s) at (4,0) {Syndrome /\\\\detector processing};\n"
          << "\\node (d) at (8,0) {Decoder};\n"
          << "\\node[dashed,draw=fsMuted] (r) at (12,0) {R(s)};\n"
          << "\\draw[double=fsBackground,->] (m.east)--(s.west);\\draw[double=fsBackground,->] "
             "(s.east)--(d.west);\\draw[double=fsBackground,->] (d.east)--(r.west);\n\\end{scope}\n";
    }
    out << "\\begin{pgfonlayer}{wires}\n";
    for (std::size_t row = 0; row < wireIntervals.size(); ++row) {
      if (wireIntervals[row].empty()) {
        continue;
      }
      out << "\\draw[fsWire] ";
      for (const auto& [start, finish] : wireIntervals[row]) {
        out << '(' << start << ',' << row << ") -- (" << finish << ',' << row << ") ";
      }
      out << ";\n";
    }
    out << "\\end{pgfonlayer}\n";
    // Ship each picture to a Portable Document Format (PDF) form immediately, releasing its TeX box. Only
    // form identifiers remain while we determine the common output-page width.
    out << "\\end{tikzpicture}}\n\\ifdim\\wd" << box << ">\\circuitwidth\\circuitwidth=\\wd" << box << "\\fi\n"
        << "\\immediate\\pdfxform" << box << '\n'
        << "\\expandafter\\xdef\\csname circuitform" << pageCount++ << "\\endcsname{\\the\\pdflastxform}\n";
    previousMeasurements.insert(visibleMeasurements.begin(), visibleMeasurements.end());
    first = std::max(end, first + 1);
  }
  for (std::size_t page = 0; page < pageCount; ++page) {
    out << "\\begin{circuitpage}\\hbox to \\circuitwidth{\\pdfrefxform\\csname circuitform" << page
        << "\\endcsname\\hfil}\\end{circuitpage}\n";
  }
  out << "\\end{document}\n";
  auto source = std::move(out).str();
  std::ofstream file(path, std::ios::binary);
  file.write(source.data(), static_cast<std::streamsize>(source.size()));
  file.close();
  if (!file) {
    throw std::runtime_error("Failed writing circuit diagram.");
  }
  return source;
}

void RunRenderer(const std::string& command, const std::filesystem::path& output) {
  RenderScratch scratch;
  if (RunShellCommand("export TMPDIR=" + ShellPath(scratch.directory) + "; " + command) != 0 ||
      !std::filesystem::exists(output) || std::filesystem::file_size(output) == 0) {
    throw std::runtime_error("Circuit renderer failed; inspect renderer logs beside " + output.string());
  }
}

void CompileCircuitPdfs(
    const std::vector<std::filesystem::path>& directories,
    const std::filesystem::path& cache,
    const std::vector<std::string>& sources,
    const std::function<void(std::size_t)>& published) {
  if (sources.size() != directories.size()) {
    throw std::invalid_argument("Circuit sources must match rendering jobs.");
  }
  std::map<std::string, std::size_t> unique;
  std::vector<const std::string*> pages;
  std::vector<std::vector<std::size_t>> sequences(directories.size());
  std::string header;
  std::size_t total = 0;
  for (std::size_t i = 0; i < directories.size(); ++i) {
    const auto& source = sources[i];
    const auto preamble = source.find("\\documentclass");
    const auto body = source.find("\\setbox\\circuitbox=");
    if (preamble == std::string::npos || body == std::string::npos) {
      throw std::runtime_error("Circuit TeX source has no page preamble.");
    }
    const auto currentHeader = source.substr(preamble, body - preamble);
    if (i == 0) {
      header = currentHeader;
    }
    if (header != currentHeader) {
      throw std::runtime_error("Circuit page cache requires matching rendering styles.");
    }
    std::size_t position = body;
    while ((position = source.find("\\begin{tikzpicture}", position)) != std::string::npos) {
      const auto end = source.find("\\end{tikzpicture}", position);
      if (end == std::string::npos) {
        throw std::runtime_error("Unterminated circuit page.");
      }
      const auto page = source.substr(position, end + std::string("\\end{tikzpicture}").size() - position);
      auto normalized = NormalizeCircuitPage(page);
      const auto [entry, inserted] = unique.try_emplace(std::move(normalized), pages.size());
      if (inserted) {
        pages.push_back(&entry->first);
      }
      sequences[i].push_back(entry->second);
      position = end + 1;
      ++total;
    }
    if (sequences[i].empty()) {
      throw std::runtime_error("Circuit source has no pages.");
    }
  }
  const auto Compile = [&](const std::filesystem::path& directory, const std::string& name, const std::string& job) {
    RunRenderer(
        "cd " + ShellPath(directory) + " && pdflatex -interaction=nonstopmode -halt-on-error -jobname=" + job + " " +
            name + " >renderer.log 2>&1",
        directory / (job + ".pdf"));
  };
  const std::size_t chunkSize = pages.size();
  std::filesystem::create_directories(cache);
  if (!Quiet()) {
    std::osyncstream(std::cout) << "CircuitDiagrams: " << total << " pages; " << pages.size()
                                << " unique vector pages | " << cache.string() << std::endl;
  }
  std::ofstream summary(cache / "summary.tsv");
  summary << "total_pages\tunique_pages\n" << total << '\t' << pages.size() << '\n';
  summary.close();
  if (!summary) {
    throw std::runtime_error("Cannot write circuit page-cache summary.");
  }
  auto cacheHeader = header;
  const auto border = cacheHeader.find("border=4mm");
  if (border == std::string::npos) {
    throw std::runtime_error("Missing circuit page border.");
  }
  cacheHeader.replace(border, std::string("border=4mm").size(), "border=0pt");
  // Reuse native page artwork directly. Per-trial LaTeX imports cost more than
  // native serialization and delay all animations behind the PDF batch barrier.
  bool nativeRendered = false;
  RenderParallel((pages.size() + chunkSize - 1) / chunkSize, [&](std::size_t chunk) {
    const auto directory = cache / std::to_string(chunk);
    std::filesystem::create_directories(directory);
    std::ostringstream out;
    std::vector<std::string_view> batch;
    for (std::size_t p = chunk * chunkSize; p < std::min(pages.size(), (chunk + 1) * chunkSize); ++p) {
      batch.push_back(*pages[p]);
    }
    const auto fast = WriteCircuitPdfBatch(out, cacheHeader, batch);
    const auto source = std::move(out).str();
    std::vector<std::pair<std::filesystem::path, std::vector<std::size_t>>> outputs;
    for (std::size_t i = 0; i < directories.size(); ++i) {
      outputs.emplace_back(directories[i] / "circuit.pdf", sequences[i]);
    }
    nativeRendered = RenderNativeCircuitBatch(directory, outputs, source, published);
    if (!nativeRendered) {
      std::ofstream file(directory / "pages.tex", std::ios::binary);
      file.write(source.data(), static_cast<std::streamsize>(source.size()));
      file.close();
      if (!file) {
        throw std::runtime_error("Cannot write vector-page batch.");
      }
      Compile(directory, "pages.tex", "pages");
    }
    if (!Quiet()) {
      std::osyncstream(std::cout) << "CircuitDiagrams: composed " << fast << '/' << batch.size()
                                  << " pages directly as vectors | " << directory.string() << std::endl;
    }
  });
  if (nativeRendered) {
    return;
  }
  RenderParallel(directories.size(), [&](std::size_t i) {
    std::ofstream out(directories[i] / "circuit-assembly.tex");
    out << header;
    for (std::size_t p = 0; p < sequences[i].size(); ++p) {
      const auto id = sequences[i][p];
      const auto pdf = std::filesystem::relative(cache / std::to_string(id / chunkSize) / "pages.pdf", directories[i]);
      out << "\\pdfximage page " << id % chunkSize + 1 << " {\\detokenize{" << pdf.generic_string() << "}}\n"
          << "\\expandafter\\xdef\\csname cachedpage" << p << "\\endcsname{\\the\\pdflastximage}\n"
          << "\\setbox\\circuitbox=\\hbox{\\pdfrefximage\\pdflastximage}\n"
          << "\\ifdim\\wd\\circuitbox>\\circuitwidth\\circuitwidth=\\wd\\circuitbox\\fi\n";
    }
    for (std::size_t p = 0; p < sequences[i].size(); ++p) {
      out << "\\begin{circuitpage}\\hbox to \\circuitwidth{\\pdfrefximage\\csname cachedpage" << p
          << "\\endcsname\\hfil}\\end{circuitpage}\n";
    }
    out << "\\end{document}\n";
    out.close();
    if (!out) {
      throw std::runtime_error("Cannot write circuit PDF assembly.");
    }
    Compile(directories[i], "circuit-assembly.tex", "circuit");
    if (published) {
      published(i);
    }
  });
}

std::map<std::uint64_t, std::map<QubitCoordinates, std::pair<double, double>>> TopologyPositionChanges(
    const CircuitDiagramDescription& description,
    const std::vector<SimulatorBase::ExecutionOperation>& operations) {
  std::map<std::uint64_t, std::map<QubitCoordinates, std::pair<double, double>>> changes;
  auto positions = description.positions;
  auto initialPositions = positions;
  std::map<QubitCoordinates, std::uint64_t> firstReset;
  for (std::size_t i = 0; i < operations.size(); ++i) {
    const auto& reset = operations[i];
    if (reset.faultSlot || !GHZResetArity(reset.label)) {
      continue;
    }
    for (const auto& region : description.topologyRegions) {
      if (region.pauliType) {
        continue;
      }
      if (!std::all_of(region.ancillas.begin(), region.ancillas.end(), [&](const auto& q) {
            return std::find(reset.qubits.begin(), reset.qubits.end(), q) != reset.qubits.end();
          })) {
        continue;
      }
      std::map<QubitCoordinates, QubitCoordinates> partners;
      for (std::size_t j = i + 1; j < operations.size(); ++j) {
        const auto& op = operations[j];
        if (op.faultSlot) {
          continue;
        }
        if (GHZResetArity(op.label) && std::any_of(region.ancillas.begin(), region.ancillas.end(), [&](const auto& q) {
              return std::find(op.qubits.begin(), op.qubits.end(), q) != op.qubits.end();
            })) {
          break;
        }
        if (op.label != "CX" && op.label != "CNOT") {
          continue;
        }
        for (std::size_t q = 0; q + 1 < op.qubits.size(); q += 2) {
          for (std::size_t side = 0; side < 2; ++side) {
            const auto& a = op.qubits[q + side];
            const auto& d = op.qubits[q + 1 - side];
            if (std::find(region.ancillas.begin(), region.ancillas.end(), a) != region.ancillas.end()) {
              partners[a] = d;
            }
          }
        }
        if (partners.size() == region.ancillas.size()) {
          break;
        }
      }
      std::set<QubitCoordinates> support;
      for (const auto& [a, d] : partners) {
        (void)a;
        support.insert(d);
      }
      if (partners.size() != region.ancillas.size() ||
          support != std::set<QubitCoordinates>(region.boundary.begin(), region.boundary.end())) {
        continue;
      }
      std::pair<double, double> center{};
      for (const auto& d : region.boundary) {
        center.first += description.positions.at(d).first / region.boundary.size();
        center.second += description.positions.at(d).second / region.boundary.size();
      }
      for (const auto& [a, d] : partners) {
        const auto vertex = description.positions.at(d);
        positions[a] = {.58 * center.first + .42 * vertex.first, .58 * center.second + .42 * vertex.second};
        if (firstReset.emplace(a, reset.cycle).second) {
          initialPositions[a] = positions[a];
        }
      }
      changes[reset.cycle] = positions;
    }
  }
  for (auto& [cycle, snapshot] : changes) {
    for (const auto& [q, first] : firstReset) {
      if (cycle < first) {
        snapshot[q] = initialPositions.at(q);
      }
    }
  }
  if (!changes.empty()) {
    changes[0] = initialPositions;
  }
  return changes;
}

void WriteTopologyBox(
    std::ostream& out,
    int& object,
    int& arrow,
    double x0,
    double y0,
    double x1,
    double y1,
    const std::string& color,
    const std::string& background,
    bool ideal,
    bool filled) {
  out << "set object " << object++ << " rect from " << x0 << ',' << y0 << " to " << x1 << ',' << y1 << " front fc rgb "
      << background << (filled ? " fs solid " : " fs empty ") << (ideal ? "noborder" : "border lc rgb " + color)
      << '\n';
  if (ideal) {
    out << "# dashed ideal/virtual outline\n";
    const std::array<std::pair<double, double>, 5> corners = {{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}, {x0, y0}}};
    for (std::size_t i = 0; i < 4; ++i) {
      const double dx = corners[i + 1].first - corners[i].first;
      const double dy = corners[i + 1].second - corners[i].second;
      const auto count = std::max(1, static_cast<int>(std::ceil(std::hypot(dx, dy) / .09)));
      for (int dash = 0; dash < count; ++dash) {
        const double start = (dash + .15) / count;
        const double end = (dash + .75) / count;
        out << "set arrow " << arrow++ << " from " << corners[i].first + start * dx << ','
            << corners[i].second + start * dy << " to " << corners[i].first + end * dx << ','
            << corners[i].second + end * dy << " nohead front lw 1.3 lc rgb " << color << '\n';
      }
    }
  }
}

void WriteTopologyConnector(
    std::ostream& out,
    int& arrow,
    std::pair<double, double> start,
    std::pair<double, double> end,
    const std::string& color,
    bool ideal,
    double width) {
  out << "# topology connector: " << (ideal ? "ideal" : "physical") << " from " << start.first << ',' << start.second
      << " to " << end.first << ',' << end.second << '\n';
  const double dx = end.first - start.first;
  const double dy = end.second - start.second;
  const int count = (ideal ? std::max(1, static_cast<int>(std::ceil(std::hypot(dx, dy) / .13))) : 1);
  for (int dash = 0; dash < count; ++dash) {
    const double a = (dash + (ideal ? .1 : 0)) / count;
    const double b = (dash + (ideal ? .7 : 1)) / count;
    out << "set arrow " << arrow++ << " from " << start.first + a * dx << ',' << start.second + a * dy << " to "
        << start.first + b * dx << ',' << start.second + b * dy << " nohead lw " << width << " lc rgb " << color
        << '\n';
  }
}

void WriteTopologyDashedTarget(std::ostream& out, int& arrow, double x, double y, const std::string& color) {
  out << "# dashed ideal/virtual target\n";
  const double turn = 2 * std::acos(-1.0);
  for (int dash = 0; dash < 8; ++dash) {
    for (int segment = 0; segment < 3; ++segment) {
      const double a = turn * (dash + .1 + .2 * segment) / 8;
      const double b = turn * (dash + .3 + .2 * segment) / 8;
      out << "set arrow " << arrow++ << " from " << x + .12 * std::cos(a) << ',' << y + .12 * std::sin(a) << " to "
          << x + .12 * std::cos(b) << ',' << y + .12 * std::sin(b) << " nohead front lw 1.3 lc rgb " << color << '\n';
    }
  }
}

std::string FrameKey(const std::string& kind, const std::string& preamble, const std::string& drawing) {
  return kind + ':' + std::to_string(preamble.size()) + ':' + preamble + std::to_string(drawing.size()) + ':' + drawing;
}

void WriteFrameLayers(
    std::ostream& output,
    const std::filesystem::path& frame,
    const std::filesystem::path& directory,
    PlotFrameCache* cache) {
  std::pair<std::filesystem::path, std::filesystem::path> layers{frame, {}};
  if (cache) {
    std::lock_guard lock(cache->mutex);
    layers = cache->layers.at(frame);
  }
  const auto Relative = [&](const std::filesystem::path& path) {
    if (path.empty()) {
      return std::string("-");
    }
    const auto result =
        std::filesystem::absolute(path).lexically_relative(std::filesystem::absolute(directory)).generic_string();
    if (result.find_first_of("\r\n\t") != std::string::npos) {
      throw std::runtime_error("Frame layer path contains a table delimiter.");
    }
    return result;
  };
  output << Relative(layers.first) << '\t' << Relative(layers.second);
}

void EncodeAnimation(
    std::size_t count,
    const std::filesystem::path& prefix,
    const std::function<void(const std::function<void(const std::string&)>&)>& produce,
    std::optional<std::pair<int, int>> rawSize) {
  const auto limit = " -frames:v " + std::to_string(count);
  if (!count) {
    throw std::invalid_argument("Animation requires at least one frame.");
  }
  const std::string input =
      (rawSize ? "-f rawvideo -pixel_format rgba -video_size " + std::to_string(rawSize->first) + "x" +
               std::to_string(rawSize->second) + " -framerate 1"
               : "-f image2pipe -framerate 1 -c:v png");
  // Parallelism belongs to independent exports. Avoid a full machine-sized pool
  // inside each input decoder and filter graph competing with those exports.
  // Retain H.264 encoder threading: changing it changes lossy reconstruction.
  const std::string command = "exec ffmpeg -nostdin -y -loglevel error -threads 1 " + input +
      " -i pipe:0 -filter_threads 1 -map 0:v" + limit +
      " -an -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart " + ShellPath(prefix.string() + ".mp4") + " >" +
      ShellPath(prefix.string() + "_animation.log") + " 2>&1";
  const auto started = std::chrono::steady_clock::now();
  double feeding = 0;
  double producing = 0;
  RenderScratch scratch;
  const auto status =
      RunShellCommand("export TMPDIR=" + ShellPath(scratch.directory) + "; " + command, [&](const auto& write) {
        const auto begin = std::chrono::steady_clock::now();
        produce([&](const std::string& bytes) {
          const auto feedStart = std::chrono::steady_clock::now();
          write(bytes);
          feeding += std::chrono::duration<double>(std::chrono::steady_clock::now() - feedStart).count();
        });
        producing = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
      });
  if (!Quiet()) {
    std::osyncstream(std::cout) << "Animation transport: frames=" << count << " input=" << (rawSize ? "rgba" : "png")
                                << " prepare=" << producing - feeding << " feed=" << feeding << " remaining="
                                << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() -
            producing << " | " << prefix.string()
                                << '\n';
  }
  if (status != 0 || !std::filesystem::exists(prefix.string() + ".mp4") ||
      std::filesystem::file_size(prefix.string() + ".mp4") == 0) {
    throw std::runtime_error("Animation encoding failed: " + prefix.string());
  }
}

void EncodeAnimation(
    const std::vector<std::filesystem::path>& frames,
    const std::filesystem::path& prefix,
    PlotFrameCache* cache) {
  if (cache && !frames.empty()) {
    std::vector<std::pair<std::filesystem::path, std::filesystem::path>> layers;
    {
      std::lock_guard lock(cache->mutex);
      for (const auto& path : frames) {
        if (!cache->layers.contains(path)) {
          layers.clear();
          break;
        }
        layers.push_back(cache->layers.at(path));
      }
    }
    if (!layers.empty()) {
      std::size_t stagedBytes = 0;
      auto first = PlotFramesLoadLayer(*cache->headers.storage, layers.front().first, stagedBytes);
      const auto size = std::make_pair(first->width, first->height);
      EncodeAnimation(
          layers.size(),
          prefix,
          [&](const auto& write) {
            ComposePlotFrames(
                layers, {}, {}, &cache->headers, [&](int width, int height, const PlotFrameProducer& produce) {
                  if (std::make_pair(width, height) != size) {
                    throw std::runtime_error("Animation frame dimensions changed.");
                  }
                  produce(write);
                  first.reset();
                });
          },
          size);
      return;
    }
  }
  const auto Read = [&](const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() <= 0) {
      throw std::runtime_error("Cannot read animation frame: " + path.string());
    }
    auto bytes = std::make_shared<std::string>(static_cast<std::size_t>(input.tellg()), '\0');
    input.seekg(0);
    if (!input.read(bytes->data(), static_cast<std::streamsize>(bytes->size()))) {
      throw std::runtime_error("Incomplete animation frame: " + path.string());
    }
    return std::shared_ptr<const std::string>(std::move(bytes));
  };
  EncodeAnimation(frames.size(), prefix, [&](const auto& write) {
    for (const auto& path : frames) {
      write(*Read(path));
    }
  });
}

std::vector<std::filesystem::path> ComposeSharedFrames(
    const std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& layers,
    PlotFrameCache& cache) {
  std::vector<std::shared_future<std::filesystem::path>> frames;
  std::vector<std::filesystem::path> ownedPaths;
  std::vector<std::promise<std::filesystem::path>> producers;
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const auto& [body, header] = layers[i];
    std::promise<std::filesystem::path> producer;
    std::lock_guard lock(cache.mutex);
    const auto key = FrameKey("composed", body.string(), header.string());
    const auto [entry, inserted] = cache.frames.try_emplace(key, producer.get_future().share());
    frames.push_back(entry->second);
    if (inserted) {
      ownedPaths.push_back(cache.directory / ("composed-" + std::to_string(cache.frames.size()) + ".png"));
      cache.layers.emplace(
          ownedPaths.back(), std::make_pair(cache.directory / body.filename(), cache.directory / header.filename()));
      producers.push_back(std::move(producer));
    }
  }
  for (std::size_t i = 0; i < producers.size(); ++i) {
    producers[i].set_value(ownedPaths[i]);
  }
  std::vector<std::filesystem::path> shared;
  for (const auto& frame : frames) {
    shared.push_back(frame.get());
  }
  if (!Quiet()) {
    std::osyncstream(std::cout) << "CircuitDiagrams: composed decoder frames total=" << frames.size()
                                << " unique=" << ownedPaths.size() << '\n';
  }
  return shared;
}

void RenderTopologyLayers(
    std::vector<std::pair<std::filesystem::path, std::string>>& frames,
    const std::string& preamble,
    const std::string& overview,
    PlotFrameCache& cache,
    const std::filesystem::path& directory,
    const std::string& extension) {
  std::vector<std::shared_future<std::filesystem::path>> images;
  std::vector<std::tuple<std::filesystem::path, std::promise<std::filesystem::path>, bool>> ownedLayers;
  std::vector<std::tuple<
      std::filesystem::path,
      std::promise<std::filesystem::path>,
      std::shared_future<std::filesystem::path>,
      std::shared_future<std::filesystem::path>>>
      ownedFrames;
  std::ostringstream source;
  const auto Layer = [&](const std::string& drawing, bool header) {
    const auto key = FrameKey((header ? "topology-header" : "topology-body"), preamble, drawing);
    std::lock_guard lock(cache.mutex);
    auto found = cache.frames.find(key);
    if (found != cache.frames.end()) {
      return found->second;
    }
    std::promise<std::filesystem::path> promise;
    auto future = promise.get_future().share();
    cache.frames.emplace(key, future);
    const auto path =
        cache.scratch.directory / ((header ? "header-" : "body-") + std::to_string(cache.frames.size()) + ".png");
    ownedLayers.emplace_back(path, std::move(promise), header);
    source << "reset\n" << preamble << "set output " << PlotText(path.string()) << '\n' << drawing << "unset output\n";
    return future;
  };
  try {
    for (const auto& [path, drawing] : frames) {
      std::promise<std::filesystem::path> promise;
      bool owned;
      std::filesystem::path output;
      const auto key = FrameKey("topology-frame", preamble, drawing);
      {
        std::lock_guard lock(cache.mutex);
        const auto [entry, inserted] = cache.frames.try_emplace(key, promise.get_future().share());
        images.push_back(entry->second);
        owned = inserted;
        if (owned) {
          output = cache.directory / ("frame-" + std::to_string(cache.frames.size()) + ".png");
        }
      }
      if (!owned) {
        continue;
      }
      // Register the frame promise before any operation that can fail.
      ownedFrames.emplace_back(
          output,
          std::move(promise),
          std::shared_future<std::filesystem::path>{},
          std::shared_future<std::filesystem::path>{});
      std::istringstream lines(drawing);
      std::string line;
      std::string title;
      std::string body;
      while (std::getline(lines, line)) {
        if (line.starts_with("set title ")) {
          title = line + '\n';
        } else if (!line.starts_with('#')) {
          body += line + '\n';
        }
      }
      // Keep the original canvas, margins, ranges and aspect ratio for title placement.
      const auto header = std::string("unset border\nunset tics\nunset key\nunset grid\nunset xlabel\nunset ylabel\n") +
          title + "plot 1/0 notitle\n";
      std::get<2>(ownedFrames.back()) = Layer(body, false);
      std::get<3>(ownedFrames.back()) = Layer(header, true);
    }
    source << "reset\n" << preamble << overview;
    RenderScratch job;
    const auto script = job.directory / "topology.gnuplot";
    std::ofstream local(script);
    local << source.view();
    local.close();
    if (!local) {
      throw std::runtime_error("Cannot write topology layer source.");
    }
    auto retained = source.str();
    for (std::size_t pos = 0; (pos = retained.find(cache.scratch.directory.string(), pos)) != std::string::npos;) {
      retained.replace(pos, cache.scratch.directory.string().size(), cache.directory.string());
      pos += cache.directory.string().size();
    }
    std::ofstream saved(directory / "topology_shared.gnuplot");
    saved << retained;
    saved.close();
    if (!saved) {
      throw std::runtime_error("Cannot retain topology layer source.");
    }
    RenderTimedStep(directory, "topology layer rendering", [&] {
      RunRenderer(
          GnuplotCommand() + " " + ShellPath(script) + " >" + ShellPath(directory / "topology.log") + " 2>&1",
          directory / ("topology." + extension));
    });
    for (auto& [path, promise, header] : ownedLayers) {
      if (header) {
        CropPlotHeader(path);
      }
      RenderScratch::Publish(path, cache.directory / path.filename());
    }
  } catch (...) {
    for (auto& [path, promise, header] : ownedLayers) {
      promise.set_exception(std::current_exception());
    }
    for (auto& [path, promise, body, header] : ownedFrames) {
      promise.set_exception(std::current_exception());
    }
    throw;
  }
  // Fulfil every owned layer before waiting on other records; no cyclic frame dependencies.
  for (auto& [path, promise, header] : ownedLayers) {
    promise.set_value(cache.directory / path.filename());
  }
  try {
    RenderTimedStep(directory, "topology composition", [&] {
      for (auto& [path, promise, body, header] : ownedFrames) {
        const auto layers = std::make_pair(body.get(), header.get());
        std::lock_guard lock(cache.mutex);
        cache.layers.emplace(path, layers);
      }
    });
  } catch (...) {
    for (std::size_t i = 0; i < ownedFrames.size(); ++i) {
      std::get<1>(ownedFrames[i]).set_exception(std::current_exception());
    }
    throw;
  }
  for (auto& [path, promise, body, header] : ownedFrames) {
    promise.set_value(path);
  }
  for (std::size_t i = 0; i < images.size(); ++i) {
    frames[i].first = images[i].get();
  }
  if (!Quiet()) {
    std::osyncstream(std::cout) << "CircuitDiagrams: topology frames total=" << frames.size()
                                << " unique=" << ownedFrames.size() << " new layers=" << ownedLayers.size() << " | "
                                << directory.string() << '\n';
  }
}

void RenderTopology(
    const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace,
    const std::filesystem::path& directory,
    const std::string& caption,
    const std::string& extension,
    bool darkMode,
    PlotFrameCache* cache) {
  if (description.positions.empty()) {
    return;
  }
  const auto script = directory / "topology.gnuplot";
  std::ostringstream out;
  std::vector<std::pair<std::filesystem::path, std::string>> frames;
  std::vector<std::string> frameMetadata;
  std::vector<SimulatorBase::ExecutionOperation> preparation;
  std::map<const SimulatorBase::ExecutionOperation*, std::size_t> faultIds;
  std::vector<std::string> faultDescriptions;
  std::map<std::pair<double, double>, std::string> overviewLabels;
  const auto executionPositions = TopologyPositionChanges(description, trace.execution.operations);
  const auto PositionsAt = [&](const auto& changes, std::uint64_t cycle) -> const auto& {
    const auto next = changes.upper_bound(cycle);
    return (next == changes.begin()) ? description.positions : std::prev(next)->second;
  };
  for (const auto& operation : trace.execution.operations) {
    if (!operation.faultSlot) {
      continue;
    }
    const auto id = faultIds.size() + 1;
    faultIds.emplace(&operation, id);
    std::string detail =
        "F" + std::to_string(id) + ": cycle " + std::to_string(operation.cycle) + ", " + operation.label + " on ";
    for (const auto& qubit : operation.qubits) {
      detail += "(" + CoordinateText(qubit) + ") ";
      if (!description.positions.contains(qubit)) {
        continue;
      }
      auto& labels = overviewLabels[PositionsAt(executionPositions, operation.cycle).at(qubit)];
      if (!labels.empty()) {
        labels += ", ";
      }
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
  RequireAnimationEncoder();
  const auto framesDirectory = directory / "topology_frames";
  if (!cache) {
    std::filesystem::create_directories(framesDirectory);
  }
  out << "set term pngcairo noenhanced size 1100,800 background rgb '" << ThemePlotColor("white", darkMode) << "'\n";
  out << "unset key\nset size ratio -1\nset lmargin 7\nset rmargin 7\nset tmargin 4\nset bmargin 7\nset xlabel "
         "'x'\nset ylabel 'y'\n";
  WriteGnuplotTheme(out, darkMode);
  double minX = 0;
  double maxX = 0;
  double minY = 0;
  double maxY = 0;
  for (const auto& [q, xy] : description.positions) {
    (void)q;
    minX = std::min(minX, xy.first);
    maxX = std::max(maxX, xy.first);
    minY = std::min(minY, xy.second);
    maxY = std::max(maxY, xy.second);
  }
  out << "set xrange [" << minX - 0.65 << ':' << maxX + 0.65 << "]\nset yrange [" << minY - 0.65 << ':' << maxY + 0.65
      << "]\n";
  std::uint64_t lastCycle =
      ((trace.execution.endCycle > trace.execution.firstCycle) ? trace.execution.endCycle - 1
                                                               : trace.execution.firstCycle);
  const auto preamble = out.str();
  for (const auto& op : trace.execution.operations) {
    lastCycle = std::max(lastCycle, op.cycle);
  }
  std::size_t frameIndex = 0;
  const auto Frame = [&](std::uint64_t cycle,
                         bool idealPreparation = false,
                         bool overview = false,
                         bool recovery = false,
                         const std::vector<SimulatorBase::ExecutionOperation>* visible = nullptr,
                         const std::string& stage = "") {
    const auto& positions = PositionsAt(idealPreparation ? preparationPositions : executionPositions, cycle);
    std::filesystem::path framePath;
    if (!overview) {
      {
        std::ostringstream filename;
        filename << "frame-" << std::setw(CIRCUIT_TRACE_FRAME_NUMBER_DIGITS) << std::setfill('0') << frameIndex
                 << ".png";
        framePath = framesDirectory / filename.str();
        out << "set output " << PlotText(framePath.string()) << '\n';
      }
      std::ostringstream metadata;
      metadata << frameIndex << '\t' << frameIndex << '\t'
               << (idealPreparation ? "preparation"
                       : recovery   ? "recovery"
                                    : "execution")
               << '\t' << cycle << '\t' << stage;
      frameMetadata.push_back(metadata.str());
      ++frameIndex;
    }
    out << "# " << PlotText(caption) << '\n';
    const auto frameStart = static_cast<std::size_t>(out.tellp());
    out << "unset label\nunset arrow\nunset object\nunset title\n# cycle " << cycle << '\n';
    out << "set title "
        << PlotText(
               overview       ? "Injected fault locations - all cycles"
                   : recovery ? "Virtual recovery / readout interpretation"
                              : (idealPreparation ? "Ideal preparation - cycle " : "Execution - cycle ") +
                       std::to_string(cycle) + (stage.empty() ? "" : " | " + stage))
        << " textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n";
    out << "set label 900 "
        << PlotText(
               description.recoveryWires.empty()
                   ? "Physical qubits    Grey dashed: ideal/virtual"
                   : "Open: data qubits    Filled: ancillas    Grey dashed: ideal/virtual")
        << " at screen 0.5,0.04 center textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n";
    if (recovery) {
      out << "set label 901 'R denotes the data-register recovery scope, not physical gates' at screen 0.5,0.015 "
             "center textcolor rgb '"
          << ThemePlotColor("black", darkMode) << "'\n";
    }
    int label = 1;
    int arrow = 1;
    int object = 1;
    for (std::size_t r = 0; r < description.topologyRegions.size(); ++r) {
      const auto& region = description.topologyRegions[r];
      if (region.boundary.empty()) {
        continue;
      }
      if (region.pauliType) {
        std::vector<std::pair<double, double>> polygon;
        for (const auto& q : region.boundary) {
          polygon.push_back(positions.at(q));
        }
        if (polygon.size() == 2 && region.ancillas.size() == 1) {
          const auto a = polygon[0];
          const auto b = polygon[1];
          const auto check = positions.at(region.ancillas.front());
          const double cx = (a.first + b.first) / 2;
          const double cy = (a.second + b.second) / 2;
          const double dx = check.first - cx, dy = check.second - cy, outward = std::hypot(dx, dy);
          const double radius = std::hypot(b.first - a.first, b.second - a.second) / 2;
          if (outward > 0) {
            // The data pair is the diameter; the check location selects the outward half.
            polygon.clear();
            for (int step = 0; step <= CIRCUIT_TRACE_SEMICIRCLE_SEGMENTS; ++step) {
              const double angle = std::acos(-1.0) * step / CIRCUIT_TRACE_SEMICIRCLE_SEGMENTS;
              polygon.push_back(
                  {cx + (a.first - cx) * std::cos(angle) + radius * dx / outward * std::sin(angle),
                   cy + (a.second - cy) * std::cos(angle) + radius * dy / outward * std::sin(angle)});
            }
            polygon.front() = a;
            polygon.back() = b;
          }
        }
        const auto fill =
            ((region.pauliType == 'X') ? (darkMode ? "#102b47" : "#d4e7fa") : (darkMode ? "#463d0d" : "#faf1c4"));
        out << "# " << region.pauliType << " stabilizer plaquette\nset object " << object++ << " polygon from ";
        for (std::size_t v = 0; v <= polygon.size(); ++v) {
          const auto xy = polygon[v % polygon.size()];
          if (v) {
            out << " to ";
          }
          out << xy.first << ',' << xy.second;
        }
        out << " behind fc rgb '" << fill << "' fs solid 1.0 noborder\n";
        continue;
      }
      const char* colors[] = {"#5187c4", "#57a773", "#c98c47"};
      // Preblend 12% face tint against the selected background so video and
      // static output use identical colors regardless of terminal transparency.
      const char* fills[] = {
          darkMode ? "#0a1018" : "#eaf1f8", darkMode ? "#0a140e" : "#ebf4ee", darkMode ? "#181109" : "#f9f1e9"};
      out << "set object " << object++ << " polygon from ";
      for (std::size_t v = 0; v <= region.boundary.size(); ++v) {
        const auto xy = positions.at(region.boundary[v % region.boundary.size()]);
        if (v) {
          out << " to ";
        }
        out << xy.first << ',' << xy.second;
      }
      out << " behind fc rgb '" << fills[r % 3] << "' fs solid 1.0 border lc rgb '" << colors[r % 3] << "' lw 1.5\n";
    }
    const auto& displayedOperations =
        (visible                ? *visible
             : idealPreparation ? preparation
                                : trace.execution.operations);
    const bool schematicFaces =
        std::any_of(description.topologyRegions.begin(), description.topologyRegions.end(), [](const auto& region) {
          return !region.pauliType;
        });
    if (!description.topologyRegions.empty() && !schematicFaces && !recovery) {
      out << "set label 902 'Plaquettes: blue = X stabilizer; yellow = Z stabilizer' at screen 0.5,0.015 center "
             "textcolor rgb '"
          << ThemePlotColor("black", darkMode) << "'\n";
    }
    if (schematicFaces) {
      if (!recovery) {
        out << "set label 902 'Ancilla relocation is schematic, not a physical SWAP' at screen 0.5,0.015 center "
               "textcolor rgb '"
            << ThemePlotColor("black", darkMode) << "'\n";
      }
      for (const auto& [q, xy] : positions) {
        const bool jointReset =
            (!overview && !recovery &&
             std::any_of(displayedOperations.begin(), displayedOperations.end(), [&](const auto& op) {
               return op.cycle == cycle && !op.faultSlot && GHZResetArity(op.label) &&
                   std::find(op.qubits.begin(), op.qubits.end(), q) != op.qubits.end();
             }));
        // Keep coordinate labels off the vertical spokes of a joint-reset hub.
        out << "set label " << label++ << ' ' << PlotText("(" + CoordinateText(q) + ")") << " at " << xy.first << ','
            << xy.second << (jointReset ? " offset 3,0" : " offset 0,1.5") << " center front font ',9' textcolor rgb '"
            << ThemePlotColor("black", darkMode) << "'\n";
      }
    }
    if (overview) {
      for (const auto& [xy, labels] : overviewLabels) {
        out << "set label " << label++ << ' ' << PlotText(labels) << " at " << xy.first << ',' << xy.second
            << " offset 0,-1.3 center front textcolor rgb '#e65c5c'\n";
      }
      for (std::size_t i = 0; i < faultDescriptions.size(); ++i) {
        out << "set label " << label++ << ' ' << PlotText(faultDescriptions[i]) << " at screen 0.03,"
            << 0.94 - i * 0.025 << " left front font ',10' textcolor rgb '#e65c5c'\n";
      }
      out << "set title 'Injected fault locations - all cycles' offset 0,2 textcolor rgb '"
          << ThemePlotColor("black", darkMode) << "'\n"
          << "set tmargin at screen " << std::max(0.55, 0.86 - faultDescriptions.size() * 0.025) << "\n";
    }
    for (const auto& op : displayedOperations) {
      if (recovery || overview || op.cycle != cycle) {
        continue;
      }
      const bool jointChannel = (op.faultSlot && op.qubits.size() > 1 && FaultInsetLayout(op).empty());
      const auto arity = (jointChannel ? op.qubits.size() : GHZResetArity(op.label));
      if (arity && (jointChannel || !op.faultSlot)) {
        for (std::size_t q = 0; q + arity <= op.qubits.size(); q += arity) {
          auto lo = positions.at(op.qubits[q]);
          auto hi = lo;
          for (std::size_t j = q; j < q + arity; ++j) {
            const auto xy = positions.at(op.qubits[j]);
            lo.first = std::min(lo.first, xy.first);
            lo.second = std::min(lo.second, xy.second);
            hi.first = std::max(hi.first, xy.first);
            hi.second = std::max(hi.second, xy.second);
          }
          // A compact hub denotes one joint operation; spokes identify its complete support.
          const double x = (lo.first + hi.first) / 2 + ((jointChannel && lo.first == hi.first) ? .4 : 0);
          const double y = (lo.second + hi.second) / 2 + ((jointChannel && lo.second == hi.second) ? .4 : 0);
          const double halfWidth = .1 + .05 * op.label.size();
          const double halfHeight = .16;
          const auto color = PlotText(ThemePlotColor(
              jointChannel   ? "#c03030"
                  : op.ideal ? "#777777"
                             : "black",
              darkMode));
          out << (jointChannel ? "# Channel hub: " : "# GHZ hub: ") << op.label << '\n';
          for (std::size_t j = q; j < q + arity; ++j) {
            const auto xy = positions.at(op.qubits[j]);
            const double dx = xy.first - x;
            const double dy = xy.second - y;
            const double reach = std::max(std::abs(dx) / halfWidth, std::abs(dy) / halfHeight);
            if (reach <= 1) {
              continue;
            }
            WriteTopologyConnector(out, arrow, {x + dx / reach, y + dy / reach}, xy, color, op.ideal);
          }
          WriteTopologyBox(
              out,
              object,
              arrow,
              x - halfWidth,
              y - halfHeight,
              x + halfWidth,
              y + halfHeight,
              color,
              PlotText(ThemePlotColor("white", darkMode)),
              op.ideal);
          out << "set label " << label++ << ' ' << PlotText(op.label) << " at " << x << ',' << y
              << " center offset char 0,-0.05 front font ',9' textcolor rgb '" << ThemePlotColor("black", darkMode)
              << "'\n";
        }
        continue;
      }
      for (std::size_t i = 0; i < op.qubits.size(); ++i) {
        const auto point = positions.find(op.qubits[i]);
        if (point == positions.end()) {
          continue;
        }
        const auto [x, y] = point->second;
        const bool paired = (TWO_QUBIT_OPERATIONS.contains(op.label) && op.qubits.size() % 2 == 0);
        const bool controlled =
            (paired && (op.label == "CX" || op.label == "CNOT" || op.label == "CY" || op.label == "CZ"));
        const auto color = PlotText(ThemePlotColor(
            op.faultSlot   ? "#c03030"
                : op.ideal ? "#777777"
                           : "#111111",
            darkMode));
        if (controlled && i % 2 == 0) {
          out << "set object " << object++ << " circle at " << x << ',' << y << " size 0.045 front fc rgb " << color
              << " fs solid border lc rgb " << color << '\n';
        } else if (controlled && (op.label == "CX" || op.label == "CNOT")) {
          out << "set object " << object++ << " circle at " << x << ',' << y << " size 0.12 front fc rgb '"
              << ThemePlotColor("white", darkMode) << "' fs solid "
              << (op.ideal ? "noborder" : "border lc rgb " + color) << '\n';
          if (op.ideal) {
            WriteTopologyDashedTarget(out, arrow, x, y, color);
          }
          // Geometric strokes stay centered independently of the font's plus-sign baseline.
          out << "set arrow " << arrow++ << " from " << x - .07 << ',' << y << " to " << x + .07 << ',' << y
              << " nohead front lw 1.3 lc rgb " << color << '\n';
          out << "set arrow " << arrow++ << " from " << x << ',' << y - .07 << " to " << x << ',' << y + .07
              << " nohead front lw 1.3 lc rgb " << color << '\n';
        } else if (paired && op.label == "SWAP") {
          out << "set label " << label++ << " 'x' at " << x << ',' << y << " center front textcolor rgb " << color
              << '\n';
        } else {
          const std::string text = (controlled ? op.label.substr(1) : op.label);
          const double halfWidth = std::max(.15, .045 * text.size() + .07);
          WriteTopologyBox(
              out,
              object,
              arrow,
              x - halfWidth,
              y - .12,
              x + halfWidth,
              y + .12,
              color,
              PlotText(ThemePlotColor("white", darkMode)),
              op.ideal);
          out << "set label " << label++ << ' ' << PlotText(text) << " at " << x << ','
              << y
              // Compensate the font baseline so the visible glyphs center inside the geometric box.
              << " center offset char 0,-0.05 front font ',8' textcolor rgb " << color << '\n';
        }
        if (TWO_QUBIT_OPERATIONS.contains(op.label) && i % 2 == 0 && i + 1 < op.qubits.size() &&
            positions.contains(op.qubits[i + 1])) {
          const auto end = positions.at(op.qubits[i + 1]);
          WriteTopologyConnector(out, arrow, point->second, end, color, op.ideal, 2);
        }
      }
    }
    for (const auto& measurement : trace.execution.measurements) {
      if (idealPreparation || overview || recovery || measurement.reset || measurement.cycle != cycle ||
          !description.positions.contains(measurement.qubit)) {
        continue;
      }
      if (visible && !std::any_of(visible->begin(), visible->end(), [&](const auto& op) {
            return !op.faultSlot && op.label.starts_with('M') &&
                std::find(op.qubits.begin(), op.qubits.end(), measurement.qubit) != op.qubits.end();
          })) {
        continue;
      }
      const auto xy = positions.at(measurement.qubit);
      out << "set label " << label++ << ' ' << PlotText(MeasurementText(measurement)) << " at " << xy.first << ','
          << xy.second << " center offset 0,-2 font ',10' front textcolor rgb '" << ThemePlotColor("black", darkMode)
          << "'\n";
    }
    if (recovery) {
      for (const auto& qubit : description.recoveryWires) {
        if (!description.positions.contains(qubit)) {
          continue;
        }
        const auto xy = positions.at(qubit);
        WriteTopologyBox(
            out,
            object,
            arrow,
            xy.first - .15,
            xy.second - .12,
            xy.first + .15,
            xy.second + .12,
            PlotText(ThemePlotColor("#777777", darkMode)),
            PlotText(ThemePlotColor("white", darkMode)),
            true);
        out << "set label " << label++ << " 'R' at " << xy.first << ',' << xy.second
            << " center offset char 0,-0.05 front font ',8' textcolor rgb '" << ThemePlotColor("#777777", darkMode)
            << "'\n";
      }
    }
    out << "plot '-' using 1:2 with points pt 6 ps 1.8 lw 2 lc rgb '" << ThemePlotColor("black", darkMode)
        << "', '-' using 1:2 with points pt 7 ps 1.2 lc rgb '" << ThemePlotColor("#777777", darkMode) << "'\n";
    for (const bool data : {true, false}) {
      for (const auto& [q, xy] : positions) {
        const bool isData =
            (std::find(description.recoveryWires.begin(), description.recoveryWires.end(), q) !=
             description.recoveryWires.end());
        if (isData == data) {
          out << xy.first << ' ' << xy.second << '\n';
        }
      }
      out << "e\n";
    }
    if (!overview) {
      out << "unset output\n";
      frames.emplace_back(framePath, out.view().substr(frameStart));
    }
  };
  for (std::size_t cycle = 0; cycle < description.preparation.size(); ++cycle) {
    Frame(cycle, true);
  }
  for (std::uint64_t cycle = trace.execution.firstCycle; cycle <= lastCycle; ++cycle) {
    std::vector<SimulatorBase::ExecutionOperation> ordinary;
    bool emitted = false;
    const auto Flush = [&]() {
      if (ordinary.empty()) {
        return;
      }
      Frame(cycle, false, false, false, &ordinary, "Operations");
      ordinary.clear();
      emitted = true;
    };
    for (const auto& op : trace.execution.operations) {
      if (op.cycle != cycle) {
        continue;
      }
      if (!op.faultSlot) {
        ordinary.push_back(op);
        continue;
      }
      Flush();
      const auto layout = FaultInsetLayout(op);
      if (layout.empty()) {
        const std::vector<SimulatorBase::ExecutionOperation> atomic{op};
        Frame(cycle, false, false, false, &atomic, "Noise: " + op.label + " (atomic)");
      } else {
        for (std::size_t step = 0; step < layout.size(); ++step) {
          std::vector<SimulatorBase::ExecutionOperation> primitives;
          for (const auto& [label, targets] :
               std::map<std::string, std::vector<QubitCoordinates>>(layout[step].begin(), layout[step].end())) {
            std::vector<QubitCoordinates> physical;
            for (const auto& q : targets) {
              physical.push_back(op.qubits.at(q.at(0)));
            }
            primitives.push_back({cycle, label, std::move(physical), false, op.faultSlot});
          }
          Frame(
              cycle,
              false,
              false,
              false,
              &primitives,
              "Noise: " + op.label + " step " + std::to_string(step + 1) + "/" + std::to_string(layout.size()));
        }
      }
      emitted = true;
    }
    Flush();
    if (!emitted) {
      Frame(cycle);
    }
  }
  if (trace.accepted && !description.recoveryWires.empty()) {
    Frame(lastCycle, false, false, true);
  }
  const auto overviewStart = static_cast<std::size_t>(out.tellp());
  out << "unset output\nset term " << PLOT_EXTENSIONS.at(extension) << " noenhanced"
      << ((extension == "pdf") ? " size 12in,9in" : " size 1200,900") << " background rgb '"
      << ThemePlotColor("white", darkMode) << "'\nset output "
      << PlotText((directory / ("topology." + extension)).string()) << '\n';
  WriteGnuplotTheme(out, darkMode);
  Frame(lastCycle, false, true);
  out << "unset output\n";
  std::ofstream source(script);
  source << out.view();
  source.close();
  if (!source) {
    throw std::runtime_error("Failed writing topology plot source.");
  }
  RenderTimedStep(directory, "topology frames", [&] {
    if (!cache) {
      RunRenderer(
          GnuplotCommand() + " " + ShellPath(script) + " >" + ShellPath(directory / "topology.log") + " 2>&1",
          framesDirectory / "frame-000000.png");
      return;
    }
    RenderTopologyLayers(frames, preamble, std::string(out.view().substr(overviewStart)), *cache, directory, extension);
  });
  if (cache) {
    // Keep the retained full source executable without materializing trial-local Portable Network Graphics (PNG) files.
    std::ofstream replaySource(script);
    replaySource << preamble;
    for (const auto& [path, drawing] : frames) {
      replaySource << "set output " << PlotText(path.string()) << '\n' << drawing;
    }
    replaySource << out.view().substr(overviewStart);
    replaySource.close();
    if (!replaySource) {
      throw std::runtime_error("Failed writing topology replay source.");
    }
  }
  std::ofstream frameTable(directory / "topology_frames.tsv");
  frameTable << "frame\ttime_seconds\tphase\tcycle\tstep\tbody\theader\n";
  for (std::size_t i = 0; i < frameMetadata.size(); ++i) {
    frameTable << frameMetadata[i] << '\t';
    WriteFrameLayers(frameTable, frames.at(i).first, directory, cache);
    frameTable << '\n';
  }
  frameTable.close();
  if (!frameTable) {
    throw std::runtime_error("Failed writing topology frame table.");
  }
  {
    const auto manifest = directory / "topology.ffconcat";
    if (!cache) {
      std::ofstream timeline(manifest);
      timeline << "ffconcat version 1.0\n";
      for (const auto& [path, drawing] : frames) {
        (void)drawing;
        const auto absolute = std::filesystem::absolute(path);
        if (absolute.string().find_first_of("\r\n") != std::string::npos) {
          throw std::runtime_error("Topology frame path contains a newline.");
        }
        timeline << "file " << ShellPath(absolute) << "\noption framerate 1\nduration 1\n";
      }
      timeline.close();
      if (!timeline) {
        throw std::runtime_error("Failed writing topology animation manifest.");
      }
    }
    RenderTimedStep(directory, "topology animations", [&] {
      std::vector<std::filesystem::path> paths;
      for (const auto& [path, drawing] : frames) {
        paths.push_back(path);
      }
      EncodeAnimation(paths, directory / "topology", cache);
    });
  }
}

void RenderDecodingGraph(
    const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace,
    const std::filesystem::path& directory,
    const std::string& caption,
    const std::string& extension,
    bool darkMode,
    PlotFrameCache* cache) {
  for (const auto& [decoder, diagnostic] : trace.decoders) {
    if (diagnostic.detectors.empty()) {
      continue;
    }
    const auto prefix = directory / ("decoding_" + SanitizeFilenameToken(decoder));
    const bool separated = (decoder.ends_with("_XCheck") || decoder.ends_with("_ZCheck"));
    const std::string selectedColor = "#65d6a0";
    const bool resolvedCycles =
        (diagnostic.executionCycles.size() == diagnostic.detectors.size() &&
         std::all_of(diagnostic.executionCycles.begin(), diagnostic.executionCycles.end(), [](const auto& cycle) {
           return cycle.has_value();
         }));
    std::vector<std::array<double, 3>> points;
    double firstTime = (resolvedCycles ? trace.execution.firstCycle : 0);
    double maxTime = 0;
    for (std::size_t index = 0; index < diagnostic.detectors.size(); ++index) {
      std::array<double, 3> point{};
      std::size_t supports = 0;
      const bool hasSupport = (index < diagnostic.spatialSupports.size() && !diagnostic.spatialSupports[index].empty());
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
          if (found == description.positions.end()) {
            continue;
          }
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
    double minX = points.front()[0];
    double maxX = minX;
    double minY = points.front()[1];
    double maxY = minY;
    for (const auto& point : points) {
      minX = std::min(minX, point[0]);
      maxX = std::max(maxX, point[0]);
      minY = std::min(minY, point[1]);
      maxY = std::max(maxY, point[1]);
    }
    // Fault markers use data-qubit coordinates, which can extend beyond the
    // check centers. Keep the full physical footprint inside the graph, using
    // the same bounds for every sampled record so graph bodies remain reusable.
    if (!separated && resolvedCycles) {
      for (const auto& [qubit, position] : description.positions) {
        minX = std::min(minX, position.first);
        maxX = std::max(maxX, position.first);
        minY = std::min(minY, position.second);
        maxY = std::max(maxY, position.second);
      }
    }
    const std::set<std::uint64_t> flips(diagnostic.flips.begin(), diagnostic.flips.end());
    std::ofstream nodes(prefix.string() + "_nodes.tsv");
    nodes << "detector\tfamily\tx\ty\tcycle\tdefect\n";
    for (std::size_t i = 0; i < points.size(); ++i) {
      nodes << i << '\t' << DetectorFamilyToString(diagnostic.detectors[i].family) << '\t' << points[i][0] << '\t'
            << points[i][1] << '\t' << points[i][2] << '\t' << flips.contains(i) << '\n';
    }
    nodes.close();
    if (!nodes) {
      throw std::runtime_error("Cannot write decoder node table.");
    }
    std::ostringstream out;
    const auto framesDirectory = std::filesystem::path(prefix.string() + "_frames");
    if (!cache) {
      std::filesystem::create_directories(framesDirectory);
    }
    std::vector<std::filesystem::path> animationFrames;
    out << "set term " << PLOT_EXTENSIONS.at("png") << " noenhanced size 1200,900 background rgb '"
        << ThemePlotColor("white", darkMode) << "'"
        << "\nset lmargin 10\nset rmargin 6\nset tmargin 7\nset bmargin 6\nset xlabel 'x'\nset ylabel 'y'\nset zlabel "
        << PlotText(resolvedCycles ? "execution cycle" : "detector coordinate (not execution time)")
        << " rotate by 90 offset -1,0\nset view 65,35,0.95,1\n"
        << "set xrange [" << minX - 0.6 << ':' << maxX + 1.1 << "]\nset yrange [" << minY - 0.6 << ':' << maxY + 0.6
        << "]\nset zrange [" << firstTime << ':' << std::max(firstTime + 1.0, maxTime) << "]\n";
    WriteGnuplotTheme(out, darkMode);
    out << "set key textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n";
    const auto preamble = out.str();
    const bool shared = (cache != nullptr);
    std::ostringstream sharedSource;
    // Future publication prevents duplicate artwork while keeping gnuplot and
    // all image decoding outside the short registration lock.
    std::vector<std::tuple<std::filesystem::path, std::promise<std::filesystem::path>, bool>> owned;
    std::vector<std::pair<std::shared_future<std::filesystem::path>, std::shared_future<std::filesystem::path>>> layers;
    const auto RegisterFrame = [&](const std::string& drawing, bool header) {
      // The source already includes the exact layer-specific preamble.
      const auto key = FrameKey((header ? "decoder-header" : "decoder-body"), {}, drawing);
      std::lock_guard lock(cache->mutex);
      const auto found = cache->frames.find(key);
      if (found != cache->frames.end()) {
        return found->second;
      }
      std::promise<std::filesystem::path> promise;
      auto future = promise.get_future().share();
      const auto path =
          cache->scratch.directory / ((header ? "header-" : "body-") + std::to_string(cache->frames.size()) + ".png");
      cache->frames.emplace(key, future);
      owned.emplace_back(path, std::move(promise), header);
      sharedSource << "reset\n"
                   << drawing.substr(0, drawing.find(CIRCUIT_TRACE_FRAME_MARKER)) << "set output "
                   << PlotText(path.string()) << '\n'
                   << drawing.substr(drawing.find(CIRCUIT_TRACE_FRAME_MARKER) + CIRCUIT_TRACE_FRAME_MARKER.size())
                   << "unset output\n";
      return future;
    };
    std::ofstream edgeTable(prefix.string() + "_edges.tsv");
    edgeTable << "edge\tfirst\tsecond\tselected\tpossible_causes\n";
    for (std::size_t i = 0; i < diagnostic.edges.size(); ++i) {
      const auto& edge = diagnostic.edges[i];
      edgeTable << "E" << i + 1 << '\t' << edge.first << '\t'
                << (edge.second                                                ? std::to_string(*edge.second)
                        : description.encodingIdentifier.starts_with("Steane") ? "matching_boundary"
                                                                               : "boundary")
                << '\t' << edge.selected << '\t';
      for (const auto& label : edge.operationLabels) {
        edgeTable << label << ' ';
      }
      edgeTable << '\n';
    }
    edgeTable.close();
    if (!edgeTable) {
      throw std::runtime_error("Cannot write decoder edge table.");
    }
    const auto Frame = [&](std::ostream& out, double time) {
      out << "unset arrow\nunset label\nunset title\n# " << PlotText(caption + " | " + decoder) << "\n# time "
          << VisibleNumber(time) << '\n';
      out << "set label 901 "
          << PlotText(
                 description.encodingIdentifier + " | " + decoder +
                 (diagnostic.singleFaultLift ? " | single-fault lift" : "") + " | through cycle " + VisibleNumber(time))
          << " at screen 0.5,0.96 center textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n"
          << "set key at screen 0.5,0.90 center horizontal maxrows 2\n"
          << "set label 900 "
          << PlotText(
                 separated ? "Red: observed defects; colored lines: decoder-selected path; dashed: boundary. "
                             "Details in node/edge tables."
                     : description.encodingIdentifier.starts_with("Steane")
                     ? "E: selected edge ID; F: injected fault; dashed: matching boundary (not physical)"
                     : "E: selected edge ID (possible causes in edge table); F: injected fault; dashed: boundary")
          << " at screen 0.5,0.025 center font ',10' textcolor rgb '" << ThemePlotColor("black", darkMode) << "'\n";
      int arrow = 1;
      int label = 1;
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
        out << "set arrow " << arrow++ << " from " << first[0] << ',' << first[1] << ',' << first[2] << " to "
            << second[0] << ',' << second[1] << ',' << second[2] << " nohead lw " << (edge.selected ? 3 : 0.6)
            << " lc rgb " << PlotText(ThemePlotColor(edge.selected ? selectedColor : "#aaaaaa", darkMode)) << " dt "
            << ((edge.selected || edge.second) ? 1 : 2) << '\n';
        if (!separated && edge.selected && !edge.operationLabels.empty()) {
          std::string labels;
          for (const auto& operation : edge.operationLabels) {
            if (!labels.empty()) {
              labels += '/';
            }
            labels += operation;
          }
          out << "# Active physical labels for edge " << edge.first << ',' << edge.second.value_or(SIZE_MAX) << ": "
              << PlotText(labels) << '\n';
          out << "set label " << label++ << ' ' << PlotText("E" + std::to_string(&edge - diagnostic.edges.data() + 1))
              << " at " << (first[0] + second[0]) / 2 << ',' << (first[1] + second[1]) / 2 << ','
              << (first[2] + second[2]) / 2 << " font ',10' textcolor rgb '" << ThemePlotColor("black", darkMode)
              << "'\n";
        }
      }
      std::size_t faultId = 0;
      for (const auto& operation : trace.execution.operations) {
        if (operation.faultSlot) {
          ++faultId;
        }
        if (separated || !resolvedCycles || !operation.faultSlot || operation.cycle > time) {
          continue;
        }
        for (const auto& qubit : operation.qubits) {
          const auto found = description.positions.find(qubit);
          if (found == description.positions.end()) {
            continue;
          }
          out << "set label " << label++ << ' ' << PlotText("F" + std::to_string(faultId)) << " at "
              << found->second.first << ',' << found->second.second << ',' << operation.cycle
              << " point pt 2 ps 1.7 lw 2 lc rgb '#e65c5c' offset 1,1 front textcolor rgb '#e65c5c'\n";
        }
      }
      out << "splot '-' using 1:2:3 with points pt 6 lc rgb '" << ThemePlotColor("#888888", darkMode)
          << "' title 'detectors', "
          << "'-' using 1:2:3 with points pt 7 ps 1.5 lc rgb '#ef6464' title 'observed flips', 1/0 with lines lw 3 lc "
             "rgb '"
          << selectedColor << "' title 'selected path'"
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
      animationFrames.push_back(framesDirectory / ("frame-" + std::to_string(cycle) + ".png"));
      out << "set output " << PlotText(animationFrames.back().string()) << '\n';
      std::ostringstream drawing;
      Frame(drawing, cycle);
      out << drawing.view();
      if (shared) {
        std::istringstream lines(drawing.str());
        std::string line;
        std::string body;
        std::string title;
        while (std::getline(lines, line)) {
          if (line.starts_with("set label 901 ")) {
            title = line + '\n';
          } else if (!line.starts_with('#')) {
            body += line + '\n';
          }
        }
        // The label is rendered on the same 1200x900 canvas before cropping;
        // screen coordinates and font rasterization therefore stay identical.
        std::ostringstream header;
        header << preamble.substr(0, preamble.find("\nset lmargin")) << '\n';
        WriteGnuplotTheme(header, darkMode);
        header << "unset border\nunset tics\nunset key\nunset grid\nset xrange [0:1]\nset yrange [0:1]\n"
               << CIRCUIT_TRACE_FRAME_MARKER << title << "plot 1/0 notitle\n";
        layers.emplace_back(
            RegisterFrame(preamble + std::string(CIRCUIT_TRACE_FRAME_MARKER) + body, false),
            RegisterFrame(header.str(), true));
      }
    }
    const std::string suffix = extension;
    out << "unset output\nset term " << PLOT_EXTENSIONS.at(extension) << " noenhanced"
        << ((extension == "pdf") ? " size 12in,9in" : " size 1200,900") << " background rgb '"
        << ThemePlotColor("white", darkMode) << "'\nset output " << PlotText(prefix.string() + '.' + suffix) << '\n';
    WriteGnuplotTheme(out, darkMode);
    Frame(out, maxTime);
    out << "unset output\n";
    std::ofstream source(prefix.string() + ".gnuplot");
    source << out.view();
    source.close();
    if (!source) {
      throw std::runtime_error("Failed writing decoding plot source.");
    }
    RenderTimedStep(directory, "decoding frames", [&] {
      if (!shared) {
        RunRenderer(
            GnuplotCommand() + " " + ShellPath(prefix.string() + ".gnuplot") + " >" +
                ShellPath(prefix.string() + ".log") + " 2>&1",
            prefix.string() + '.' + suffix);
        return;
      }
      try {
        // The standalone final plot remains a full original rendering, including
        // non-PNG exports. Publish owned images before waiting for other records.
        const auto finalPlot = out.str().rfind("unset output\nset term ");
        sharedSource << "reset\n" << preamble << out.view().substr(finalPlot);
        RenderScratch job;
        const auto script = job.directory / "decoding.gnuplot";
        std::ofstream file(script);
        file << sharedSource.view();
        file.close();
        if (!file) {
          throw std::runtime_error("Cannot write shared decoding source.");
        }
        auto retained = sharedSource.str();
        for (std::size_t pos = 0; (pos = retained.find(cache->scratch.directory.string(), pos)) != std::string::npos;) {
          retained.replace(pos, cache->scratch.directory.string().size(), cache->directory.string());
          pos += cache->directory.string().size();
        }
        std::ofstream retainedFile(prefix.string() + "_shared.gnuplot");
        retainedFile << retained;
        retainedFile.close();
        if (!retainedFile) {
          throw std::runtime_error("Cannot retain shared decoding source.");
        }
        RenderTimedStep(directory, "decoding layer rendering", [&] {
          RunRenderer(
              GnuplotCommand() + " " + ShellPath(script) + " >" + ShellPath(prefix.string() + ".log") + " 2>&1",
              prefix.string() + '.' + suffix);
        });
        for (auto& [path, promise, header] : owned) {
          if (header) {
            CropPlotHeader(path);
          }
          RenderScratch::Publish(path, cache->directory / path.filename());
        }
      } catch (...) {
        for (auto& [path, promise, header] : owned) {
          promise.set_exception(std::current_exception());
        }
        throw;
      }
      for (auto& [path, promise, header] : owned) {
        promise.set_value(cache->directory / path.filename());
      }
      std::vector<std::pair<std::filesystem::path, std::filesystem::path>> images;
      for (const auto& [body, header] : layers) {
        images.emplace_back(body.get(), header.get());
      }
      RenderTimedStep(directory, "decoding composition and animation", [&] {
        const auto sharedFrames = ComposeSharedFrames(images, *cache);
        // Retain an executable full-frame source without trial-local PNG aliases.
        auto retained = out.str();
        for (std::size_t i = 0; i < animationFrames.size(); ++i) {
          const auto target = "set output " + PlotText(animationFrames[i].string()) + '\n';
          const auto pos = retained.find(target);
          if (pos == std::string::npos) {
            throw std::runtime_error("Missing decoder frame in retained source.");
          }
          retained.replace(pos, target.size(), "set output " + PlotText(sharedFrames[i].string()) + '\n');
        }
        RenderScratch::PublishBytes(retained, prefix.string() + ".gnuplot");
        animationFrames = sharedFrames;
      });
      if (!Quiet()) {
        std::osyncstream(std::cout) << "CircuitDiagrams: decoder frames=" << layers.size()
                                    << " new layers=" << owned.size() << " | " << directory.string() << '\n';
      }
    });
    std::ostringstream table;
    std::ostringstream timeline;
    table << "frame\ttime_seconds\tcycle\tbody\theader\n";
    timeline << "ffconcat version 1.0\n";
    for (std::size_t i = 0; i < animationFrames.size(); ++i) {
      const auto path = std::filesystem::absolute(animationFrames[i]);
      if (path.string().find_first_of("\r\n\t") != std::string::npos) {
        throw std::runtime_error("Decoder frame path contains a table delimiter.");
      }
      table << i << '\t' << i << '\t' << firstTime + i << '\t';
      WriteFrameLayers(table, path, directory, cache);
      table << '\n';
      timeline << "file " << ShellPath(path) << "\noption framerate 1\nduration 1\n";
    }
    RenderScratch::PublishBytes(table.str(), prefix.string() + "_frames.tsv");
    if (!cache) {
      RenderScratch::PublishBytes(timeline.str(), prefix.string() + ".ffconcat");
    }
    RenderTimedStep(directory, "decoding animation", [&] { EncodeAnimation(animationFrames, prefix, cache); });
  }
}

void RenderNativeSyndromes(
    const CircuitDiagramDescription& description,
    const DecoderDiagnostic& diagnostic,
    const std::filesystem::path& prefix,
    const std::string& title,
    const std::string& extension,
    bool darkMode) {
  std::map<std::vector<QubitCoordinates>, unsigned> checks;
  std::vector<unsigned> columns;
  for (std::size_t i = 0; i < diagnostic.detectors.size(); ++i) {
    auto support =
        ((i < diagnostic.spatialSupports.size()) ? diagnostic.spatialSupports[i] : std::vector<QubitCoordinates>{});
    if (support.empty()) {
      for (const auto& [q, cycles] : diagnostic.detectors[i]) {
        support.push_back(q);
      }
    }
    std::sort(support.begin(), support.end());
    if (!checks.contains(support)) {
      checks[support] = checks.size();
    }
    columns.push_back(checks.at(support));
  }
  const std::set<std::uint64_t> flips(diagnostic.flips.begin(), diagnostic.flips.end());
  std::ofstream table(prefix.string() + "_syndromes.tsv");
  table << "detector\tcheck\tcycle\tdefect\tdata_support\n";
  double last = 1;
  double first = -1;
  for (std::size_t i = 0; i < columns.size(); ++i) {
    const double cycle =
        ((i < diagnostic.executionCycles.size() && diagnostic.executionCycles[i])
             ? double(*diagnostic.executionCycles[i])
             : double(i));
    last = std::max(last, cycle);
    first = ((first < 0) ? cycle : std::min(first, cycle));
    table << i << '\t' << columns[i] + 1 << '\t' << cycle << '\t' << flips.contains(i) << '\t';
    if (i < diagnostic.spatialSupports.size()) {
      for (const auto& q : diagnostic.spatialSupports[i]) {
        table << '(' << CoordinateText(q) << ") ";
      }
    }
    table << '\n';
  }
  std::ofstream branches(prefix.string() + "_recovery.tsv");
  branches << "block\tsyndrome_mask\tprobability\tphysical_correction\n";
  std::map<QubitCoordinates, double> correctionProbability;
  std::map<std::size_t, double> identityProbability;
  const bool analytical = (!diagnostic.recoveryBranches.empty());
  for (const auto& branch : diagnostic.recoveryBranches) {
    branches << branch.block << '\t' << branch.syndromeMask << '\t'
             << std::setprecision(VISUALIZATION_ROUND_TRIP_DIGITS) << branch.probability << '\t';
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
    for (const auto& [q, letters] : diagnostic.predictedFlips) {
      if (!letters.empty()) {
        correctionProbability[q] = 1;
      }
    }
  }
  table.close();
  branches.close();
  if (!table || !branches) {
    throw std::runtime_error("Cannot write native diagnostic tables.");
  }
  const auto foreground = ThemePlotColor("black", darkMode);
  const bool xChecks = (diagnostic.detectors.front().family == DetectorFamily::X_CHECK);
  const std::string color = (xChecks ? "#5599ee" : "#e8c547");
  std::ofstream out(prefix.string() + ".gnuplot");
  out << "set term " << PLOT_EXTENSIONS.at(extension) << " noenhanced"
      << ((extension == "pdf") ? " size 14in,8in" : " size 1400,800") << " background rgb '"
      << ThemePlotColor("white", darkMode) << "'\nset output " << PlotText(prefix.string() + '.' + extension) << '\n';
  WriteGnuplotTheme(out, darkMode);
  out << "set multiplot\nset label 900 " << PlotText(title) << " at screen 0.5,0.965 center font ',18' tc rgb '"
      << foreground << "'\n"
      << "set origin 0,0.10\nset size 0.48,0.81\nset lmargin 10\nset rmargin 3\n"
      << "set title 'Measured syndrome history'\nset xlabel 'Stabilizer check' offset 0,0.7\nset ylabel 'Execution "
         "cycle' offset 2,0\n"
      << "set xrange [0.5:" << checks.size() + 0.5 << "]\nset yrange [" << first - 5 << ':' << last + 5
      << "]\nset xtics 1\n"
      << "set key bottom outside horizontal textcolor rgb '" << foreground << "'\nset grid xtics lc rgb '"
      << ThemePlotColor("#cccccc", darkMode) << "' dt 2\n"
      << "plot " << PlotText(prefix.string() + "_syndromes.tsv") << " using 2:3 with points pt 6 ps 1.4 lc rgb '"
      << color
      << "' title 'Check readout', '' using 2:($4 == 1 ? $3 : 1/0) with points pt 7 ps 1.5 lc rgb '#ef6464' title "
         "'Defect'\n"
      << "unset label 900\nunset grid\nset origin 0.48,0.10\nset size 0.52,0.81\nset lmargin 3\nset rmargin 3\n"
      << "set title "
      << PlotText(analytical ? "Terminal native recovery (analytical)" : "Native syndrome-lookup prediction")
      << "\nunset xlabel\nunset ylabel\nunset xtics\nunset ytics\nunset border\nunset key\nset size ratio -1\n";
  std::set<QubitCoordinates> data;
  for (const auto& region : description.topologyRegions) {
    data.insert(region.boundary.begin(), region.boundary.end());
  }
  double minX = 0;
  double maxX = 0;
  double minY = 0;
  double maxY = 0;
  for (const auto& q : data) {
    const auto p = description.positions.at(q);
    minX = std::min(minX, p.first);
    maxX = std::max(maxX, p.first);
    minY = std::min(minY, p.second);
    maxY = std::max(maxY, p.second);
  }
  out << "set xrange [" << minX - 1 << ':' << maxX + 1 << "]\nset yrange [" << minY - 1.4 << ':' << maxY + 1 << "]\n";
  int arrow = 1;
  int label = 1;
  for (const auto& [support, index] : checks) {
    std::pair<double, double> center{};
    for (const auto& q : support) {
      if (!description.positions.contains(q)) {
        continue;
      }
      center.first += description.positions.at(q).first / support.size();
      center.second += description.positions.at(q).second / support.size();
    }
    out << "set label " << label++ << ' ' << PlotText("C" + std::to_string(index + 1)) << " at " << center.first << ','
        << center.second << " center tc rgb '" << color << "'\n";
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
    out << "set label " << label++ << ' ' << PlotText("(" + CoordinateText(q) + ")") << " at " << p.first << ','
        << p.second << " center offset 0,1.2 tc rgb '" << foreground << "'\n";
    if (correctionProbability.contains(q)) {
      out << "set label " << label++ << ' '
          << PlotText(
                 std::string(xChecks ? "Z" : "X") +
                 (analytical ? ": " + VisibleNumber(100 * correctionProbability[q]) + "%" : " prediction"))
          << " at " << p.first << ',' << p.second << " center offset 0,-1.3 tc rgb '#65d6ba'\n";
    }
  }
  std::string identity;
  for (const auto& [block, probability] : identityProbability) {
    identity += "Block " + std::to_string(block) + ": I = " + VisibleNumber(100 * probability) + "%  ";
  }
  if (!analytical) {
    identity =
        (correctionProbability.empty() ? "No returned correction in this check family."
                                       : "Returned Pauli labels; not additional quantum gates.");
  }
  out << "set label 898 " << PlotText(identity) << " at screen 0.74,0.14 center font ',11' tc rgb '" << foreground
      << "'\n"
      << "set label 899 "
      << PlotText(
             analytical ? "Red: observed detector event. Green: terminal correction probability, not an executed gate."
                 : description.encodingIdentifier.starts_with("Steane")
                 ? "Red: observed detector event. Green: native syndrome-lookup prediction; final readout also uses "
                   "Hamming correction."
                 : "Red: observed detector event. Green: native decoder prediction, not an executed gate.")
      << " at screen 0.5,0.05 center font ',12' tc rgb '" << foreground << "'\n"
      << "set label 897 "
      << PlotText(
             analytical ? "The check families show separate marginals, not independent or joint outcomes. No "
                          "matching edges are implied."
                        : "This view reports the syndrome decoder output, not the complete readout-recovery "
                          "computation. No matching edges are implied.")
      << " at screen 0.5,0.025 center font ',11' tc rgb '" << foreground << "'\n"
      << "plot '-' with points pt 7 ps 1.3 lc rgb '" << foreground
      << "', '-' with points pt 6 ps 3 lw 2 lc rgb '#65d6ba'\n";
  for (const auto& q : data) {
    out << description.positions.at(q).first << ' ' << description.positions.at(q).second << '\n';
  }
  out << "e\n";
  for (const auto& [q, probability] : correctionProbability) {
    if (description.positions.contains(q)) {
      out << description.positions.at(q).first << ' ' << description.positions.at(q).second << '\n';
    }
  }
  out << "e\nunset multiplot\nunset output\n";
  out.close();
  if (!out) {
    throw std::runtime_error("Cannot write native diagnostic source.");
  }
  RunRenderer(
      GnuplotCommand() + " " + ShellPath(prefix.string() + ".gnuplot") + " >" + ShellPath(prefix.string() + ".log") +
          " 2>&1",
      prefix.string() + '.' + extension);
}

DetectorPlotLayout BuildDetectorPlotLayout(
    const CircuitDiagramDescription& description,
    const DecoderDiagnostic& diagnostic) {
  DetectorPlotLayout result;
  const bool native = diagnostic.edges.empty();
  const bool steane = description.encodingIdentifier.starts_with("Steane");
  const bool groupRounds = (native || steane);
  const bool explicitRounds = result.explicitRounds =
      (diagnostic.syndromeRounds.size() == diagnostic.detectors.size() &&
       std::all_of(diagnostic.syndromeRounds.begin(), diagnostic.syndromeRounds.end(), [](const auto& round) {
         return round.has_value();
       }));
  auto& rounds = result.rounds;
  if (explicitRounds) {
    for (const auto& round : diagnostic.syndromeRounds) {
      rounds.insert(*round);
    }
  }
  auto& nodes = result.nodes;
  nodes.resize(diagnostic.detectors.size());
  auto& histories = result.histories;
  std::set<double> cycles;
  auto& [minX, maxX, minY, maxY] = result.bounds;
  for (const auto& [q, p] : description.positions) {
    minX = std::min(minX, p.first);
    maxX = std::max(maxX, p.first);
    minY = std::min(minY, p.second);
    maxY = std::max(maxY, p.second);
  }
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    auto support =
        ((i < diagnostic.spatialSupports.size()) ? diagnostic.spatialSupports[i] : std::vector<QubitCoordinates>{});
    if (support.empty()) {
      for (const auto& [q, times] : diagnostic.detectors[i]) {
        support.push_back(q);
      }
    }
    std::sort(support.begin(), support.end());
    std::size_t count = 0;
    for (const auto& q : support) {
      if (!description.positions.contains(q)) {
        continue;
      }
      nodes[i].x += description.positions.at(q).first;
      nodes[i].y += description.positions.at(q).second;
      ++count;
    }
    if (!count) {
      throw std::runtime_error("Detector layer has no resolved spatial support.");
    }
    nodes[i].x /= count;
    nodes[i].y /= count;
    if (i >= diagnostic.executionCycles.size() || !diagnostic.executionCycles[i]) {
      throw std::runtime_error("Detector layers require resolved measurement cycles.");
    }
    nodes[i].cycle = *diagnostic.executionCycles[i];
    cycles.insert(nodes[i].cycle);
    histories[support].push_back(i);
  }
  auto& layerCount = result.layerCount;
  layerCount = (explicitRounds ? rounds.size() : groupRounds ? 0 : cycles.size());
  for (auto& [support, history] : histories) {
    std::sort(history.begin(), history.end(), [&](auto a, auto b) { return nodes[a].cycle < nodes[b].cycle; });
    if (groupRounds && !explicitRounds) {
      if (layerCount && layerCount != history.size()) {
        throw std::runtime_error("Check histories have unequal round counts.");
      }
      layerCount = history.size();
    }
    for (std::size_t j = 0; j < history.size(); ++j) {
      nodes[history[j]].layer =
          (explicitRounds    ? std::distance(rounds.begin(), rounds.find(*diagnostic.syndromeRounds[history[j]]))
               : groupRounds ? j
                             : std::distance(cycles.begin(), cycles.find(nodes[history[j]].cycle)));
    }
  }
  return result;
}

void RenderDetectorLayers(
    const CircuitDiagramDescription& description,
    const DecoderDiagnostic& diagnostic,
    const std::filesystem::path& prefix,
    const std::string& title,
    const std::string& extension,
    bool darkMode,
    bool includeAllEdges,
    PlotFrameCache* cache,
    std::vector<std::filesystem::path>* batch) {
  if (diagnostic.detectors.empty()) {
    return;
  }
  const bool native = diagnostic.edges.empty();
  const bool steane = description.encodingIdentifier.starts_with("Steane");
  const bool groupRounds = (native || steane);
  std::shared_ptr<const DetectorPlotLayout> layout;
  std::ostringstream identity;
  identity << description.encodingIdentifier << '|' << native << '|' << diagnostic.syndromeRounds.size() << '|'
           << diagnostic.executionCycles.size() << '|';
  for (const auto& [q, position] : description.positions) {
    identity << CoordinateText(q) << ':' << std::setprecision(VISUALIZATION_ROUND_TRIP_DIGITS) << position.first << ','
             << position.second << ';';
  }
  for (std::size_t i = 0; i < diagnostic.detectors.size(); ++i) {
    for (const auto& [q, times] : diagnostic.detectors[i]) {
      identity << CoordinateText(q) << ':';
      for (const auto time : times) {
        identity << time << ',';
      }
    }
    identity << '|';
    if (i < diagnostic.spatialSupports.size()) {
      for (const auto& q : diagnostic.spatialSupports[i]) {
        identity << CoordinateText(q) << ';';
      }
    }
    identity << '|'
             << ((i < diagnostic.executionCycles.size() && diagnostic.executionCycles[i])
                     ? std::to_string(*diagnostic.executionCycles[i])
                     : "missing")
             << '|'
             << ((i < diagnostic.syndromeRounds.size() && diagnostic.syndromeRounds[i])
                     ? std::to_string(*diagnostic.syndromeRounds[i])
                     : "missing")
             << '\n';
  }
  const auto key = identity.str();
  if (cache) {
    std::lock_guard lock(cache->mutex);
    const auto found = cache->detectorLayouts.find(key);
    if (found != cache->detectorLayouts.end()) {
      layout = found->second;
    }
  }
  if (!layout) {
    layout = std::make_shared<const DetectorPlotLayout>(BuildDetectorPlotLayout(description, diagnostic));
    if (cache) {
      std::lock_guard lock(cache->mutex);
      layout = cache->detectorLayouts.emplace(key, layout).first->second;
    }
  }
  const auto& nodes = layout->nodes;
  const auto& histories = layout->histories;
  const auto& rounds = layout->rounds;
  const auto& [minX, maxX, minY, maxY] = layout->bounds;
  const auto layerCount = layout->layerCount;
  const bool explicitRounds = layout->explicitRounds;
  const double pitch = 4.6;
  const auto Project = [&](double x, double y, std::size_t layer) {
    const double u = (x - minX) / (maxX - minX);
    const double v = (y - minY) / (maxY - minY);
    return std::pair<double, double>{8 * u + 1.3 * v, pitch * layer + 2.6 * v};
  };
  const auto At = [&](std::size_t i) { return Project(nodes[i].x, nodes[i].y, nodes[i].layer); };
  const std::set<std::uint64_t> fired(diagnostic.flips.begin(), diagnostic.flips.end());
  std::ofstream table(prefix.string() + "_layers.tsv");
  table << "detector\tlayer\tcycle\tx\ty\tdefect\n";
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    table << i << '\t' << nodes[i].layer + 1 << '\t' << nodes[i].cycle << '\t' << nodes[i].x << '\t' << nodes[i].y
          << '\t' << fired.contains(i) << '\n';
  }
  table.close();
  if (!table) {
    throw std::runtime_error("Cannot write detector layer table.");
  }
  std::ofstream out(prefix.string() + ".gnuplot");
  const auto fg = ThemePlotColor("black", darkMode);
  const auto faint = ThemePlotColor("#bbbbbb", darkMode);
  const auto edgeColor = ThemePlotColor("#888888", darkMode);
  const bool recovery = (native && (!diagnostic.recoveryBranches.empty() || !diagnostic.predictedFlips.empty()));
  const auto panels = layerCount + (recovery ? 1 : 0);
  const auto height = 100 + 215 * panels;
  // Size the surrounding canvas to the visible graph without rescaling its geometry.
  const auto BoundaryPoint = [&](std::size_t i) {
    const bool xCheck = (diagnostic.detectors[i].family == DetectorFamily::X_CHECK);
    const auto& n = nodes[i];
    const double x =
        (xCheck ? n.x : ((n.x < (minX + maxX) / 2) ? minX - .06 * (maxX - minX) : maxX + .06 * (maxX - minX)));
    const double y =
        ((!xCheck) ? n.y : ((n.y < (minY + maxY) / 2) ? minY - .06 * (maxY - minY) : maxY + .06 * (maxY - minY)));
    return Project(x, y, n.layer);
  };
  double graphLeft = At(0).first;
  double graphRight = graphLeft;
  const auto IncludePoint = [&](const auto& p) {
    graphLeft = std::min(graphLeft, p.first);
    graphRight = std::max(graphRight, p.first);
  };
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    IncludePoint(At(i));
  }
  for (const auto& region : description.topologyRegions) {
    for (const auto& q : region.boundary) {
      const auto p = description.positions.at(q);
      IncludePoint(Project(p.first, p.second, 0));
    }
  }
  for (const auto& edge : diagnostic.edges) {
    if (!edge.second && (includeAllEdges || edge.selected || !edge.operationLabels.empty())) {
      IncludePoint(BoundaryPoint(edge.first));
    }
  }
  if (recovery) {
    if (diagnostic.recoveryBranches.empty()) {
      for (const auto& [q, letters] : diagnostic.predictedFlips) {
        if (!letters.empty()) {
          const auto p = description.positions.at(q);
          IncludePoint(Project(p.first, p.second, 0));
        }
      }
    }
    for (const auto& branch : diagnostic.recoveryBranches) {
      for (const auto& [q, letter] : branch.correction.second) {
        const auto p = description.positions.at(q);
        IncludePoint(Project(p.first, p.second, 0));
      }
    }
  }
  const double pixelsPerUnit = 1200.0 / 13.2;
  if (graphLeft == graphRight) {
    graphLeft -= 0.5;
    graphRight += 0.5;
  }
  const double sidePadding = 32;
  const double labelGap = 24;
  const double graphWidth = (graphRight - graphLeft) * pixelsPerUnit;
  const auto width =
      static_cast<unsigned>(std::ceil(sidePadding + graphWidth + labelGap + (recovery ? 230 : 150) + 20));
  const double labelX = graphRight + labelGap / pixelsPerUnit;
  out << "set term " << PLOT_EXTENSIONS.at(extension) << " noenhanced"
      << ((extension == "pdf")
              ? " size " + VisibleNumber(width * 12.0 / 1250) + "in," + VisibleNumber(height / 100.0) + "in"
              : " size " + std::to_string(width) + ',' + std::to_string(height))
      << " background rgb '" << ThemePlotColor("white", darkMode) << "'\nset output "
      << PlotText(prefix.string() + '.' + extension) << '\n';
  WriteGnuplotTheme(out, darkMode);
  out << "unset border\nunset tics\nunset key\nset lmargin at screen " << sidePadding / width
      << "\nset rmargin at screen " << (sidePadding + graphWidth) / width << "\nset bmargin at screen " << 24.0 / height
      << "\nset tmargin at screen " << 1 - 82.0 / height << '\n'
      << "set xrange [" << graphLeft << ':' << graphRight << "]\nset yrange [-0.6:" << pitch * (panels - 1) + 3.0
      << "]\n"
      << "set label 900 " << PlotText(title + (diagnostic.singleFaultLift ? " | single-fault lift" : ""))
      << " at screen 0.5," << 1 - 25.0 / height << " center tc rgb '" << fg << "' font ',18'\n"
      << "set label 901 "
      << PlotText(
             native       ? "White: no detector flip | Red: defect | Green: correction"
                 : steane ? "White: no detector flip | Red: defect | Green: selected path"
                          : "White: no detector flip | Red: defect | Green: correction | Yellow: boundary")
      << " at screen 0.5," << 1 - 55.0 / height << " center tc rgb '" << fg << "' font ',13'\n";
  int label = 1;
  // Consecutive style groups preserve the original back-to-front stroke order.
  std::vector<std::pair<std::string, std::vector<std::array<double, 4>>>> segments;
  const auto Line = [&](auto a, auto b, const std::string& color, double width, int dash) {
    const auto style = "lc rgb '" + color + "' lw " + VisibleNumber(width) + " dt " + std::to_string(dash);
    if (segments.empty() || segments.back().first != style) {
      segments.emplace_back(style, std::vector<std::array<double, 4>>{});
    }
    segments.back().second.push_back({a.first, a.second, b.first - a.first, b.second - a.second});
  };
  for (std::size_t layer = 0; layer < panels; ++layer) {
    for (const auto& region : description.topologyRegions) {
      for (std::size_t j = 0; j < region.boundary.size(); ++j) {
        const auto a = description.positions.at(region.boundary[j]);
        const auto b = description.positions.at(region.boundary[(j + 1) % region.boundary.size()]);
        Line(Project(a.first, a.second, layer), Project(b.first, b.second, layer), faint, 0.8, 1);
      }
    }
    double first = CIRCUIT_TRACE_CYCLE_SEARCH_START;
    double last = -1;
    for (const auto& node : nodes) {
      if (node.layer == layer) {
        first = std::min(first, node.cycle);
        last = std::max(last, node.cycle);
      }
    }
    const int round = ((explicitRounds && layer < layerCount) ? *std::next(rounds.begin(), layer) : int(layer));
    const auto heading =
        ((layer == layerCount)
             ? (diagnostic.recoveryBranches.empty() ? "Native recovery prediction" : "Terminal recovery marginal")
             : (explicitRounds && round < 0)
             ? "Preparation"
             : (groupRounds ? "Round " : "Detector layer ") + std::to_string(round + 1));
    const auto subheading =
        ((layer == layerCount)
             ? (diagnostic.recoveryBranches.empty() ? "Sampled syndrome lookup" : "Analytical recovery probability")
             : "cycle " + VisibleNumber(first) + ((last == first) ? "" : " - " + VisibleNumber(last)));
    out << "set label " << label++ << ' ' << PlotText(heading) << " at " << labelX << ',' << pitch * layer + 1.8
        << " tc rgb '" << fg << "' font ',13'\n";
    out << "set label " << label++ << ' ' << PlotText(subheading) << " at " << labelX << ',' << pitch * layer + 1.35
        << " tc rgb '" << fg << "' font ',10'\n";
    if (layer == layerCount) {
      out << "set label " << label++ << " 'Virtual; not a measured layer' at " << labelX << ',' << pitch * layer + 0.95
          << " tc rgb '" << fg << "' font ',10'\n";
    }
  }
  if (native) {
    for (const auto& [support, history] : histories) {
      for (std::size_t j = 1; j < history.size(); ++j) {
        Line(At(history[j - 1]), At(history[j]), edgeColor, 1.3, 2);
      }
    }
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      for (std::size_t j = i + 1; j < nodes.size(); ++j) {
        if (nodes[i].layer != nodes[j].layer) {
          continue;
        }
        const auto& a = diagnostic.spatialSupports.at(i);
        const auto& b = diagnostic.spatialSupports.at(j);
        if (std::any_of(
                a.begin(), a.end(), [&](const auto& q) { return std::find(b.begin(), b.end(), q) != b.end(); })) {
          Line(At(i), At(j), edgeColor, 1.5, 1);
        }
      }
    }
  } else {
    for (const bool selected : {false, true}) {
      for (const auto& edge : diagnostic.edges) {
        if (edge.selected != selected) {
          continue;
        }
        auto a = At(edge.first);
        auto b = a;
        if (edge.second) {
          b = At(*edge.second);
          if (!includeAllEdges && !selected && nodes[edge.first].layer != nodes[*edge.second].layer &&
              (nodes[edge.first].x != nodes[*edge.second].x || nodes[edge.first].y != nodes[*edge.second].y)) {
            continue;
          }
        } else {
          // Artificial fallback edges have no physical cause and need not crowd the
          // overview. A selected fallback is still shown; no decoder decision is hidden.
          if (!includeAllEdges && !selected && edge.operationLabels.empty()) {
            continue;
          }
          b = BoundaryPoint(edge.first);
          out << "set label " << label++ << " '' at " << b.first << ',' << b.second << " center point pt "
              << (steane ? 6 : 7) << " ps 1.2 lc rgb '" << (steane ? edgeColor : "#e8c547") << "' front\n";
        }
        Line(a, b, selected ? "#65d6a0" : edgeColor, selected ? 3.8 : 1.15, (selected || edge.second) ? 1 : 2);
      }
    }
  }
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const auto p = At(i);
    const double roundedX =
        std::round(nodes[i].x * CIRCUIT_TRACE_COORDINATE_LABEL_SCALE) / CIRCUIT_TRACE_COORDINATE_LABEL_SCALE;
    const double roundedY =
        std::round(nodes[i].y * CIRCUIT_TRACE_COORDINATE_LABEL_SCALE) / CIRCUIT_TRACE_COORDINATE_LABEL_SCALE;
    const std::string coordinate = "(" + VisibleNumber(roundedX) + "," + VisibleNumber(roundedY) + ")";
    out << "set label " << label++ << ' ' << PlotText(coordinate) << " at " << p.first << ',' << p.second
        << " center offset 0,-1 font ',8' tc rgb '" << fg << "' front\n";
  }
  if (recovery) {
    std::map<QubitCoordinates, double> targets;
    for (const auto& branch : diagnostic.recoveryBranches) {
      for (const auto& [q, letter] : branch.correction.second) {
        targets[q] += branch.probability;
      }
    }
    if (diagnostic.recoveryBranches.empty()) {
      for (const auto& [q, letters] : diagnostic.predictedFlips) {
        if (!letters.empty()) {
          targets[q] = 1;
        }
      }
    }
    for (const auto& [q, probability] : targets) {
      const auto physical = description.positions.at(q), p = Project(physical.first, physical.second, layerCount);
      out << "set label " << label++ << ' '
          << PlotText(
                 std::string((diagnostic.detectors.front().family == DetectorFamily::X_CHECK) ? "Z(" : "X(") +
                 CoordinateText(q) + ")" +
                 (diagnostic.recoveryBranches.empty() ? " prediction" : "  " + VisibleNumber(probability * 100) + "%"))
          << " at " << p.first << ',' << p.second
          << " point pt 7 ps 1.8 lc rgb '#65d6a0' tc rgb '#65d6a0' offset 0,1 front center\n";
    }
    if (targets.empty()) {
      out << "set label " << label++ << " 'Identity recovery (100%)' at 4," << pitch * layerCount + 1
          << " center tc rgb '#65d6a0'\n";
    }
  }
  out << "plot ";
  for (const auto& [style, data] : segments) {
    out << "'-' using 1:2:3:4 with vectors nohead " << style << " notitle, ";
  }
  out << "'-' with points pt 7 ps " << (native ? 1.75 : 1.15) << " lc rgb '" << fg << "', '-' with points pt 7 ps "
      << (native ? 1.9 : 1.6) << " lc rgb '#ef6464'\n";
  for (const auto& [style, data] : segments) {
    for (const auto& point : data) {
      out << point[0] << ' ' << point[1] << ' ' << point[2] << ' ' << point[3] << '\n';
    }
    out << "e\n";
  }
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    out << At(i).first << ' ' << At(i).second << '\n';
  }
  out << "e\n";
  for (const auto i : fired) {
    out << At(i).first << ' ' << At(i).second << '\n';
  }
  out << "e\nunset output\n";
  out.close();
  if (!out) {
    throw std::runtime_error("Cannot write detector layer source.");
  }
  if (batch) {
    batch->push_back(prefix);
    return;
  }
  RunRenderer(
      GnuplotCommand() + " " + ShellPath(prefix.string() + ".gnuplot") + " >" + ShellPath(prefix.string() + ".log") +
          " 2>&1",
      prefix.string() + '.' + extension);
}

void RenderDecoderDiagnosticsImpl(
    const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace,
    const std::filesystem::path& directory,
    const std::string& caption,
    const std::string& extension,
    bool darkMode,
    PlotFrameCache* cache) {
  std::vector<std::filesystem::path> detectorPlots;
  for (const auto& [decoder, original] : trace.decoders) {
    if (original.detectors.empty()) {
      continue;
    }
    // Baseline diagnostics must not masquerade as a selected decoder's recovery.
    if (!trace.expectations.empty() && !trace.expectations.contains(decoder)) {
      continue;
    }
    std::filesystem::create_directories(directory);
    std::ofstream predictions(directory / ("decoding_" + SanitizeFilenameToken(decoder) + "_predictions.tsv"));
    predictions
        << (original.edges.empty() ? "physical_coordinate\trecovery_paulis\n" : "logical_coordinate\tparity_tags\n");
    for (const auto& [q, letters] : original.predictedFlips) {
      predictions << CoordinateText(q) << '\t';
      for (const auto letter : letters) {
        predictions << letter;
      }
      predictions << '\n';
    }
    predictions.close();
    if (!predictions) {
      throw std::runtime_error("Cannot write decoder prediction table.");
    }
    if (!original.edges.empty()) {
      auto combined = trace;
      combined.decoders = {{decoder, original}};
      RenderDecodingGraph(description, combined, directory, caption, extension, darkMode, cache);
    }
    for (const auto family : {DetectorFamily::X_CHECK, DetectorFamily::Z_CHECK, DetectorFamily::GENERIC}) {
      DecoderDiagnostic part;
      part.singleFaultLift = original.singleFaultLift;
      std::map<std::size_t, std::size_t> remap;
      for (std::size_t i = 0; i < original.detectors.size(); ++i) {
        if (original.detectors[i].family != family) {
          continue;
        }
        remap[i] = part.detectors.size();
        part.detectors.push_back(original.detectors[i]);
        part.executionCycles.push_back(
            (i < original.executionCycles.size()) ? original.executionCycles[i] : std::nullopt);
        part.syndromeRounds.push_back((i < original.syndromeRounds.size()) ? original.syndromeRounds[i] : std::nullopt);
        part.spatialSupports.push_back(
            (i < original.spatialSupports.size()) ? original.spatialSupports[i] : std::vector<QubitCoordinates>{});
      }
      if (part.detectors.empty()) {
        continue;
      }
      for (const auto i : original.flips) {
        if (remap.contains(i)) {
          part.flips.push_back(remap.at(i));
        }
      }
      for (const auto& edge : original.edges) {
        if (!remap.contains(edge.first)) {
          continue;
        }
        if (edge.second && !remap.contains(*edge.second)) {
          throw std::runtime_error("Cannot split a decoder edge spanning different check families.");
        }
        auto copy = edge;
        copy.first = remap.at(edge.first);
        if (edge.second) {
          copy.second = remap.at(*edge.second);
        }
        part.edges.push_back(copy);
      }
      for (const auto& branch : original.recoveryBranches) {
        if (branch.family == family) {
          part.recoveryBranches.push_back(branch);
        }
      }
      for (const auto& [q, letters] : original.predictedFlips) {
        for (const auto letter : letters) {
          if (family == DetectorFamily::GENERIC || letter == 'Y' ||
              (family == DetectorFamily::X_CHECK && letter == 'Z') ||
              (family == DetectorFamily::Z_CHECK && letter == 'X')) {
            part.predictedFlips[q].push_back(letter);
          }
        }
      }
      const std::string suffix =
          ((family == DetectorFamily::X_CHECK)       ? "XCheck"
               : (family == DetectorFamily::Z_CHECK) ? "ZCheck"
                                                     : "Generic");
      const std::string name = decoder + "_" + suffix;
      if (original.edges.empty()) {
        RenderTimedStep(directory, "native recovery plot", [&] {
          RenderNativeSyndromes(
              description,
              part,
              directory / ("decoding_" + SanitizeFilenameToken(name) + "_recovery"),
              description.encodingIdentifier + " | " + decoder + " | " + suffix +
                  ((family == DetectorFamily::X_CHECK) ? " (detects Z errors)" : " (detects X errors)"),
              extension,
              darkMode);
        });
      }
      if (family != DetectorFamily::GENERIC) {
        RenderTimedStep(directory, "detector overview plot", [&] {
          RenderDetectorLayers(
              description,
              part,
              directory / ("decoding_" + SanitizeFilenameToken(name)),
              description.encodingIdentifier + " | " + decoder + " | " + suffix,
              extension,
              darkMode,
              false,
              cache,
              &detectorPlots);
        });
      }
      if (family != DetectorFamily::GENERIC && !original.edges.empty()) {
        RenderTimedStep(directory, "detector full plot", [&] {
          RenderDetectorLayers(
              description,
              part,
              directory / ("decoding_" + SanitizeFilenameToken(name) + "_full"),
              description.encodingIdentifier + " | " + decoder + " | " + suffix + " | full connectivity",
              extension,
              darkMode,
              true,
              cache,
              &detectorPlots);
        });
      }
    }
  }
  if (!detectorPlots.empty()) {
    RenderTimedStep(directory, "detector plot batch", [&] {
      RenderScratch scratch;
      const auto script = scratch.directory / "detectors.gnuplot";
      std::ofstream output(script);
      for (const auto& prefix : detectorPlots) {
        output << "reset\nload " << PlotText(prefix.string() + ".gnuplot") << '\n';
      }
      output.close();
      if (!output) {
        throw std::runtime_error("Cannot write detector plot batch.");
      }
      RunRenderer(
          GnuplotCommand() + " " + ShellPath(script) + " >" + ShellPath(directory / "detectors.log") + " 2>&1",
          detectorPlots.front().string() + '.' + extension);
      for (const auto& prefix : detectorPlots) {
        if (!std::filesystem::exists(prefix.string() + '.' + extension) ||
            !std::filesystem::file_size(prefix.string() + '.' + extension)) {
          throw std::runtime_error("Missing batched detector plot: " + prefix.string());
        }
      }
    });
  }
}

void RenderDecoderDiagnostics(
    const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace,
    const std::filesystem::path& directory,
    const std::string& caption,
    const std::string& extension,
    bool darkMode) {
  RenderDecoderDiagnosticsImpl(description, trace, directory, caption, extension, darkMode, nullptr);
}

std::string TraceCaption(
    const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace,
    const std::string& source,
    std::size_t occurrences,
    std::size_t repetitions) {
  return description.circuitConfig + " | " + description.encodingIdentifier + "\nsource: " + source +
      " | execution: " + (trace.accepted ? "accepted" : "rejected") +
      (trace.configurationAveraged ? " | result: conditional configuration average; pictured history: seeded reference"
                                   : "") +
      (trace.seed ? " | seed " + std::to_string(*trace.seed) : "") +
      ((repetitions > 1) ? " | occurrences " + std::to_string(occurrences) + "/" + std::to_string(repetitions) : "");
}

void ValidateDetectorCycles(const CircuitExecutionTrace& trace) {
  for (const auto& [decoder, diagnostic] : trace.decoders) {
    if (!trace.expectations.empty() && !trace.expectations.contains(decoder)) {
      continue;
    }
    for (std::size_t i = 0; i < diagnostic.detectors.size(); ++i) {
      if (diagnostic.detectors[i].family == DetectorFamily::GENERIC) {
        continue;
      }
      if (i < diagnostic.executionCycles.size() && diagnostic.executionCycles[i]) {
        continue;
      }
      std::ostringstream detail;
      detail << "Unresolved detector measurement cycle: " << decoder << " row " << i << " family "
             << DetectorFamilyToString(diagnostic.detectors[i].family);
      for (const auto& [qubit, cycles] : diagnostic.detectors[i]) {
        detail << " (" << CoordinateText(qubit) << "):";
        for (const auto cycle : cycles) {
          detail << cycle << ',';
        }
      }
      throw std::runtime_error(detail.str());
    }
  }
}

void RenderCircuitTrace(
    const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace,
    const std::filesystem::path& directory,
    std::size_t occurrences,
    std::size_t repetitions,
    const std::string& source,
    const std::string& plotExtension,
    bool darkMode) {
  RequireAnimationEncoder();
  ValidateDetectorCycles(trace);
  std::filesystem::create_directories(directory);
  const auto caption = TraceCaption(description, trace, source, occurrences, repetitions);
  std::vector<std::string> sources(1);
  RenderTimedStep(directory, "TeX layout", [&] {
    sources.front() = WriteCircuitTex(description, trace, directory / "circuit.tex", caption, darkMode);
  });
  RenderTimedStep(directory, "PDF", [&] { CompileCircuitPdfs({directory}, directory / "PageCache", sources); });
  sources.clear();
  RenderTimedStep(
      directory, "topology", [&] { RenderTopology(description, trace, directory, caption, plotExtension, darkMode); });
  RenderTimedStep(directory, "decoding", [&] {
    RenderDecoderDiagnostics(description, trace, directory, caption, plotExtension, darkMode);
  });
}

CircuitFrameCache::CircuitFrameCache(const std::filesystem::path& directory) : storage(std::make_unique<Storage>()) {
  storage->topology.directory = std::filesystem::absolute(directory / "TopologyFrames");
  storage->decoding.directory = std::filesystem::absolute(directory / "DecoderFrames");
  std::filesystem::create_directories(storage->topology.directory);
  std::filesystem::create_directories(storage->decoding.directory);
}

CircuitFrameCache::~CircuitFrameCache() = default;

CircuitRenderContext::CircuitRenderContext(
    const CircuitDiagramDescription& description,
    const std::filesystem::path& cache,
    const std::string& extension,
    bool dark,
    std::function<void()> completed,
    std::shared_ptr<CircuitFrameCache> frames)
    : storage(std::make_unique<Storage>()) {
  RequireAnimationEncoder();
  storage->description = description;
  storage->cache = cache;
  storage->extension = extension;
  storage->dark = dark;
  storage->completed = std::move(completed);
  storage->frames = (frames ? std::move(frames) : std::make_shared<CircuitFrameCache>(cache.parent_path()));
}

CircuitRenderContext::~CircuitRenderContext() = default;

void CircuitRenderContext::Render(const std::vector<CircuitRenderRecord>& records) {
  if (records.empty()) {
    return;
  }
  auto& state = *storage;
  const auto& description = state.description;
  const auto pageCache =
      ((state.submissions == 0) ? state.cache : state.cache / ("submission-" + std::to_string(state.submissions)));
  ++state.submissions;
  std::vector<std::filesystem::path> directories;
  for (const auto& [trace, directory, source] : records) {
    ValidateDetectorCycles(trace);
    (void)source;
    if (!state.directories.insert(std::filesystem::absolute(directory).lexically_normal()).second) {
      throw std::invalid_argument("Circuit rendering jobs require distinct output directories.");
    }
    directories.push_back(directory);
  }
  std::vector<std::string> sources(records.size());
  std::vector<std::shared_ptr<BundleCompletion>> ready;
  for (const auto& directory : directories) {
    std::filesystem::create_directories(directory);
    auto completion = std::make_shared<BundleCompletion>();
    completion->completed = [callback = state.completed, directory, began = std::chrono::steady_clock::now()] {
      if (callback) {
        callback();
      }
      if (!Quiet()) {
        std::osyncstream(std::cout) << "CircuitDiagrams: finished bundle in "
                                    << std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count()
                                    << " s | " << directory.string() << '\n';
      }
    };
    ready.push_back(std::move(completion));
  }
  RenderParallel(2, [&](std::size_t pipeline) {
    if (pipeline == 0) {
      RenderParallel(records.size(), [&](std::size_t i) {
        const auto& [trace, directory, source] = records[i];
        RenderTimedStep(directory, "TeX layout", [&] {
          sources[i] = WriteCircuitTex(
              description, trace, directory / "circuit.tex", TraceCaption(description, trace, source), state.dark);
        });
      });
      RenderTimedStep(pageCache, "shared PDFs", [&] {
        CompileCircuitPdfs(directories, pageCache, sources, [&](std::size_t i) { ready[i]->Done(); });
      });
      sources.clear();
      return;
    }
    RenderParallel(records.size(), [&](std::size_t i) {
      const auto& [trace, directory, source] = records[i];
      const auto caption = TraceCaption(description, trace, source);
      RenderTimedStep(directory, "topology", [&] {
        RenderTopology(
            description, trace, directory, caption, state.extension, state.dark, &state.frames->storage->topology);
      });
      RenderTimedStep(directory, "decoding", [&] {
        RenderDecoderDiagnosticsImpl(
            description, trace, directory, caption, state.extension, state.dark, &state.frames->storage->decoding);
      });
      ready[i]->Done();
    });
  });
}

void RenderCircuitTraces(
    const CircuitDiagramDescription& description,
    const std::vector<CircuitRenderRecord>& records,
    const std::filesystem::path& cache,
    const std::string& plotExtension,
    bool darkMode,
    const std::function<void()>& completed) {
  if (records.empty()) {
    return;
  }
  CircuitRenderContext context(description, cache, plotExtension, darkMode, completed);
  context.Render(records);
}

void RenderConceptualCircuit(
    const CircuitDiagramDescription& description,
    const std::filesystem::path& directory,
    bool darkMode) {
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
    trace.execution.operations.push_back(
        {cycle, site.label, site.location.qubits, false, (site.placement == NoisePlacement::BEFORE) ? -1 : 1});
  }
  std::stable_sort(
      trace.execution.operations.begin(), trace.execution.operations.end(), [](const auto& first, const auto& second) {
        return std::tie(first.cycle, first.faultSlot) < std::tie(second.cycle, second.faultSlot);
      });
  trace.execution.endCycle = endCycle;
  std::filesystem::create_directories(directory);
  std::vector<std::string> sources(1);
  RenderTimedStep(directory, "conceptual TeX layout", [&] {
    sources.front() = WriteCircuitTex(
        description,
        trace,
        directory / "circuit.tex",
        description.circuitConfig + " | " + description.encodingIdentifier + " | conceptual circuit",
        darkMode);
  });
  RenderTimedStep(
      directory, "conceptual PDF", [&] { CompileCircuitPdfs({directory}, directory / "PageCache", sources); });
  if (!description.spacetimeDefects.empty()) {
    RenderTimedStep(directory, "conceptual spacetime", [&] {
      RenderCircuitSpacetime(description, directory / "spacetime", darkMode);
    });
  }
}

std::uint64_t CircuitDiagramRecordsIndexChecksum(const CircuitDiagramRecordsFrameIndex& frames) {
  std::uint64_t hash = FNV1A_64_OFFSET_BASIS;
  for (const auto& [offset, count] : frames) {
    for (const auto value : {offset, count}) {
      hash = (hash ^ value) * FNV1A_64_PRIME;
    }
  }
  return hash;
}

std::vector<TrialData> CircuitDiagramRecordsReadFrame(
    std::istream& input,
    bool rejected,
    const std::vector<std::size_t>* selected,
    std::size_t* recordCount) {
  std::vector<TrialData> trials;
  if (rejected) {
    std::vector<RejectedTrialData> configurations;
    if (!ReadCompressedRejectedConfigurationBatch(input, configurations, selected, recordCount)) {
      throw std::runtime_error("Missing indexed rejected-trial frame.");
    }
    trials.reserve(configurations.size());
    for (auto& configuration : configurations) {
      TrialData trial;
      trial.trialWeight = 0;
      trial.trialExpectation = 0;
      trial.randomSeed = configuration.randomSeed;
      trial.SetFaultConfiguration(configuration.faultConfiguration);
      trials.push_back(std::move(trial));
    }
  } else {
    if (!ReadCompressedTrialDataBatch(input, trials, selected, recordCount)) {
      throw std::runtime_error("Missing indexed trial frame.");
    }
    for (auto& trial : trials) {
      if (trial.trialFaultConfiguration.empty()) {
        trial.trialFaultConfiguration.emplace_back();
      }
    }
  }
  return trials;
}

bool CircuitDiagramRecordsLoadIndex(
    const std::filesystem::path& path,
    std::uint64_t size,
    std::int64_t stamp,
    bool rejected,
    CircuitDiagramRecordsFrameIndex& frames) {
  std::ifstream input(path);
  std::uint64_t savedSize;
  std::uint64_t count;
  std::uint64_t checksum;
  std::int64_t savedStamp;
  int savedKind;
  if (!(input >> savedSize >> savedStamp >> savedKind >> count >> checksum) || savedSize != size ||
      savedStamp != stamp || savedKind != static_cast<int>(rejected) ||
      count > size / CIRCUIT_TRACE_FRAME_SIZE_PREFIX_BYTES) {
    return false;
  }
  CircuitDiagramRecordsFrameIndex loaded;
  std::uint64_t total = 0;
  for (std::uint64_t i = 0; i < count; ++i) {
    std::uint64_t offset;
    std::uint64_t records;
    if (!(input >> offset >> records) || offset >= size || size - offset < CIRCUIT_TRACE_FRAME_SIZE_PREFIX_BYTES ||
        (i == 0 && offset != 0) || (i && offset <= loaded.back().first) ||
        (i && offset - loaded.back().first < CIRCUIT_TRACE_FRAME_SIZE_PREFIX_BYTES) ||
        records > std::numeric_limits<std::uint64_t>::max() - total) {
      return false;
    }
    total += records;
    loaded.emplace_back(offset, records);
  }
  input >> std::ws;
  if (!input.eof() || (size && loaded.empty()) || checksum != CircuitDiagramRecordsIndexChecksum(loaded)) {
    return false;
  }
  frames = std::move(loaded);
  return true;
}

void CircuitDiagramRecordsSaveIndex(
    const std::filesystem::path& path,
    std::uint64_t size,
    std::int64_t stamp,
    bool rejected,
    const CircuitDiagramRecordsFrameIndex& frames) {
  std::ostringstream output;
  output << size << ' ' << stamp << ' ' << rejected << ' ' << frames.size() << ' '
         << CircuitDiagramRecordsIndexChecksum(frames) << '\n';
  for (const auto& [offset, count] : frames) {
    output << offset << ' ' << count << '\n';
  }
  try {
    RenderScratch::PublishBytes(output.str(), path);
  } catch (const std::exception&) {
    if (Verbose()) {
      std::osyncstream(std::cerr) << "Warning: CircuitDiagrams could not retain the optional record index | "
                                  << path.string() << '\n';
    }
  }
}

void AppendDiagramRecordIndex(
    const std::filesystem::path& file,
    bool rejected,
    std::uint64_t previousSize,
    std::filesystem::file_time_type previousTime,
    std::size_t count) {
  if (!count) {
    return;
  }
  // This is an optional derived product. Failure must not turn a successful raw
  // append into a failed simulation transaction; selection can rebuild it.
  try {
    const auto path = std::filesystem::path(file.string() + ".diagram-index");
    CircuitDiagramRecordsFrameIndex frames;
    if (previousSize &&
        !CircuitDiagramRecordsLoadIndex(
            path, previousSize, static_cast<std::int64_t>(previousTime.time_since_epoch().count()), rejected, frames)) {
      return;
    }
    const auto size = std::filesystem::file_size(file);
    if (size <= previousSize) {
      return;
    }
    frames.emplace_back(previousSize, count);
    CircuitDiagramRecordsSaveIndex(
        path,
        size,
        static_cast<std::int64_t>(std::filesystem::last_write_time(file).time_since_epoch().count()),
        rejected,
        frames);
  } catch (const std::filesystem::filesystem_error&) {
    if (Verbose()) {
      std::osyncstream(std::cerr) << "Warning: CircuitDiagrams could not extend the optional record index | "
                                  << file.string() << '\n';
    }
  }
}

std::vector<TrialData> SampleDiagramRecords(
    const std::filesystem::path& file,
    bool rejected,
    std::size_t limit,
    std::mt19937_64& rng,
    std::size_t* recordCount) {
  if (recordCount) {
    *recordCount = 0;
  }
  if ((limit == 0 && !recordCount) || !std::filesystem::exists(file)) {
    return {};
  }
  const auto start = std::chrono::steady_clock::now();
  const auto size = std::filesystem::file_size(file);
  const auto modified = std::filesystem::last_write_time(file);
  const auto stamp = static_cast<std::int64_t>(modified.time_since_epoch().count());
  const auto statisticsFile = GetStatisticsFileBesideStratumFile(file);
  std::uint64_t committed = 0;
  if (statisticsFile.empty()) {
    committed = GetCompleteCompressedFrameLength(file);
  } else {
    const auto committedLengths = GetCommittedStoredTrialLengths(statisticsFile);
    committed = (rejected ? committedLengths.rejectedBytes : committedLengths.trialBytes);
  }
  if (committed == 0) {
    return {};
  }
  const auto path = std::filesystem::path(file.string() + ".diagram-index");
  CircuitDiagramRecordsFrameIndex frames;
  bool reused = CircuitDiagramRecordsLoadIndex(path, size, stamp, rejected, frames);
  // An index written with an append also covers a batch whose statistics were never committed.
  std::erase_if(frames, [committed](const auto& frame) { return frame.first >= committed; });
  std::vector<char> buffer(CIRCUIT_TRACE_RECORD_READ_BUFFER_BYTES);
  std::ifstream input;
  input.rdbuf()->pubsetbuf(buffer.data(), static_cast<std::streamsize>(buffer.size()));
  input.open(file, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Cannot open circuit diagnostic data: " + file.string());
  }
  const auto Unchanged = [&] {
    if (std::filesystem::file_size(file) != size || std::filesystem::last_write_time(file) != modified) {
      throw std::runtime_error("Saved trial source changed during diagram selection: " + file.string());
    }
  };
  std::size_t decoded = 0;
  const auto Build = [&] {
    frames.clear();
    input.clear();
    input.seekg(0);
    std::uint64_t offset = 0;
    while (offset < committed) {
      std::size_t count = 0;
      const std::vector<std::size_t> none;
      CircuitDiagramRecordsReadFrame(input, rejected, &none, &count);
      ++decoded;
      frames.emplace_back(offset, count);
      const auto next = input.tellg();
      if (next < 0 || static_cast<std::uint64_t>(next) <= offset || static_cast<std::uint64_t>(next) > committed) {
        throw std::runtime_error("Invalid trial frame boundary: " + file.string());
      }
      offset = static_cast<std::uint64_t>(next);
    }
    Unchanged();
    CircuitDiagramRecordsSaveIndex(path, size, stamp, rejected, frames);
  };
  const auto originalRng = rng;
  const auto Select = [&] {
    std::uint64_t total = 0;
    for (const auto& [offset, count] : frames) {
      (void)offset;
      if (count > std::numeric_limits<std::uint64_t>::max() - total) {
        throw std::runtime_error("Too many indexed records.");
      }
      total += count;
    }
    if (recordCount) {
      *recordCount = total;
    }
    const auto amount = std::min<std::uint64_t>(limit, total);
    // Floyd's algorithm samples record indices across frames, so unequal batch sizes
    // do not bias the selection. Sorting only determines the display order.
    std::set<std::uint64_t> chosen;
    for (auto j = total - amount; j < total; ++j) {
      const auto candidate = std::uniform_int_distribution<std::uint64_t>(0, j)(rng);
      if (!chosen.insert(candidate).second) {
        chosen.insert(j);
      }
    }
    std::vector<TrialData> result;
    auto next = chosen.begin();
    std::uint64_t first = 0;
    for (const auto& [offset, count] : frames) {
      if (next == chosen.end()) {
        break;
      }
      if (*next < first + count) {
        input.clear();
        input.seekg(static_cast<std::streamoff>(offset));
        std::vector<std::size_t> selected;
        while (next != chosen.end() && *next < first + count) {
          selected.push_back(*(next++) - first);
        }
        std::size_t actual = 0;
        auto trials = CircuitDiagramRecordsReadFrame(input, rejected, &selected, &actual);
        ++decoded;
        if (actual != count) {
          throw std::runtime_error("Indexed frame record count differs from source.");
        }
        for (auto& trial : trials) {
          result.push_back(std::move(trial));
        }
      }
      first += count;
    }
    if (result.size() != amount) {
      throw std::runtime_error("Incomplete indexed record selection.");
    }
    Unchanged();
    return result;
  };
  const auto Attempt = [&]() -> std::optional<std::vector<TrialData>> {
    try {
      if (!reused) {
        Build();
      }
      return Select();
    } catch (const std::exception&) {
      Unchanged();
      return std::nullopt;
    }
  };
  auto selection = Attempt();
  if (!selection.has_value() && reused) {
    // A damaged index must not conceal a readable source; a full scan rebuilds it.
    reused = false;
    rng = originalRng;
    selection = Attempt();
  }
  if (!selection.has_value()) {
    // An unreadable saved source is replayed as holding no records; without its statistics file, the next load finds
    // the damage and the next export restarts the stratum.
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    DiscardDamagedStratumStatistics(statisticsFile);
    rng = originalRng;
    if (recordCount) {
      *recordCount = 0;
    }
    if (Verbose()) {
      std::osyncstream(std::cerr) << "Note: CircuitDiagrams treats unreadable saved records as empty | "
                                  << file.string() << '\n';
    }
    return {};
  }
  auto result = std::move(*selection);
  if (!Quiet()) {
    std::osyncstream(std::cout) << "CircuitDiagrams: record selection index=" << (reused ? "reused" : "built")
                                << " frames=" << decoded << '/' << frames.size() << " selected=" << result.size()
                                << " seconds="
                                << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                                << " | " << file.string() << '\n';
  }
  return result;
}

std::size_t CountDiagramRecords(const std::filesystem::path& file, bool rejected) {
  std::size_t total = 0;
  std::mt19937_64 indexing(0);
  SampleDiagramRecords(file, rejected, 0, indexing, &total);
  return total;
}

std::vector<std::array<std::size_t, 2>> SelectDiagramQuotas(
    std::vector<std::array<std::size_t, 2>> capacities,
    std::size_t limit,
    std::mt19937_64& rng) {
  std::vector<std::array<std::size_t, 2>> quotas(capacities.size(), {0, 0});
  for (std::size_t source = 0; source < 2; ++source) {
    std::vector<std::size_t> active;
    for (std::size_t i = 0; i < capacities.size(); ++i) {
      if (capacities[i][source]) {
        active.push_back(i);
      }
    }
    for (std::size_t draw = 0; draw < limit && !active.empty(); ++draw) {
      const auto slot = std::uniform_int_distribution<std::size_t>(0, active.size() - 1)(rng);
      const auto group = active[slot];
      ++quotas[group][source];
      if (--capacities[group][source] == 0) {
        active[slot] = active.back();
        active.pop_back();
      }
    }
  }
  return quotas;
}

void CreateOutputDirectory(const std::filesystem::path& path, std::set<std::filesystem::path>& created) {
  if (path.empty() || created.contains(path)) {
    return;
  }
  const auto parent = path.parent_path();
  if (parent != path) {
    CreateOutputDirectory(parent, created);
  }
  std::filesystem::create_directory(path);
  created.insert(path);
}

std::map<double, std::set<std::size_t>> DiagramStrata(
    const std::filesystem::path& directory,
    const std::string& backend) {
  std::map<double, std::set<std::size_t>> result;
  if (!std::filesystem::exists(directory)) {
    return result;
  }
  for (const auto& reference : std::filesystem::directory_iterator(directory)) {
    if (!reference.is_directory()) {
      continue;
    }
    double value;
    try {
      value = ParseFloatingPoint(reference.path().filename().string(), "DiagramStrata");
    } catch (const std::invalid_argument&) {
      continue;
    }
    if (!IsFiniteDistributionDouble(value) || value < 0) {
      continue;
    }
    const auto HasCommittedRecords = [&](std::size_t faultCount, bool includeRejected) {
      try {
        const auto committed = GetCommittedStoredTrialLengths(reference.path(), backend, faultCount);
        return committed.trialBytes > 0 || (includeRejected && committed.rejectedBytes > 0);
      } catch (const std::runtime_error&) {
        return false;
      }
    };
    if (backend != "StabilizerState") {
      if (HasCommittedRecords(0, false)) {
        result[value].insert(0);
      }
      continue;
    }
    std::set<std::size_t> storedFaultCounts;
    for (const auto& file : std::filesystem::directory_iterator(reference.path())) {
      const auto name = file.path().filename().string();
      const auto separator = name.find('_');
      if (separator == std::string::npos || separator == 0 ||
          !std::all_of(name.begin(), name.begin() + separator, [](unsigned char c) { return std::isdigit(c); })) {
        continue;
      }
      if (name.substr(separator) != "_data.bin.zst" && name.substr(separator) != "_rejected_configurations.bin.zst") {
        continue;
      }
      if (file.is_regular_file()) {
        storedFaultCounts.insert(ParseSize(name.substr(0, separator), "DiagramStrata"));
      }
    }
    for (const auto faultCount : storedFaultCounts) {
      if (HasCommittedRecords(faultCount, true)) {
        result[value].insert(faultCount);
      }
    }
  }
  return result;
}

void VisualizeCircuitDiagrams(const Configurator& cfg, std::size_t limit) {
  if (limit == 0) {
    return;
  }
  const auto range = std::make_tuple(cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution);
  std::set<std::array<std::string, 5>> uniqueJobs;
  for (const auto& parent : cfg.circuitConfigs) {
    for (const auto& noise : cfg.noises) {
      Noise probe(noise, range, cfg.physicalMetric, cfg.noisePlacement, cfg.decompositionApproximationTolerance);
      for (const auto& resolved : Circuit::ResolveCompositeCircuitConfigurations(parent, probe)) {
        for (const auto& circuit : Circuit::GetComponentCircuitConfigurations(resolved)) {
          for (const auto& parentEncoding : cfg.encodings) {
            for (const auto& encoding : Encoding::GetComponentEncodingSchemes(parentEncoding, circuit, range)) {
              for (const auto& backend : cfg.simulators) {
                Encoding encodingProbe(encoding);
                for (const auto& decoder : Encoding::FilterSupportedDecoders(encodingProbe(), cfg.decoders)) {
                  uniqueJobs.insert({circuit, encoding, noise, decoder, backend});
                }
              }
            }
          }
        }
      }
    }
  }
  std::vector<std::array<std::string, 5>> jobs;
  if (uniqueJobs.empty()) {
    return;
  }
  std::set<std::filesystem::path> experimentPaths;
  for (const auto& job : uniqueJobs) {
    const auto& [circuitConfig, encoding, noise, decoder, backend] = job;
    const auto path = Experiment::GetExperimentPath(
        circuitConfig,
        encoding,
        noise,
        cfg.physicalMetric,
        backend,
        decoder,
        cfg.noisePlacement,
        cfg.decompositionApproximationTolerance);
    if (experimentPaths.insert(path).second) {
      jobs.push_back(job);
    }
  }
  std::vector<std::string> failures(jobs.size());
  std::vector<std::size_t> rendered(jobs.size(), 0);
  std::vector<std::array<double, 5>> phases(jobs.size());
  std::vector<std::map<double, std::set<std::size_t>>> storedStrata(jobs.size());
  std::size_t maximumDiagrams = 0;
  for (std::size_t index = 0; index < jobs.size(); ++index) {
    const auto& [circuitConfig, encoding, noise, decoder, backend] = jobs[index];
    const auto path = Experiment::GetExperimentPath(
        circuitConfig,
        encoding,
        noise,
        cfg.physicalMetric,
        backend,
        decoder,
        cfg.noisePlacement,
        cfg.decompositionApproximationTolerance);
    storedStrata[index] = DiagramStrata(DATA_PATH / path, backend);
    std::size_t groups = 0;
    for (const auto& [reference, counts] : storedStrata[index]) {
      // Rejection replay can select stored references outside the requested interval.
      if (!(cfg.useRejectionSampling && backend == "StabilizerState") &&
          (reference < cfg.minPhysicalMetric || reference > cfg.maxPhysicalMetric)) {
        continue;
      }
      for (const auto count : counts) {
        if (backend == "StabilizerState" && cfg.useFaultCountRange &&
            (count < cfg.minFaultCount || count > cfg.maxFaultCount)) {
          continue;
        }
        ++groups;
      }
    }
    if (groups) {
      maximumDiagrams += 1 + 2 * limit;
    }
  }
  const auto start = std::chrono::steady_clock::now();
  std::atomic<std::size_t> completed{0};
  if (!Quiet()) {
    std::cout << "CircuitDiagrams: " << jobs.size() << " deduplicated contexts; at most " << maximumDiagrams
              << " diagrams (one conceptual per context, up to " << limit << " accepted and " << limit
              << " rejected records per context across reference strengths and strata)." << std::endl;
  }
  const auto Complete = [&] {
    const auto count = ++completed;
    if (!Quiet()) {
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      std::osyncstream(std::cout) << "CircuitDiagrams: " << count << " completed / " << maximumDiagrams
                                  << " planned upper bound | elapsed " << seconds << " s" << std::endl;
    }
  };
  std::vector<std::size_t> indices(jobs.size());
  std::iota(indices.begin(), indices.end(), std::size_t{0});
  const auto invocation = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  // Prepare outside the parallel region: blocked setup jobs would otherwise occupy
  // the workers needed by nested parallel fault-outcome generation.
  std::vector<std::unique_ptr<Circuit>> circuits(jobs.size());
  for (const auto index : indices) {
    if (storedStrata[index].empty()) {
      continue;
    }
    const auto& [circuitConfig, encoding, noiseScheme, decoder, backend] = jobs[index];
    const auto began = std::chrono::steady_clock::now();
    try {
      const auto experimentPath = Experiment::GetExperimentPath(
          circuitConfig,
          encoding,
          noiseScheme,
          cfg.physicalMetric,
          backend,
          decoder,
          cfg.noisePlacement,
          cfg.decompositionApproximationTolerance);
      auto owned = std::make_unique<Circuit>(
          circuitConfig,
          noiseScheme,
          range,
          cfg.physicalMetric,
          encoding,
          std::vector<std::string>{},
          backend,
          cfg.quickSimulation,
          cfg.noisePlacement,
          cfg.decompositionApproximationTolerance);
      auto& circuit = *owned;
      try {
        circuit().encoding().LoadReplaySetup(DATA_PATH / experimentPath / "ReplaySetup", circuit().noise, backend);
      } catch (const std::runtime_error& error) {
        if (Verbose()) {
          std::osyncstream(std::cerr)
              << "Warning: CircuitDiagrams skips saved trials whose replay setup cannot be loaded | " << circuitConfig
              << " | " << encoding << " | " << decoder << ": " << error.what() << std::endl;
        }
        storedStrata[index].clear();
        continue;
      }
      circuit().noise.localization().Initialize(circuit().encoding, circuit().noise);
      circuit().decoding = Decoding({decoder});
      if (circuit().encoding().CheckDecoderSupport(circuit().decoding.GetDecoderIdentifiers())) {
        circuit().decoding.Initialize(circuit().encoding, circuit().noise, circuit().GetCircuitIdentifier());
      }
      circuits[index] = std::move(owned);
    } catch (const std::exception& error) {
      failures[index] = circuitConfig + " | " + encoding + " | " + noiseScheme + " | " + decoder + ": " + error.what();
    }
    phases[index][0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    if (!Quiet()) {
      std::osyncstream(std::cout) << "CircuitDiagrams: prepared context " << index + 1 << '/' << jobs.size() << " in "
                                  << phases[index][0] << " s | " << circuitConfig << " | " << encoding << " | "
                                  << decoder << std::endl;
    }
  }
  // Strength-specific cache publication remains protected; no decoder construction here.
  std::mutex weightMutex;
  auto frames = std::make_shared<CircuitFrameCache>(
      RESULTS_PATH / "Visualizations" / "CircuitDiagrams" / "SharedFrames" / invocation);
  const auto Execute = [&](std::size_t index) {
    const auto& [circuitConfig, encoding, noiseScheme, decoder, backend] = jobs[index];
    const auto setupStart = std::chrono::steady_clock::now();
    const auto Measure = [&](std::size_t phase, const auto& action) {
      const auto began = std::chrono::steady_clock::now();
      try {
        action();
      } catch (...) {
        phases[index][phase] += std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        throw;
      }
      phases[index][phase] += std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    };
    try {
      const auto experimentPath = Experiment::GetExperimentPath(
          circuitConfig,
          encoding,
          noiseScheme,
          cfg.physicalMetric,
          backend,
          decoder,
          cfg.noisePlacement,
          cfg.decompositionApproximationTolerance);
      const auto& strata = storedStrata[index];
      if (strata.empty() || !circuits[index]) {
        return;
      }
      auto& circuit = *circuits[index];
      std::vector<double> available;
      for (const auto& [reference, counts] : strata) {
        (void)counts;
        available.push_back(reference);
      }
      std::vector<double> references;
      if (cfg.useRejectionSampling && backend == "StabilizerState") {
        references = circuit().noise.localization().GetStoredNoiseReferencesCoveringRange(
            circuit().GetCircuitIdentifier(true),
            circuit().noise,
            circuit().encoding,
            available,
            cfg.minPhysicalMetric,
            cfg.maxPhysicalMetric,
            cfg.minimumRejectionAcceptance);
      } else {
        for (const auto reference : available) {
          if (reference >= cfg.minPhysicalMetric && reference <= cfg.maxPhysicalMetric) {
            references.push_back(reference);
          }
        }
      }
      std::mt19937_64 rng(std::random_device{}());
      std::vector<std::pair<double, std::size_t>> groups;
      std::vector<std::array<std::size_t, 2>> capacities;
      for (const auto reference : references) {
        const auto found = std::find_if(strata.begin(), strata.end(), [&](const auto& item) {
          return ToScientificString(item.first) == ToScientificString(reference);
        });
        if (found == strata.end()) {
          continue;
        }
        for (const auto count : found->second) {
          if (backend == "StabilizerState" && cfg.useFaultCountRange &&
              (count < cfg.minFaultCount || count > cfg.maxFaultCount)) {
            continue;
          }
          std::array<std::size_t, 2> records{};
          for (std::size_t source = 0; source < 2; ++source) {
            records[source] = CountDiagramRecords(
                DATA_PATH / experimentPath / ToScientificString(reference) /
                    TrialStorageFile(backend, count, source ? "rejected_configurations.bin.zst" : "data.bin.zst"),
                source != 0);
          }
          groups.emplace_back(reference, count);
          capacities.push_back(records);
        }
      }
      const auto quotas = SelectDiagramQuotas(capacities, limit, rng);
      std::map<std::pair<double, std::size_t>, std::array<std::size_t, 2>> selected;
      for (std::size_t i = 0; i < groups.size(); ++i) {
        if (quotas[i][0] || quotas[i][1]) {
          selected.emplace(groups[i], quotas[i]);
        }
      }
      if (selected.empty()) {
        return;
      }
      const auto description = circuit().encoding().DescribeCircuit(circuitConfig, circuit().noise, backend);
      phases[index][0] += std::chrono::duration<double>(std::chrono::steady_clock::now() - setupStart).count();
      std::set<std::filesystem::path> outputParents;
      const auto conceptualDirectory =
          RESULTS_PATH / "Visualizations" / "CircuitDiagrams" / experimentPath / invocation / "Conceptual";
      CreateOutputDirectory(conceptualDirectory.parent_path(), outputParents);
      std::ofstream selection(conceptualDirectory.parent_path() / "selection.tsv");
      selection << "reference\tstratum\tsource\tseed\toutput\n";
      bool conceptualRendered = false;
      CircuitRenderContext renderer(
          description,
          conceptualDirectory.parent_path() / "PageCache",
          cfg.plotExtension,
          cfg.darkMode,
          Complete,
          frames);
      for (const auto reference : references) {
        const auto availableIt = std::find_if(strata.begin(), strata.end(), [&](const auto& item) {
          return ToScientificString(item.first) == ToScientificString(reference);
        });
        if (availableIt == strata.end()) {
          continue;
        }
        bool noisePrepared = false;
        for (const auto count : availableIt->second) {
          const auto quota = selected.find({reference, count});
          if (quota == selected.end()) {
            continue;
          }
          if (backend == "StabilizerState" && cfg.useFaultCountRange &&
              (count < cfg.minFaultCount || count > cfg.maxFaultCount)) {
            continue;
          }
          std::vector<CircuitRenderRecord> records;
          Measure(0, [&] {
            std::lock_guard lock(weightMutex);
            circuit().noise.localization().UpdateNoiseParameter(reference, count);
            // Only the conditional count changes between strata; channels and decoder weights do not.
            if (!noisePrepared) {
              circuit().noise.localization().ConstructNoiseMap(circuit().encoding, circuit().noise);
              circuit().decoding.RefreshDecoderWeights(
                  circuit().encoding, circuit().noise, circuit().GetCircuitIdentifier());
              noisePrepared = true;
            }
          });
          const auto inputDirectory = DATA_PATH / experimentPath / ToScientificString(reference);
          const auto outputDirectory = RESULTS_PATH / "Visualizations" / "CircuitDiagrams" / experimentPath /
              ToScientificString(reference) /
              ((backend == "StabilizerState") ? "k_" + std::to_string(count) : "Direct") / invocation;
          if (!conceptualRendered) {
            Measure(4, [&] { RenderConceptualCircuit(description, conceptualDirectory, cfg.darkMode); });
            conceptualRendered = true;
            Complete();
          }
          Measure(3, [&] {
            CreateOutputDirectory(outputDirectory, outputParents);
            std::ofstream conceptualLink(outputDirectory / "conceptual.txt");
            // Both paths are constructed beneath the same results root; resolving
            // filesystem aliases again is unnecessary for this relative link.
            conceptualLink << (conceptualDirectory / "circuit.pdf").lexically_relative(outputDirectory).generic_string()
                           << '\n';
            conceptualLink.close();
            if (!conceptualLink) {
              throw std::runtime_error("Cannot write shared conceptual diagram reference.");
            }
          });
          for (const bool rejected : {false, true}) {
            if (quota->second[rejected] == 0) {
              continue;
            }
            const std::string source = (rejected ? "RejectedSource" : "AcceptedSource");
            std::vector<TrialData> samples;
            Measure(1, [&] {
              samples = SampleDiagramRecords(
                  inputDirectory /
                      TrialStorageFile(backend, count, rejected ? "rejected_configurations.bin.zst" : "data.bin.zst"),
                  rejected,
                  quota->second[rejected],
                  rng);
            });
            for (std::size_t sample = 0; sample < samples.size(); ++sample) {
              CircuitExecutionTrace trace;
              Measure(2, [&] {
                trace = circuit().encoding().ReplayTrial(
                    circuitConfig, samples[sample], circuit().noise, circuit().decoding, backend);
                if (trace.accepted == rejected) {
                  throw std::runtime_error("Replay acceptance differs from the saved source record.");
                }
                if (!rejected) {
                  const auto key = Decoding::ConstructDecoderIdentifier(decoder);
                  if (!trace.expectations.contains(key) ||
                      std::abs(trace.expectations.at(key) - samples[sample].trialExpectation) >
                          CIRCUIT_TRACE_REPLAY_EXPECTATION_TOLERANCE) {
                    throw std::runtime_error(
                        "Replay contribution differs from the saved trial: seed=" +
                        std::to_string(samples[sample].randomSeed) + " reference=" + ToScientificString(reference) +
                        " k=" + std::to_string(count) + " saved=" + std::to_string(samples[sample].trialExpectation) +
                        " replay=" +
                        (trace.expectations.contains(key) ? std::to_string(trace.expectations.at(key)) : "missing"));
                  }
                }
              });
              const auto destination = outputDirectory / source / ("record_" + std::to_string(sample));
              selection << ToScientificString(reference) << '\t'
                        << ((backend == "StabilizerState") ? std::to_string(count) : "Direct") << '\t' << source << '\t'
                        << samples[sample].randomSeed << '\t'
                        << destination.lexically_relative(conceptualDirectory.parent_path()).generic_string() << '\n';
              records.emplace_back(std::move(trace), destination, source);
            }
          }
          // Preserve context caches while publishing this stratum before loading the next.
          Measure(4, [&] { renderer.Render(records); });
          rendered[index] += records.size();
        }
      }
      selection.close();
      if (!selection) {
        throw std::runtime_error("Cannot write circuit diagram selection manifest.");
      }
    } catch (const std::exception& error) {
      failures[index] = circuitConfig + " | " + encoding + " | " + noiseScheme + " | " + decoder + ": " + error.what();
    }
  };
  // par, not par_unseq: contexts catch exceptions, lock the weight cache and write synchronized progress.
  std::for_each(std::execution::par, indices.begin(), indices.end(), Execute);
  if (!Quiet()) {
    std::array<double, 5> totals{};
    for (const auto& times : phases) {
      for (std::size_t i = 0; i < totals.size(); ++i) {
        totals[i] += times[i];
      }
    }
    std::cout << "CircuitDiagrams: elapsed="
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
              << " s; summed parallel phase seconds: setup=" << totals[0] << " records=" << totals[1]
              << " replay=" << totals[2] << " directories=" << totals[3] << " rendering=" << totals[4]
              << " (overlapping worker times, not additive wall time)" << std::endl;
  }
  std::size_t failureCount = 0;
  for (const auto& failure : failures) {
    if (!failure.empty()) {
      std::cerr << failure << '\n';
      ++failureCount;
    }
  }
  if (failureCount) {
    throw std::runtime_error("CircuitDiagrams failed for " + std::to_string(failureCount) + " experiment contexts.");
  }
  const auto total = std::accumulate(rendered.begin(), rendered.end(), std::size_t{0});
  if (total == 0) {
    throw std::runtime_error("CircuitDiagrams: no saved records matched the requested contexts and ranges.");
  }
  if (!Quiet()) {
    std::cout << "CircuitDiagrams: " << total << " saved trial replays rendered.\n";
  }
}
