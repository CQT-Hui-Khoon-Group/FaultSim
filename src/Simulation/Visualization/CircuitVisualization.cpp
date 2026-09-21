////////////////////////////////////////////////////////////
/// @file CircuitVisualization.cpp
/// @brief Circuit page layout, reusable vector artwork, and PDF composition.
///
/// Lays out conceptual and recorded circuits, builds reusable vector artwork,
/// and assembles paginated PDFs. Native composition handles supported drawing
/// commands while LaTeX renders symbols and complete fallback pages when needed.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "CircuitVisualization.hpp"

#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Numeric.hpp>
#include <Simulation/Utility/Process.hpp>
#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cairo-pdf.h>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <execution>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <poppler.h>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <syncstream>
#include <unordered_map>

std::vector<ConceptualNoiseSite> BuildConceptualNoiseSites(const Noise& noise) {
  const auto& localizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& localizedMultipliers = noise.localization().GetEncodedLocalizedMultipliers();
  if (localizedSchedule.size() != localizedMultipliers.size()) {
    throw std::runtime_error("BuildConceptualNoiseSites: localized schedule/multiplier size mismatch.");
  }

  std::set<uint8_t> localizedChannelIndices;
  std::set<std::int64_t> localizedMultiplierLanes;
  for (std::size_t siteIndex = 0; siteIndex < localizedSchedule.size(); ++siteIndex) {
    localizedChannelIndices.insert(localizedSchedule[siteIndex].second);
    localizedMultiplierLanes.insert(QuantizeDouble(localizedMultipliers[siteIndex]));
  }
  const bool includeChannelIndex = (localizedChannelIndices.size() > 1);
  const bool includeRelativeStrength = (noise.RelativePhysicalMetricValues() && localizedMultiplierLanes.size() > 1);

  std::vector<ConceptualNoiseSite> conceptualSites;
  conceptualSites.reserve(localizedSchedule.size());
  for (std::size_t siteIndex = 0; siteIndex < localizedSchedule.size(); ++siteIndex) {
    const auto& [location, channelIndex] = localizedSchedule[siteIndex];
    std::string label = "\\mathcal{N}";
    if (includeChannelIndex) {
      label += "_{" + std::to_string(channelIndex) + "}";
    }
    if (includeRelativeStrength) {
      std::ostringstream multiplierStream;
      multiplierStream << std::setprecision(3) << std::defaultfloat << localizedMultipliers[siteIndex];
      label += "^{(r=" + multiplierStream.str() + ")}";
    }
    conceptualSites.push_back(
        {location, std::move(label), noise.localization().GetEncodedLocalizedNoisePlacement(siteIndex)});
  }
  return conceptualSites;
}

std::string EscapeLatex(const std::string& s) {
  std::string out;
  out.reserve(s.size() * 2);
  for (char c : s) {
    if (c == '#' || c == '$' || c == '%' || c == '&' || c == '_' || c == '{' || c == '}' || c == '~' || c == '^' ||
        c == '\\') {
      out.push_back('\\');
    }
    out.push_back(c);
  }
  return out;
}

std::string QubitLabel(const QubitCoordinates& q) {
  std::ostringstream oss;
  oss << "$(";
  for (std::size_t i = 0; i < q.size(); ++i) {
    if (i) {
      oss << ",";
    }
    oss << q[i];
  }
  oss << ")$";
  return oss.str();
}

std::vector<QubitCoordinates> CollectSortedQubits(const std::vector<std::vector<CircuitLayout>>& batches) {
  std::set<QubitCoordinates, QubitWireOrderLess> qs;
  for (const auto& batch : batches) {
    for (const auto& layout : batch) {
      for (const auto& cycle : layout) {
        for (const auto& [op, qubits] : cycle) {
          (void)(op);
          for (const auto& q : qubits) {
            qs.insert(q);
          }
        }
      }
    }
  }
  return std::vector<QubitCoordinates>(qs.begin(), qs.end());
}

std::map<QubitCoordinates, std::size_t> WireRowMap(const std::vector<QubitCoordinates>& sorted) {
  std::map<QubitCoordinates, std::size_t> m;
  for (std::size_t i = 0; i < sorted.size(); ++i) {
    m[sorted[i]] = i;
  }
  return m;
}

InstructionCycle MergeAtDepth(const std::vector<CircuitLayout>& batch, std::size_t depth) {
  InstructionCycle merged;
  for (const auto& layout : batch) {
    if (depth >= layout.size()) {
      continue;
    }
    const auto& cycle = layout[depth];
    for (const auto& [op, qubits] : cycle) {
      auto& slot = merged[op];
      slot.insert(slot.end(), qubits.begin(), qubits.end());
    }
  }
  return merged;
}

std::size_t MaxDepth(const std::vector<CircuitLayout>& batch) {
  std::size_t d = 0;
  for (const auto& layout : batch) {
    d = std::max(d, layout.size());
  }
  return d;
}

int ApproximateVisibleLatexChars(const std::string& s) {
  int visible = 0;
  for (std::size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (c == '\\') {
      std::size_t j = i + 1;
      while (j < s.size() && std::isalpha(static_cast<unsigned char>(s[j])) != 0) {
        ++j;
      }
      i = ((j > i + 1) ? (j - 1) : i);
      continue;
    }
    if (c == '{' || c == '}' || c == '^' || c == '_') {
      continue;
    }
    ++visible;
  }
  return std::max(visible, 1);
}

std::string GatePrefixWithAdaptiveWidth(
    const std::string& label,
    const std::string& styleName,
    double baseWidthEm,
    double heightEm) {
  const int visibleChars = ApproximateVisibleLatexChars(label);
  const double widthFromText = 0.62 * visibleChars + 0.95;
  const double widthEm = std::max(baseWidthEm, widthFromText);
  std::ostringstream oss;
  oss << "\\gate[disable auto height";
  if (!styleName.empty()) {
    oss << ",style=" << styleName;
  }
  oss << "][" << widthEm << "em][" << heightEm << "em]";
  return oss.str();
}

std::string IdealGateBody(const std::string& op) {
  if (op == "H") {
    return "H";
  }
  if (op == "X" || op == "Y" || op == "Z") {
    return op;
  }
  if (op == "CNOT") {
    return "\\mathrm{CNOT}";
  }
  if (op == "I") {
    return "\\mathrm{I}";
  }
  if (op.size() >= 2 && op[0] == 'M') {
    return "\\mathrm{" + EscapeLatex(op) + "}";
  }
  return "\\mathrm{" + EscapeLatex(op) + "}";
}

Column MakeFaultColumn(
    std::uint64_t noisyIdx,
    int slot,
    const SampledFaultConfiguration& faults,
    const std::vector<std::pair<CircuitLocation, uint8_t>>& encodedLocalizedSchedule,
    const std::map<QubitCoordinates, std::size_t>& wireRow,
    std::size_t numWires) {
  Column col(numWires, "\\qw ");
  const auto cycleFaultConfigurationIt = faults.find(noisyIdx);
  if (cycleFaultConfigurationIt == faults.end()) {
    return col;
  }

  const auto& cycleFaults =
      ((slot == 0) ? cycleFaultConfigurationIt->second.first : cycleFaultConfigurationIt->second.second);
  const auto& labelTable = GetSerializedFaultOperationLabelTable();

  for (std::size_t faultIndex = 0; faultIndex < cycleFaults.first.size(); ++faultIndex) {
    const auto& circuitLocation = encodedLocalizedSchedule[cycleFaults.first[faultIndex]].first;
    const std::string body = EscapeLatex(labelTable[cycleFaults.second[faultIndex]]);
    const std::string gatePrefix = GatePrefixWithAdaptiveWidth(body, "faultgate", 1.0, 0.95);
    for (const auto& q : circuitLocation.qubits) {
      if (!wireRow.contains(q)) {
        continue;
      }
      const std::size_t r = wireRow.at(q);
      col[r] = gatePrefix + "{" + body + "} ";
    }
  }
  return col;
}

std::vector<IdealPlacedOperation> FlattenCycleOperations(
    const InstructionCycle& cycle,
    const std::map<QubitCoordinates, std::size_t>& wireRow) {
  std::vector<IdealPlacedOperation> placed;
  std::vector<std::string> opOrder;
  opOrder.reserve(cycle.size());
  for (const auto& [op, _] : cycle) {
    opOrder.push_back(op);
  }
  std::sort(opOrder.begin(), opOrder.end());

  for (const std::string& op : opOrder) {
    const auto& qubits = cycle.at(op);
    if (TWO_QUBIT_OPERATIONS.contains(op) && qubits.size() >= 2) {
      for (std::size_t k = 0; k + 1 < qubits.size(); k += 2) {
        const auto& q0 = qubits[k];
        const auto& q1 = qubits[k + 1];
        if (!wireRow.contains(q0) || !wireRow.contains(q1)) {
          continue;
        }
        IdealPlacedOperation gate;
        gate.op = op;
        gate.isTwoQubit = true;
        gate.rowA = wireRow.at(q0);
        gate.rowB = wireRow.at(q1);
        gate.spanMin = std::min(gate.rowA, gate.rowB);
        gate.spanMax = std::max(gate.rowA, gate.rowB);
        placed.push_back(std::move(gate));
      }
      continue;
    }
    for (const auto& q : qubits) {
      if (!wireRow.contains(q)) {
        continue;
      }
      IdealPlacedOperation gate;
      gate.op = op;
      gate.rowA = wireRow.at(q);
      gate.rowB = gate.rowA;
      gate.spanMin = gate.rowA;
      gate.spanMax = gate.rowA;
      gate.isTwoQubit = false;
      placed.push_back(std::move(gate));
    }
  }
  return placed;
}

bool OverlapsRange(std::size_t loA, std::size_t hiA, std::size_t loB, std::size_t hiB) {
  return std::max(loA, loB) <= std::min(hiA, hiB);
}

bool CanPlaceWithoutConflict(
    const IdealPlacedOperation& gate,
    const std::vector<IdealPlacedOperation>& columnOps,
    const std::vector<char>& occupiedRows) {
  if (occupiedRows[gate.rowA] != 0) {
    return false;
  }
  if (occupiedRows[gate.rowB] != 0) {
    return false;
  }
  for (const auto& existing : columnOps) {
    if (existing.isTwoQubit && gate.isTwoQubit &&
        OverlapsRange(existing.spanMin, existing.spanMax, gate.spanMin, gate.spanMax)) {
      return false;
    }
    if (existing.isTwoQubit && !gate.isTwoQubit && gate.rowA >= existing.spanMin && gate.rowA <= existing.spanMax) {
      return false;
    }
    if (!existing.isTwoQubit && gate.isTwoQubit && existing.rowA >= gate.spanMin && existing.rowA <= gate.spanMax) {
      return false;
    }
  }
  return true;
}

Column RenderIdealColumn(const std::vector<IdealPlacedOperation>& columnOps, std::size_t numWires) {
  Column col(numWires, "\\qw ");
  for (const auto& gate : columnOps) {
    if (gate.isTwoQubit) {
      const std::size_t controlRow = gate.rowA;
      const std::size_t targetRow = gate.rowB;
      const auto span = static_cast<std::ptrdiff_t>(targetRow) - static_cast<std::ptrdiff_t>(controlRow);
      if ((gate.op == "CNOT" || gate.op == "CX") && span != 0) {
        col[controlRow] = "\\ctrl{" + std::to_string(span) + "} ";
        col[targetRow] = "\\targ{} ";
      } else if (gate.op == "SWAP" && span != 0) {
        const std::size_t rowLo = std::min(gate.rowA, gate.rowB);
        const std::size_t rowHi = std::max(gate.rowA, gate.rowB);
        const std::size_t swapSpan = rowHi - rowLo;
        col[rowLo] = "\\swap{" + std::to_string(swapSpan) + "} ";
        col[rowHi] = "\\targX{} ";
      } else if ((gate.op == "CY" || gate.op == "CZ") && span != 0) {
        const std::string targetBody = ((gate.op == "CY") ? "Y" : "Z");
        col[controlRow] = "\\ctrl{" + std::to_string(span) + "} ";
        const std::string gatePrefix = GatePrefixWithAdaptiveWidth("\\Fsglabel{" + targetBody + "}", "", 0.95, 0.92);
        col[targetRow] = gatePrefix + "{\\Fsglabel{" + targetBody + "}} ";
      } else {
        const std::string gateBody = "\\Fsglabel{" + IdealGateBody(gate.op) + "}";
        const std::string gatePrefix = GatePrefixWithAdaptiveWidth(gateBody, "", 0.95, 0.92);
        col[gate.rowA] = gatePrefix + "{" + gateBody + "} ";
        col[gate.rowB] = gatePrefix + "{" + gateBody + "} ";
      }
      continue;
    }
    const std::string gateBody = "\\Fsglabel{" + IdealGateBody(gate.op) + "}";
    const std::string gatePrefix = GatePrefixWithAdaptiveWidth(gateBody, "", 0.95, 0.92);
    col[gate.rowA] = gatePrefix + "{" + gateBody + "} ";
  }
  return col;
}

std::vector<Column> MakeIdealColumns(
    const InstructionCycle& cycle,
    const std::map<QubitCoordinates, std::size_t>& wireRow,
    std::size_t numWires) {
  const auto gates = FlattenCycleOperations(cycle, wireRow);
  if (gates.empty()) {
    return {Column(numWires, "\\qw ")};
  }

  std::vector<std::vector<IdealPlacedOperation>> packedColumns;
  std::vector<std::vector<char>> packedOccupied;
  for (const auto& gate : gates) {
    bool placed = false;
    for (std::size_t ci = 0; ci < packedColumns.size(); ++ci) {
      if (!CanPlaceWithoutConflict(gate, packedColumns[ci], packedOccupied[ci])) {
        continue;
      }
      packedColumns[ci].push_back(gate);
      packedOccupied[ci][gate.rowA] = 1;
      packedOccupied[ci][gate.rowB] = 1;
      placed = true;
      break;
    }
    if (!placed) {
      packedColumns.push_back({gate});
      std::vector<char> occupied(numWires, 0);
      occupied[gate.rowA] = 1;
      occupied[gate.rowB] = 1;
      packedOccupied.push_back(std::move(occupied));
    }
  }

  std::vector<Column> rendered;
  rendered.reserve(packedColumns.size());
  for (const auto& packed : packedColumns) {
    rendered.push_back(RenderIdealColumn(packed, numWires));
  }
  return rendered;
}

Column MakeConceptualNoiseColumn(
    std::uint64_t globalTime,
    const std::vector<ConceptualNoiseSite>& sites,
    const std::map<QubitCoordinates, std::size_t>& wireRow,
    std::size_t numWires,
    const NoisePlacement placement) {
  Column col(numWires, "\\qw ");
  for (const auto& site : sites) {
    const auto& loc = site.location;
    if (loc.cycleIndex != globalTime) {
      continue;
    }
    if (site.placement != placement) {
      continue;
    }
    for (const auto& q : loc.qubits) {
      if (!wireRow.contains(q)) {
        continue;
      }
      const std::size_t r = wireRow.at(q);
      const std::string gateBody = "\\Fsglabel{" + site.label + "}";
      const std::string gatePrefix = GatePrefixWithAdaptiveWidth(gateBody, "fsnoisechannel", 1.08, 0.98);
      col[r] = gatePrefix + "{" + gateBody + "} ";
    }
  }
  return col;
}

bool ColumnHasConceptualNoise(const Column& col) {
  constexpr std::string_view needle = "fsnoisechannel";
  for (const auto& cell : col) {
    if (cell.find(needle) != std::string::npos) {
      return true;
    }
  }
  return false;
}

bool ColumnIsQuietWireOnly(const Column& col) {
  constexpr std::string_view qwCellPrefix = "\\qw ";
  for (const auto& cell : col) {
    if (cell != qwCellPrefix) {
      return false;
    }
  }
  return true;
}

void AppendSliceToColumn(Column& sliceColumn, std::uint64_t sliceLabelAfterTimestep) {
  (void)(sliceLabelAfterTimestep);
  const std::string slice = "\\slice{} ";
  sliceColumn[0] += slice;
}

int TryPdflatex(const std::filesystem::path& texPath) {
  const auto dir = std::filesystem::absolute(texPath.parent_path());
  const auto fname = texPath.filename().string();
  const std::filesystem::path pdfPath = dir / (texPath.stem().string() + ".pdf");
  RenderScratch scratch;
  const std::string cmdBase = "cd " + NativeCircuitPdfQuote(dir) +
      " && TMPDIR=" + NativeCircuitPdfQuote(scratch.directory) +
      " pdflatex -interaction=nonstopmode -halt-on-error -output-directory=" +
      NativeCircuitPdfQuote(scratch.directory) + " " + NativeCircuitPdfQuote(fname);
  (void)RunShellCommand(cmdBase + " >/dev/null 2>&1");
  const auto status = RunShellCommand(cmdBase + " >/dev/null 2>&1");
  const auto rendered = scratch.directory / pdfPath.filename();
  if (status == 0 && std::filesystem::exists(rendered)) {
    RenderScratch::Publish(rendered, pdfPath);
    return 0;
  }
  const auto log = scratch.directory / (texPath.stem().string() + ".log");
  if (std::filesystem::exists(log))
    RenderScratch::Publish(log, dir / log.filename());
  return 1;
}

std::vector<std::vector<CircuitLayout>> BuildEvolveBatchesErrorCorrectionCodeBase(
    const std::vector<std::vector<CircuitLayout>>& encoded,
    bool noisyObservables) {
  std::vector<std::vector<CircuitLayout>> batches;
  std::size_t ending = encoded.size();
  if (noisyObservables && ending > 0) {
    ending--;
  }
  for (std::size_t c = 0; c < ending; ++c) {
    batches.push_back(encoded[c]);
  }
  if (noisyObservables && !encoded.empty()) {
    batches.push_back(encoded.back());
  }
  return batches;
}

std::vector<std::vector<CircuitLayout>> BuildEvolveBatchesNone(
    const std::vector<std::vector<CircuitLayout>>& encoded,
    bool noisyInitalization,
    bool noisyObservables) {
  std::vector<std::vector<CircuitLayout>> batches;
  std::size_t ending = encoded.size();
  if (noisyObservables && ending > 0) {
    ending--;
  }
  std::size_t start = 0;
  if (noisyInitalization && !encoded.empty()) {
    batches.push_back({encoded[0][0]});
    start = 1;
  }
  for (std::size_t s = start; s < ending; ++s) {
    batches.push_back({encoded[s][0]});
  }
  if (noisyObservables && !encoded.empty()) {
    batches.push_back({encoded.back()[0]});
  }
  return batches;
}

std::vector<std::vector<CircuitLayout>> BuildEvolveBatchesCliNR(
    const std::vector<std::vector<CircuitLayout>>& encoded,
    bool noisyInitalization,
    std::size_t numSubcircuits,
    const CircuitLayout& swapCircuit) {
  std::vector<std::vector<CircuitLayout>> batches;
  std::size_t idx = 0;
  if (noisyInitalization) {
    if (idx < encoded.size()) {
      batches.push_back({encoded[idx][0]});
      ++idx;
    }
  }
  for (std::size_t r = 0; r < numSubcircuits; ++r) {
    for (std::size_t step = 0; step < 4; ++step) {
      if (idx < encoded.size()) {
        batches.push_back({encoded[idx][0]});
        ++idx;
      }
    }
    if (!swapCircuit.empty()) {
      batches.push_back({swapCircuit});
    }
  }
  return batches;
}

void ExportCircuitDiagram(const CircuitDiagramExportParams& params) {
  // Standalone exports are caller-directed and independent of runtime verbosity.
  if (!params.encodedCircuit) {
    return;
  }

  std::vector<std::vector<CircuitLayout>> batches = params.evolveBatches;
  if (batches.empty() && params.mode == CircuitDiagramMode::Conceptual) {
    batches = BuildEvolveBatchesErrorCorrectionCodeBase(*params.encodedCircuit, false);
    if (batches.empty()) {
      batches = BuildEvolveBatchesNone(*params.encodedCircuit, false, false);
    }
  }
  if (batches.empty()) {
    return;
  }

  const SampledFaultConfiguration emptyFaults;
  const SampledFaultConfiguration& faults =
      ((params.mode == CircuitDiagramMode::FaultTrial && params.faultConfiguration) ? *params.faultConfiguration
                                                                                    : emptyFaults);
  const std::vector<std::pair<CircuitLocation, uint8_t>> emptySchedule;
  const std::vector<std::pair<CircuitLocation, uint8_t>>& encodedLocalizedSchedule =
      ((params.mode == CircuitDiagramMode::FaultTrial && params.encodedLocalizedSchedule)
           ? *params.encodedLocalizedSchedule
           : emptySchedule);

  const std::vector<QubitCoordinates> wires = CollectSortedQubits(batches);
  if (wires.empty()) {
    return;
  }
  const std::map<QubitCoordinates, std::size_t> wireRow = WireRowMap(wires);
  const std::size_t numWires = wires.size();

  std::size_t totalTimesteps = 0;
  for (const auto& batch : batches) {
    totalTimesteps += MaxDepth(batch);
  }

  std::vector<Column> columns;
  std::uint64_t noisyIdx = 0;
  std::uint64_t globalTime = 0;

  for (const auto& batch : batches) {
    const std::size_t maxD = MaxDepth(batch);
    for (std::size_t depth = 0; depth < maxD; ++depth) {
      const InstructionCycle merged = MergeAtDepth(batch, depth);
      const bool hasMoreTimesteps = (globalTime + 1u < totalTimesteps);
      if (params.mode == CircuitDiagramMode::FaultTrial) {
        Column preFault = MakeFaultColumn(noisyIdx, 0, faults, encodedLocalizedSchedule, wireRow, numWires);
        if (!ColumnIsQuietWireOnly(preFault)) {
          columns.push_back(std::move(preFault));
        }
        const auto idealColumns = MakeIdealColumns(merged, wireRow, numWires);
        columns.insert(columns.end(), idealColumns.begin(), idealColumns.end());
        const std::size_t lastIdealIdx = columns.size() - 1;
        Column postFault = MakeFaultColumn(noisyIdx, 1, faults, encodedLocalizedSchedule, wireRow, numWires);
        const bool havePostFault = (!ColumnIsQuietWireOnly(postFault));
        if (havePostFault) {
          columns.push_back(std::move(postFault));
        }
        if (!faults.empty()) {
          noisyIdx++;
        }
        globalTime++;
        if (hasMoreTimesteps) {
          if (havePostFault) {
            AppendSliceToColumn(columns.back(), globalTime);
          } else {
            AppendSliceToColumn(columns[lastIdealIdx], globalTime);
          }
        }
        continue;
      }
      {
        Column preNoise = MakeConceptualNoiseColumn(
            globalTime, params.conceptualNoiseSites, wireRow, numWires, NoisePlacement::before);
        if (ColumnHasConceptualNoise(preNoise)) {
          columns.push_back(std::move(preNoise));
        }
        const auto idealColumns = MakeIdealColumns(merged, wireRow, numWires);
        columns.insert(columns.end(), idealColumns.begin(), idealColumns.end());
        const std::size_t lastIdealColIdx = columns.size() - 1;
        Column postNoise = MakeConceptualNoiseColumn(
            globalTime, params.conceptualNoiseSites, wireRow, numWires, NoisePlacement::after);
        if (ColumnHasConceptualNoise(postNoise)) {
          columns.push_back(std::move(postNoise));
        }
        globalTime++;
        if (hasMoreTimesteps) {
          if (!columns.empty() && ColumnHasConceptualNoise(columns.back())) {
            AppendSliceToColumn(columns.back(), globalTime);
          } else {
            AppendSliceToColumn(columns[lastIdealColIdx], globalTime);
          }
        }
      }
    }
  }

  std::ostringstream doc;
  doc << "\\documentclass[tikz,border=10pt]{standalone}\n";
  doc << "\\usepackage{amsmath}\n";
  doc << "\\usepackage{tikz}\n";
  doc << "\\usetikzlibrary{decorations.pathmorphing}\n";
  doc << "\\usepackage{xcolor}\n";
  doc << "\\usepackage{quantikz}\n";
  WriteLatexTheme(doc, params.darkMode);
  doc << "\\newcommand{\\Fsglabel}[1]{\\ensuremath{\\vphantom{\\widetilde{\\mathcal{G}}^{(A)}}#1}}\n";
  doc << "\\tikzset{faultgate/.style={fill=red!20!fsBackground,draw=red,line width=0.6pt}}\n";
  doc << "\\tikzset{fsnoisechannel/"
         ".style={operator,fill=yellow!8!fsBackground,draw=fsForeground!72!fsBackground,text=fsForeground,"
         "inner xsep=2.5pt,inner ysep=1.8pt,minimum width=2.0em,"
         "decorate,decoration={zigzag,segment length=0.055cm,amplitude=0.012cm}}}\n";
  doc << "\\tikzset{operator/.append style={draw=fsForeground,fill=fsBackground,text=fsForeground,inner "
         "xsep=1.5pt,inner ysep=1.2pt,minimum width=0pt}}\n";
  doc << "\\tikzset{slice/.append style={densely dashed,thin,fsGrid}}\n";
  doc << "\\begin{document}\n";

  constexpr std::size_t maxColumnsPerQuantikz = 32;
  for (std::size_t chunkStart = 0; chunkStart < columns.size();) {
    std::size_t chunkEnd = std::min(chunkStart + maxColumnsPerQuantikz, columns.size());
    while (chunkEnd < columns.size() && chunkEnd > chunkStart + 1 &&
           columns[chunkEnd - 1][0].find("\\slice") != std::string::npos) {
      --chunkEnd;
    }
    if (chunkStart != 0) {
      doc << "\\par\\vspace{0.8em}\n";
    }
    doc << "\\begin{quantikz}[row sep=0.30cm,column sep=0.44cm,thin lines,color=fsForeground,background "
           "color=fsBackground,every node/.append style={text=fsForeground},"
           "slice style={densely dashed,thin,fsGrid},"
           "slice label style={text=fsForeground,font=\\scriptsize,inner sep=4pt,text depth=1.5pt}]\n";

    for (std::size_t r = 0; r < numWires; ++r) {
      doc << "\\lstick{" << QubitLabel(wires[r]) << "} & ";
      for (std::size_t ci = chunkStart; ci < chunkEnd; ++ci) {
        doc << columns[ci][r];
        if (ci + 1 < chunkEnd) {
          doc << " & ";
        }
      }
      if (r + 1 < numWires) {
        doc << " \\\\\n";
      } else {
        doc << "\n";
      }
    }

    doc << "\\end{quantikz}\n";
    chunkStart = chunkEnd;
  }
  doc << "\\end{document}\n";

  std::filesystem::create_directories(params.outputTex.parent_path());
  std::ofstream out(params.outputTex);
  if (!out.is_open()) {
    return;
  }
  out << doc.str();
  out.close();

  if (params.tryCompilePdf) {
    const int code = TryPdflatex(params.outputTex);
    if (code != 0 && !Quiet()) {
      std::cerr << "ExportCircuitDiagram: pdflatex failed for " << params.outputTex << "\n";
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief The generated coordinate system accepted by the direct compositor.
////////////////////////////////////////////////////////////
const std::string pictureStart =
    "\\begin{tikzpicture}[x=1.1cm,y=-0.95cm,every node/.style={font=\\scriptsize,text=fsForeground},draw=fsForeground]";

double CircuitPdfCoordinate(const std::string& value, bool horizontal) {
  const double basis = (horizontal ? 2051159.0 : -1771440.0);
  return std::round(std::round(std::stod(value) * 65536.0) * basis / 65536.0) / 65536.0;
}

void CircuitPdfWriteFaultOutline(std::ostream& out, double width, double height) {
  const auto w = static_cast<std::int64_t>(std::llround(width * 65536));
  const auto h = static_cast<std::int64_t>(std::llround(height * 65536));
  const std::int64_t verticalFirstEdgeLengths[] = {std::abs(h), std::abs(w), std::abs(h), std::abs(w)};
  const int dx[] = {0, (w >= 0 ? 1 : -1), 0, (w >= 0 ? -1 : 1)};
  const int dy[] = {(h >= 0 ? 1 : -1), 0, (h >= 0 ? -1 : 1), 0};
  const std::int64_t x[] = {0, 0, w, w}, y[] = {0, h, h, 0};
  constexpr std::int64_t half = 98304, quarter = 49152, amplitude = 39322;
  const auto total = 2 * (std::abs(w) + std::abs(h));
  std::int64_t edgeStart = 0;
  int edge = 0;
  const auto point = [&](std::int64_t px, std::int64_t py) {
    out << "\\pgfpathlineto{\\pgfqpoint{" << px << "sp}{" << py << "sp}}";
  };
  out << "\\draw[draw=red!80!black,fill=red!8!fsBackground] (0pt,0pt) \\pgfextra{";
  std::int64_t distance = 0;
  for (; distance + half <= total; distance += half) {
    while (edge < 3 && distance >= edgeStart + verticalFirstEdgeLengths[edge])
      edgeStart += verticalFirstEdgeLengths[edge++];
    const auto offset = distance - edgeStart + quarter;
    const auto normal = ((distance / half) % 2 ? -amplitude : amplitude);
    point(x[edge] + dx[edge] * offset - dy[edge] * normal, y[edge] + dy[edge] * offset + dx[edge] * normal);
  }
  if (distance < total) {
    while (edge < 3 && distance >= edgeStart + verticalFirstEdgeLengths[edge])
      edgeStart += verticalFirstEdgeLengths[edge++];
    point(x[edge] + dx[edge] * (distance - edgeStart), y[edge] + dy[edge] * (distance - edgeStart));
  }
  point(0, 0);
  out << "};\n";
}

std::string CircuitPdfComposePage(
    std::string_view source,
    std::map<std::pair<std::string, std::string>, std::size_t>& symbols) {
  if (!source.starts_with(pictureStart + "\n") || !source.ends_with("\\end{tikzpicture}"))
    return {};
  std::string body(source.substr(
      pictureStart.size() + 1, source.size() - pictureStart.size() - 1 - std::string("\\end{tikzpicture}").size()));
  const std::string beginWires = "\\begin{pgfonlayer}{wires}\n", endWires = "\\end{pgfonlayer}";
  const auto first = body.find(beginWires), last = body.find(endWires);
  if (first == std::string::npos || last == std::string::npos || last < first)
    return {};
  // The source emits live wires last, but PGF places that layer behind all glyphs.
  auto wires = body.substr(first + beginWires.size(), last - first - beginWires.size());
  // Adjacent live-wire strokes have one style and no overlapping segments.
  // Combine their paths without changing the background layer or wire endpoints.
  const std::string wirePrefix = "\\draw[fsWire] ";
  std::istringstream wireInput(wires);
  std::string wireLine, wireSegments;
  bool mergeWires = true;
  while (std::getline(wireInput, wireLine)) {
    if (wireLine.empty())
      continue;
    if (!wireLine.starts_with(wirePrefix) || !wireLine.ends_with(';')) {
      mergeWires = false;
      break;
    }
    wireSegments += wireLine.substr(wirePrefix.size(), wireLine.size() - wirePrefix.size() - 1) + ' ';
  }
  if (mergeWires && !wireSegments.empty())
    wires = wirePrefix + wireSegments + ";\n";
  body = wires + body.substr(0, first) + body.substr(last + endWires.size());
  static const std::regex labelColumn(R"(\\node\[anchor=east\] at \(0,[-.0-9]+\) \{[^\n]*\};)");
  std::string labels, withoutLabels, candidate;
  std::istringstream labelInput(body);
  while (std::getline(labelInput, candidate)) {
    // Never run a backtracking regex over long merged wire paths or whole pages.
    if (candidate.starts_with("\\node[anchor=east] at (0,") && std::regex_match(candidate, labelColumn)) {
      if (labels.empty())
        withoutLabels += "\\FSLabels\n";
      labels += candidate + '\n';
    } else
      withoutLabels += candidate + '\n';
  }
  body = std::move(withoutLabels);
  static const std::regex node(R"(\\node\[([^\n]*)\](?: \(([^)]+)\))? at \(([-.0-9]+),([-.0-9]+)\) \{([^\n]*)\};)");
  static const std::regex rectangle(
      R"(\\draw\[([^\n]*)\] \(([-.0-9]+),([-.0-9]+)\) rectangle \(([-.0-9]+),([-.0-9]+)\);)");
  static const std::regex point(R"(\(([-.0-9]+),([-.0-9]+)\)|\(([A-Za-z0-9]+)(?:\.(north|south|east|west))?\))");
  static const std::regex coordinate(R"(\\coordinate \(([A-Za-z0-9]+)\) at \(([^)]+)\);)");
  static const std::regex style(R"((fsWire|fsGrid|fsForeground|fsMuted|red!80!black)(,dashed)?|densely dashed,fsGrid)");
  static const std::regex recoveryScope(
      R"(\\begin\{scope\}\[shift=\{\(0,([-.0-9]+)\)\},every node/\.style=\{draw,align=center,font=\\small,anchor=west\}\])");
  const std::string recoveryBody =
      "\\node (m) at (0,0) {Measurement\\\\register};\n"
      "\\node (s) at (4,0) {Syndrome /\\\\detector processing};\n"
      "\\node (d) at (8,0) {Decoder};\n"
      "\\node[dashed,draw=fsMuted] (r) at (12,0) {R(s)};\n"
      "\\draw[double=fsBackground,->] (m.east)--(s.west);\\draw[double=fsBackground,->] "
      "(s.east)--(d.west);\\draw[double=fsBackground,->] (d.east)--(r.west);\n\\end{scope}\n";
  const std::string controlStyle =
      "double=fsBackground,double distance=0.6pt,line width=0.6pt,blue!60!black,preaction={draw=fsBackground,line "
      "width=2.6pt}";
  std::map<std::string, std::pair<std::string, std::string>> anchors;
  const auto resolve = [&](const std::string& text) -> std::pair<std::string, std::string> {
    std::smatch match;
    if (!std::regex_match(text, match, point))
      return {};
    if (match[1].matched) {
      std::ostringstream x, y;
      x << std::fixed << std::setprecision(8) << CircuitPdfCoordinate(match[1], true) << "pt";
      y << std::fixed << std::setprecision(8) << CircuitPdfCoordinate(match[2], false) << "pt";
      return {x.str(), y.str()};
    }
    const auto key = match[3].str() + (match[4].matched ? "." + match[4].str() : "");
    const auto it = anchors.find(key);
    return (it == anchors.end() ? std::pair<std::string, std::string>{} : it->second);
  };
  std::ostringstream commands;
  commands << std::fixed << std::setprecision(8) << "\\FSBegin%\n";
  std::istringstream input(body);
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty() || line.starts_with('%'))
      continue;
    if (line.starts_with("\\draw ("))
      line.replace(0, 6, "\\draw[fsForeground] ");
    if (line.starts_with("\\node at "))
      line.replace(0, 6, "\\node[text=fsForeground] ");
    std::smatch match;
    const auto pathStyleEnd = (line.starts_with("\\draw[") ? line.find("] ") : std::string::npos);
    const auto pathAttributes = (pathStyleEnd == std::string::npos ? std::string{} : line.substr(6, pathStyleEnd - 6));
    if (line.starts_with("\\begin{scope}") && std::regex_match(line, match, recoveryScope)) {
      // Reuse only the exact generated flowchart; arbitrary scopes retain the fallback.
      std::string actual, next;
      while (std::getline(input, next)) {
        actual += next + '\n';
        if (next == "\\end{scope}")
          break;
      }
      if (actual != recoveryBody)
        return {};
      const auto artwork =
          "\\begin{scope}[every node/.style={draw,align=center,font=\\small,anchor=west}]\n" + recoveryBody;
      const auto [entry, inserted] = symbols.try_emplace(std::pair{std::string{}, artwork}, symbols.size());
      (void)inserted;
      commands << "\\FSPlace{" << entry->second << "}{0pt}{" << CircuitPdfCoordinate(match[1], false) << "pt}%\n";
    } else if (line == "\\FSLabels") {
      const auto [entry, inserted] = symbols.try_emplace(std::pair{std::string{}, labels}, symbols.size());
      (void)inserted;
      commands << "\\FSPlace{" << entry->second << "}{0pt}{0pt}%\n";
    } else if (line.find(" rectangle ") != std::string::npos && std::regex_match(line, match, rectangle)) {
      const double x = CircuitPdfCoordinate(match[2], true), y = CircuitPdfCoordinate(match[3], false);
      std::ostringstream artwork;
      const auto width = CircuitPdfCoordinate(match[4], true) - x, height = CircuitPdfCoordinate(match[5], false) - y;
      if (match[1] ==
          "draw=red!80!black,fill=red!8!fsBackground,decorate,decoration={zigzag,segment length=3pt,amplitude=0.6pt}")
        CircuitPdfWriteFaultOutline(artwork, width, height);
      else
        artwork << std::fixed << std::setprecision(8) << "\\draw[" << match[1] << "] (0pt,0pt) rectangle (" << width
                << "pt," << height << "pt);\n";
      const auto [entry, inserted] = symbols.try_emplace(std::pair{std::string{}, artwork.str()}, symbols.size());
      (void)inserted;
      commands << "\\FSPlace{" << entry->second << "}{" << x << "pt}{" << y << "pt}%\n";
    } else if (line.starts_with("\\node[") && std::regex_match(line, match, node)) {
      if (match[1].str().empty())
        return {};
      const auto key = std::pair{match[1].str(), match[5].str()};
      const auto [entry, inserted] = symbols.try_emplace(key, symbols.size());
      (void)inserted;
      commands << "\\FSPlace{" << entry->second << "}{" << CircuitPdfCoordinate(match[3], true) << "pt}{"
               << CircuitPdfCoordinate(match[4], false) << "pt}%\n";
      if (match[2].matched) {
        for (const std::string anchor : {"north", "south", "east", "west"}) {
          const auto expression = [&](bool x) {
            std::ostringstream value;
            value << "\\dimexpr" << std::fixed << std::setprecision(8) << CircuitPdfCoordinate(match[(x ? 3 : 4)], x)
                  << "pt+\\csname sa" << entry->second << anchor << (x ? 'x' : 'y') << "\\endcsname\\relax";
            return value.str();
          };
          anchors[match[2].str() + "." + anchor] = {expression(true), expression(false)};
        }
      }
    } else if (line.starts_with("\\coordinate ") && std::regex_match(line, match, coordinate)) {
      const auto position = resolve("(" + match[2].str() + ")");
      if (position.first.empty())
        return {};
      anchors[match[1]] = position;
    } else if (
        pathStyleEnd != std::string::npos && line.ends_with(';') &&
        (std::regex_match(pathAttributes, style) || pathAttributes == controlStyle)) {
      const std::string attributes = pathAttributes;
      const auto segments = std::string_view(line).substr(pathStyleEnd + 2, line.size() - pathStyleEnd - 3);
      const bool control = (attributes == controlStyle);
      const auto color =
          (attributes.starts_with("densely dashed,") ? "fsGrid" : attributes.substr(0, attributes.find(',')));
      std::ostringstream drawing;
      drawing << std::fixed << std::setprecision(8) << "q 0.39850560 w ";
      if (attributes.find("densely dashed") != std::string::npos)
        drawing << "[2.98879203 1.99252802] 0 d ";
      else if (attributes.find("dashed") != std::string::npos)
        drawing << "[2.98879203 2.98879203] 0 d ";
      else
        drawing << "[] 0 d ";
      std::ostringstream geometry;
      std::size_t copied = 0, count = 0;
      double minX = std::numeric_limits<double>::infinity(), minY = minX, maxX = -minX, maxY = -minX;
      std::size_t position = 0;
      while ((position = segments.find('(', copied)) != std::string_view::npos) {
        const auto end = segments.find(')', position);
        if (end == std::string_view::npos)
          return {};
        const auto token = std::string(segments.substr(position, end - position + 1));
        std::smatch pointMatch;
        if (!std::regex_match(token, pointMatch, point))
          return {};
        auto separator = std::string(segments.substr(copied, position - copied));
        separator.erase(
            std::remove_if(separator.begin(), separator.end(), [](char c) { return c == ' ' || c == '\t'; }),
            separator.end());
        if ((!separator.empty() && separator != "--") || (!count && !separator.empty()))
          return {};
        const auto [x, y] = resolve(token);
        if (x.empty())
          return {};
        const auto padding = (control ? "1.3pt" : "0.2pt");
        if (pointMatch[1].matched) {
          const double px = CircuitPdfCoordinate(pointMatch[1], true), py = CircuitPdfCoordinate(pointMatch[2], false);
          minX = std::min(minX, px);
          minY = std::min(minY, py);
          maxX = std::max(maxX, px);
          maxY = std::max(maxY, py);
        } else {
          commands << "\\FSPoint{\\dimexpr" << x << '-' << padding << "\\relax}{\\dimexpr" << y << '-' << padding
                   << "\\relax}"
                   << "\\FSPoint{\\dimexpr" << x << '+' << padding << "\\relax}{\\dimexpr" << y << '+' << padding
                   << "\\relax}%\n";
        }
        geometry << "\\FSNumber{" << x << "} \\FSNumber{" << y << "}" << (separator.empty() ? " m " : " l ");
        copied = end + 1;
        ++count;
      }
      if (!count || segments.substr(copied).find_first_not_of(" \t") != std::string::npos)
        return {};
      if (std::isfinite(minX)) {
        const double padding = (control ? 1.3 : 0.2);
        commands << "\\FSPoint{" << minX - padding << "pt}{" << minY - padding << "pt}\\FSPoint{" << maxX + padding
                 << "pt}{" << maxY + padding << "pt}%\n";
      }
      if (control) {
        commands << "\\FSLine{fsBackground}{q [] 0 d 2.59028643 w " << geometry.str() << "S Q}%\n"
                 << "\\FSLine{blue!60!black}{q [] 0 d 1.79327522 w " << geometry.str() << "S Q}%\n"
                 << "\\FSLine{fsBackground}{q [] 0 d 0.59775841 w " << geometry.str() << "S Q}%\n";
      } else {
        commands << "\\FSLine{" << color << "}{" << drawing.str() << geometry.str() << "S Q}%\n";
      }
    } else {
      return {};
    }
  }
  commands << "\\FSEnd\n";
  return commands.str();
}

std::string NormalizeCircuitPage(std::string_view page) {
  std::map<std::string_view, std::string> names;
  std::string normalized;
  normalized.reserve(page.size());
  std::size_t copied = 0, search = 0;
  const auto digit = [](char c) { return c >= '0' && c <= '9'; };
  while ((search = page.find("(g", search)) != std::string_view::npos) {
    const auto begin = search;
    search += 2;
    auto end = search;
    while (end < page.size() && digit(page[end]))
      ++end;
    if (end == search || end == page.size() || page[end++] != 'q')
      continue;
    const auto firstDigit = end;
    while (end < page.size() && digit(page[end]))
      ++end;
    if (end == firstDigit || end == page.size() || (page[end] != '.' && page[end] != ')'))
      continue;
    normalized.append(page.substr(copied, begin - copied));
    const auto [name, inserted] =
        names.try_emplace(page.substr(begin, end - begin), "(cachedGate" + std::to_string(names.size()));
    (void)inserted;
    normalized += name->second;
    copied = search = end;
  }
  normalized.append(page.substr(copied));
  return normalized;
}

std::size_t WriteCircuitPdfBatch(
    std::ostream& out,
    const std::string& header,
    const std::vector<std::string_view>& pages) {
  std::map<std::pair<std::string, std::string>, std::size_t> symbols;
  std::vector<std::string> composed;
  std::size_t fast = 0;
  for (const auto page : pages) {
    composed.push_back(CircuitPdfComposePage(page, symbols));
    fast += !composed.back().empty();
  }
  out << header;
  if (fast) {
    // Each artwork form is drawn by TikZ, preserving its fonts, stroke, fill and bounds.
    // TeX boxes place those forms without re-running TikZ's node/path parsers per page.
    out << R"(
\newbox\symbolbox
\newbox\pagebox
\newdimen\minx \newdimen\miny \newdimen\maxx \newdimen\maxy
\newdimen\posx \newdimen\posy \newdimen\sizex \newdimen\sizey
\makeatletter
\def\FSNumber#1{\strip@pt\dimexpr#1*7200/7227\relax}
\makeatother
\def\FSPoint#1#2{\posx=#1\relax\posy=#2\relax\ifdim\posx<\minx\global\minx=\posx\fi\ifdim\posx>\maxx\global\maxx=\posx\fi\ifdim\posy<\miny\global\miny=\posy\fi\ifdim\posy>\maxy\global\maxy=\posy\fi}
\def\FSPlace#1#2#3{\posx=\dimexpr#2+\csname sx#1\endcsname\relax\posy=\dimexpr#3+\csname sy#1\endcsname\relax\FSPoint{\posx}{\posy}\hbox to0pt{\kern\posx\raise\posy\hbox{\pdfrefxform\csname sf#1\endcsname}\hss}\advance\posx by\csname sw#1\endcsname\relax\advance\posy by\csname sh#1\endcsname\relax\FSPoint{\posx}{\posy}}
\def\FSLine#1#2{\convertcolorspec{named}{#1}{rgb}\linecolor\edef\linecolor{\expandafter\FSRGB\linecolor\relax}\pdfliteral{q \linecolor\space RG #2 Q}}
\def\FSRGB#1,#2,#3\relax{#1 #2 #3}
\def\FSBegin{\global\minx=16000pt\global\miny=16000pt\global\maxx=-16000pt\global\maxy=-16000pt\setbox\pagebox=\hbox\bgroup\ignorespaces}
\def\FSEnd{\unskip\egroup\sizex=\dimexpr\maxx-\minx\relax\sizey=\dimexpr\maxy-\miny\relax\setbox\pagebox=\hbox{\kern-\minx\raise-\miny\box\pagebox}\wd\pagebox=\sizex\ht\pagebox=\sizey\dp\pagebox=0pt\begin{circuitpage}\hbox{ \box\pagebox}\end{circuitpage}}
\makeatletter
)";
    for (const auto& [symbol, id] : symbols) {
      out << "\\setbox\\symbolbox=\\hbox{" << pictureStart << '\n';
      if (symbol.first.empty())
        out << symbol.second;
      else
        out << "\\node[" << symbol.first << "] (symbol) at (0,0) {" << symbol.second << "};\n";
      for (const std::string anchor : {"north", "south", "east", "west"}) {
        if (symbol.first.empty())
          break;
        out << "\\pgfpointanchor{symbol}{" << anchor << "}"
            << "\\expandafter\\xdef\\csname sa" << id << anchor << "x\\endcsname{\\the\\pgf@x}"
            << "\\expandafter\\xdef\\csname sa" << id << anchor << "y\\endcsname{\\the\\pgf@y}\n";
      }
      out << "\\expandafter\\xdef\\csname sx" << id << "\\endcsname{\\the\\pgf@picminx}"
          << "\\expandafter\\xdef\\csname sy" << id << "\\endcsname{\\the\\pgf@picminy}\n\\end{tikzpicture}}\n"
          << "\\expandafter\\xdef\\csname sw" << id << "\\endcsname{\\the\\wd\\symbolbox}"
          << "\\expandafter\\xdef\\csname sh" << id
          << "\\endcsname{\\the\\dimexpr\\ht\\symbolbox+\\dp\\symbolbox\\relax}\n"
          << "\\immediate\\pdfxform\\symbolbox\n\\expandafter\\xdef\\csname sf" << id
          << "\\endcsname{\\the\\pdflastxform}\n";
    }
    out << "\\makeatother\n";
  }
  out << "% Begin circuit pages\n";
  for (std::size_t i = 0; i < pages.size(); ++i) {
    if (composed[i].empty())
      out << "\\begin{circuitpage}\\hbox{\n" << pages[i] << "}\\end{circuitpage}\n";
    else
      out << composed[i];
  }
  out << "\\end{document}\n";
  return fast;
}

////////////////////////////////////////////////////////////
/// @brief Converts TeX points to PDF points.
////////////////////////////////////////////////////////////
constexpr double pointScale = 72.0 / 72.27;

std::string NativeCircuitPdfQuote(const std::filesystem::path& path) {
  std::string result = "'";
  for (const char c : path.string())
    result += ((c == '\'') ? "'\\''" : std::string(1, c));
  return result + "'";
}

std::string NativeCircuitPdfReadFile(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input || input.tellg() < 0)
    throw std::runtime_error("Cannot read circuit artifact: " + path.string());
  std::string contents(static_cast<std::size_t>(input.tellg()), '\0');
  input.seekg(0);
  if (!input.read(contents.data(), static_cast<std::streamsize>(contents.size())))
    throw std::runtime_error("Cannot read circuit artifact: " + path.string());
  return contents;
}

NativeCircuitPdfDocument NativeCircuitPdfOpenPdf(const std::string& contents) {
  GError* error = nullptr;
  auto bytes = g_bytes_new(contents.data(), contents.size());
  auto document = poppler_document_new_from_bytes(bytes, nullptr, &error);
  g_bytes_unref(bytes);
  if (!document) {
    const std::string message = (error ? error->message : "Unknown PDF import error");
    if (error)
      g_error_free(error);
    throw std::runtime_error("Cannot import circuit atlas: " + message);
  }
  return NativeCircuitPdfDocument(document, g_object_unref);
}

NativeCircuitPdfSurface NativeCircuitPdfArtwork(PopplerDocument* document, std::size_t index) {
  if (index >= static_cast<std::size_t>(poppler_document_get_n_pages(document)))
    throw std::runtime_error("PDF page index is out of range.");
  auto page = poppler_document_get_page(document, static_cast<int>(index));
  double width, height;
  poppler_page_get_size(page, &width, &height);
  cairo_rectangle_t bounds{0, 0, width, height};
  NativeCircuitPdfSurface surface(
      cairo_recording_surface_create(CAIRO_CONTENT_COLOR_ALPHA, &bounds), cairo_surface_destroy);
  NativeCircuitPdfContext context(cairo_create(surface.get()), cairo_destroy);
  poppler_page_render_for_printing(page, context.get());
  g_object_unref(page);
  if (cairo_status(context.get()) != CAIRO_STATUS_SUCCESS)
    throw std::runtime_error("Cannot import circuit vector artwork.");
  return surface;
}

cairo_rectangle_t NativeCircuitPdfBounds(cairo_surface_t* surface) {
  cairo_rectangle_t bounds{};
  if (!cairo_recording_surface_get_extents(surface, &bounds))
    throw std::runtime_error("Missing vector artwork bounds.");
  return bounds;
}

void NativeCircuitPdfBeginPage(cairo_surface_t* surface, cairo_t* context, double width, double height, bool dark) {
  cairo_pdf_surface_set_size(surface, width, height);
  cairo_set_source_rgb(context, (dark ? 0 : 1), (dark ? 0 : 1), (dark ? 0 : 1));
  cairo_paint(context);
}

void NativeCircuitPdfPaint(cairo_t* context, cairo_surface_t* artwork, double x, double y) {
  cairo_save(context);
  cairo_set_source_surface(context, artwork, x, y);
  cairo_paint(context);
  cairo_restore(context);
}

void NativeCircuitPdfFinish(cairo_surface_t* surface) {
  cairo_surface_finish(surface);
  if (cairo_surface_status(surface) != CAIRO_STATUS_SUCCESS)
    throw std::runtime_error("Cannot write native circuit PDF.");
}

std::vector<std::string> NativeCircuitPdfArguments(const std::string& command) {
  std::vector<std::string> values;
  for (std::size_t pos = command.find('{'); pos != std::string::npos; pos = command.find('{', pos)) {
    const auto first = ++pos;
    int depth = 1;
    while (pos < command.size() && depth) {
      if (command[pos] == '{')
        ++depth;
      if (command[pos] == '}')
        --depth;
      ++pos;
    }
    if (depth)
      throw std::runtime_error("Unbalanced generated PDF command.");
    values.push_back(command.substr(first, pos - first - 1));
  }
  return values;
}

double NativeCircuitPdfDimension(const std::string& expression, const std::map<std::string, double>& metrics) {
  double value = 0, sign = 1;
  std::size_t pos = 0;
  while (pos < expression.size()) {
    if (expression.compare(pos, 8, "\\dimexpr") == 0) {
      pos += 8;
      continue;
    }
    if (expression.compare(pos, 6, "\\relax") == 0) {
      pos += 6;
      continue;
    }
    if (expression[pos] == ' ' || expression[pos] == '+') {
      ++pos;
      continue;
    }
    if (expression[pos] == '-') {
      sign = -sign;
      ++pos;
      continue;
    }
    if (expression.compare(pos, 8, "\\csname ") == 0) {
      const auto end = expression.find("\\endcsname", pos);
      if (end == std::string::npos)
        throw std::runtime_error("Missing generated anchor name.");
      value += sign * metrics.at(expression.substr(pos + 8, end - pos - 8));
      pos = end + 10;
    } else {
      char* end = nullptr;
      const double number = std::strtod(expression.c_str() + pos, &end);
      if (end == expression.c_str() + pos ||
          expression.substr(static_cast<std::size_t>(end - expression.c_str()), 2) != "pt")
        throw std::runtime_error("Unsupported generated PDF dimension: " + expression);
      value += sign * number;
      pos = static_cast<std::size_t>(end - expression.c_str()) + 2;
    }
    sign = 1;
  }
  return value;
}

std::string NativeCircuitPdfResolvePath(std::string text, const std::map<std::string, double>& metrics) {
  std::size_t pos = 0;
  while ((pos = text.find("\\FSNumber{", pos)) != std::string::npos) {
    const auto end = text.find('}', pos);
    if (end == std::string::npos)
      throw std::runtime_error("Missing generated path coordinate.");
    const auto value =
        std::to_string(NativeCircuitPdfDimension(text.substr(pos + 10, end - pos - 10), metrics) * pointScale);
    text.replace(pos, end - pos + 1, value);
    pos += value.size();
  }
  return text;
}

void NativeCircuitPdfStroke(cairo_t* context, const std::string& color, std::string path, bool dark) {
  const double foreground = (dark ? 1 : 0), background = 1 - foreground;
  double gray = foreground;
  if (color == "fsWire")
    gray = 0.4 * foreground + 0.6 * background;
  else if (color == "fsGrid")
    gray = 0.25 * foreground + 0.75 * background;
  else if (color == "fsMuted")
    gray = 0.55 * foreground + 0.45 * background;
  else if (color == "fsBackground")
    gray = background;
  cairo_save(context);
  if (color == "red!80!black")
    cairo_set_source_rgb(context, 0.8, 0, 0);
  else if (color == "blue!60!black")
    cairo_set_source_rgb(context, 0, 0, 0.6);
  else
    cairo_set_source_rgb(context, gray, gray, gray);
  for (const char bracket : {'[', ']'}) {
    for (std::size_t pos = 0; (pos = path.find(bracket, pos)) != std::string::npos; pos += 3)
      path.replace(pos, 1, std::string(" ") + bracket + ' ');
  }
  std::istringstream input(path);
  std::vector<double> operands, dash;
  bool inDash = false;
  std::string token;
  while (input >> token) {
    if (token == "q" || token == "Q")
      continue;
    if (token == "[") {
      inDash = true;
      dash.clear();
      continue;
    }
    if (token == "]") {
      inDash = false;
      continue;
    }
    if (token == "w" && operands.size() == 1) {
      cairo_set_line_width(context, operands[0]);
      operands.clear();
    } else if (token == "d" && operands.size() == 1) {
      cairo_set_dash(context, dash.data(), static_cast<int>(dash.size()), operands[0]);
      operands.clear();
    } else if ((token == "m" || token == "l") && operands.size() == 2) {
      if (token == "m")
        cairo_move_to(context, operands[0], operands[1]);
      else
        cairo_line_to(context, operands[0], operands[1]);
      operands.clear();
    } else if (token == "S")
      cairo_stroke(context);
    else {
      std::size_t consumed = 0;
      const double number = std::stod(token, &consumed);
      if (consumed != token.size())
        throw std::runtime_error("Unsupported generated PDF path token.");
      (inDash ? dash : operands).push_back(number);
    }
  }
  cairo_restore(context);
}

bool RenderNativeCircuitBatch(
    const std::filesystem::path& directory,
    const std::vector<std::pair<std::filesystem::path, std::vector<std::size_t>>>& outputs,
    const std::string& generated,
    const std::function<void(std::size_t)>& published) {
  const auto parseStart = std::chrono::steady_clock::now();
  const auto loaded = (generated.empty() ? NativeCircuitPdfReadFile(directory / "pages.tex") : std::string{});
  const auto& source = (generated.empty() ? loaded : generated);
  const auto split = source.find("% Begin circuit pages\n");
  if (split == std::string::npos || source.find("\\FSBegin%\n", split) == std::string::npos)
    return false;
  auto header = source.substr(0, split);
  const bool dark = (header.find("{fsBackground}{HTML}{000000}") != std::string::npos);
  const auto pageColor = header.find("\\pagecolor{fsBackground}");
  if (pageColor != std::string::npos)
    header.erase(pageColor, std::string("\\pagecolor{fsBackground}").size());
  std::vector<std::string> pages;
  std::size_t pos = split + std::string("% Begin circuit pages\n").size();
  while (pos < source.size()) {
    const bool fast = (source.compare(pos, 10, "\\FSBegin%\n") == 0);
    const std::string endToken = (fast ? "\\FSEnd\n" : "\\end{circuitpage}\n");
    const auto end = source.find(endToken, pos);
    if (end == std::string::npos)
      break;
    pages.push_back(source.substr(pos, end + endToken.size() - pos));
    pos = end + endToken.size();
  }
  std::map<std::size_t, std::size_t> symbolPages;
  const std::regex form(R"(\\csname sf([0-9]+)\\endcsname\{\\the\\pdflastxform\})");
  for (auto it = std::sregex_iterator(header.begin(), header.end(), form); it != std::sregex_iterator(); ++it)
    symbolPages.try_emplace(std::stoull((*it)[1]), 0);
  if (symbolPages.empty())
    return false;
  std::map<std::size_t, std::string> definitions, keys;
  std::string common;
  std::size_t cursor = 0, insertion = 0;
  const std::string definitionEnd = "\\endcsname{\\the\\pdflastxform}\n";
  while ((pos = header.find("\\setbox\\symbolbox=", cursor)) != std::string::npos) {
    common += header.substr(cursor, pos - cursor);
    if (definitions.empty())
      insertion = common.size();
    const auto end = header.find(definitionEnd, pos);
    if (end == std::string::npos)
      throw std::runtime_error("Incomplete circuit symbol definition.");
    const auto definition = header.substr(pos, end + definitionEnd.size() - pos);
    std::smatch match;
    if (!std::regex_search(definition, match, form))
      throw std::runtime_error("Missing circuit symbol identity.");
    definitions.emplace(std::stoull(match[1]), definition);
    cursor = end + definitionEnd.size();
  }
  common += header.substr(cursor);
  static const std::regex identifier(R"((\\csname s[a-z]+)[0-9]+)");
  for (const auto& [id, definition] : definitions)
    keys[id] = "symbol\n" + common + std::regex_replace(definition, identifier, "$1ID");
  std::map<std::size_t, std::string> fallbackKeys;
  for (std::size_t i = 0; i < pages.size(); ++i)
    if (!pages[i].starts_with("\\FSBegin"))
      fallbackKeys[i] = "page\n" + common + pages[i];
  // A promise prevents two concurrent contexts from compiling the same artwork.
  // Producers publish their own artwork before awaiting other jobs.
  static std::mutex cacheMutex;
  static std::condition_variable cacheChanged;
  static std::size_t cacheRevision = 0;
  static std::map<std::string, std::shared_future<NativeCircuitPdfCachedArtwork>> cache;
  std::map<std::size_t, std::shared_future<NativeCircuitPdfCachedArtwork>> requested, requestedFallback;
  std::map<std::size_t, std::promise<NativeCircuitPdfCachedArtwork>> producers, fallbackProducers;
  {
    const std::lock_guard lock(cacheMutex);
    for (const auto& [id, key] : keys) {
      const auto [entry, inserted] = cache.try_emplace(key);
      if (inserted)
        entry->second = producers[id].get_future().share();
      requested.emplace(id, entry->second);
    }
    for (const auto& [index, key] : fallbackKeys) {
      const auto [entry, inserted] = cache.try_emplace(key);
      if (inserted)
        entry->second = fallbackProducers[index].get_future().share();
      requestedFallback.emplace(index, entry->second);
    }
  }
  const auto compiledSymbols = producers.size();
  const auto compiledFallback = fallbackProducers.size();
  // Publish independent atlas chunks promptly. A slow composite symbol/fallback
  // must not hold every reusable glyph promise until one large TeX job finishes.
  // The chunk size controls work granularity, not the number of parallel workers.
  std::vector<std::pair<std::vector<std::size_t>, std::vector<std::size_t>>> batches;
  for (const auto& [id, producer] : producers) {
    if (batches.empty() || batches.back().first.size() == 16)
      batches.emplace_back();
    batches.back().first.push_back(id);
  }
  for (const auto& [index, producer] : fallbackProducers)
    batches.push_back({{}, {index}});
  std::vector<std::exception_ptr> failures(batches.size());
  double latexSeconds = 0;
  std::atomic<double> latexWorkerSeconds{0};
  const double parseSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - parseStart).count();
  std::function<void()> publishReady;
  const auto compile = [&] {
    try {
      const auto latexStart = std::chrono::steady_clock::now();
      std::for_each(std::execution::par, batches.begin(), batches.end(), [&](const auto& batch) {
        try {
          std::string newDefinitions;
          for (const auto id : batch.first)
            newDefinitions += definitions.at(id);
          auto batchHeader = common;
          batchHeader.insert(insertion, newDefinitions);
          RenderScratch scratch;
          const auto* working = &scratch.directory;
          std::ofstream atlas(*working / "atlas.tex");
          atlas << batchHeader << "\\newwrite\\metrics\\immediate\\openout\\metrics=atlas.metrics\n";
          std::size_t page = 0;
          std::map<std::size_t, std::size_t> batchSymbols, fallback;
          for (const auto id : batch.first) {
            batchSymbols[id] = page++;
            for (const auto prefix : {"sx", "sy", "sw", "sh"})
              atlas << "\\immediate\\write\\metrics{" << prefix << id << " \\csname " << prefix << id
                    << "\\endcsname}\n";
            for (const auto anchor : {"north", "south", "east", "west"})
              for (const char axis : {'x', 'y'}) {
                const auto name = "sa" + std::to_string(id) + anchor + axis;
                atlas << "\\ifcsname " << name << "\\endcsname\\immediate\\write\\metrics{" << name << " \\csname "
                      << name << "\\endcsname}\\fi\n";
              }
            atlas << "\\begin{circuitpage}\\pdfrefxform\\csname sf" << id << "\\endcsname\\end{circuitpage}\n";
          }
          for (const auto index : batch.second) {
            fallback[index] = page++;
            atlas << pages[index];
          }
          atlas << "\\immediate\\closeout\\metrics\n\\end{document}\n";
          atlas.close();
          if (!atlas)
            throw std::runtime_error("Cannot write circuit symbol atlas: " + directory.string());
          const auto compilerStart = std::chrono::steady_clock::now();
          const int status = RunShellCommand(
              "cd " + NativeCircuitPdfQuote(*working) + " && TMPDIR=" + NativeCircuitPdfQuote(*working) +
              " pdflatex -interaction=nonstopmode -halt-on-error atlas.tex >renderer.log 2>&1");
          latexWorkerSeconds.fetch_add(
              std::chrono::duration<double>(std::chrono::steady_clock::now() - compilerStart).count());
          if (status != 0) {
            const std::lock_guard lock(cacheMutex);
            for (const auto& artifact : std::filesystem::directory_iterator(*working))
              std::filesystem::copy_file(
                  artifact.path(),
                  directory / artifact.path().filename(),
                  std::filesystem::copy_options::overwrite_existing);
            throw std::runtime_error("Cannot compile circuit symbol atlas: " + directory.string());
          }
          auto fresh = std::make_shared<NativeCircuitPdfAtlas>();
          fresh->pdf = NativeCircuitPdfReadFile(*working / "atlas.pdf");
          std::ifstream measured(*working / "atlas.metrics");
          std::string name, value;
          while (measured >> name >> value)
            fresh->metrics[name] = std::stod(value);
          {
            const std::lock_guard lock(cacheMutex);
            for (const auto id : batch.first) {
              producers.at(id).set_value({fresh, id, batchSymbols.at(id)});
              producers.erase(id);
            }
            for (const auto index : batch.second) {
              fallbackProducers.at(index).set_value({fresh, 0, fallback.at(index)});
              fallbackProducers.erase(index);
            }
            ++cacheRevision;
            cacheChanged.notify_all();
          }
          publishReady();
        } catch (...) {
          failures[&batch - batches.data()] = std::current_exception();
        }
      });
      latexSeconds =
          (batches.empty() ? 0 : std::chrono::duration<double>(std::chrono::steady_clock::now() - latexStart).count());
      for (const auto& failure : failures)
        if (failure)
          std::rethrow_exception(failure);
    } catch (...) {
      const std::lock_guard lock(cacheMutex);
      for (auto& [id, producer] : producers) {
        producer.set_exception(std::current_exception());
        cache.erase(keys.at(id));
      }
      for (auto& [index, producer] : fallbackProducers) {
        producer.set_exception(std::current_exception());
        cache.erase(fallbackKeys.at(index));
      }
      ++cacheRevision;
      cacheChanged.notify_all();
      throw;
    }
  };
  const auto nativeStart = std::chrono::steady_clock::now();
  double cacheWaitSeconds = 0, publishSeconds = 0, prepareSeconds = 0, encodeSeconds = 0;
  std::map<std::string, double> metrics;
  std::map<const NativeCircuitPdfAtlas*, NativeCircuitPdfDocument> documents;
  std::map<std::size_t, NativeCircuitPdfSurface> artwork;
  std::vector<NativeCircuitPdfSurface> pictures;
  for (std::size_t i = 0; i < pages.size(); ++i)
    pictures.emplace_back(nullptr, cairo_surface_destroy);
  std::vector<std::vector<std::size_t>> dependencies(pages.size());
  static const std::regex dependency(R"(\\FSPlace\{([0-9]+)\}|\\csname sa([0-9]+))");
  for (std::size_t i = 0; i < pages.size(); ++i) {
    for (auto it = std::sregex_iterator(pages[i].begin(), pages[i].end(), dependency); it != std::sregex_iterator();
         ++it) {
      const auto id = std::stoull((*it)[1].matched ? (*it)[1].str() : (*it)[2].str());
      if (!requested.contains(id))
        throw std::runtime_error("Missing circuit symbol dependency.");
      dependencies[i].push_back(id);
    }
    std::sort(dependencies[i].begin(), dependencies[i].end());
    dependencies[i].erase(std::unique(dependencies[i].begin(), dependencies[i].end()), dependencies[i].end());
  }
  for (const auto& [path, sequence] : outputs) {
    if (sequence.empty())
      throw std::invalid_argument("Circuit PDF assembly needs at least one page.");
    for (const auto index : sequence)
      if (index >= pictures.size())
        throw std::runtime_error("Missing circuit assembly page.");
  }
  // Metrics are fixed within the batch. Reuse resolved wire/grid coordinates,
  // but stroke directly into each page to preserve thin-line rasterization.
  std::map<std::string, std::string> geometry;
  const auto preparePage = [&](std::size_t i) {
    if (requestedFallback.contains(i)) {
      const auto page = requestedFallback.at(i).get();
      if (!documents.contains(page.atlas.get()))
        documents.emplace(page.atlas.get(), NativeCircuitPdfOpenPdf(page.atlas->pdf));
      pictures[i] = NativeCircuitPdfArtwork(documents.at(page.atlas.get()).get(), page.page);
    } else {
      std::array<double, 4> bounds{
          std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity()};
      const auto point = [&](double x, double y) {
        bounds[0] = std::min(bounds[0], x);
        bounds[1] = std::min(bounds[1], y);
        bounds[2] = std::max(bounds[2], x);
        bounds[3] = std::max(bounds[3], y);
      };
      std::istringstream commands(pages[i]);
      std::string line;
      while (std::getline(commands, line)) {
        const auto args = NativeCircuitPdfArguments(line);
        if (line.starts_with("\\FSPoint")) {
          for (std::size_t a = 0; a < args.size(); a += 2)
            point(NativeCircuitPdfDimension(args[a], metrics), NativeCircuitPdfDimension(args[a + 1], metrics));
        } else if (line.starts_with("\\FSPlace")) {
          const auto id = args[0];
          const double x = NativeCircuitPdfDimension(args[1], metrics) + metrics.at("sx" + id),
                       y = NativeCircuitPdfDimension(args[2], metrics) + metrics.at("sy" + id);
          point(x, y);
          point(x + metrics.at("sw" + id), y + metrics.at("sh" + id));
        }
      }
      constexpr double leading = 3.33333;
      cairo_rectangle_t rectangle{
          0, 0, (bounds[2] - bounds[0] + leading) * pointScale, (bounds[3] - bounds[1]) * pointScale};
      pictures[i].reset(cairo_recording_surface_create(CAIRO_CONTENT_COLOR_ALPHA, &rectangle));
      NativeCircuitPdfContext context(cairo_create(pictures[i].get()), cairo_destroy);
      commands.clear();
      commands.str(pages[i]);
      while (std::getline(commands, line)) {
        const auto args = NativeCircuitPdfArguments(line);
        if (line.starts_with("\\FSPlace")) {
          const auto id = args[0];
          const double x = NativeCircuitPdfDimension(args[1], metrics) + metrics.at("sx" + id),
                       y = NativeCircuitPdfDimension(args[2], metrics) + metrics.at("sy" + id);
          NativeCircuitPdfPaint(
              context.get(),
              artwork.at(std::stoull(id)).get(),
              (leading + x - bounds[0]) * pointScale,
              (bounds[3] - y - metrics.at("sh" + id)) * pointScale);
        } else if (line.starts_with("\\FSLine")) {
          cairo_save(context.get());
          cairo_translate(context.get(), (leading - bounds[0]) * pointScale, bounds[3] * pointScale);
          cairo_scale(context.get(), 1, -1);
          if (args[0] == "fsWire" || args[0] == "fsGrid") {
            auto entry = geometry.find(args[1]);
            if (entry == geometry.end()) {
              entry = geometry.emplace(args[1], NativeCircuitPdfResolvePath(args[1], metrics)).first;
            }
            NativeCircuitPdfStroke(context.get(), args[0], entry->second, dark);
          } else {
            NativeCircuitPdfStroke(context.get(), args[0], NativeCircuitPdfResolvePath(args[1], metrics), dark);
          }
          cairo_restore(context.get());
        }
      }
    }
  };
  // Replay vector operations directly; importing the intermediate PDFs again
  // would repeatedly decode embedded fonts for every sampled execution.
  const auto write = [&](const std::filesystem::path& path, const std::vector<std::size_t>& sequence, double border) {
    if (sequence.empty())
      throw std::invalid_argument("Circuit PDF assembly needs at least one page.");
    double width = 0;
    for (const auto index : sequence) {
      if (index >= pictures.size())
        throw std::runtime_error("Missing circuit assembly page.");
      width = std::max(width, NativeCircuitPdfBounds(pictures[index].get()).width);
    }
    std::string pdf;
    const auto append = [](void* target, const unsigned char* data, unsigned int size) noexcept {
      try {
        static_cast<std::string*>(target)->append(reinterpret_cast<const char*>(data), size);
        return CAIRO_STATUS_SUCCESS;
      } catch (...) {
        return CAIRO_STATUS_WRITE_ERROR;
      }
    };
    NativeCircuitPdfSurface output(cairo_pdf_surface_create_for_stream(append, &pdf, 1, 1), cairo_surface_destroy);
    NativeCircuitPdfContext context(cairo_create(output.get()), cairo_destroy);
    for (const auto index : sequence) {
      const auto bounds = NativeCircuitPdfBounds(pictures[index].get());
      NativeCircuitPdfBeginPage(
          output.get(),
          context.get(),
          (border > 0 ? width : bounds.width) + 2 * border,
          bounds.height + 2 * border,
          dark);
      NativeCircuitPdfPaint(context.get(), pictures[index].get(), border, border);
      cairo_show_page(context.get());
    }
    NativeCircuitPdfFinish(output.get());
    // Publish one complete document, not thousands of small writes to a visible
    // PDF that preview/indexing services may try to read while it is unfinished.
    const auto publishStart = std::chrono::steady_clock::now();
    const auto partial = std::filesystem::path(path.string() + ".part");
    std::ofstream file(partial, std::ios::binary);
    file.write(pdf.data(), static_cast<std::streamsize>(pdf.size()));
    file.close();
    if (!file)
      throw std::runtime_error("Cannot publish circuit PDF: " + path.string());
    std::filesystem::rename(partial, path);
    publishSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - publishStart).count();
  };
  std::mutex assemblyMutex;
  std::vector<bool> completed(outputs.empty() ? 1 : outputs.size(), false);
  const auto ready = [](const auto& future) {
    return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  };
  publishReady = [&] {
    // Never occupy a worker waiting for another context's compiler. Imports and
    // Cairo surfaces are serialized only within this context, not across exports.
    std::unique_lock lock(assemblyMutex, std::try_to_lock);
    if (!lock.owns_lock())
      return;
    const auto begin = std::chrono::steady_clock::now();
    for (const auto& [id, future] : requested) {
      if (artwork.contains(id) || !ready(future))
        continue;
      const auto symbol = future.get();
      if (!documents.contains(symbol.atlas.get()))
        documents.emplace(symbol.atlas.get(), NativeCircuitPdfOpenPdf(symbol.atlas->pdf));
      artwork.emplace(id, NativeCircuitPdfArtwork(documents.at(symbol.atlas.get()).get(), symbol.page));
      for (const auto prefix : {"sx", "sy", "sw", "sh"})
        metrics[prefix + std::to_string(id)] = symbol.atlas->metrics.at(prefix + std::to_string(symbol.id));
      for (const auto anchor : {"north", "south", "east", "west"})
        for (const char axis : {'x', 'y'}) {
          const auto old = "sa" + std::to_string(symbol.id) + anchor + axis;
          if (symbol.atlas->metrics.contains(old))
            metrics["sa" + std::to_string(id) + anchor + axis] = symbol.atlas->metrics.at(old);
        }
    }
    for (std::size_t i = 0; i < pages.size(); ++i) {
      if (pictures[i])
        continue;
      if (requestedFallback.contains(i)) {
        if (!ready(requestedFallback.at(i)))
          continue;
      } else if (!std::all_of(
                     dependencies[i].begin(), dependencies[i].end(), [&](auto id) { return artwork.contains(id); }))
        continue;
      preparePage(i);
    }
    prepareSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    for (std::size_t i = 0; i < completed.size(); ++i) {
      if (completed[i])
        continue;
      std::vector<std::size_t> allPages;
      if (outputs.empty())
        for (std::size_t p = 0; p < pages.size(); ++p)
          allPages.push_back(p);
      const auto& sequence = (outputs.empty() ? allPages : outputs[i].second);
      if (!std::all_of(sequence.begin(), sequence.end(), [&](auto p) { return bool(pictures[p]); }))
        continue;
      const auto encoding = std::chrono::steady_clock::now();
      const auto priorPublication = publishSeconds;
      write(
          outputs.empty() ? directory / "pages.pdf" : outputs[i].first,
          sequence,
          outputs.empty() ? 0 : 4.0 * 72.0 / 25.4);
      encodeSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - encoding).count() -
          (publishSeconds - priorPublication);
      completed[i] = true;
      if (!outputs.empty() && published)
        published(i);
    }
  };
  compile();
  // Producers finish before waiting. Wake on any context's artwork publication,
  // so an unrelated slow future cannot hide another document's ready pages.
  while (true) {
    std::size_t revision;
    {
      std::lock_guard lock(cacheMutex);
      revision = cacheRevision;
    }
    publishReady();
    if (std::all_of(completed.begin(), completed.end(), [](bool value) { return value; }))
      break;
    const auto begin = std::chrono::steady_clock::now();
    std::unique_lock lock(cacheMutex);
    cacheChanged.wait(lock, [&] { return cacheRevision != revision; });
    cacheWaitSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  }
  std::ofstream resolved(directory / "resolved.metrics");
  resolved << std::setprecision(17);
  for (const auto& [name, value] : metrics)
    resolved << name << ' ' << value << '\n';
  resolved.close();
  if (!resolved)
    throw std::runtime_error("Cannot write circuit symbol measurements.");
  if (!Quiet())
    std::osyncstream(std::cout) << "CircuitDiagrams: " << symbolPages.size() << " symbols (" << compiledSymbols
                                << " newly compiled); " << requestedFallback.size() << " fallback pages ("
                                << compiledFallback << " newly compiled); atlas worker " << latexWorkerSeconds.load()
                                << " s; compile/assembly span " << latexSeconds << " s; total assembly span "
                                << std::chrono::duration<double>(std::chrono::steady_clock::now() - nativeStart).count()
                                << " s | " << directory.string() << std::endl;
  if (!Quiet())
    std::osyncstream(std::cout) << "CircuitDiagrams: native phase seconds: parse=" << parseSeconds
                                << " cache-wait=" << cacheWaitSeconds << " prepare=" << prepareSeconds
                                << " encode=" << encodeSeconds << " publish=" << publishSeconds << " | "
                                << directory.string() << std::endl;
  return true;
}

bool QubitWireOrderLess::operator()(const QubitCoordinates& a, const QubitCoordinates& b) const {
  if (a.size() != b.size()) {
    return a.size() > b.size();
  }
  for (std::size_t k = a.size(); k > 0; --k) {
    const std::size_t i = k - 1;
    if (a[i] != b[i]) {
      return a[i] < b[i];
    }
  }
  return false;
}
