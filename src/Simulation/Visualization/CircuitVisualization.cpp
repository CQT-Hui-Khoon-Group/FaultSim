////////////////////////////////////////////////////////////
/// @file CircuitVisualization.cpp
/// @brief LaTeX/Quantikz export for encoded circuits (conceptual and fault trial).
///
/// Author: Mark Myers II with the aid of Cursor
////////////////////////////////////////////////////////////

#include "CircuitVisualization.hpp"
#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Numeric.hpp>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

std::vector<ConceptualNoiseSite> BuildConceptualNoiseSites(
    const Noise& noise) {
  const auto& localizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& localizedMultipliers = noise.localization().GetEncodedLocalizedMultipliers();
  if (localizedSchedule.size() != localizedMultipliers.size()) {
    throw std::runtime_error(
        "BuildConceptualNoiseSites: localized schedule/multiplier size mismatch.");
  }

  std::set<uint8_t> localizedChannelIndices;
  std::set<std::int64_t> localizedMultiplierLanes;
  for (std::size_t siteIndex = 0; siteIndex < localizedSchedule.size(); ++siteIndex) {
    localizedChannelIndices.insert(localizedSchedule[siteIndex].second);
    localizedMultiplierLanes.insert(QuantizeDouble(localizedMultipliers[siteIndex]));
  }
  const bool includeChannelIndex = localizedChannelIndices.size() > 1;
  const bool includeRelativeStrength =
      noise.RelativePhysicalMetricValues() && localizedMultiplierLanes.size() > 1;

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
      multiplierStream << std::setprecision(3) << std::defaultfloat
                       << localizedMultipliers[siteIndex];
      label += "^{(r=" + multiplierStream.str() + ")}";
    }
    conceptualSites.push_back({location,
        std::move(label),
        noise.localization().GetEncodedLocalizedNoisePlacement(siteIndex)});
  }
  return conceptualSites;
}

std::string EscapeLatex(
    const std::string& s) {
  std::string out;
  out.reserve(s.size() * 2);
  for (char c : s) {
    if (c == '#' || c == '$' || c == '%' || c == '&' || c == '_' || c == '{' || c == '}' || c == '~' || c == '^' || c == '\\') {
      out.push_back('\\');
    }
    out.push_back(c);
  }
  return out;
}

std::string QubitLabel(
    const QubitCoordinates& q) {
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

std::vector<QubitCoordinates> CollectSortedQubits(
    const std::vector<std::vector<CircuitLayout>>& batches) {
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

std::map<QubitCoordinates, std::size_t> WireRowMap(
    const std::vector<QubitCoordinates>& sorted) {
  std::map<QubitCoordinates, std::size_t> m;
  for (std::size_t i = 0; i < sorted.size(); ++i) {
    m[sorted[i]] = i;
  }
  return m;
}

InstructionCycle MergeAtDepth(
    const std::vector<CircuitLayout>& batch,
    std::size_t depth) {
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

std::size_t MaxDepth(
    const std::vector<CircuitLayout>& batch) {
  std::size_t d = 0;
  for (const auto& layout : batch) {
    d = std::max(d, layout.size());
  }
  return d;
}

int ApproximateVisibleLatexChars(
    const std::string& s) {
  int visible = 0;
  for (std::size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (c == '\\') {
      std::size_t j = i + 1;
      while (j < s.size() && std::isalpha(static_cast<unsigned char>(s[j])) != 0) {
        ++j;
      }
      i = (j > i + 1) ? (j - 1) : i;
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

std::string IdealGateBody(
    const std::string& op) {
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

  const auto& cycleFaults = (slot == 0) ? cycleFaultConfigurationIt->second.first : cycleFaultConfigurationIt->second.second;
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
      col[r] =
          gatePrefix + "{" + body + "} ";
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

bool OverlapsRange(
    std::size_t loA,
    std::size_t hiA,
    std::size_t loB,
    std::size_t hiB) {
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
    if (existing.isTwoQubit && !gate.isTwoQubit &&
        gate.rowA >= existing.spanMin && gate.rowA <= existing.spanMax) {
      return false;
    }
    if (!existing.isTwoQubit && gate.isTwoQubit &&
        existing.rowA >= gate.spanMin && existing.rowA <= gate.spanMax) {
      return false;
    }
  }
  return true;
}

Column RenderIdealColumn(
    const std::vector<IdealPlacedOperation>& columnOps,
    std::size_t numWires) {
  Column col(numWires, "\\qw ");
  for (const auto& gate : columnOps) {
    if (gate.isTwoQubit) {
      const std::size_t controlRow = gate.rowA;
      const std::size_t targetRow = gate.rowB;
      const auto span =
          static_cast<std::ptrdiff_t>(targetRow) - static_cast<std::ptrdiff_t>(controlRow);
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
        const std::string targetBody = (gate.op == "CY") ? "Y" : "Z";
        col[controlRow] = "\\ctrl{" + std::to_string(span) + "} ";
        const std::string gatePrefix = GatePrefixWithAdaptiveWidth("\\Fsglabel{" + targetBody + "}", "", 0.95, 0.92);
        col[targetRow] =
            gatePrefix + "{\\Fsglabel{" + targetBody + "}} ";
      } else {
        const std::string gateBody = "\\Fsglabel{" + IdealGateBody(gate.op) + "}";
        const std::string gatePrefix = GatePrefixWithAdaptiveWidth(gateBody, "", 0.95, 0.92);
        col[gate.rowA] =
            gatePrefix + "{" + gateBody + "} ";
        col[gate.rowB] =
            gatePrefix + "{" + gateBody + "} ";
      }
      continue;
    }
    const std::string gateBody = "\\Fsglabel{" + IdealGateBody(gate.op) + "}";
    const std::string gatePrefix = GatePrefixWithAdaptiveWidth(gateBody, "", 0.95, 0.92);
    col[gate.rowA] =
        gatePrefix + "{" + gateBody + "} ";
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
      col[r] =
          gatePrefix + "{" + gateBody + "} ";
    }
  }
  return col;
}

bool ColumnHasConceptualNoise(
    const Column& col) {
  constexpr std::string_view needle = "fsnoisechannel";
  for (const auto& cell : col) {
    if (cell.find(needle) != std::string::npos) {
      return true;
    }
  }
  return false;
}

bool ColumnIsQuietWireOnly(
    const Column& col) {
  constexpr std::string_view qwCellPrefix = "\\qw ";
  for (const auto& cell : col) {
    if (cell != qwCellPrefix) {
      return false;
    }
  }
  return true;
}

void AppendSliceToColumn(
    Column& sliceColumn,
    std::uint64_t sliceLabelAfterTimestep) {
  (void)(sliceLabelAfterTimestep);
  const std::string slice = "\\slice{} ";
  sliceColumn[0] += slice;
}

void RemovePdflatexAuxiliaryFiles(
    const std::filesystem::path& texPath) {
  const std::filesystem::path dir = texPath.parent_path();
  const std::string stem = texPath.stem().string();
  for (const char* ext : {".log", ".aux"}) {
    std::error_code ec;
    std::filesystem::remove(dir / (stem + ext), ec);
  }
}

int TryPdflatex(
    const std::filesystem::path& texPath) {
  const auto dir = texPath.parent_path();
  const auto fname = texPath.filename().string();
  const std::filesystem::path pdfPath = dir / (texPath.stem().string() + ".pdf");
  std::string cmdBase =
      "cd \"" + dir.string() + "\" && pdflatex -interaction=nonstopmode -halt-on-error \"" + fname + "\"";
  (void)std::system((cmdBase + " >/dev/null 2>&1").c_str());
  (void)std::system((cmdBase + " >/dev/null 2>&1").c_str());
  RemovePdflatexAuxiliaryFiles(texPath);
  if (std::filesystem::exists(pdfPath)) {
    return 0;
  }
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

void ExportCircuitDiagram(
    const CircuitDiagramExportParams& params) {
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
      (params.mode == CircuitDiagramMode::FaultTrial && params.faultConfiguration)
      ? *params.faultConfiguration
      : emptyFaults;
  const std::vector<std::pair<CircuitLocation, uint8_t>> emptySchedule;
  const std::vector<std::pair<CircuitLocation, uint8_t>>& encodedLocalizedSchedule =
      (params.mode == CircuitDiagramMode::FaultTrial && params.encodedLocalizedSchedule)
      ? *params.encodedLocalizedSchedule
      : emptySchedule;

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
      const bool hasMoreTimesteps =
          globalTime + 1u < totalTimesteps;
      if (params.mode == CircuitDiagramMode::FaultTrial) {
        Column preFault = MakeFaultColumn(noisyIdx, 0, faults, encodedLocalizedSchedule, wireRow, numWires);
        if (!ColumnIsQuietWireOnly(preFault)) {
          columns.push_back(std::move(preFault));
        }
        const auto idealColumns = MakeIdealColumns(merged, wireRow, numWires);
        columns.insert(columns.end(), idealColumns.begin(), idealColumns.end());
        const std::size_t lastIdealIdx = columns.size() - 1;
        Column postFault = MakeFaultColumn(noisyIdx, 1, faults, encodedLocalizedSchedule, wireRow, numWires);
        const bool havePostFault = !ColumnIsQuietWireOnly(postFault);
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
            globalTime,
            params.conceptualNoiseSites,
            wireRow,
            numWires,
            NoisePlacement::before);
        if (ColumnHasConceptualNoise(preNoise)) {
          columns.push_back(std::move(preNoise));
        }
        const auto idealColumns = MakeIdealColumns(merged, wireRow, numWires);
        columns.insert(columns.end(), idealColumns.begin(), idealColumns.end());
        const std::size_t lastIdealColIdx = columns.size() - 1;
        Column postNoise = MakeConceptualNoiseColumn(
            globalTime,
            params.conceptualNoiseSites,
            wireRow,
            numWires,
            NoisePlacement::after);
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
  doc << "\\tikzset{fsnoisechannel/.style={operator,fill=yellow!8!fsBackground,draw=fsForeground!72!fsBackground,text=fsForeground,"
         "inner xsep=2.5pt,inner ysep=1.8pt,minimum width=2.0em,"
         "decorate,decoration={zigzag,segment length=0.055cm,amplitude=0.012cm}}}\n";
  doc << "\\tikzset{operator/.append style={draw=fsForeground,fill=fsBackground,text=fsForeground,inner xsep=1.5pt,inner ysep=1.2pt,minimum width=0pt}}\n";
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
    doc << "\\begin{quantikz}[row sep=0.30cm,column sep=0.44cm,thin lines,color=fsForeground,background color=fsBackground,every node/.append style={text=fsForeground},"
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
