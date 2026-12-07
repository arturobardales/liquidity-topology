// Payments and value in fixed time bins, for several node definitions.
//
// Inputs (under <data>/daily/cpp/):
//   edges/*.bin   from encode
//   <file>        u32 node id per address id, for each name=file argument
//                 (own.bin, user_c99all.bin, ...)
//                 The word wallet in place of a file makes each address its own node.
// Outputs: <out.csv>, columns network, bin_start (unix seconds UTC), payments, value.
//          The network column is the name given before the equals sign.
// Usage:   bins <seconds per bin> <out.csv> <name>=<wallet|file> ...
// Run by:  04_network_measures/02_time_bins_cpp.sh (also tests/test_cpp_smoke.sh)
//
// Transfers inside a node are dropped and the rest are summed by (sender node, receiver node).
// payments counts the kept transfers and value is the sum of the node-pair sums, in dollars.
// Data root: $TOPO_DATA_DIR, else ./data.

#include "common.hpp"

#include <omp.h>
#include <algorithm>
#include <iostream>
#include <sstream>
namespace fs = std::filesystem;

// ============================================================================
// Node-pair sums
// ============================================================================

// Sums the transfers of one bin by (sender node, receiver node) and returns the sum of the
// node-pair values in dollars, added in pair order. Transfers inside a node are dropped.
// n_payments counts the kept transfers. An empty node_of means each address is its own node.
static double pair_value(const std::vector<Edge>& edges,
                         size_t first,
                         size_t last,
                         const std::vector<uint32_t>& node_of,
                         size_t& n_payments) {
  const bool wallet_nodes = node_of.empty();
  std::vector<std::pair<uint64_t, int64_t>> pairs;
  pairs.reserve(last - first);

  for (size_t i = first; i < last; ++i) {
    uint32_t sender   = wallet_nodes ? edges[i].src : node_of[edges[i].src];
    uint32_t receiver = wallet_nodes ? edges[i].dst : node_of[edges[i].dst];
    if (sender != receiver) {
      pairs.push_back({uint64_t(sender) << 32 | receiver, edges[i].amt});
    }
  }

  n_payments = pairs.size();
  std::sort(pairs.begin(), pairs.end(), [](auto& x, auto& y) { return x.first < y.first; });

  double value = 0.0;

  for (size_t i = 0; i < pairs.size();) {
    size_t j    = i;
    int64_t sum = 0;

    while (j < pairs.size() && pairs[j].first == pairs[i].first) {
      sum += pairs[j].second;
      ++j;
    }

    value += sum / 1e6;
    i = j;
  }

  return value;
}

// ============================================================================
// Output rows
// ============================================================================

// Writes one csv row per bin of one network for one day. Edges must be sorted by ts.
static void write_bin_rows(std::ostringstream& out,
                           const std::string& network,
                           const std::vector<Edge>& edges,
                           const std::vector<uint32_t>& node_of,
                           uint32_t seconds_per_bin) {
  for (size_t bin_first = 0; bin_first < edges.size();) {
    const uint32_t bin_start = edges[bin_first].ts / seconds_per_bin * seconds_per_bin;
    size_t bin_end           = bin_first;
    while (bin_end < edges.size() && edges[bin_end].ts / seconds_per_bin * seconds_per_bin == bin_start) {
      ++bin_end;
    }

    size_t n_payments      = 0;
    const double bin_value = pair_value(edges, bin_first, bin_end, node_of, n_payments);

    out << network << "," << bin_start << "," << n_payments << "," << bin_value << "\n";
    bin_first = bin_end;
  }
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: bins <seconds> <out.csv> <name>=<wallet|file> ...\n";
    return 1;
  }

  const uint32_t seconds_per_bin = std::atoi(argv[1]);

  // One node map per name=file argument. An empty map stands for wallet nodes.
  std::vector<std::string> names;
  std::vector<std::vector<uint32_t>> node_maps;

  for (int i = 3; i < argc; ++i) {
    std::string arg = argv[i];
    auto equals     = arg.find('=');
    names.push_back(arg.substr(0, equals));
    node_maps.emplace_back();
    std::string source = arg.substr(equals + 1);
    if (source != "wallet") load(CPP + source, node_maps.back());
  }

  std::vector<std::string> days;
  for (auto& entry : fs::directory_iterator(CPP + "edges")) {
    if (entry.path().extension() == ".bin") days.push_back(entry.path().stem());
  }
  std::sort(days.begin(), days.end());

  std::vector<std::string> day_rows(days.size());
  omp_set_num_threads(16);

#pragma omp parallel for schedule(dynamic)
  for (size_t day_index = 0; day_index < days.size(); ++day_index) {
    std::vector<Edge> edges;
    load(CPP + "edges/" + days[day_index] + ".bin", edges);
    std::sort(edges.begin(), edges.end(), [](const Edge& x, const Edge& y) { return x.ts < y.ts; });
    std::ostringstream out;
    for (size_t k = 0; k < names.size(); ++k) {
      write_bin_rows(out, names[k], edges, node_maps[k], seconds_per_bin);
    }
    day_rows[day_index] = out.str();
  }

  std::ofstream csv(argv[2]);
  csv << "network,bin_start,payments,value\n";
  for (auto& rows : day_rows) csv << rows;
}
