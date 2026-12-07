// Intraday topology in fixed time bins, for several node definitions.
//
// Inputs (under <data>/daily/cpp/):
//   edges/*.bin   from encode
//   <file>        u32 node id per address id, for each name=file argument
//                 (own.bin, user_c99all.bin, ...)
//                 The word wallet in place of a file makes each address its own node.
// Outputs: <out.csv>, columns network, bin_start (unix seconds UTC), payments, value, top10,
//          e10, e50, s10, s50. The network column is the name given before the equals sign.
// Usage:   bins <seconds per bin> <out.csv> <name>=<wallet|file> ...
//
// Transfers inside a node are dropped and the rest are summed by (sender node, receiver node).
// top10 is the value sent by the 10 largest sending nodes over the bin value. e10 and e50 are the
// node pairs carrying the largest 10% and 50% of the bin value. s10 and s50 are the value share of
// those steps on directed cycles (Boost strong_components).
// Data root: $TOPO_DATA_DIR, else ./data.

#include <boost/graph/compressed_sparse_row_graph.hpp>
#include <boost/graph/strong_components.hpp>
#include <omp.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <sstream>
#include <vector>
namespace fs = std::filesystem;

// ============================================================================
// Parameters and types
// ============================================================================

// Folder holding transfers/, addr_features/ and cpp/.
static std::string daily_dir() {
  if (const char* d = std::getenv("TOPO_DATA_DIR")) return std::string(d) + "/daily/";
  return "data/daily/";
}

struct Edge {
  uint32_t src, dst, ts, pad;
  int64_t amt;
};

using G = boost::compressed_sparse_row_graph<
    boost::directedS, boost::no_property, boost::no_property, boost::no_property,
    uint32_t, uint32_t>;

template <class T>
static void load(const std::string& path, std::vector<T>& v) {
  v.resize(fs::file_size(path) / sizeof(T));
  std::ifstream in(path, std::ios::binary);
  in.read((char*)v.data(), v.size() * sizeof(T));
}

// ============================================================================
// Strongly connected components
// ============================================================================

// Value share of the first n_steps steps whose two ends lie in one strongly connected component.
static double scc_share(const std::vector<uint32_t>& step_src,
                        const std::vector<uint32_t>& step_dst,
                        const std::vector<double>& step_value,
                        size_t n_steps) {
  if (n_steps == 0) return 0;

  // Renumber the nodes used by these steps to 0..n-1.
  std::vector<uint32_t> nodes;
  nodes.reserve(2 * n_steps);

  for (size_t i = 0; i < n_steps; ++i) {
    nodes.push_back(step_src[i]);
    nodes.push_back(step_dst[i]);
  }

  std::sort(nodes.begin(), nodes.end());
  nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
  auto local_id = [&](uint32_t node) {
    return uint32_t(std::lower_bound(nodes.begin(), nodes.end(), node) - nodes.begin());
  };
  std::vector<std::pair<uint32_t, uint32_t>> local_edges(n_steps);
  for (size_t i = 0; i < n_steps; ++i) {
    local_edges[i] = {local_id(step_src[i]), local_id(step_dst[i])};
  }

  G graph(boost::edges_are_unsorted_multi_pass, local_edges.begin(), local_edges.end(), nodes.size());
  std::vector<uint32_t> component(nodes.size());
  boost::strong_components(
      graph,
      boost::make_iterator_property_map(component.begin(), boost::get(boost::vertex_index, graph)));

  double value_in_cycles = 0;
  double value_total     = 0;

  for (size_t i = 0; i < n_steps; ++i) {
    value_total += step_value[i];
    bool on_cycle = component[local_edges[i].first] == component[local_edges[i].second];
    if (on_cycle) value_in_cycles += step_value[i];
  }

  return value_total > 0 ? value_in_cycles / value_total : 0;
}

// ============================================================================
// Steps and bin statistics
// ============================================================================

// One summed step: all value sent from one node to another inside a bin.
struct Steps {
  std::vector<uint32_t> src;
  std::vector<uint32_t> dst;
  std::vector<double> value;
};

// Sums the transfers of one bin by (sender node, receiver node).
// Transfers inside a node are dropped. n_payments counts the kept transfers.
// An empty node_of means each address is its own node.
static Steps sum_steps(const std::vector<Edge>& edges,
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

  Steps steps;

  for (size_t i = 0; i < pairs.size();) {
    size_t j    = i;
    int64_t sum = 0;

    while (j < pairs.size() && pairs[j].first == pairs[i].first) {
      sum += pairs[j].second;
      ++j;
    }

    steps.src.push_back(pairs[i].first >> 32);
    steps.dst.push_back(uint32_t(pairs[i].first));
    steps.value.push_back(sum / 1e6);
    i = j;
  }

  return steps;
}

// Value sent by the 10 largest sending nodes.
static double top10_sent(const Steps& steps) {
  std::vector<std::pair<uint32_t, double>> sent_by_step;
  for (size_t i = 0; i < steps.value.size(); ++i) {
    sent_by_step.push_back({steps.src[i], steps.value[i]});
  }
  std::sort(sent_by_step.begin(), sent_by_step.end());

  std::vector<double> sent_per_node;

  for (size_t i = 0; i < sent_by_step.size();) {
    size_t j    = i;
    double sent = 0;

    while (j < sent_by_step.size() && sent_by_step[j].first == sent_by_step[i].first) {
      sent += sent_by_step[j].second;
      ++j;
    }

    sent_per_node.push_back(sent);
    i = j;
  }

  std::sort(sent_per_node.begin(), sent_per_node.end(), std::greater<>());

  double top10 = 0;
  for (size_t i = 0; i < std::min<size_t>(10, sent_per_node.size()); ++i) {
    top10 += sent_per_node[i];
  }
  return top10;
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
  const double top_fractions[2] = {0.1, 0.5};

  for (size_t bin_first = 0; bin_first < edges.size();) {
    const uint32_t bin_start = edges[bin_first].ts / seconds_per_bin * seconds_per_bin;
    size_t bin_end           = bin_first;
    while (bin_end < edges.size() && edges[bin_end].ts / seconds_per_bin * seconds_per_bin == bin_start) {
      ++bin_end;
    }

    size_t n_payments      = 0;
    Steps steps            = sum_steps(edges, bin_first, bin_end, node_of, n_payments);
    const size_t n_steps   = steps.value.size();
    const double bin_value = std::accumulate(steps.value.begin(), steps.value.end(), 0.0);

    double top10           = 0;
    size_t steps_needed[2] = {0, 0};  // e10 and e50
    double cycle_share[2]  = {0, 0};  // s10 and s50
    if (n_steps > 0 && bin_value > 0) {
      top10 = top10_sent(steps);

      // Order the steps from the largest value down.
      std::vector<uint32_t> order(n_steps);
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(),
                       [&](uint32_t x, uint32_t y) { return steps.value[x] > steps.value[y]; });
      std::vector<uint32_t> ordered_src(n_steps);
      std::vector<uint32_t> ordered_dst(n_steps);
      std::vector<double> ordered_value(n_steps);

      for (size_t i = 0; i < n_steps; ++i) {
        ordered_src[i] = steps.src[order[i]];
        ordered_dst[i] = steps.dst[order[i]];
        ordered_value[i] = steps.value[order[i]];
      }

      // Count the largest steps needed to carry 10% and 50% of the bin value.
      double carried       = 0;
      size_t next_fraction = 0;

      for (size_t i = 0; i < n_steps && next_fraction < 2; ++i) {
        carried += ordered_value[i];

        while (next_fraction < 2 &&
               carried >= top_fractions[next_fraction] * bin_value - 1e-9 * bin_value) {
          steps_needed[next_fraction++] = i + 1;
        }
      }

      cycle_share[0] = scc_share(ordered_src, ordered_dst, ordered_value, steps_needed[0]);
      cycle_share[1] = scc_share(ordered_src, ordered_dst, ordered_value, steps_needed[1]);
    }

    out << network << "," << bin_start << "," << n_payments << "," << bin_value << ","
        << (bin_value > 0 ? top10 / bin_value : 0) << ","
        << steps_needed[0] << "," << steps_needed[1] << ","
        << cycle_share[0] << "," << cycle_share[1] << "\n";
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
  const std::string cpp_dir      = daily_dir() + "cpp/";

  // One node map per name=file argument. An empty map stands for wallet nodes.
  std::vector<std::string> names;
  std::vector<std::vector<uint32_t>> node_maps;

  for (int i = 3; i < argc; ++i) {
    std::string arg = argv[i];
    auto equals     = arg.find('=');
    names.push_back(arg.substr(0, equals));
    node_maps.emplace_back();
    std::string source = arg.substr(equals + 1);
    if (source != "wallet") load(cpp_dir + source, node_maps.back());
  }

  std::vector<std::string> days;
  for (auto& entry : fs::directory_iterator(cpp_dir + "edges")) {
    if (entry.path().extension() == ".bin") days.push_back(entry.path().stem());
  }
  std::sort(days.begin(), days.end());

  std::vector<std::string> day_rows(days.size());
  omp_set_num_threads(16);

#pragma omp parallel for schedule(dynamic)
  for (size_t day_index = 0; day_index < days.size(); ++day_index) {
    std::vector<Edge> edges;
    load(cpp_dir + "edges/" + days[day_index] + ".bin", edges);
    std::sort(edges.begin(), edges.end(), [](const Edge& x, const Edge& y) { return x.ts < y.ts; });
    std::ostringstream out;
    for (size_t k = 0; k < names.size(); ++k) {
      write_bin_rows(out, names[k], edges, node_maps[k], seconds_per_bin);
    }
    day_rows[day_index] = out.str();
  }

  std::ofstream csv(argv[2]);
  csv << "network,bin_start,payments,value,top10,e10,e50,s10,s50\n";
  for (auto& rows : day_rows) csv << rows;
}
