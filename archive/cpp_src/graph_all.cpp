// Full lifetime counterparty graph with no addresses excluded.
//
// Inputs (under <data>/daily/cpp/): flags.bin (only its size, the number of addresses N),
//   edges/*.bin
// Outputs (under <data>/daily/cpp/):
//   nbr_all_off.bin  u64 offsets (N+1)
//   nbr_all.bin      u32 neighbours, each row sorted
// Usage:   graph_all [n_threads]
// Run by:  03_owners_classifier/03_classifier_features_cpp.sh
//
// graph.cpp leaves deposit addresses out of neighbour lists. This graph keeps every counterparty
// and serves classifier-only candidates across all addresses. Pair features still drop deposit
// addresses by flags.bin at feature time, as in training.
// Both directions are stored. Self-transfers and unmatched endpoints are ignored.
// Data root: $TOPO_DATA_DIR, else ./data.

#include <boost/graph/compressed_sparse_row_graph.hpp>
#include <boost/sort/sort.hpp>
#include <omp.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;


// ============================================================================
// Parameters
// ============================================================================

// Folder holding transfers/, addr_features/ and cpp/.
static std::string daily_dir() {
  if (const char* d = std::getenv("TOPO_DATA_DIR")) return std::string(d) + "/daily/";
  return "data/daily/";
}
static const std::string CPP = daily_dir() + "cpp/";

static const int DEFAULT_THREADS = 16;   // OpenMP threads unless given on the command line


// ============================================================================
// Types and helpers
// ============================================================================

struct Edge { uint32_t src, dst, ts, pad; int64_t amt; };
constexpr uint32_t NONE = UINT32_MAX;

// 32-bit vertex ids, 64-bit edge offsets.
using CSR = boost::compressed_sparse_row_graph<boost::directedS, boost::no_property, boost::no_property,
                                               boost::no_property, uint32_t, uint64_t>;

template <class T>
static void save(const std::string& p, const std::vector<T>& v) {
  std::ofstream o(p, std::ios::binary);
  o.write((const char*)v.data(), v.size() * sizeof(T));
}


// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
  int nt = argc > 1 ? std::atoi(argv[1]) : DEFAULT_THREADS;
  omp_set_num_threads(nt);

  auto t0 = std::chrono::steady_clock::now();
  auto log = [&](const std::string& s) {
    int secs = int(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::cerr << s << " [" << secs << " s]" << std::endl;
  };

  const uint32_t N = fs::file_size(CPP + "flags.bin");

  // --- Distinct undirected pairs, per day then globally --------------------
  std::vector<std::string> days;
  for (auto& e : fs::directory_iterator(CPP + "edges"))
    if (e.path().extension() == ".bin") days.push_back(e.path());
  std::sort(days.begin(), days.end());

  std::vector<std::vector<uint64_t>> dp(days.size());

#pragma omp parallel for schedule(dynamic)
  for (size_t d = 0; d < days.size(); ++d) {
    std::vector<Edge> E(fs::file_size(days[d]) / sizeof(Edge));
    {
      std::ifstream i(days[d], std::ios::binary);
      i.read((char*)E.data(), E.size() * sizeof(Edge));
    }

    auto& v = dp[d];
    v.reserve(E.size());
    for (auto& e : E)
      if (e.src != NONE && e.dst != NONE && e.src != e.dst)
        v.push_back(uint64_t(std::min(e.src, e.dst)) << 32 | std::max(e.src, e.dst));

    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    v.shrink_to_fit();
  }

  size_t tot = 0;
  for (auto& v : dp) tot += v.size();

  std::vector<uint64_t> P;
  P.reserve(tot);

  for (auto& v : dp) {
    P.insert(P.end(), v.begin(), v.end());
    std::vector<uint64_t>().swap(v);
  }

  boost::sort::block_indirect_sort(P.begin(), P.end(), (uint32_t)nt);
  P.erase(std::unique(P.begin(), P.end()), P.end());
  P.shrink_to_fit();
  log("distinct undirected pairs " + std::to_string(P.size()));

  // --- Both directions into a Boost CSR graph ------------------------------
  std::vector<uint32_t> S, T;
  S.reserve(2 * P.size());
  T.reserve(2 * P.size());

  for (uint64_t p : P) {
    uint32_t a = p >> 32, b = uint32_t(p);
    S.push_back(a);
    T.push_back(b);
    S.push_back(b);
    T.push_back(a);
  }

  std::vector<uint64_t>().swap(P);

  CSR g(boost::construct_inplace_from_sources_and_targets, S, T, N);
  auto& off = g.m_forward.m_rowstart;
  auto& nbr = g.m_forward.m_column;

#pragma omp parallel for schedule(dynamic, 65536)
  for (uint32_t i = 0; i < N; ++i)
    std::sort(nbr.begin() + off[i], nbr.begin() + off[i + 1]);

  save(CPP + "nbr_all_off.bin", off);
  save(CPP + "nbr_all.bin", nbr);
  log("Boost CSR (all counterparties): " + std::to_string(boost::num_vertices(g)) + " vertices, " +
      std::to_string(boost::num_edges(g)) + " entries");
}
