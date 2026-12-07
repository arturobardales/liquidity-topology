// Step 2 of the C++ owner pipeline: node tables and the counterparty graph.
// The rule owner map goes to own.bin.
//
// Inputs (under <data>/daily/):
//   cpp/keys.bin, cpp/edges/*.bin  from encode
//   owner_map.parquet              deposit-address map (addr, owner)
//   addr_features/b=*.parquet      first_funder per address
// Outputs (under <data>/daily/cpp/):
//   own.bin         u32 per id, rule owner (itself if not merged)
//   flags.bin       u8 per id, bit0 deposit address (in the map)
//   funder.bin      u32 per id, first funder id (UINT32_MAX if none)
//   nbr_off.bin     u64 offsets (N+1)
//   nbr.bin         u32 distinct counterparties per address over 2020-2026, both directions, sorted
//   graph_stats.txt sizes
// Usage:   graph [n_threads]
// Run by:  02_owners_rule/03_rule_graph_cpp.sh
//
// Deposit addresses are excluded as counterparties, as in the training features, so a shared
// exchange deposit is not overlap. Self-transfers and unmatched endpoints are ignored.
// Data root: $TOPO_DATA_DIR, else ./data.

#include "common.hpp"

#include <arrow/util/thread_pool.h>
#include <omp.h>
#include <boost/sort/sort.hpp>
#include <boost/graph/compressed_sparse_row_graph.hpp>

#include <atomic>
#include <chrono>
#include <iostream>

namespace fs = std::filesystem;


// ============================================================================
// Parameters
// ============================================================================

static const int DEFAULT_THREADS     = 16;  // OpenMP threads unless given on the command line
static const int ARROW_IO_THREADS    = 4;   // Arrow I/O pool
static const int FUNDER_READ_THREADS = 4;   // parallel reads of addr_features

// flags.bin bit of a deposit address.
static const uint8_t FLAG_DEPOSIT = 1;


// ============================================================================
// Types
// ============================================================================

// 32-bit vertex ids (294m addresses), 64-bit edge offsets.
using CSR = boost::compressed_sparse_row_graph<boost::directedS, boost::no_property, boost::no_property,
                                               boost::no_property, uint32_t, uint64_t>;


// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
  int nt = argc > 1 ? std::atoi(argv[1]) : DEFAULT_THREADS;
  omp_set_num_threads(nt);
  arrow::SetCpuThreadPoolCapacity(1).ok();
  arrow::io::SetIOThreadPoolCapacity(ARROW_IO_THREADS).ok();

  auto t0 = std::chrono::steady_clock::now();
  auto el = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

  std::ofstream stats(CPP + "graph_stats.txt");
  auto log = [&](const std::string& s) {
    std::cerr << s << " [" << el() << " s]\n";
    stats << s << "\n";
    stats.flush();
  };

  // --- Keys and index -------------------------------------------------------
  std::vector<Key> keys;
  load(CPP + "keys.bin", keys);
  const uint32_t N = keys.size();
  Index ix(keys);
  log("addresses " + std::to_string(N));

  // --- Rule owner and flags -------------------------------------------------
  std::vector<uint32_t> own(N);
  for (uint32_t i = 0; i < N; ++i) own[i] = i;
  std::vector<uint8_t> flags(N, 0);
  {
    auto t = read_cols(DAILY + "owner_map.parquet", {"addr", "owner"});
    std::vector<uint32_t> a(t->num_rows()), o(t->num_rows());
    each_str(t->column(0), [&](int64_t r, std::string_view s) { a[r] = ix.find(s); });
    each_str(t->column(1), [&](int64_t r, std::string_view s) { o[r] = ix.find(s); });

    long bad = 0;

    for (size_t r = 0; r < a.size(); ++r) {
      if (a[r] == NONE || o[r] == NONE) {
        bad++;
        continue;
      }

      own[a[r]] = o[r];
      flags[a[r]] |= FLAG_DEPOSIT;
    }

    log("owner map rows " + std::to_string(a.size()) + ", unmatched " + std::to_string(bad));
  }
  save(CPP + "own.bin", own);
  save(CPP + "flags.bin", flags);

  // --- First funder ---------------------------------------------------------
  std::vector<uint32_t> funder(N, NONE);
  {
    std::vector<std::string> af;
    for (auto& e : fs::directory_iterator(DAILY + "addr_features")) af.push_back(e.path());

#pragma omp parallel for schedule(dynamic) num_threads(FUNDER_READ_THREADS)
    for (size_t f = 0; f < af.size(); ++f) {
      auto t = read_cols(af[f], {"addr", "first_funder"});
      std::vector<uint32_t> a(t->num_rows());
      each_str(t->column(0), [&](int64_t r, std::string_view s) { a[r] = ix.find(s); });
      each_str(t->column(1), [&](int64_t r, std::string_view s) {
        if (a[r] != NONE && !s.empty()) funder[a[r]] = ix.find(s);
      });
    }
  }
  save(CPP + "funder.bin", funder);
  log("first funders loaded");

  // --- Distinct undirected pairs, deduplicated per day, then globally ------
  std::vector<std::string> days;
  for (auto& e : fs::directory_iterator(CPP + "edges"))
    if (e.path().extension() == ".bin") days.push_back(e.path());
  std::sort(days.begin(), days.end());

  std::vector<std::vector<uint64_t>> dp(days.size());
  std::atomic<long> nedges{0};

#pragma omp parallel for schedule(dynamic)
  for (size_t d = 0; d < days.size(); ++d) {
    std::vector<Edge> E;
    load(days[d], E);

    // Pair (a, b) with a < b, packed into one u64.
    auto& v = dp[d];
    v.reserve(E.size());

    for (auto& e : E) {
      if (e.src == NONE || e.dst == NONE || e.src == e.dst) continue;
      uint32_t a = std::min(e.src, e.dst), b = std::max(e.src, e.dst);
      v.push_back(uint64_t(a) << 32 | b);
    }

    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    v.shrink_to_fit();

    nedges += E.size();
  }

  size_t tot = 0;
  for (auto& v : dp) tot += v.size();

  std::vector<uint64_t> P;
  P.reserve(tot);

  for (auto& v : dp) {
    P.insert(P.end(), v.begin(), v.end());
    std::vector<uint64_t>().swap(v);
  }

  log("transfers " + std::to_string(nedges) + ", day-distinct pairs " + std::to_string(tot));

  boost::sort::block_indirect_sort(P.begin(), P.end(), (uint32_t)nt);
  P.erase(std::unique(P.begin(), P.end()), P.end());
  P.shrink_to_fit();
  log("distinct undirected pairs " + std::to_string(P.size()));

  // --- Counterparty graph (Boost CSR) ---------------------------------------
  // Built in place from source/target vectors, both directions: a's list holds
  // b unless b is a deposit address. Rows are then sorted and written as
  // nbr_off.bin / nbr.bin, so later steps can intersect neighbour lists and
  // reload the same graph with the edges_are_sorted constructor.

  // The index is no longer needed: free about 10 GB.
  ix.release();
  std::vector<Key>().swap(keys);

  size_t m = 0;

  for (uint64_t p : P) {
    uint32_t a = p >> 32, b = uint32_t(p);
    m += !(flags[b] & FLAG_DEPOSIT);
    m += !(flags[a] & FLAG_DEPOSIT);
  }

  std::vector<uint32_t> S, T;
  S.reserve(m);
  T.reserve(m);

  for (uint64_t p : P) {
    uint32_t a = p >> 32, b = uint32_t(p);

    if (!(flags[b] & FLAG_DEPOSIT)) {
      S.push_back(a);
      T.push_back(b);
    }

    if (!(flags[a] & FLAG_DEPOSIT)) {
      S.push_back(b);
      T.push_back(a);
    }
  }

  std::vector<uint64_t>().swap(P);
  log("directed adjacency entries " + std::to_string(m));

  CSR g(boost::construct_inplace_from_sources_and_targets, S, T, N);
  auto& off = g.m_forward.m_rowstart;
  auto& nbr = g.m_forward.m_column;

#pragma omp parallel for schedule(dynamic, 65536)
  for (uint32_t i = 0; i < N; ++i)
    std::sort(nbr.begin() + off[i], nbr.begin() + off[i + 1]);

  save(CPP + "nbr_off.bin", off);
  save(CPP + "nbr.bin", nbr);
  log("Boost CSR graph: " + std::to_string(boost::num_vertices(g)) + " vertices, " +
      std::to_string(boost::num_edges(g)) + " directed entries");
}
