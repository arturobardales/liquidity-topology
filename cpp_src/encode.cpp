// Step 1 of the C++ owner pipeline: integer address ids and compact binary daily transfers.
//
// Inputs (under <data>/daily/):
//   addr_features/b=*.parquet     every address (column addr), once
//   transfers/day=D/part.parquet  ts, src, dst, amt
// Outputs (under <data>/daily/cpp/):
//   keys.bin          sorted 20-byte keys, an address's id is its index
//   edges/D.bin       one file per day, records {u32 src, u32 dst, u32 ts (unix seconds), u32 pad,
//                     i64 amt (micro-dollars)}
//   encode_stats.txt  counts, unmatched addresses, non-zero prefixes
// Usage:   encode [n_threads]
// Run by:  02_owners_rule/02_encode_edges_cpp.sh (also tests/test_cpp_smoke.sh)
//
// Addresses are "0x" + 64 hex chars (first 12 bytes zero). The last 20 bytes become the key.
// An endpoint not found in keys.bin gets id UINT32_MAX. A day whose edges file exists is skipped.
// Data root: $TOPO_DATA_DIR, else ./data.

#include "common.hpp"

#include <arrow/util/thread_pool.h>
#include <omp.h>
#include <parallel/algorithm>

#include <atomic>
#include <chrono>
#include <iostream>

namespace fs = std::filesystem;


// ============================================================================
// Parameters
// ============================================================================

static const int DEFAULT_THREADS  = 32;   // OpenMP threads unless given on the command line
static const int ARROW_IO_THREADS = 4;    // Arrow I/O pool
static const int PROGRESS_EVERY   = 100;  // days between progress lines


// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
  int nt = argc > 1 ? std::atoi(argv[1]) : DEFAULT_THREADS;
  omp_set_num_threads(nt);
  arrow::SetCpuThreadPoolCapacity(1).ok();
  arrow::io::SetIOThreadPoolCapacity(ARROW_IO_THREADS).ok();

  fs::create_directories(CPP + "edges");

  auto t0 = std::chrono::steady_clock::now();
  auto el = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

  // --- Keys from addr_features ----------------------------------------------
  std::vector<std::string> af;
  for (auto& e : fs::directory_iterator(DAILY + "addr_features")) af.push_back(e.path());
  std::sort(af.begin(), af.end());

  std::vector<std::vector<Key>> part(af.size());
  std::atomic<long> badprefix{0};

#pragma omp parallel for schedule(dynamic)
  for (size_t f = 0; f < af.size(); ++f) {
    auto t = read_cols(af[f], {"addr"});
    part[f].reserve(t->num_rows());
    each_str(t->column(0), [&](int64_t, std::string_view s) {
      Key k{};
      if (!parse_key(s, k) || !zero_prefix(s)) badprefix++;
      part[f].push_back(k);
    });
  }

  // Sorted unique keys. The id of an address is its position.
  std::vector<Key> keys;

  for (auto& p : part) {
    keys.insert(keys.end(), p.begin(), p.end());
    std::vector<Key>().swap(p);
  }

  __gnu_parallel::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  std::cerr << "keys " << keys.size() << " (non-zero prefix " << badprefix << ") at " << el() << " s\n";

  save(CPP + "keys.bin", keys);

  Index ix(keys);
  std::cerr << "index built at " << el() << " s\n";

  // --- Transfers, one day per task ------------------------------------------
  std::vector<std::string> days;
  for (auto& e : fs::directory_iterator(DAILY + "transfers"))
    days.push_back(e.path().filename().string().substr(4));   // strip "day="
  std::sort(days.begin(), days.end());

  std::atomic<long> rows{0}, miss{0}, badts{0};
  std::atomic<int> done{0};

#pragma omp parallel for schedule(dynamic)
  for (size_t d = 0; d < days.size(); ++d) {
    std::string out = CPP + "edges/" + days[d] + ".bin";
    if (fs::exists(out)) {
      done++;
      continue;
    }

    auto t = read_cols(DAILY + "transfers/day=" + days[d] + "/part.parquet", {"ts", "src", "dst", "amt"});
    int64_t n = t->num_rows();
    std::vector<Edge> E(n);

    // Timestamps: microseconds -> seconds.
    int64_t r = 0;

    for (auto& ch : t->column(0)->chunks()) {
      auto a = std::static_pointer_cast<arrow::TimestampArray>(ch);
      for (int64_t i = 0; i < a->length(); ++i, ++r) {
        int64_t us = a->Value(i);
        E[r].ts = uint32_t(us / 1000000);
        if (us < 0) badts++;
      }
    }

    // Amounts.
    r = 0;

    for (auto& ch : t->column(3)->chunks()) {
      auto a = std::static_pointer_cast<arrow::Int64Array>(ch);
      for (int64_t i = 0; i < a->length(); ++i) E[r++].amt = a->Value(i);
    }

    // Endpoints -> ids.
    long m = 0;
    auto to_id = [&](std::string_view s) {
      uint32_t id = ix.find(s);
      m += (id == NONE);
      return id;
    };
    each_str(t->column(1), [&](int64_t i, std::string_view s) { E[i].src = to_id(s); });
    each_str(t->column(2), [&](int64_t i, std::string_view s) { E[i].dst = to_id(s); });

    // Write atomically.
    save(out + ".tmp", E);
    fs::rename(out + ".tmp", out);

    rows += n;
    miss += m;
    int k = ++done;
    if (k % PROGRESS_EVERY == 0) {
#pragma omp critical
      std::cerr << k << "/" << days.size() << " days, " << rows << " rows, " << el() << " s\n";
    }
  }

  // --- Summary --------------------------------------------------------------
  std::ofstream st(CPP + "encode_stats.txt");
  st << "addresses " << keys.size()
     << "\nnonzero_prefix " << badprefix
     << "\ndays " << days.size()
     << "\nrows_this_run " << rows
     << "\nunmatched_endpoints " << miss
     << "\nnegative_ts " << badts
     << "\nseconds " << el() << "\n";
  std::cerr << "done: " << rows << " rows, unmatched " << miss << ", " << el() << " s\n";
}
