// Daily totals of all transfers and of the transfers within one owner, for any address-to-owner
// map. One pass over the daily transfers.
//
// Inputs (under <data>/daily/):
//   transfers/day=D/part.parquet  src, dst, amt
//   cpp/keys.bin                  address id order
//   cpp/<map.bin>                 u32 owner id per address id (own.bin, user_c99all.bin, ...)
// Outputs (<out_dir> is used as given, relative to the working directory):
//   <out_dir>/_stats.csv          per day, no header: day, rows, internal rows, value,
//                                 internal value (dollars)
// Usage:   owner_apply <map.bin> <out_dir> [n_threads]
// Run by:  03_owners_classifier/05_classifier_score_cluster_cpp.sh
//
// internal means both endpoints map to the same owner. An endpoint not in keys.bin has no owner
// and its transfer is not internal. Every run rewrites _stats.csv for all days.
// Data root: $TOPO_DATA_DIR, else ./data.

#include "common.hpp"

#include <arrow/util/thread_pool.h>
#include <omp.h>

#include <atomic>
#include <chrono>
#include <iostream>

namespace fs = std::filesystem;


// ============================================================================
// Parameters
// ============================================================================

static const int DEFAULT_THREADS    = 12;       // OpenMP threads unless given
static const double UNITS_PER_USD   = 1e6;      // 6-decimal tokens
static const int PROGRESS_EVERY     = 200;      // days between progress lines


// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: owner_apply <map.bin> <out_dir> [n_threads]\n";
    return 1;
  }

  const std::string map_file = CPP + argv[1];
  const std::string out      = argv[2];
  omp_set_num_threads(argc > 3 ? std::atoi(argv[3]) : DEFAULT_THREADS);
  arrow::SetCpuThreadPoolCapacity(1).ok();

  auto t0        = std::chrono::steady_clock::now();
  auto elapsed_s = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

  // --- Index and owner map -------------------------------------------------
  std::vector<Key> keys;
  load(CPP + "keys.bin", keys);
  Index index(keys);

  std::vector<uint32_t> own;
  load(map_file, own);

  if (own.size() != keys.size()) {
    std::cerr << "map size mismatch\n";
    return 1;
  }

  std::cerr << "index and map loaded [" << elapsed_s() << " s]" << std::endl;

  // --- Days ----------------------------------------------------------------
  std::vector<std::string> days;
  for (auto& e : fs::directory_iterator(DAILY + "transfers"))
    days.push_back(e.path().filename().string().substr(4));   // strip "day="
  std::sort(days.begin(), days.end());

  std::vector<std::string> stat(days.size());
  std::atomic<long> miss{0};
  std::atomic<int> done{0};

#pragma omp parallel for schedule(dynamic)
  for (size_t d = 0; d < days.size(); ++d) {
    // Read the day's transfers.
    auto t = read_cols(DAILY + "transfers/day=" + days[d] + "/part.parquet", {"src", "dst", "amt"});
    t = t->CombineChunks().ValueOrDie();
    const int64_t n = t->num_rows();

    // Owner id of each endpoint.
    std::vector<uint32_t> src_owner(n), dst_owner(n);
    long m = 0;
    auto owner_of = [&](std::string_view s) {
      uint32_t i = index.find(s);
      if (i == NONE) {
        ++m;
        return NONE;
      }

      return own[i];
    };
    each_str(t->GetColumnByName("src"), [&](int64_t r, std::string_view s) { src_owner[r] = owner_of(s); });
    each_str(t->GetColumnByName("dst"), [&](int64_t r, std::string_view s) { dst_owner[r] = owner_of(s); });

    // Internal flag and daily totals.
    long n_internal    = 0;
    double value_total = 0, value_internal = 0;
    auto amt = std::static_pointer_cast<arrow::Int64Array>(t->GetColumnByName("amt")->chunk(0));

    for (int64_t r = 0; r < n; ++r) {
      bool internal = src_owner[r] != NONE && src_owner[r] == dst_owner[r];

      double a = amt->Value(r) / UNITS_PER_USD;
      value_total += a;

      if (internal) {
        ++n_internal;
        value_internal += a;
      }
    }

    char line[160];
    std::snprintf(line, sizeof line, "%s,%ld,%ld,%.2f,%.2f\n", days[d].c_str(), (long)n, n_internal, value_total, value_internal);
    stat[d] = line;

    miss += m;
    int k = ++done;
    if (k % PROGRESS_EVERY == 0) {
#pragma omp critical
      std::cerr << k << "/" << days.size() << " days [" << elapsed_s() << " s]" << std::endl;
    }
  }

  fs::create_directories(out);
  std::ofstream st(out + "/_stats.csv");
  for (auto& s : stat) st << s;
  std::cerr << "done; unmatched endpoints " << miss << " [" << elapsed_s() << " s]" << std::endl;
}
