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

#include <arrow/api.h>
#include <arrow/util/thread_pool.h>
#include <arrow/io/interfaces.h>
#include <arrow/io/file.h>
#include <parquet/arrow/reader.h>
#include <omp.h>
#include <parallel/algorithm>

#include <atomic>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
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
static const std::string DAILY = daily_dir();
static const std::string OUT   = DAILY + "cpp/";

static const int DEFAULT_THREADS  = 32;   // OpenMP threads unless given on the command line
static const int ARROW_IO_THREADS = 4;    // Arrow I/O pool
static const int PROGRESS_EVERY   = 100;  // days between progress lines


// ============================================================================
// Types and parsing
// ============================================================================

using Key = std::array<uint8_t, 20>;

struct Edge { uint32_t src, dst, ts, pad; int64_t amt; };
static_assert(sizeof(Edge) == 24);

static inline int hexv(char c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; }

// Parse "0x" + 64 hex into the 20-byte key. Returns false if the 12-byte
// prefix is not zero (or the string has the wrong length).
static inline bool parse(std::string_view s, Key& k) {
  if (s.size() != 66) return false;

  bool zero = true;
  for (int i = 2; i < 26; ++i) zero &= (s[i] == '0');

  for (int i = 0; i < 20; ++i)
    k[i] = uint8_t(hexv(s[26 + 2 * i]) << 4 | hexv(s[27 + 2 * i]));

  return zero;
}


// ============================================================================
// Parquet helpers
// ============================================================================

static std::shared_ptr<arrow::Table> read_cols(const std::string& path,
                                               const std::vector<std::string>& cols) {
  auto in = arrow::io::ReadableFile::Open(path).ValueOrDie();
  auto rd = parquet::arrow::OpenFile(in, arrow::default_memory_pool()).ValueOrDie();

  std::shared_ptr<arrow::Schema> s;
  PARQUET_THROW_NOT_OK(rd->GetSchema(&s));

  std::vector<int> idx;
  for (auto& c : cols) idx.push_back(s->GetFieldIndex(c));

  std::shared_ptr<arrow::Table> t;
  PARQUET_THROW_NOT_OK(rd->ReadTable(idx, &t));
  return t;
}

// Visit every string of a string or large_string chunked column.
template <class F>
static void each_str(const std::shared_ptr<arrow::ChunkedArray>& col, F f) {
  int64_t row = 0;

  for (auto& ch : col->chunks()) {
    if (ch->type_id() == arrow::Type::STRING) {
      auto a = std::static_pointer_cast<arrow::StringArray>(ch);
      for (int64_t i = 0; i < a->length(); ++i) f(row++, a->GetView(i));
    } else {
      auto a = std::static_pointer_cast<arrow::LargeStringArray>(ch);
      for (int64_t i = 0; i < a->length(); ++i) f(row++, a->GetView(i));
    }
  }
}


// ============================================================================
// Key -> id lookup
// ============================================================================

// Open-addressing hash table. A slot holds id + 1 (0 = empty). The hash uses
// the last 8 key bytes.
struct Index {
  const std::vector<Key>& keys;
  std::vector<uint32_t> slot;
  uint64_t mask;

  explicit Index(const std::vector<Key>& k) : keys(k) {
    uint64_t n = 1;
    while (n < keys.size() * 2) n <<= 1;
    slot.assign(n, 0);
    mask = n - 1;

    for (uint32_t i = 0; i < keys.size(); ++i) {
      uint64_t h = hash(keys[i]) & mask;
      while (slot[h]) h = (h + 1) & mask;
      slot[h] = i + 1;
    }
  }

  static uint64_t hash(const Key& k) {
    uint64_t h;
    std::memcpy(&h, k.data() + 12, 8);
    return h * 0x9E3779B97F4A7C15ull >> 1;
  }

  int64_t find(const Key& k) const {
    uint64_t h = hash(k) & mask;
    while (uint32_t s = slot[h]) {
      if (keys[s - 1] == k) return s - 1;
      h = (h + 1) & mask;
    }

    return -1;
  }
};


// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
  int nt = argc > 1 ? std::atoi(argv[1]) : DEFAULT_THREADS;
  omp_set_num_threads(nt);
  arrow::SetCpuThreadPoolCapacity(1).ok();
  arrow::io::SetIOThreadPoolCapacity(ARROW_IO_THREADS).ok();

  fs::create_directories(OUT + "edges");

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
      Key k;
      if (!parse(s, k)) badprefix++;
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

  {
    std::ofstream o(OUT + "keys.bin", std::ios::binary);
    o.write((const char*)keys.data(), keys.size() * sizeof(Key));
  }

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
    std::string out = OUT + "edges/" + days[d] + ".bin";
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
      Key k;
      parse(s, k);
      int64_t id = ix.find(k);
      if (id < 0) {
        m++;
        id = UINT32_MAX;
      }

      return uint32_t(id);
    };
    each_str(t->column(1), [&](int64_t i, std::string_view s) { E[i].src = to_id(s); });
    each_str(t->column(2), [&](int64_t i, std::string_view s) { E[i].dst = to_id(s); });

    // Write atomically.
    {
      std::ofstream o(out + ".tmp", std::ios::binary);
      o.write((const char*)E.data(), n * sizeof(Edge));
    }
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
  std::ofstream st(OUT + "encode_stats.txt");
  st << "addresses " << keys.size()
     << "\nnonzero_prefix " << badprefix
     << "\ndays " << days.size()
     << "\nrows_this_run " << rows
     << "\nunmatched_endpoints " << miss
     << "\nnegative_ts " << badts
     << "\nseconds " << el() << "\n";
  std::cerr << "done: " << rows << " rows, unmatched " << miss << ", " << el() << " s\n";
}
