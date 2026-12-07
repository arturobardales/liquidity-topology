// Step 2 of the C++ owner pipeline: node tables and the counterparty graph.
// The rule owner map goes to own.bin.
//
// Inputs (under <data>/daily/):
//   cpp/keys.bin, cpp/edges/*.bin  from encode
//   owner_map.parquet              deposit-address map (addr, owner)
//   addr_features/b=*.parquet      first_funder per address
// Outputs (under <data>/daily/cpp/):
//   own.bin         u32 per id, rule owner (itself if not merged)
//   flags.bin       u8 per id, bit0 deposit address (in the map), bit1 collector (an owner root)
//   funder.bin      u32 per id, first funder id (UINT32_MAX if none)
//   nbr_off.bin     u64 offsets (N+1)
//   nbr.bin         u32 distinct counterparties per address over 2020-2026, both directions, sorted
//   graph_stats.txt sizes and candidate-pair counts at several free-neighbour caps
// Usage:   graph [n_threads]
//
// Deposit addresses are excluded as counterparties, as in the training features, so a shared
// exchange deposit is not overlap. Self-transfers and unmatched endpoints are ignored.
// Candidate pair kinds (sibling, overlap, funding) are described in docs/methods.md.
// Data root: $TOPO_DATA_DIR, else ./data.

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <arrow/io/interfaces.h>
#include <arrow/util/thread_pool.h>
#include <parquet/arrow/reader.h>
#include <omp.h>
#include <boost/sort/sort.hpp>
#include <boost/graph/compressed_sparse_row_graph.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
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
static const std::string DAILY = daily_dir();
static const std::string CPP   = DAILY + "cpp/";

static const int DEFAULT_THREADS     = 16;  // OpenMP threads unless given on the command line
static const int ARROW_IO_THREADS    = 4;   // Arrow I/O pool
static const int FUNDER_READ_THREADS = 4;   // parallel reads of addr_features

// Candidate counts reported in graph_stats.txt.
static const uint32_t MAX_FAN     = 20;                      // funder fan-out cap
static const int NEIGHBOUR_CAPS[] = {10, 20, 50, 100, 200};  // free-neighbour caps
static const int N_CAPS           = sizeof(NEIGHBOUR_CAPS) / sizeof(int);

// flags.bin bits.
static const uint8_t FLAG_DEPOSIT   = 1;
static const uint8_t FLAG_COLLECTOR = 2;


// ============================================================================
// Types
// ============================================================================

using Key = std::array<uint8_t, 20>;
struct Edge { uint32_t src, dst, ts, pad; int64_t amt; };
constexpr uint32_t NONE = UINT32_MAX;

// 32-bit vertex ids (294m addresses), 64-bit edge offsets.
using CSR = boost::compressed_sparse_row_graph<boost::directedS, boost::no_property, boost::no_property,
                                               boost::no_property, uint32_t, uint64_t>;


// ============================================================================
// Address lookup (as in encode.cpp)
// ============================================================================

static inline int hexv(char c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; }

// "0x" + 64 hex -> last 20 bytes.
static inline bool parse(std::string_view s, Key& k) {
  if (s.size() != 66) return false;
  for (int i = 0; i < 20; ++i)
    k[i] = uint8_t(hexv(s[26 + 2 * i]) << 4 | hexv(s[27 + 2 * i]));
  return true;
}

// Open-addressing hash table over the sorted keys. A slot holds id + 1 and 0 means empty.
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

  uint32_t find(std::string_view s) const {
    Key k;
    if (!parse(s, k)) return NONE;
    uint64_t h = hash(k) & mask;
    while (uint32_t x = slot[h]) {
      if (keys[x - 1] == k) return x - 1;
      h = (h + 1) & mask;
    }

    return NONE;
  }
};


// ============================================================================
// File helpers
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

// Visit every string of a string or large_string column. Nulls give "".
template <class F>
static void each_str(const std::shared_ptr<arrow::ChunkedArray>& col, F f) {
  int64_t row = 0;

  for (auto& ch : col->chunks()) {
    if (ch->type_id() == arrow::Type::STRING) {
      auto a = std::static_pointer_cast<arrow::StringArray>(ch);
      for (int64_t i = 0; i < a->length(); ++i)
        f(row++, a->IsNull(i) ? std::string_view() : a->GetView(i));
    } else {
      auto a = std::static_pointer_cast<arrow::LargeStringArray>(ch);
      for (int64_t i = 0; i < a->length(); ++i)
        f(row++, a->IsNull(i) ? std::string_view() : a->GetView(i));
    }
  }
}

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
  std::vector<Key> keys(fs::file_size(CPP + "keys.bin") / sizeof(Key));
  {
    std::ifstream i(CPP + "keys.bin", std::ios::binary);
    i.read((char*)keys.data(), keys.size() * sizeof(Key));
  }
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
      flags[o[r]] |= FLAG_COLLECTOR;
    }

    log("owner map rows " + std::to_string(a.size()) + ", unmatched " + std::to_string(bad));
  }
  save(CPP + "own.bin", own);
  save(CPP + "flags.bin", flags);

  // --- First funder and fan-out ---------------------------------------------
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

  std::vector<uint32_t> fan(N, 0);   // addresses each funder funded first
  for (uint32_t i = 0; i < N; ++i)
    if (funder[i] != NONE) fan[funder[i]]++;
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
    std::vector<Edge> E(fs::file_size(days[d]) / sizeof(Edge));
    {
      std::ifstream i(days[d], std::ios::binary);
      i.read((char*)E.data(), E.size() * sizeof(Edge));
    }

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
  std::vector<Key>().swap(keys);
  ix.slot = std::vector<uint32_t>();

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

  // --- Candidate counts -----------------------------------------------------
  // "Free" = neither a deposit address nor a collector.
  auto freeN = [&](uint32_t x) { return flags[x] == 0; };

  // Neighbour candidates: pairs of free neighbours of each counterparty v.
  double npairs[N_CAPS] = {0};
  long nhubs[N_CAPS]    = {0};

#pragma omp parallel for schedule(dynamic, 65536) reduction(+:npairs[:N_CAPS]) reduction(+:nhubs[:N_CAPS])
  for (uint32_t v = 0; v < N; ++v) {
    if (flags[v] & FLAG_DEPOSIT) continue;
    long k = 0;
    for (uint64_t j = off[v]; j < off[v + 1]; ++j) k += freeN(nbr[j]);
    for (int c = 0; c < N_CAPS; ++c)
      if (k >= 2 && k <= NEIGHBOUR_CAPS[c]) {
        npairs[c] += double(k) * (k - 1) / 2;
        nhubs[c]++;
      }
  }

  for (int c = 0; c < N_CAPS; ++c)
    log("neighbour candidates, shared counterparty with <= " + std::to_string(NEIGHBOUR_CAPS[c]) +
        " free neighbours: " + std::to_string((long)npairs[c]) + " pairs (with repeats) from " +
        std::to_string(nhubs[c]) + " counterparties");

  // Sibling and funding candidates.
  double sib = 0, fund = 0;

  std::vector<uint32_t> ffree(N, 0);   // free addresses each small funder funded
  for (uint32_t i = 0; i < N; ++i)
    if (freeN(i) && funder[i] != NONE && fan[funder[i]] <= MAX_FAN) ffree[funder[i]]++;
  for (uint32_t f = 0; f < N; ++f)
    if (ffree[f] >= 2) sib += double(ffree[f]) * (ffree[f] - 1) / 2;

  for (uint32_t i = 0; i < N; ++i)
    if (freeN(i) && funder[i] != NONE && funder[i] != i && freeN(funder[i]) && fan[funder[i]] <= MAX_FAN)
      fund++;

  long nfree = 0;
  for (uint32_t i = 0; i < N; ++i) nfree += freeN(i);

  log("free addresses " + std::to_string(nfree) + "; sibling pairs " + std::to_string((long)sib) +
      "; funding pairs " + std::to_string((long)fund));
}
