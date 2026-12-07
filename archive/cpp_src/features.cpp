// Step 3 of the C++ owner pipeline: pair features and network-wide scoring.
//
// Inputs (under <data>/daily/cpp/): flags.bin, funder.bin, nbr_off.bin and nbr.bin (graph.cpp)
//   or nbr_all_off.bin and nbr_all.bin (graph_all.cpp). Also addr_features/ and, per mode,
//   a pairs file.
// Outputs: per mode below. The score modes write pairs with p >= 0.5 as {u32 a, u32 b, f32 p}.
// Usage:   features <mode> <args>
//
// Modes
//   train <pairs.parquet> <out.bin>        features of labelled pairs (columns a, b as 0x hex),
//                                          graph.cpp lists
//   train_full <pairs.parquet> <out.bin>   the same with graph_all.cpp lists, filtered to match
//                                          train
//   score <cap> <out.bin>                  candidates among addresses in no rule cluster
//                                          (WITH_MODEL)
//   score_all <cap> <out.bin>              the paper's classifier: all addresses, rule clusters
//                                          ignored, hash partitions bound memory
//                                          (WITH_MODEL, cap 20)
//   check <train_feats.bin> <n>            raw model output for the first n labelled rows
//                                          (WITH_MODEL)
//
// The same feature code serves training and application. The 28 pair features and the candidate
// kinds of the score modes are described in docs/methods.md.
// Node covariates are cached in <data>/daily/cpp/nodes.bin, delete it if addr_features change.
// Data root: $TOPO_DATA_DIR, else ./data.

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <arrow/io/interfaces.h>
#include <arrow/util/thread_pool.h>
#include <parquet/arrow/reader.h>
#include <omp.h>
#include <boost/sort/sort.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#ifdef WITH_MODEL
#include "model_export.cpp"
#endif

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

static const int THREADS           = 16;  // OpenMP threads
static const int ARROW_IO_THREADS  = 4;   // Arrow I/O pool
static const int NODE_READ_THREADS = 2;   // parallel reads of addr_features

// funder fan-out cap for sibling / funding pairs
static const uint32_t MAX_FAN         = 20;
// score modes keep pairs with p >= this
static const double KEEP_P            = 0.5;
// printed histogram
static const double P_BIN_EDGES[]     = {0.5, 0.8, 0.9, 0.95, 0.99};
// score_all: hash partitions of the smaller id
static const int SCORE_ALL_PARTITIONS = 4;
// overlap(): binary search when one list is this much longer.
static const uint64_t GALLOP_RATIO = 32;

static const double PROFILE_SCALE = 65535;  // hour / weekday shares stored as uint16

// flags.bin bits (graph.cpp).
static const uint8_t FLAG_DEPOSIT   = 1;
static const uint8_t FLAG_COLLECTOR = 2;


// ============================================================================
// Address lookup (as in encode.cpp)
// ============================================================================

using Key               = std::array<uint8_t, 20>;
constexpr uint32_t NONE = UINT32_MAX;

static inline int hexv(char c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; }

static inline bool parse(std::string_view s, Key& k) {
  if (s.size() != 66) return false;
  for (int i = 0; i < 20; ++i)
    k[i] = uint8_t(hexv(s[26 + 2 * i]) << 4 | hexv(s[27 + 2 * i]));
  return true;
}

// Open-addressing hash table over keys.bin. A slot holds id + 1 and 0 means empty.
struct Index {
  std::vector<Key> keys;
  std::vector<uint32_t> slot;
  uint64_t mask;

  Index() {
    keys.resize(fs::file_size(CPP + "keys.bin") / sizeof(Key));
    {
      std::ifstream i(CPP + "keys.bin", std::ios::binary);
      i.read((char*)keys.data(), keys.size() * sizeof(Key));
    }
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

// Numeric column -> double per row (NaN for null). Handles int64, double and
// timestamp (returned in seconds). The array is cast once per chunk: a
// per-value shared_ptr cast costs an atomic refcount update per value and
// made the first version 10x slower.
template <class F>
static void each_num(const std::shared_ptr<arrow::ChunkedArray>& col, F f) {
  int64_t row = 0;

  for (auto& ch : col->chunks()) {
    auto ty   = ch->type_id();
    int64_t n = ch->length();

    if (ty == arrow::Type::DOUBLE) {
      auto* a = static_cast<const arrow::DoubleArray*>(ch.get());
      for (int64_t i = 0; i < n; ++i, ++row) f(row, a->IsNull(i) ? NAN : a->Value(i));
    } else if (ty == arrow::Type::INT64) {
      auto* a = static_cast<const arrow::Int64Array*>(ch.get());
      for (int64_t i = 0; i < n; ++i, ++row) f(row, a->IsNull(i) ? NAN : (double)a->Value(i));
    } else if (ty == arrow::Type::TIMESTAMP) {
      auto* a = static_cast<const arrow::TimestampArray*>(ch.get());
      for (int64_t i = 0; i < n; ++i, ++row) f(row, a->IsNull(i) ? NAN : a->Value(i) / 1e6);
    } else {
      for (int64_t i = 0; i < n; ++i, ++row) f(row, NAN);
    }
  }
}

template <class T>
static void load(const std::string& p, std::vector<T>& v) {
  v.resize(fs::file_size(p) / sizeof(T));
  std::ifstream i(p, std::ios::binary);
  i.read((char*)v.data(), v.size() * sizeof(T));
}


// ============================================================================
// Node covariates and graph (globals)
// ============================================================================

// One struct per address (about 100 bytes).
struct Node {
  float first_ts, last_ts, fund_ts;   // days since 1970 (NaN if missing)
  float days, months, rate, sent, recv, nout, nin, fwd;
  uint16_t h[24], w[7];               // hour / weekday shares x PROFILE_SCALE
  bool ok;                            // covariates present
};

static std::vector<Node> nodes;
static std::vector<uint32_t> funder, fan;
static std::vector<uint8_t> flags;
static std::vector<uint64_t> off;
static std::vector<uint32_t> nbr;

// FULL: off / nbr hold ALL counterparties (graph_all). Deposit addresses are
// then filtered out here, so overlap, degree and direct link match the
// training definitions (graph.cpp's lists, which omit deposit addresses).
static bool FULL = false;
static std::vector<uint32_t> ndeg;   // non-deposit degree (FULL only)

static inline bool keepv(uint32_t v) { return !FULL || !(flags[v] & FLAG_DEPOSIT); }
static inline uint64_t degree(uint32_t a) { return FULL ? ndeg[a] : off[a + 1] - off[a]; }

static void load_nodes(const Index& ix) {
  nodes.assign(ix.keys.size(), Node{NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, {}, {}, false});

  std::vector<std::string> af;
  for (auto& e : fs::directory_iterator(DAILY + "addr_features")) af.push_back(e.path());

  // Column order matters: indices below refer to it.
  std::vector<std::string> cols = {"addr", "first_ts", "last_ts", "first_funded_ts",
                                   "days_active", "months_active", "activity_rate",
                                   "sent", "recv", "n_out", "n_in", "days_fwd"};
  for (int i = 0; i < 24; ++i) { char b[8]; std::snprintf(b, 8, "h%02d", i); cols.push_back(b); }
  for (int i = 0; i < 7; ++i) cols.push_back("w" + std::to_string(i));

#pragma omp parallel for schedule(dynamic) num_threads(NODE_READ_THREADS)
  for (size_t f = 0; f < af.size(); ++f) {
    auto t = read_cols(af[f], cols);

    std::vector<uint32_t> id(t->num_rows());
    each_str(t->column(0), [&](int64_t r, std::string_view s) { id[r] = ix.find(s); });

    // Scalar covariates (timestamps: seconds -> days).
    auto setf = [&](int c, float Node::*m, double scale) {
      each_num(t->column(c), [&](int64_t r, double v) {
        if (id[r] != NONE) nodes[id[r]].*m = float(v * scale);
      });
    };
    setf(1, &Node::first_ts, 1 / 86400.0);
    setf(2, &Node::last_ts, 1 / 86400.0);
    setf(3, &Node::fund_ts, 1 / 86400.0);
    setf(4, &Node::days, 1);
    setf(5, &Node::months, 1);
    setf(6, &Node::rate, 1);
    setf(7, &Node::sent, 1);
    setf(8, &Node::recv, 1);
    setf(9, &Node::nout, 1);
    setf(10, &Node::nin, 1);
    setf(11, &Node::fwd, 1);

    // Hour (24) and weekday (7) counts -> shares.
    std::vector<std::array<double, 31>> prof(t->num_rows());
    for (int k = 0; k < 31; ++k)
      each_num(t->column(12 + k), [&](int64_t r, double v) { prof[r][k] = std::isnan(v) ? 0 : v; });

    for (int64_t r = 0; r < t->num_rows(); ++r) {
      if (id[r] == NONE) continue;
      Node& n = nodes[id[r]];
      n.ok = true;

      double sh = 0, sw = 0;
      for (int k = 0; k < 24; ++k) sh += prof[r][k];
      for (int k = 24; k < 31; ++k) sw += prof[r][k];

      for (int k = 0; k < 24; ++k)
        n.h[k] = sh > 0 ? uint16_t(std::lround(prof[r][k] / sh * PROFILE_SCALE)) : 0;
      for (int k = 0; k < 7; ++k)
        n.w[k] = sw > 0 ? uint16_t(std::lround(prof[r][24 + k] / sw * PROFILE_SCALE)) : 0;
    }
  }
}


// ============================================================================
// Neighbour overlap and direct link
// ============================================================================

// Number of common (kept) counterparties of a and b.
static uint64_t overlap(uint32_t a, uint32_t b) {
  uint64_t a0 = off[a], a1 = off[a + 1], b0 = off[b], b1 = off[b + 1];
  // Make a the shorter list.
  if (a1 - a0 > b1 - b0) {
    std::swap(a0, b0);
    std::swap(a1, b1);
  }

  uint64_t n = 0, sa = a1 - a0, sb = b1 - b0;
  if (sa == 0) return 0;

  if (sb > GALLOP_RATIO * sa) {
    // Galloping: binary-search each element of the short list.
    for (uint64_t i = a0; i < a1; ++i)
      if (keepv(nbr[i])) n += std::binary_search(nbr.begin() + b0, nbr.begin() + b1, nbr[i]);
  } else {
    // Merge of two sorted lists.
    uint64_t i = a0, j = b0;

    while (i < a1 && j < b1) {
      if (nbr[i] < nbr[j]) ++i;
      else if (nbr[i] > nbr[j]) ++j;
      else {
        n += keepv(nbr[i]);
        ++i;
        ++j;
      }
    }
  }

  return n;
}

// Did a and b ever transact directly?
static bool linked(uint32_t a, uint32_t b) {
  return (keepv(b) && std::binary_search(nbr.begin() + off[a], nbr.begin() + off[a + 1], b)) ||
         (keepv(a) && std::binary_search(nbr.begin() + off[b], nbr.begin() + off[b + 1], a));
}


// ============================================================================
// Pair features
// ============================================================================

constexpr int NF = 28;
const char* FNAMES[NF] = {
    "d_first", "d_last", "life_overlap",
    "d_ldays", "d_months", "d_rate", "min_ldays",
    "s_lsent", "d_lsent", "s_lrecv", "d_lrecv", "d_lnout", "d_lnin",
    "hour_cos", "hour_js", "peak_gap", "wday_cos",
    "same_funder", "funded_other", "fan_min", "fan_max", "d_fund_h",
    "fwd_max", "fwd_min",
    "nb_overlap", "nb_jaccard", "nb_degmin", "direct_link"};

static void feats(uint32_t a, uint32_t b, float* x) {
  const Node &A = nodes[a], &B = nodes[b];
  auto L        = [](float v) { return std::log1p(std::max(v, 0.f)); };

  // Age.
  x[0] = std::fabs(A.first_ts - B.first_ts);
  x[1] = std::fabs(A.last_ts - B.last_ts);
  float lo   = std::max(A.first_ts, B.first_ts), hi = std::min(A.last_ts, B.last_ts);
  float span = std::max(A.last_ts, B.last_ts) - std::min(A.first_ts, B.first_ts);
  x[2] = std::max(0.f, hi - lo) / std::max(span, 1.f / 86400);

  // Frequency.
  x[3] = std::fabs(L(A.days) - L(B.days));
  x[4] = std::fabs(A.months - B.months);
  x[5] = std::fabs(A.rate - B.rate);
  x[6] = L(std::min(A.days, B.days));

  // Size.
  x[7] = L(A.sent) + L(B.sent);
  x[8] = std::fabs(L(A.sent) - L(B.sent));
  x[9] = L(A.recv) + L(B.recv);
  x[10] = std::fabs(L(A.recv) - L(B.recv));
  x[11] = std::fabs(L(A.nout) - L(B.nout));
  x[12] = std::fabs(L(A.nin) - L(B.nin));

  // Timing: hour profiles (cosine, Jensen-Shannon, circular peak gap).
  double dot = 0, na = 0, nb = 0, js = 0;
  int pa     = 0, pb = 0;

  for (int k = 0; k < 24; ++k) {
    double p = A.h[k] / PROFILE_SCALE, q = B.h[k] / PROFILE_SCALE, m = (p + q) / 2;
    dot += p * q;
    na += p * p;
    nb += q * q;
    if (p > 0) js += 0.5 * p * std::log(p / m);
    if (q > 0) js += 0.5 * q * std::log(q / m);
    if (A.h[k] > A.h[pa]) pa = k;
    if (B.h[k] > B.h[pb]) pb = k;
  }

  x[13] = (na > 0 && nb > 0) ? float(dot / std::sqrt(na * nb)) : NAN;
  x[14] = float(std::sqrt(std::max(js, 0.0)));
  int g = std::abs(pa - pb);
  x[15] = float(std::min(g, 24 - g));

  // Timing: weekday profiles (cosine).
  dot = na = nb = 0;

  for (int k = 0; k < 7; ++k) {
    double p = A.w[k], q = B.w[k];
    dot += p * q;
    na += p * p;
    nb += q * q;
  }

  x[16] = (na > 0 && nb > 0) ? float(dot / std::sqrt(na * nb)) : NAN;

  // First funder.
  uint32_t fa = funder[a], fb = funder[b];
  x[17] = (fa != NONE && fa == fb);
  x[18] = (fa == b || fb == a);
  float ca = fa != NONE ? std::log1p((float)fan[fa]) : 0.f;
  float cb = fb != NONE ? std::log1p((float)fan[fb]) : 0.f;
  x[19] = std::min(ca, cb);
  x[20] = std::max(ca, cb);
  x[21] = std::fabs(A.fund_ts - B.fund_ts) * 24;

  // Forwarding.
  float wa = A.fwd / std::max(A.days, 1.f), wb = B.fwd / std::max(B.days, 1.f);
  x[22] = std::fmax(wa, wb);
  x[23] = std::fmin(wa, wb);

  // Neighbours.
  uint64_t ov = overlap(a, b), da = degree(a), db = degree(b);
  x[24] = float(ov);
  x[25] = float(ov) / std::max<double>(double(da + db - ov), 1);
  x[26] = std::log1p((float)std::min(da, db));
  x[27] = linked(a, b);

  // Missing covariates: the node-based features are unknown.
  if (!A.ok || !B.ok)
    for (int k = 0; k < 24; ++k) x[k] = NAN;
}


#ifndef FEATURES_NO_MAIN

// ============================================================================
// Candidate and scoring helpers
// ============================================================================

#ifdef WITH_MODEL
// Model probability for one pair.
static inline double score_pair(const std::vector<float>& x) {
  return 1 / (1 + std::exp(-ApplyCatboostModel(x)));
}

// Append the unordered pair (a, b), a != b, packed into one u64.
static inline void add_pair(std::vector<uint64_t>& v, uint32_t a, uint32_t b) {
  if (a > b) std::swap(a, b);
  if (a != b) v.push_back(uint64_t(a) << 32 | b);
}

// Concatenate per-thread vectors, sort and deduplicate.
static std::vector<uint64_t> merge_unique(std::vector<std::vector<uint64_t>>& part, int T, size_t& tot) {
  tot = 0;
  for (auto& v : part) tot += v.size();

  std::vector<uint64_t> P;
  P.reserve(tot);

  for (auto& v : part) {
    P.insert(P.end(), v.begin(), v.end());
    std::vector<uint64_t>().swap(v);
  }

  boost::sort::block_indirect_sort(P.begin(), P.end(), (uint32_t)T);
  P.erase(std::unique(P.begin(), P.end()), P.end());
  P.shrink_to_fit();
  return P;
}

static std::string bins_text(const long* h) {
  return std::to_string(h[0]) + " " + std::to_string(h[1]) + " " + std::to_string(h[2]) + " " +
         std::to_string(h[3]) + " " + std::to_string(h[4]) + " " + std::to_string(h[5]);
}
#endif  // WITH_MODEL


// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: features train <pairs.parquet> <out.bin> | score <cap> <out.bin>\n";
    return 1;
  }

  std::string mode = argv[1];
  omp_set_num_threads(THREADS);
  arrow::SetCpuThreadPoolCapacity(1).ok();
  arrow::io::SetIOThreadPoolCapacity(ARROW_IO_THREADS).ok();

  auto t0 = std::chrono::steady_clock::now();
  auto el = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  auto log = [&](const std::string& s) { std::cerr << s << " [" << int(el()) << " s]" << std::endl; };

#ifdef WITH_MODEL
  // --- check: raw model output for the first labelled rows ------------------
  if (mode == "check") {
    std::ifstream i(argv[2], std::ios::binary);
    uint64_t hdr[2];
    i.read((char*)hdr, 16);

    std::vector<float> x(NF);

    for (int r = 0, done = 0; done < std::atoi(argv[3]); ++r) {
      i.read((char*)x.data(), NF * 4);
      if (std::isnan(x[0])) continue;
      std::cout << ApplyCatboostModel(x) << "\n";
      ++done;
    }

    return 0;
  }
#endif

  // --- Node covariates (cached) and labelled pairs --------------------------
  std::vector<uint32_t> ta, tb;
  const std::string NB = CPP + "nodes.bin";
  const bool train     = (mode == "train" || mode == "train_full");

  if (fs::exists(NB)) {
    load(NB, nodes);
    log("node covariates from cache");
  }

  if (train || nodes.empty()) {
    Index ix;
    log("index");

    if (nodes.empty()) {
      load_nodes(ix);
      log("node covariates");
      {
        std::ofstream o(NB + ".tmp", std::ios::binary);
        o.write((const char*)nodes.data(), nodes.size() * sizeof(Node));
      }
      fs::rename(NB + ".tmp", NB);
    }

    if (train) {
      auto t = read_cols(argv[2], {"a", "b"});
      ta.resize(t->num_rows());
      tb.resize(t->num_rows());
      each_str(t->column(0), [&](int64_t r, std::string_view s) { ta[r] = ix.find(s); });
      each_str(t->column(1), [&](int64_t r, std::string_view s) { tb[r] = ix.find(s); });
    }
  }   // the index is freed here

  // --- Graph and funders ----------------------------------------------------
  FULL = (mode == "train_full" || mode == "score_all");
  load(CPP + "funder.bin", funder);
  load(CPP + "flags.bin", flags);

  if (FULL) {
    load(CPP + "nbr_all_off.bin", off);
    load(CPP + "nbr_all.bin", nbr);

    // Degree without deposit addresses.
    ndeg.assign(funder.size(), 0);

#pragma omp parallel for schedule(dynamic, 65536)
    for (uint32_t i = 0; i < funder.size(); ++i) {
      uint32_t k = 0;
      for (uint64_t j = off[i]; j < off[i + 1]; ++j) k += !(flags[nbr[j]] & FLAG_DEPOSIT);
      ndeg[i] = k;
    }
  } else {
    load(CPP + "nbr_off.bin", off);
    load(CPP + "nbr.bin", nbr);
  }

  const uint32_t N = funder.size();
  fan.assign(N, 0);
  for (uint32_t i = 0; i < N; ++i)
    if (funder[i] != NONE) fan[funder[i]]++;
  log("graph and funders");

  // --- train / train_full ---------------------------------------------------
  if (train) {
    size_t n = ta.size();
    std::vector<float> X(n * NF, NAN);
    long miss = 0;

#pragma omp parallel for schedule(dynamic, 1024) reduction(+:miss)
    for (size_t i = 0; i < n; ++i) {
      if (ta[i] == NONE || tb[i] == NONE) {
        miss++;
        continue;
      }

      feats(ta[i], tb[i], &X[i * NF]);
    }

    std::ofstream o(argv[3], std::ios::binary);
    uint64_t hdr[2] = {n, NF};
    o.write((const char*)hdr, 16);
    o.write((const char*)X.data(), X.size() * 4);

    std::ofstream nm(std::string(argv[3]) + ".names");
    for (auto f : FNAMES) nm << f << "\n";

    log("train features for " + std::to_string(n) + " pairs, unmatched " + std::to_string(miss));
    return 0;
  }

#ifdef WITH_MODEL
  const uint32_t cap = std::atoi(argv[2]);
  const int T        = omp_get_max_threads();

  // --- score_all: classifier only, all addresses ---------------------------
  if (mode == "score_all") {
    // Hash partition of the smaller id.
    auto part_of = [](uint32_t x) { return int((x * 2654435761u) >> 30); };

    // Addresses whose first funder funded at most MAX_FAN addresses, by funder.
    std::vector<uint32_t> order;
    for (uint32_t i = 0; i < N; ++i)
      if (funder[i] != NONE && fan[funder[i]] <= MAX_FAN) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](uint32_t x, uint32_t y) { return funder[x] < funder[y]; });

    std::ofstream o(argv[3], std::ios::binary);
    std::array<long, 6> H{};
    size_t tot_all = 0, dist_all = 0, nk = 0;

    for (int k = 0; k < SCORE_ALL_PARTITIONS; ++k) {
      std::vector<std::vector<uint64_t>> part(T);
      auto add = [&](std::vector<uint64_t>& v, uint32_t a, uint32_t b) {
        if (a > b) std::swap(a, b);
        if (a != b && part_of(a) == k) v.push_back(uint64_t(a) << 32 | b);
      };

      // Neighbour candidates: pairs of neighbours of a counterparty with 2..cap neighbours.
#pragma omp parallel
      {
        auto& v = part[omp_get_thread_num()];

#pragma omp for schedule(dynamic, 65536)
        for (uint32_t c = 0; c < N; ++c) {
          uint64_t d = off[c + 1] - off[c];
          if (d < 2 || d > cap) continue;
          for (uint64_t i = off[c]; i < off[c + 1]; ++i)
            for (uint64_t j = i + 1; j < off[c + 1]; ++j) add(v, nbr[i], nbr[j]);
        }
      }

      // Sibling and funding candidates.
      auto& v0 = part[0];

      for (size_t i = 0; i < order.size();) {
        size_t j = i;
        while (j < order.size() && funder[order[j]] == funder[order[i]]) ++j;

        for (size_t p = i; p < j; ++p) {
          for (size_t q = p + 1; q < j; ++q) add(v0, order[p], order[q]);
          if (funder[order[p]] != order[p]) add(v0, order[p], funder[order[p]]);
        }

        i = j;
      }

      size_t tot;
      std::vector<uint64_t> P = merge_unique(part, T, tot);

      // Score.
      std::vector<std::vector<std::array<uint32_t, 3>>> keep(T);
      std::vector<std::array<long, 6>> hist(T, std::array<long, 6>{});
#pragma omp parallel
      {
        int t = omp_get_thread_num();
        std::vector<float> x(NF);

#pragma omp for schedule(dynamic, 16384)
        for (size_t i = 0; i < P.size(); ++i) {
          uint32_t a = P[i] >> 32, b = uint32_t(P[i]);
          feats(a, b, x.data());
          double p = score_pair(x);

          int q = 0;
          while (q < 5 && p >= P_BIN_EDGES[q]) ++q;
          hist[t][q]++;

          if (p >= KEEP_P) {
            float pf = float(p);
            uint32_t pu;
            std::memcpy(&pu, &pf, 4);
            keep[t].push_back({a, b, pu});
          }
        }
      }

      for (auto& v : keep) { o.write((const char*)v.data(), v.size() * 12); nk += v.size(); }
      for (auto& h : hist) for (int q = 0; q < 6; ++q) H[q] += h[q];
      tot_all += tot;
      dist_all += P.size();
      log("partition " + std::to_string(k) + ": " + std::to_string(tot) + " candidates with repeats, " +
          std::to_string(P.size()) + " distinct");
    }

    log("score_all: candidates " + std::to_string(tot_all) + " with repeats, " + std::to_string(dist_all) +
        " distinct; p bins [0,.5) [.5,.8) [.8,.9) [.9,.95) [.95,.99) [.99,1]: " + bins_text(H.data()) +
        "; kept " + std::to_string(nk));
    return 0;
  }

  // --- score: candidates among addresses in no rule cluster ----------------
  // "Free" = neither a deposit address nor a collector.
  auto isfree = [&](uint32_t x) { return flags[x] == 0; };
  std::vector<std::vector<uint64_t>> part(T);

  // Neighbour candidates: free neighbours of a counterparty with 2..cap of them.
#pragma omp parallel
  {
    auto& v = part[omp_get_thread_num()];
    std::vector<uint32_t> fr;

#pragma omp for schedule(dynamic, 65536)
    for (uint32_t c = 0; c < N; ++c) {
      if (flags[c] & FLAG_DEPOSIT) continue;
      fr.clear();
      for (uint64_t j = off[c]; j < off[c + 1] && fr.size() <= cap; ++j)
        if (isfree(nbr[j])) fr.push_back(nbr[j]);
      if (fr.size() < 2 || fr.size() > cap) continue;
      for (size_t i = 0; i < fr.size(); ++i)
        for (size_t j = i + 1; j < fr.size(); ++j) add_pair(v, fr[i], fr[j]);
    }
  }

  // Sibling and funding candidates.
  std::vector<uint32_t> order;
  for (uint32_t i = 0; i < N; ++i)
    if (isfree(i) && funder[i] != NONE && fan[funder[i]] <= MAX_FAN) order.push_back(i);
  std::sort(order.begin(), order.end(), [&](uint32_t x, uint32_t y) { return funder[x] < funder[y]; });

  auto& v0 = part[0];

  for (size_t i = 0; i < order.size();) {
    size_t j = i;
    while (j < order.size() && funder[order[j]] == funder[order[i]]) ++j;

    for (size_t p = i; p < j; ++p) {
      for (size_t q = p + 1; q < j; ++q) add_pair(v0, order[p], order[q]);
      uint32_t f = funder[order[p]];
      if (f != order[p] && isfree(f)) add_pair(v0, order[p], f);
    }

    i = j;
  }

  size_t tot;
  std::vector<uint64_t> P = merge_unique(part, T, tot);
  log("candidates " + std::to_string(tot) + " with repeats, " + std::to_string(P.size()) + " distinct");

  // Score.
  std::vector<std::vector<std::array<uint32_t, 3>>> keep(T);
  std::vector<std::array<long, 7>> hist(T, std::array<long, 7>{});
#pragma omp parallel
  {
    int t = omp_get_thread_num();
    std::vector<float> x(NF);

#pragma omp for schedule(dynamic, 16384)
    for (size_t i = 0; i < P.size(); ++i) {
      uint32_t a = P[i] >> 32, b = uint32_t(P[i]);
      feats(a, b, x.data());
      double p = score_pair(x);

      int k = 0;
      while (k < 5 && p >= P_BIN_EDGES[k]) ++k;
      hist[t][k]++;

      if (p >= KEEP_P) {
        float pf = float(p);
        uint32_t pu;
        std::memcpy(&pu, &pf, 4);
        keep[t].push_back({a, b, pu});
      }
    }
  }

  std::ofstream o(argv[3], std::ios::binary);
  size_t nk = 0;
  for (auto& v : keep) { o.write((const char*)v.data(), v.size() * 12); nk += v.size(); }

  std::array<long, 7> h{};
  for (auto& x : hist) for (int k = 0; k < 7; ++k) h[k] += x[k];
  log("scored " + std::to_string(P.size()) + "; p bins [0,.5) [.5,.8) [.8,.9) [.9,.95) [.95,.99) [.99,1]: " +
      bins_text(h.data()) + "; kept " + std::to_string(nk));
#else
  std::cerr << "score mode needs -DWITH_MODEL\n";
  return 1;
#endif
}

#endif  // FEATURES_NO_MAIN
