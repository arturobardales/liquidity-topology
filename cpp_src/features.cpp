// Step 3 of the C++ owner pipeline: pair features and network-wide scoring.
//
// Inputs (under <data>/daily/cpp/): flags.bin, funder.bin, nbr_off.bin and nbr.bin (graph.cpp)
//   or nbr_all_off.bin and nbr_all.bin (graph_all.cpp). Also addr_features/ and, per mode,
//   a pairs file. features_score (-DWITH_MODEL) compiles in model/catboost_model.cpp.
// Outputs: per mode below. score_all writes pairs with p >= 0.5 as {u32 a, u32 b, f32 p}.
// Usage:   features <mode> <args>
// Run by:  03_owners_classifier/03_classifier_features_cpp.sh (features train),
//          03_owners_classifier/05_classifier_score_cluster_cpp.sh (features_score score_all)
//
// Modes
//   train <pairs.parquet> <out.bin>        features of labelled pairs (columns a, b as 0x hex),
//                                          graph.cpp lists
//   score_all <cap> <out.bin>              the paper's classifier: all addresses, rule clusters
//                                          ignored, hash partitions bound memory
//                                          (WITH_MODEL, cap 20)
//
// The same feature code serves training and application. The 28 pair features and the candidate
// kinds of score_all are described in docs/methods.md.
// Node covariates are cached in <data>/daily/cpp/nodes.bin, delete it if addr_features change.
// Data root: $TOPO_DATA_DIR, else ./data.

#include "common.hpp"

#include <arrow/util/thread_pool.h>
#include <omp.h>
#include <boost/iterator/function_output_iterator.hpp>
#include <boost/sort/sort.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>

#ifdef WITH_MODEL
#include "../model/catboost_model.cpp"
#endif

namespace fs = std::filesystem;


// ============================================================================
// Parameters
// ============================================================================

static const int THREADS           = 16;  // OpenMP threads
static const int ARROW_IO_THREADS  = 4;   // Arrow I/O pool
static const int NODE_READ_THREADS = 2;   // parallel reads of addr_features

// funder fan-out cap for sibling / funding pairs
static const uint32_t MAX_FAN         = 20;
// score_all keeps pairs with p >= this
static const double KEEP_P            = 0.5;
// printed histogram
static const double P_BIN_EDGES[]     = {0.5, 0.8, 0.9, 0.95, 0.99};
// score_all: hash partitions of the smaller id
static const int SCORE_ALL_PARTITIONS = 4;
// overlap(): binary search when one list is this much longer.
static const uint64_t GALLOP_RATIO = 32;

static const double PROFILE_SCALE = 65535;  // hour / weekday shares stored as uint16

// flags.bin bit of a deposit address (graph.cpp).
static const uint8_t FLAG_DEPOSIT = 1;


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
  nodes.assign(ix.size(), Node{NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, {}, {}, false});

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
    // Galloping: binary-search each element of the short list. A merge would walk the whole
    // long list, which costs far more than |short| x log|long| when one list is much longer.
    for (uint64_t i = a0; i < a1; ++i)
      if (keepv(nbr[i])) n += std::binary_search(nbr.begin() + b0, nbr.begin() + b1, nbr[i]);
  } else {
    // Merge of two sorted lists, counting the kept common values.
    std::set_intersection(nbr.begin() + a0, nbr.begin() + a1, nbr.begin() + b0, nbr.begin() + b1,
                          boost::make_function_output_iterator([&](uint32_t v) { n += keepv(v); }));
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

// The 28 features in column order (docs/methods.md):
//   d_first, d_last, life_overlap,
//   d_ldays, d_months, d_rate, min_ldays,
//   s_lsent, d_lsent, s_lrecv, d_lrecv, d_lnout, d_lnin,
//   hour_cos, hour_js, peak_gap, wday_cos,
//   same_funder, funded_other, fan_min, fan_max, d_fund_h,
//   fwd_max, fwd_min,
//   nb_overlap, nb_jaccard, nb_degmin, direct_link
constexpr int NF = 28;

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


// ============================================================================
// Candidate and scoring helpers
// ============================================================================

#ifdef WITH_MODEL
// Model probability for one pair.
static inline double score_pair(const std::vector<float>& x) {
  return 1 / (1 + std::exp(-ApplyCatboostModel(x)));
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
    std::cerr << "usage: features train <pairs.parquet> <out.bin> | score_all <cap> <out.bin>\n";
    return 1;
  }

  std::string mode = argv[1];
  if (mode != "train" && mode != "score_all") {
    std::cerr << "unknown mode " << mode << "\n";
    return 1;
  }

  omp_set_num_threads(THREADS);
  arrow::SetCpuThreadPoolCapacity(1).ok();
  arrow::io::SetIOThreadPoolCapacity(ARROW_IO_THREADS).ok();

  auto t0 = std::chrono::steady_clock::now();
  auto el = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  auto log = [&](const std::string& s) { std::cerr << s << " [" << int(el()) << " s]" << std::endl; };

  // --- Node covariates (cached) and labelled pairs --------------------------
  std::vector<uint32_t> ta, tb;
  const std::string NB = CPP + "nodes.bin";
  const bool train     = (mode == "train");

  if (fs::exists(NB)) {
    load(NB, nodes);
    log("node covariates from cache");
  }

  if (train || nodes.empty()) {
    std::vector<Key> keys;
    load(CPP + "keys.bin", keys);
    Index ix(keys);
    log("index");

    if (nodes.empty()) {
      load_nodes(ix);
      log("node covariates");
      save(NB + ".tmp", nodes);
      fs::rename(NB + ".tmp", NB);
    }

    if (train) {
      auto t = read_cols(argv[2], {"a", "b"});
      ta.resize(t->num_rows());
      tb.resize(t->num_rows());
      each_str(t->column(0), [&](int64_t r, std::string_view s) { ta[r] = ix.find(s); });
      each_str(t->column(1), [&](int64_t r, std::string_view s) { tb[r] = ix.find(s); });
    }
  }   // the keys and index are freed here

  // --- Graph and funders ----------------------------------------------------
  FULL = (mode == "score_all");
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

  // --- train ----------------------------------------------------------------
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
#else
  std::cerr << "score_all needs -DWITH_MODEL\n";
  return 1;
#endif
}
