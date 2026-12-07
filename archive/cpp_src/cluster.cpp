// Step 4 of the C++ owner pipeline: user clusters from the classifier links.
//
// Inputs (under <data>/daily/cpp/):
//   <scores file>  {u32 a, u32 b, f32 p} for p >= 0.5, default scores_cap20.bin
//   own.bin        rule owner per id
// Outputs (under <data>/daily/cpp/):
//   user_<tag>.bin     u32 per id, the network node after both merges (rule owner, else
//                      classifier cluster representative, else itself)
//   cluster_<tag>.txt  statistics
// Usage:   cluster <threshold> <max_size> <tag> [scores file] [norule]
//
// Links with p >= threshold are merged with Boost disjoint_sets. Components larger than max_size
// are treated as chaining artefacts and left unmerged (reported).
// The option norule ignores the deposit-address rule. The paper's classifier network is
// cluster 0.99 <max_size> c99all scores_all_cap20.bin norule.
// Data root: $TOPO_DATA_DIR, else ./data.

#include <boost/pending/disjoint_sets.hpp>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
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

static const std::string DEFAULT_SCORES = "scores_cap20.bin";


// ============================================================================
// Helpers
// ============================================================================

template <class T>
static void load(const std::string& p, std::vector<T>& v) {
  v.resize(fs::file_size(p) / sizeof(T));
  std::ifstream i(p, std::ios::binary);
  i.read((char*)v.data(), v.size() * sizeof(T));
}

struct Link { uint32_t a, b; float p; };


// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: cluster <threshold> <max_size> <tag> [scores file] [norule]\n";
    return 1;
  }

  const float th        = std::atof(argv[1]);
  const uint32_t maxs   = std::atoi(argv[2]);
  const std::string tag = argv[3];
  const std::string sf  = argc > 4 ? argv[4] : DEFAULT_SCORES;
  const bool norule     = argc > 5 && std::string(argv[5]) == "norule";

  // Rule owners (or every address its own owner, without the rule).
  std::vector<uint32_t> own;
  load(CPP + "own.bin", own);
  const uint32_t N = own.size();
  if (norule)
    for (uint32_t i = 0; i < N; ++i) own[i] = i;

  // --- Union-find over links above the threshold ---------------------------
  std::vector<Link> L;
  load(CPP + sf, L);

  std::vector<uint32_t> rank(N, 0), parent(N);
  for (uint32_t i = 0; i < N; ++i) parent[i] = i;
  boost::disjoint_sets<uint32_t*, uint32_t*> ds(rank.data(), parent.data());

  size_t used = 0;

  for (auto& l : L)
    if (l.p >= th) {
      ds.union_set(l.a, l.b);
      ++used;
    }

  std::vector<uint32_t> root(N), size(N, 0);

  for (uint32_t i = 0; i < N; ++i) {
    root[i] = ds.find_set(i);
    size[root[i]]++;
  }

  // --- Network node per address --------------------------------------------
  std::vector<uint32_t> user(N);
  size_t merged = 0, big = 0, bigaddr = 0, clusters = 0;
  std::map<int, size_t> hist;   // log2 size bucket -> clusters

  for (uint32_t i = 0; i < N; ++i) {
    uint32_t r = root[i], s = size[r];

    // Rule cluster (deposit address).
    if (own[i] != i) {
      user[i] = own[i];
      continue;
    }

    // Classifier cluster, else alone, or the component is too big.
    if (s > 1 && s <= maxs) {
      user[i] = r;
      ++merged;
    } else {
      user[i] = i;
    }

    if (i == r && s > 1) {
      if (s <= maxs) {
        ++clusters;
        hist[31 - __builtin_clz(s)]++;
      } else {
        ++big;
        bigaddr += s;
      }
    }
  }

  {
    std::ofstream o(CPP + "user_" + tag + ".bin", std::ios::binary);
    o.write((const char*)user.data(), N * 4);
  }

  // --- Statistics ----------------------------------------------------------
  std::ofstream st(CPP + "cluster_" + tag + ".txt");
  auto out = [&](const std::string& s) { std::cerr << s << "\n"; st << s << "\n"; };

  out("threshold " + std::to_string(th) + ", max cluster size " + std::to_string(maxs));
  out("links above threshold " + std::to_string(used) + " of " + std::to_string(L.size()));
  out("classifier clusters " + std::to_string(clusters) + " holding " + std::to_string(merged) + " addresses");
  out("components above max size (left unmerged): " + std::to_string(big) + " holding " +
      std::to_string(bigaddr) + " addresses");
  for (auto& [k, c] : hist)
    out("  size " + std::to_string(1u << k) + "-" + std::to_string((2u << k) - 1) + ": " +
        std::to_string(c) + " clusters");

  size_t nodes = 0;
  std::vector<uint8_t> seen(N, 0);
  for (uint32_t i = 0; i < N; ++i)
    if (!seen[user[i]]) {
      seen[user[i]] = 1;
      ++nodes;
    }
  out("network nodes after both merges " + std::to_string(nodes) + " (addresses " + std::to_string(N) + ")");
}
