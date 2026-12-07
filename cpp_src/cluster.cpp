// Step 4 of the C++ owner pipeline: owner clusters from the classifier links alone.
//
// Inputs (under <data>/daily/cpp/):
//   <scores file>  {u32 a, u32 b, f32 p} for p >= 0.5 (features_score score_all)
//   own.bin        only its size, the number of addresses N
// Outputs (under <data>/daily/cpp/):
//   user_<tag>.bin     u32 per id, the network node (classifier cluster representative, else
//                      itself)
//   cluster_<tag>.txt  statistics
// Usage:   cluster <threshold> <tag> <scores file>
// Run by:  03_owners_classifier/05_classifier_score_cluster_cpp.sh
//
// Links with p >= threshold are merged with Boost disjoint_sets, with no cap on cluster size.
// The deposit-address rule is ignored.
// The paper's classifier network is cluster 0.99 c99all scores_all_cap20.bin.
// Data root: $TOPO_DATA_DIR, else ./data.

#include "common.hpp"

#include <boost/pending/disjoint_sets.hpp>

#include <algorithm>
#include <iostream>
#include <map>

namespace fs = std::filesystem;


// ============================================================================
// Types
// ============================================================================

struct Link { uint32_t a, b; float p; };


// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: cluster <threshold> <tag> <scores file>\n";
    return 1;
  }

  const float th        = std::atof(argv[1]);
  const std::string tag = argv[2];
  const std::string sf  = argv[3];

  // Number of addresses, from the size of the rule owner file (one u32 per address id).
  const uint32_t N = fs::file_size(CPP + "own.bin") / sizeof(uint32_t);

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
  size_t merged = 0, clusters = 0;
  std::map<int, size_t> hist;   // log2 size bucket -> clusters

  for (uint32_t i = 0; i < N; ++i) {
    uint32_t r = root[i], s = size[r];

    // Classifier cluster, else alone.
    if (s > 1) {
      user[i] = r;
      ++merged;
    } else {
      user[i] = i;
    }

    if (i == r && s > 1) {
      ++clusters;
      hist[31 - __builtin_clz(s)]++;
    }
  }

  save(CPP + "user_" + tag + ".bin", user);

  // --- Statistics ----------------------------------------------------------
  std::ofstream st(CPP + "cluster_" + tag + ".txt");
  auto out = [&](const std::string& s) { std::cerr << s << "\n"; st << s << "\n"; };

  out("threshold " + std::to_string(th));
  out("links above threshold " + std::to_string(used) + " of " + std::to_string(L.size()));
  out("classifier clusters " + std::to_string(clusters) + " holding " + std::to_string(merged) + " addresses");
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
  out("network nodes " + std::to_string(nodes) + " (addresses " + std::to_string(N) + ")");
}
