// Shared pieces of the C++ owner pipeline: data paths, address keys and their lookup,
// Parquet column readers and binary vector files.
//
// Inputs:  none, header only
// Outputs: none
// Usage:   #include "common.hpp" (needs the Arrow, Parquet and Boost headers)
// Run by:  every program in cpp_src/
//
// Data root: $TOPO_DATA_DIR, else ./data.

#pragma once

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <arrow/io/interfaces.h>
#include <parquet/arrow/reader.h>
#include <boost/unordered/unordered_flat_set.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>


// ============================================================================
// Paths
// ============================================================================

// Folder holding transfers/, addr_features/ and cpp/.
inline std::string daily_dir() {
  if (const char* d = std::getenv("TOPO_DATA_DIR")) return std::string(d) + "/daily/";
  return "data/daily/";
}
inline const std::string DAILY = daily_dir();
inline const std::string CPP   = DAILY + "cpp/";


// ============================================================================
// Types
// ============================================================================

// Last 20 bytes of an address. An address's id is its index in the sorted keys.bin.
using Key = std::array<uint8_t, 20>;

// Id of an unmatched endpoint or a missing address.
constexpr uint32_t NONE = UINT32_MAX;

// One transfer in edges/D.bin: ts in unix seconds, amt in micro-dollars.
struct Edge { uint32_t src, dst, ts, pad; int64_t amt; };
static_assert(sizeof(Edge) == 24);


// ============================================================================
// Address parsing
// ============================================================================

inline int hexv(char c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; }

// "0x" + 64 hex -> last 20 bytes. False (k untouched) if the length is not 66.
inline bool parse_key(std::string_view s, Key& k) {
  if (s.size() != 66) return false;
  for (int i = 0; i < 20; ++i)
    k[i] = uint8_t(hexv(s[26 + 2 * i]) << 4 | hexv(s[27 + 2 * i]));
  return true;
}

// Are the 12 bytes in front of the key zero? Needs a 66-character address.
inline bool zero_prefix(std::string_view s) {
  bool zero = true;
  for (int i = 2; i < 26; ++i) zero &= (s[i] == '0');
  return zero;
}


// ============================================================================
// Key -> id lookup
// ============================================================================

// Hash set of ids (4 bytes per slot) over a sorted key vector. Hash and equality look the key
// up through the id, and both also accept a Key, so find(Key) needs no id (heterogeneous lookup).
// The keys must outlive the index. A duplicate key keeps its first id. For the 294m keys the
// table takes about 2.4 GB and one minute to build, on one thread.
class Index {
  struct Hash {
    using is_transparent = void;
    const std::vector<Key>* keys;

    // Last 8 key bytes. Boost mixes the value further.
    size_t operator()(const Key& k) const {
      uint64_t h;
      std::memcpy(&h, k.data() + 12, 8);
      return h;
    }
    size_t operator()(uint32_t id) const { return (*this)((*keys)[id]); }
  };

  struct Equal {
    using is_transparent = void;
    const std::vector<Key>* keys;

    bool operator()(uint32_t a, uint32_t b) const { return (*keys)[a] == (*keys)[b]; }
    bool operator()(const Key& k, uint32_t id) const { return k == (*keys)[id]; }
    bool operator()(uint32_t id, const Key& k) const { return k == (*keys)[id]; }
  };

  const std::vector<Key>& keys_;
  boost::unordered_flat_set<uint32_t, Hash, Equal> set_;

 public:
  explicit Index(const std::vector<Key>& keys)
      : keys_(keys), set_(0, Hash{&keys}, Equal{&keys}) {
    set_.reserve(keys.size());
    for (uint32_t i = 0; i < keys.size(); ++i) set_.insert(i);
  }

  Index(const Index&)            = delete;
  Index& operator=(const Index&) = delete;

  size_t size() const { return keys_.size(); }

  // Id of k, or NONE.
  uint32_t find(const Key& k) const {
    auto it = set_.find(k);
    return it == set_.end() ? NONE : *it;
  }

  // Id of "0x" + 64 hex, or NONE (also for a string of the wrong length).
  uint32_t find(std::string_view s) const {
    Key k;
    return parse_key(s, k) ? find(k) : NONE;
  }

  // Free the table.
  void release() { decltype(set_)(0, set_.hash_function(), set_.key_eq()).swap(set_); }
};


// ============================================================================
// Parquet helpers
// ============================================================================

// Read the named columns of a Parquet file, in the given order.
inline std::shared_ptr<arrow::Table> read_cols(const std::string& path, const std::vector<std::string>& cols) {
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
void each_str(const std::shared_ptr<arrow::ChunkedArray>& col, F f) {
  int64_t row = 0;

  for (auto& ch : col->chunks()) {
    if (ch->type_id() == arrow::Type::STRING) {
      auto* a = static_cast<const arrow::StringArray*>(ch.get());
      for (int64_t i = 0; i < a->length(); ++i)
        f(row++, a->IsNull(i) ? std::string_view() : a->GetView(i));
    } else {
      auto* a = static_cast<const arrow::LargeStringArray*>(ch.get());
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
void each_num(const std::shared_ptr<arrow::ChunkedArray>& col, F f) {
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


// ============================================================================
// Binary vector files
// ============================================================================

// Whole file as a vector of T (raw bytes, native layout).
template <class T>
void load(const std::string& p, std::vector<T>& v) {
  v.resize(std::filesystem::file_size(p) / sizeof(T));
  std::ifstream i(p, std::ios::binary);
  i.read((char*)v.data(), v.size() * sizeof(T));
}

template <class T>
void save(const std::string& p, const std::vector<T>& v) {
  std::ofstream o(p, std::ios::binary);
  o.write((const char*)v.data(), v.size() * sizeof(T));
}
