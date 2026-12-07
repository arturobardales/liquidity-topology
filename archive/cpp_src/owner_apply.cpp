// Transaction-level owner-to-owner dataset for any address-to-owner map.
// One pass over the daily transfers.
//
// Inputs (under <data>/daily/):
//   transfers/day=D/part.parquet  tid, ts, src, dst, amt, usdc
//   cpp/keys.bin                  address id order
//   cpp/<map.bin>                 u32 owner id per address id (own.bin, user_c99all.bin, ...)
// Outputs (<out_dir> is used as given, relative to the working directory):
//   <out_dir>/day=D/part.parquet  tid, ts, src, dst, src_owner, dst_owner, amt, usdc, internal
//   <out_dir>/_stats.csv          per day: rows, internal rows, value, internal value (dollars)
// Usage:   owner_apply <map.bin> <out_dir> [n_threads]
// Run by:  03_owners_classifier/05_classifier_score_cluster_cpp.sh
//
// Owners are the owner's representative address in 0x hex (66 chars). internal means both
// endpoints map to the same owner. An endpoint not in keys.bin gets a null owner and its transfer
// is not internal. A day whose output exists is skipped.
// Data root: $TOPO_DATA_DIR, else ./data.

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <arrow/util/thread_pool.h>
#include <arrow/compute/api.h>
#include <parquet/arrow/reader.h>
#include <parquet/arrow/writer.h>
#include <omp.h>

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

static const int DEFAULT_THREADS    = 12;       // OpenMP threads unless given
static const double UNITS_PER_USD   = 1e6;      // 6-decimal tokens
static const int64_t ROW_GROUP_SIZE = 1 << 20;  // parquet row group
static const int PROGRESS_EVERY     = 200;      // days between progress lines


// ============================================================================
// Address lookup and hex output
// ============================================================================

using Key               = std::array<uint8_t, 20>;
constexpr uint32_t NONE = UINT32_MAX;

static inline int hexv(char c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; }

// Open-addressing hash table over keys.bin. A slot holds id + 1 and 0 means empty.
struct Index {
  std::vector<Key> keys;
  std::vector<uint32_t> slot;
  uint64_t mask;

  explicit Index(const std::string& f) {
    keys.resize(fs::file_size(f) / sizeof(Key));
    {
      std::ifstream i(f, std::ios::binary);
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

  // "0x" + 64 hex -> id, or NONE.
  uint32_t find(std::string_view s) const {
    if (s.size() != 66) return NONE;
    Key k;
    for (int i = 0; i < 20; ++i)
      k[i] = uint8_t(hexv(s[26 + 2 * i]) << 4 | hexv(s[27 + 2 * i]));

    uint64_t h = hash(k) & mask;
    while (uint32_t x = slot[h]) {
      if (keys[x - 1] == k) return x - 1;
      h = (h + 1) & mask;
    }

    return NONE;
  }

  // id -> "0x" + 24 zeros + 40 hex, written to out[0..65].
  void hex(uint32_t id, char* out) const {
    static const char* d = "0123456789abcdef";
    out[0] = '0';
    out[1] = 'x';
    std::memset(out + 2, '0', 24);

    for (int i = 0; i < 20; ++i) {
      out[26 + 2 * i] = d[keys[id][i] >> 4];
      out[27 + 2 * i] = d[keys[id][i] & 15];
    }
  }
};

// Visit every string of a string or large_string column.
template <class F>
static void each_str(const std::shared_ptr<arrow::ChunkedArray>& col, F f) {
  int64_t row = 0;

  for (auto& ch : col->chunks()) {
    if (ch->type_id() == arrow::Type::STRING) {
      auto* a = static_cast<const arrow::StringArray*>(ch.get());
      for (int64_t i = 0; i < a->length(); ++i) f(row++, a->GetView(i));
    } else {
      auto* a = static_cast<const arrow::LargeStringArray*>(ch.get());
      for (int64_t i = 0; i < a->length(); ++i) f(row++, a->GetView(i));
    }
  }
}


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
  Index index(CPP + "keys.bin");

  std::vector<uint32_t> own(fs::file_size(map_file) / 4);
  {
    std::ifstream i(map_file, std::ios::binary);
    i.read((char*)own.data(), own.size() * 4);
  }

  if (own.size() != index.keys.size()) {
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

  auto schema = arrow::schema({
      arrow::field("tid", arrow::int64()),
      arrow::field("ts", arrow::timestamp(arrow::TimeUnit::MICRO)),
      arrow::field("src", arrow::utf8()),
      arrow::field("dst", arrow::utf8()),
      arrow::field("src_owner", arrow::utf8()),
      arrow::field("dst_owner", arrow::utf8()),
      arrow::field("amt", arrow::int64()),
      arrow::field("usdc", arrow::boolean()),
      arrow::field("internal", arrow::boolean())});

#pragma omp parallel for schedule(dynamic)
  for (size_t d = 0; d < days.size(); ++d) {
    const std::string dir = out + "/day=" + days[d];
    const std::string f   = dir + "/part.parquet";
    if (fs::exists(f)) {
      ++done;
      continue;
    }

    // Read the day's transfers.
    auto in = arrow::io::ReadableFile::Open(DAILY + "transfers/day=" + days[d] + "/part.parquet").ValueOrDie();
    auto rd = parquet::arrow::OpenFile(in, arrow::default_memory_pool()).ValueOrDie();
    std::shared_ptr<arrow::Schema> sch;
    PARQUET_THROW_NOT_OK(rd->GetSchema(&sch));
    std::vector<int> idx;
    for (auto c : {"tid", "ts", "src", "dst", "amt", "usdc"}) idx.push_back(sch->GetFieldIndex(c));
    std::shared_ptr<arrow::Table> t;
    PARQUET_THROW_NOT_OK(rd->ReadTable(idx, &t));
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

    // Owner columns, internal flag, and daily totals.
    arrow::StringBuilder src_owner_builder, dst_owner_builder;
    arrow::BooleanBuilder internal_builder;
    PARQUET_THROW_NOT_OK(src_owner_builder.ReserveData(n * 66));
    PARQUET_THROW_NOT_OK(dst_owner_builder.ReserveData(n * 66));

    char buf[66];
    long n_internal    = 0;
    double value_total = 0, value_internal = 0;
    auto amt = std::static_pointer_cast<arrow::Int64Array>(t->GetColumnByName("amt")->chunk(0));

    for (int64_t r = 0; r < n; ++r) {
      if (src_owner[r] == NONE) PARQUET_THROW_NOT_OK(src_owner_builder.AppendNull());
      else {
        index.hex(src_owner[r], buf);
        PARQUET_THROW_NOT_OK(src_owner_builder.Append(buf, 66));
      }

      if (dst_owner[r] == NONE) PARQUET_THROW_NOT_OK(dst_owner_builder.AppendNull());
      else {
        index.hex(dst_owner[r], buf);
        PARQUET_THROW_NOT_OK(dst_owner_builder.Append(buf, 66));
      }

      bool internal = src_owner[r] != NONE && src_owner[r] == dst_owner[r];
      PARQUET_THROW_NOT_OK(internal_builder.Append(internal));

      double a = amt->Value(r) / UNITS_PER_USD;
      value_total += a;

      if (internal) {
        ++n_internal;
        value_internal += a;
      }
    }

    std::shared_ptr<arrow::Array> as, ad, ai;
    PARQUET_THROW_NOT_OK(src_owner_builder.Finish(&as));
    PARQUET_THROW_NOT_OK(dst_owner_builder.Finish(&ad));
    PARQUET_THROW_NOT_OK(internal_builder.Finish(&ai));

    // Address columns as utf8 (the input may be large_string).
    auto src = t->GetColumnByName("src"), dst = t->GetColumnByName("dst");
    if (src->type()->id() == arrow::Type::LARGE_STRING)
      src = arrow::compute::Cast(src, arrow::utf8()).ValueOrDie().chunked_array();
    if (dst->type()->id() == arrow::Type::LARGE_STRING)
      dst = arrow::compute::Cast(dst, arrow::utf8()).ValueOrDie().chunked_array();

    auto ot = arrow::Table::Make(schema, {
        t->GetColumnByName("tid"), t->GetColumnByName("ts"), src, dst,
        std::make_shared<arrow::ChunkedArray>(as), std::make_shared<arrow::ChunkedArray>(ad),
        t->GetColumnByName("amt"), t->GetColumnByName("usdc"),
        std::make_shared<arrow::ChunkedArray>(ai)});

    // Write atomically.
    fs::create_directories(dir);
    auto props = parquet::WriterProperties::Builder().compression(parquet::Compression::ZSTD)->build();
    {
      auto os = arrow::io::FileOutputStream::Open(f + ".tmp").ValueOrDie();
      PARQUET_THROW_NOT_OK(parquet::arrow::WriteTable(*ot, arrow::default_memory_pool(), os, ROW_GROUP_SIZE, props));
      PARQUET_THROW_NOT_OK(os->Close());
    }
    fs::rename(f + ".tmp", f);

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

  std::ofstream st(out + "/_stats.csv", std::ios::app);
  for (auto& s : stat) st << s;
  std::cerr << "done; unmatched endpoints " << miss << " [" << elapsed_s() << " s]" << std::endl;
}
