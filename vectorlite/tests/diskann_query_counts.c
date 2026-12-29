/* Native CTest gate for the Debug-only DiskANN query statement-shape counters.
 *
 * This host is an ordinary SQLite application: it links the host SQLite library,
 * loads the built extension with sqlite3_load_extension, and drives the public
 * deferred-indexing lifecycle with plain SQL. It resolves the Debug-only
 * instrumentation entry points from the loaded module (dlsym / GetProcAddress)
 * and includes no Vectorlite header.
 *
 * Phase-4 C3 statement gate measured here (Debug only):
 *   - the exact conservation law prepares + retained_before == finalizes +
 *     retained_after holds on EVERY measured window (cold, warm, uncached,
 *     projected, error, fallback, partial-admission, demotion, invalidation and
 *     the streaming ladder), together with blob_opens == blob_closes;
 *   - retained_before/retained_after come from the live
 *     vectorlite_test_query_stmt_retained() gauge, and a full un-reset
 *     connection lifecycle ending at sqlite3_close() proves
 *     total_prepares == total_finalizes with query_stmt_retained() == 0;
 *   - warm query #2 (SELECT rowid, distance, quantized) prepares 0, finalizes 0,
 *     keeps retained_after == retained_before > 0, reads projection 0, samples
 *     MEMUSED 0, has query_stmt_hits > 0 / misses == 0 / evictions == 0,
 *     nav_cache_hits == 1, node_expand == 0, blob_opens == 0, setup == 8 and the
 *     unprojected D10 identity expansions + 2*scored + decision + rerank_reads;
 *   - a projected SELECT rowid, embedding, distance window charges projection ==
 *     k and last_query_visits == expansions + 2*scored + decision + rerank_reads
 *     + k on quantized, and unchanged 2*k on quantization=none (no
 *     double-charging), returns byte-identical vectors to the uncached run, and
 *     its warm repeat runs the retained ExactPoint with prepares == 0;
 *   - quantization=none keeps Format 5's exact-FP32 identity
 *     expansions + 2*scored + decision + 2*k with zero code-slab reads,
 *     QSLOT_CURRENT_VERIFY adds exactly k statement executions, and the
 *     two-table NodeScore form is the only Slot-1 shape;
 *   - all four code-access paths are exercised and counted: (a) the bulk
 *     in-operation load (code_bulk_loads > 0), (b) MemoizedBlob for a generation
 *     above the 1.5 MB bulk threshold (code_slab_blob_reads <= code_slabs, i.e.
 *     zero extra reads on every nonconsecutive slab revisit), (c) BlobStreaming
 *     under a tight cache_bytes (code_slab_blob_reads > 0), and (d) SqlStreaming
 *     when the Debug force_blob_open_fail hook is armed (code_slab_sql_reads > 0);
 *   - Slot 1 prepares exactly the two-table NodeScore form on quantization=none
 *     and exactly the three-table RerankPoint form on every quantized table;
 *   - a three-table fallback fixture whose retired set cannot be admitted still
 *     answers identically to its graph-route twin and balances finalization;
 *   - a partial-admission fixture with cache_bytes=71000 still fails with HEAD's
 *     SQLITE_TOOBIG scratch message, returns no rows and closes every statement.
 *
 * Phase-3 navigation-cache and Format-6 code-access evidence is preserved (the
 * cache is default-on, lazy-memoized and strictly non-authoritative):
 *   - cold query #1 records nav_cache_misses == 1, nav_cache_slab_misses > 0 and
 *     code_slab_blob_reads > 0 on quantized tables, nav_cache_adj_misses > 0 and
 *     a non-empty nav_cache_bytes, with setup == 9 and one retained admission;
 *   - warm query #2 records nav_cache_hits == 1, nav_cache_slab_hits > 0
 *     (quantized), nav_cache_adj_hits == expansions, zero nav_cache_*_misses,
 *     node_expand == 0, setup == 8 and bit-identical rows;
 *   - the uncached windows arm force_nav_cache_off() AND
 *     force_query_readers_off(), so they keep both Format 6's operation-local
 *     code path (SQ8 bulk load, SQ4 MemoizedBlob, none exact route) and its
 *     per-query prepare/finalize statement path;
 *   - the InMemory -> BlobStreaming -> SqlStreaming ladder is swept and every
 *     rung conserves its statements;
 *   - a supported DML on the same connection evicts both the navigation entry
 *     and the retained pool, and its write-then-read window conserves every
 *     statement;
 *   - a cross-connection commit evicts only the navigation entry, leaving this
 *     connection's retained pool untouched.
 *
 * counts_ok (SQ8), cq (SQ4) and counts_none each run a cold/warm/uncached
 * L=10 window followed by a matching cold->warm pair at L=100; counts_ok and
 * counts_none additionally run an uncached/cold/warm projected-vector window.
 *
 * Debug-only fail-reader-prepare hook mask semantics (ReaderShape::ALL bit
 * index): bit 0 NodeExpand, bit 1 RerankPoint, bit 2 NodeIdentity,
 * bit 3 ExactUnfiltered, bit 4 ExactPoint. The construction-failure windows arm
 * force_query_readers_off() as well: a reused retained slot never prepares a
 * statement and would leave the one-shot failure bit armed. The eager graph plan
 * no longer prepares the two exact shapes, so an exact projected query drains
 * their bits before the next window runs.
 *
 * Forced-error fixture: a valid core configuration with max_visits=16 over 600
 * published rows, queried with k=1 and L=8. Its first expansion executes a
 * reader and then deterministically exceeds the visit budget, so the query fails
 * SQLITE_TOOBIG during traversal with no rows returned.
 *
 * Partial-admission fixture: a valid core configuration with cache_bytes=71000
 * over 600 published rows, queried with k=3 and L=4.
 *
 * Fallback fixture: the same 600-row population published at the pinned minimum
 * budget 8,623,280, then churned with ten supported DELETEs. The retired set's
 * load cannot fit the zero reader allowance, so the whole query keeps the
 * three-table fallback reader. A twin table at the default cache_bytes carries
 * the same churn and acts as the graph-route reference.
 *
 * Streaming fixtures: 256 rows in 128 dimensions published at a cache_bytes
 * ladder that brackets the D10 code-surplus band, so BlobStreaming (and, with the
 * forced hook, SqlStreaming) is reached deterministically.
 */
#include <sqlite3.h>

#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
typedef HMODULE SymbolHandle;
#else
#include <dlfcn.h>
typedef void *SymbolHandle;
#endif

#define REQUIRE(condition) do { \
  if (!(condition)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
    exit(1); \
  } \
} while (0)

enum {
  /* Declared vector spaces and the published populations. */
  DIMENSION = 8,
  STREAM_DIMENSION = 128,
  SUCCESS_ROWS = 10000,
  STREAM_ROWS = 256,
  /* SQ4 + MemoizedBlob fixture: 1,050 x 3,000D SQ4 stores 1,575,000 code bytes,
   * above the 1,500,000 bulk threshold, in 525 two-row tagless slabs. */
  SQ4_DIMENSION = 3000,
  SQ4_ROWS = 1050,
  SQ4_CODE_SLABS = 525,
  FORCED_ERROR_ROWS = 600,
  PARTIAL_ADMISSION_ROWS = 600,
  FALLBACK_ROWS = 600,
  /* C3 query shapes. */
  SUCCESS_K = 10,
  SUCCESS_LOW_L = 10,
  SUCCESS_HIGH_L = 100,
  FORCED_ERROR_K = 1,
  FORCED_ERROR_L = 8,
  PARTIAL_ADMISSION_K = 3,
  PARTIAL_ADMISSION_L = 4,
  FALLBACK_K = 3,
  FALLBACK_L = 4,
  STREAM_K = 10,
  STREAM_L = 40,
  /* C3 statement-shape limit, sized from the measured counts_ok windows at
   * 10,000 x 8 SQ8: the coldest retained window prepares 13 statements and a
   * forced-uncached Format-6 window (every retained slot evicted first)
   * prepares at most this many. A warm retained hit prepares zero. Kept tight
   * so a new eager read or a leaked prepare cannot hide. */
  PREPARE_LIMIT = 16,
  /* Demotion must prepare far more than the retained reader set. */
  /* Chunked rerank prepares one statement per 16 candidates, so demotion still
   * prepares more than the retained baseline but no longer one statement per
   * candidate. */
  FORCED_DEMOTE_MIN_EXTRA_PREPARES = 2,
  /* Measured Phase-4 exact value: the fixed setup/header prepares the partial
   * route issues before its reader allowance closes (metadata, generation, root,
   * retired count, identity/state probes, schema stamp and the cache-key
   * pragmas) plus the one admission-closing reader try. Re-pinned from the live
   * Debug build. */
  PARTIAL_ADMISSION_MAX_ATTEMPTS = 8,
  /* MEMUSED samples per query: admission plus every reprepare-gated re-measure. */
  MEMUSED_MIN_PER_QUERY = 1,
  MEMUSED_MAX_PER_QUERY = 16,
  /* ReaderShape::ALL and the per-shape Debug-hook masks. */
  READER_SHAPE_ALL = 0x1F,
  READER_SHAPE_NODE_EXPAND = 0x01,
  READER_SHAPE_RERANK_POINT = 0x02,
  READER_SHAPE_NODE_IDENTITY = 0x04,
  READER_SHAPE_EXACT_UNFILTERED = 0x08,
  READER_SHAPE_EXACT_POINT = 0x10,
  /* Captured (rowid, distance) rows: the largest measured query is k=10. */
  RESULT_SLOTS = 32,
  /* Projected query windows run on the dim-8 fixtures, so one float32 vector is
   * 32 bytes; the buffer is oversized and every capture is bounds-checked. */
  PROJECTED_VECTOR_BYTES = 64,
  /* Small fixture for the full un-reset connection lifecycle. */
  LIFECYCLE_ROWS = 300,
  /* Bounded public lifecycle steps. */
  STEP_RECORDS = 256,
  STEP_BYTES = 65536,
  MAX_LIFECYCLE_STEPS = 100000,
  OPTIONS_BYTES = 2048,
  /* Cache-bytes ladder that brackets the D10 code-surplus band for the
   * 256 x 128 streaming fixture (16 KiB steps around the transition). */
  STREAM_LADDER = 12,
  /* T5 cross-generation WAL fixture: 128 rows in 16 dimensions is enough for
   * the real graph route while every publish stays cheap. */
  WAL_ROWS = 128,
  WAL_DIMENSION = 16,
  WAL_K = 8,
  WAL_L = 10,
  /* T5 oversized-payload tamper fixture and its tight SQLite length limit. */
  TAMPER_ROWS = 32,
  TAMPER_K = 1,
  TAMPER_L = 4,
  TAMPER_PAYLOAD_BYTES = 2 * 1024 * 1024,
  TAMPER_LENGTH_LIMIT = 8192,
  /* H3 decoupled RetiredBitmap fixture: 22,000 retired rows is past the old
   * ~20.5k reader-allowance cliff. */
  HIGH_CHURN_ROWS = 25000,
  HIGH_CHURN_RETIRED = 22000
};

static const uint64_t BUILD_BUDGET_BYTES = 536870912ULL;
static const char SUCCESS_TABLE[] = "counts_ok";
static const char NONE_TABLE[] = "counts_none";
static const char FORCED_ERROR_TABLE[] = "counts_err";
static const char PARTIAL_ADMISSION_TABLE[] = "cap";
static const char FALLBACK_TABLE[] = "cf";
static const char FALLBACK_REFERENCE_TABLE[] = "cg";
static const char HIGH_CHURN_TABLE[] = "ch";
static const char STREAM_TABLE[] = "cs";
static const char SQ4_TABLE[] = "cq";
static const char LIFECYCLE_TABLE[] = "cl";
static const char SUCCESS_OPTIONS[] =
    "degree=8, build_list_size=16, search_list_size=8, max_visits=65536, "
    "cache_bytes=67108864, quantization=auto";
static const char NONE_OPTIONS[] =
    "degree=8, build_list_size=16, search_list_size=8, max_visits=65536, "
    "cache_bytes=67108864, quantization=none";
static const char FORCED_ERROR_OPTIONS[] =
    "degree=8, build_list_size=16, search_list_size=8, max_visits=16, "
    "cache_bytes=67108864, quantization=auto";
static const char PARTIAL_ADMISSION_OPTIONS[] =
    "degree=8, build_list_size=16, search_list_size=8, max_visits=65536, "
    "cache_bytes=71000, quantization=auto";
/* T6/T0 pinned minimum: the smallest cache_bytes whose owner head accepts the
 * whole core scratch floor for this configuration, so the reader allowance is
 * exactly zero and the retired shape is declined (three-table fallback). */
static const uint64_t FALLBACK_CACHE_BYTES = 8623280ULL;
static const char FALLBACK_OPTIONS[] =
    "degree=8, build_list_size=16, search_list_size=8, max_visits=65536, "
    "cache_bytes=8623280, quantization=auto";
static const char FALLBACK_REFERENCE_OPTIONS[] =
    "degree=8, build_list_size=16, search_list_size=8, max_visits=65536, "
    "cache_bytes=67108864, quantization=auto";
static const char HIGH_CHURN_OPTIONS[] =
    "degree=8, build_list_size=16, search_list_size=8, max_visits=65536, "
    "cache_bytes=67108864, quantization=auto";
/* A minimal degree keeps the 3,000D build cheap while still exercising the
 * real graph route, the SQ4 plan and the memoized slab reader. */
static const char SQ4_OPTIONS[] =
    "degree=2, build_list_size=2, search_list_size=8, max_visits=65536, "
    "cache_bytes=67108864, quantization=sq4";
static const char LIFECYCLE_OPTIONS[] =
    "degree=4, build_list_size=8, search_list_size=8, max_visits=65536, "
    "cache_bytes=67108864, quantization=auto";
static const char STREAM_OPTIONS_BASE[] =
    "degree=16, build_list_size=32, search_list_size=8, max_visits=65536, "
    "quantization=sq8, cache_bytes=";
/* T5 cross-generation WAL fixture: table defaults stay untouched while two
 * maintenance publishes override the serving build parameters. */
static const char WAL_TABLE[] = "cw";
static const char WAL_OPTIONS[] =
    "degree=16, build_list_size=32, search_list_size=16, max_visits=65536, "
    "cache_bytes=67108864, quantization=auto";
static const char WAL_GEN1_PARAMS[] =
    "{\"degree\":8,\"build_list_size\":24,\"quantization\":\"sq4\"}";
static const char WAL_GEN2_PARAMS[] =
    "{\"degree\":32,\"build_list_size\":48,\"quantization\":\"none\"}";
static const char WAL_GEN3_PARAMS[] =
    "{\"degree\":16,\"build_list_size\":32,\"quantization\":\"sq8\"}";
/* T5 oversized build-parameter tamper fixture. */
static const char TAMPER_TABLE[] = "ct";
static const char TAMPER_OPTIONS[] =
    "degree=4, build_list_size=8, search_list_size=8, max_visits=65536, "
    "cache_bytes=67108864, quantization=auto";
/* HEAD's exact core workspace rejection for the partial-admission fixture. */
static const char PARTIAL_ADMISSION_MESSAGE[] =
    "DiskANN algorithm scratch exceeds workspace limit";

/* --- Debug-only instrumentation entry points ----------------------------- */

typedef struct TestApi {
  void (*reset_counters)(void);
  void (*read_counters)(uint64_t *out);
  uint64_t (*last_search_l)(void);
  uint64_t (*reader_executions)(void);
  uint64_t (*batch_calls)(void);
  uint64_t (*prepare_attempts)(void);
  void (*force_demote)(void);
  void (*force_carry_off)(void);
  void (*force_blob_open_fail)(void);
  void (*fail_reader_prepare)(uint64_t mask);
  /* C3 reader-shape and setup counters. */
  uint64_t (*identity_3table_executions)(void);
  uint64_t (*fallback_3table_executions)(void);
  uint64_t (*node_expand_executions)(void);
  uint64_t (*rerank_point_executions)(void);
  uint64_t (*node_identity_executions)(void);
  uint64_t (*setup_reads)(void);
  /* D3 retired-shape counters. */
  uint64_t (*retired_admissions)(void);
  uint64_t (*retired_fallbacks)(void);
  uint64_t (*retired_size)(void);
  uint64_t (*retired_cache_hits)(void);
  uint64_t (*rowid_map_hits)(void);
  uint64_t (*rowid_map_loads)(void);
  /* Traversal work counters (C3 identity terms and visit accounting). */
  uint64_t (*decision_reads)(void);
  uint64_t (*expansions)(void);
  uint64_t (*scored_candidates)(void);
  uint64_t (*projection_reads)(void);
  /* D5 carry counters. */
  uint64_t (*carry_hits)(void);
  uint64_t (*carry_misses)(void);
  uint64_t (*carry_admissions)(void);
  uint64_t (*carry_bytes)(void);
  /* Format-6 quantized code-access and rerank counters. */
  uint64_t (*code_bulk_loads)(void);
  uint64_t (*code_slab_blob_reads)(void);
  uint64_t (*code_slab_sql_reads)(void);
  uint64_t (*rerank_reads)(void);
  uint64_t (*point_slot_node_score)(void);
  uint64_t (*point_slot_rerank_point)(void);
  /* MEMUSED sampling and optional incremental-BLOB handle balance. */
  uint64_t (*memused_samples)(void);
  uint64_t (*blob_opens)(void);
  uint64_t (*blob_closes)(void);
  /* Owner visit totals. */
  uint64_t (*owner_visit_total)(void);
  uint64_t (*last_query_visits)(void);
  /* Phase-3 D7 navigation-cache counters and the one-shot bypass hook. */
  uint64_t (*nav_cache_hits)(void);
  uint64_t (*nav_cache_misses)(void);
  uint64_t (*nav_cache_evictions)(void);
  uint64_t (*nav_cache_slab_hits)(void);
  uint64_t (*nav_cache_slab_misses)(void);
  uint64_t (*nav_cache_adj_hits)(void);
  uint64_t (*nav_cache_adj_misses)(void);
  uint64_t (*nav_cache_bytes)(void);
  void (*force_nav_cache_off)(void);
  /* Phase-4 D5 retained query-statement counters and bypass hook. */
  uint64_t (*query_stmt_hits)(void);
  uint64_t (*query_stmt_misses)(void);
  uint64_t (*query_stmt_evictions)(void);
  uint64_t (*query_stmt_retained)(void);
  void (*force_query_readers_off)(void);
} TestApi;

#define TEST_API_SYMBOL_COUNT 55

/* C3 verdict checks are non-fatal: every measurement is reported before the
 * host exits nonzero, so a failing gate still records its machine-checkable
 * summary. Setup and lifecycle invariants above use REQUIRE and fail fast. */
#define CHECK(condition) do {   if (condition) {     ++checks;   } else {     fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);     ++failures;   } } while (0)

static TestApi test_api;
static float query_vector[DIMENSION];
static float stream_query_vector[STREAM_DIMENSION];
static float sq4_query_vector[SQ4_DIMENSION];
static float wal_query_vector[WAL_DIMENSION];
static int checks = 0;
static int failures = 0;

typedef struct Counters {
  uint64_t prepares;
  uint64_t finalizes;
} Counters;

/* --- SQLite host helpers -------------------------------------------------- */

static void execute(sqlite3 *db, const char *sql) {
  char *error = NULL;
  int rc = sqlite3_exec(db, sql, NULL, NULL, &error);
  if (rc != SQLITE_OK) {
    fprintf(stderr, "SQL failed (%d): %s\n%s\n", rc,
            error ? error : sqlite3_errmsg(db), sql);
    sqlite3_free(error);
    exit(1);
  }
}

static sqlite3 *open_host(const char *extension, const char *database) {
  sqlite3 *db = NULL;
  REQUIRE(sqlite3_open(database, &db) == SQLITE_OK);
  REQUIRE(sqlite3_extended_result_codes(db, 1) == SQLITE_OK);
  REQUIRE(sqlite3_enable_load_extension(db, 1) == SQLITE_OK);
  char *error = NULL;
  int rc = sqlite3_load_extension(db, extension, NULL, &error);
  if (rc != SQLITE_OK) {
    fprintf(stderr, "Cannot load extension (%d): %s\n", rc,
            error ? error : sqlite3_errmsg(db));
    sqlite3_free(error);
    exit(1);
  }
  REQUIRE(sqlite3_enable_load_extension(db, 0) == SQLITE_OK);
  return db;
}

static char *query_text(sqlite3 *db, const char *sql) {
  sqlite3_stmt *statement = NULL;
  REQUIRE(sqlite3_prepare_v2(db, sql, -1, &statement, NULL) == SQLITE_OK);
  REQUIRE(sqlite3_step(statement) == SQLITE_ROW);
  REQUIRE(sqlite3_column_type(statement, 0) == SQLITE_TEXT);
  char *text = sqlite3_mprintf("%s", sqlite3_column_text(statement, 0));
  REQUIRE(text != NULL);
  REQUIRE(sqlite3_step(statement) == SQLITE_DONE);
  REQUIRE(sqlite3_finalize(statement) == SQLITE_OK);
  return text;
}

/* --- dedicated fixture databases ----------------------------------------- */

/* The managed CTest wrapper accepts only the four base artifacts, so every
 * derived fixture database removes itself and its journal companions. */
static void remove_database_files(const char *path) {
  static const char *const suffixes[] = {"", "-wal", "-shm", "-journal"};
  char companion[1100];
  for (size_t index = 0; index < sizeof(suffixes) / sizeof(suffixes[0]);
       ++index) {
    int written = snprintf(companion, sizeof(companion), "%s%s", path,
                           suffixes[index]);
    REQUIRE(written > 0 && (size_t)written < sizeof(companion));
    (void)remove(companion);
  }
}

static void reserve_database_file(const char *path) {
  FILE *reserved;
  remove_database_files(path);
  reserved = fopen(path, "wx");
  REQUIRE(reserved != NULL);
  REQUIRE(fclose(reserved) == 0);
}

/* One public statement measured without aborting, so a corruption fixture can
 * assert the exact primary and extended failure code. */
typedef struct ErrorProbe {
  int prepare_code;
  int step_code;
  int primary_code;
  int extended_code;
  int finalize_code;
  size_t rows;
  char message[256];
} ErrorProbe;

static ErrorProbe probe_sql_error(sqlite3 *db, const char *sql,
                                  const float *vector, int dimension) {
  ErrorProbe probe;
  sqlite3_stmt *statement = NULL;
  int rc;
  memset(&probe, 0, sizeof(probe));
  probe.prepare_code = sqlite3_prepare_v2(db, sql, -1, &statement, NULL);
  if (probe.prepare_code != SQLITE_OK) {
    probe.step_code = probe.prepare_code;
    probe.primary_code = sqlite3_errcode(db);
    probe.extended_code = sqlite3_extended_errcode(db);
    snprintf(probe.message, sizeof(probe.message), "%s", sqlite3_errmsg(db));
    return probe;
  }
  if (vector != NULL) {
    REQUIRE(sqlite3_bind_blob(statement, 1, vector,
                              (int)((size_t)dimension * sizeof(float)),
                              SQLITE_STATIC) == SQLITE_OK);
  }
  while ((rc = sqlite3_step(statement)) == SQLITE_ROW) ++probe.rows;
  probe.step_code = rc;
  probe.primary_code = sqlite3_errcode(db);
  probe.extended_code = sqlite3_extended_errcode(db);
  snprintf(probe.message, sizeof(probe.message), "%s", sqlite3_errmsg(db));
  probe.finalize_code = sqlite3_finalize(statement);
  return probe;
}

/* --- Debug-only symbol resolution ---------------------------------------- */

static SymbolHandle loaded_module(const char *extension) {
#if defined(_WIN32)
  HMODULE module = GetModuleHandleA(extension);
  if (module == NULL) module = LoadLibraryA(extension);
  return module;
#else
#ifdef RTLD_NOLOAD
  void *module = dlopen(extension, RTLD_LAZY | RTLD_NOLOAD);
  if (module == NULL) module = dlopen(extension, RTLD_LAZY);
  return module;
#else
  return dlopen(extension, RTLD_LAZY);
#endif
#endif
}

static void *module_symbol(SymbolHandle module, const char *name) {
#if defined(_WIN32)
  return (void *)GetProcAddress(module, name);
#else
  return dlsym(module, name);
#endif
}

static void *require_symbol(SymbolHandle module, const char *name) {
  void *symbol = module_symbol(module, name);
  if (symbol == NULL) {
    fprintf(stderr, "FAIL missing Debug-only instrumentation symbol: %s\n",
            name);
    exit(1);
  }
  return symbol;
}

/* Every symbol below is compiled out of Release builds, so a missing export is a
 * configuration error, never a skipped check. */
static TestApi resolve_test_api(const char *extension) {
  TestApi api;
  SymbolHandle module = loaded_module(extension);
  if (module == NULL) {
    fprintf(stderr, "FAIL cannot inspect the loaded extension module: %s\n",
            extension);
    exit(1);
  }
  api.reset_counters = (void (*)(void))require_symbol(
      module, "vectorlite_test_reset_counters");
  api.read_counters = (void (*)(uint64_t *))require_symbol(
      module, "vectorlite_test_read_counters");
  api.last_search_l = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_last_search_l");
  api.reader_executions = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_reader_executions");
  api.batch_calls = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_batch_calls");
  api.prepare_attempts = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_prepare_attempts");
  api.force_demote = (void (*)(void))require_symbol(
      module, "vectorlite_test_force_demote");
  api.force_carry_off = (void (*)(void))require_symbol(
      module, "vectorlite_test_force_carry_off");
  api.force_blob_open_fail = (void (*)(void))require_symbol(
      module, "vectorlite_test_force_blob_open_fail");
  api.fail_reader_prepare = (void (*)(uint64_t))require_symbol(
      module, "vectorlite_test_fail_reader_prepare");
  api.identity_3table_executions = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_identity_3table_executions");
  api.fallback_3table_executions = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_fallback_3table_executions");
  api.node_expand_executions = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_node_expand_executions");
  api.rerank_point_executions = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_rerank_point_executions");
  api.node_identity_executions = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_node_identity_executions");
  api.setup_reads = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_setup_reads");
  api.retired_admissions = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_retired_admissions");
  api.retired_fallbacks = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_retired_fallbacks");
  api.retired_size = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_retired_size");
  api.retired_cache_hits = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_retired_cache_hits");
  api.rowid_map_hits = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_rowid_map_hits");
  api.rowid_map_loads = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_rowid_map_loads");
  api.decision_reads = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_decision_reads");
  api.expansions = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_expansions");
  api.scored_candidates = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_scored_candidates");
  api.projection_reads = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_projection_reads");
  api.carry_hits = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_carry_hits");
  api.carry_misses = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_carry_misses");
  api.carry_admissions = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_carry_admissions");
  api.carry_bytes = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_carry_bytes");
  api.code_bulk_loads = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_code_bulk_loads");
  api.code_slab_blob_reads = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_code_slab_blob_reads");
  api.code_slab_sql_reads = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_code_slab_sql_reads");
  api.rerank_reads = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_rerank_reads");
  api.point_slot_node_score = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_point_slot_node_score");
  api.point_slot_rerank_point = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_point_slot_rerank_point");
  api.memused_samples = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_memused_samples");
  api.blob_opens = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_blob_opens");
  api.blob_closes = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_blob_closes");
  api.owner_visit_total = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_owner_visit_total");
  api.last_query_visits = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_last_query_visits");
  api.nav_cache_hits = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_nav_cache_hits");
  api.nav_cache_misses = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_nav_cache_misses");
  api.nav_cache_evictions = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_nav_cache_evictions");
  api.nav_cache_slab_hits = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_nav_cache_slab_hits");
  api.nav_cache_slab_misses = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_nav_cache_slab_misses");
  api.nav_cache_adj_hits = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_nav_cache_adj_hits");
  api.nav_cache_adj_misses = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_nav_cache_adj_misses");
  api.nav_cache_bytes = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_nav_cache_bytes");
  api.force_nav_cache_off = (void (*)(void))require_symbol(
      module, "vectorlite_test_force_nav_cache_off");
  /* Phase-4 D5: reused retained slots, cold admissions, evictions, the live
   * retained gauge, and the one-shot per-query-readers bypass. */
  api.query_stmt_hits = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_query_stmt_hits");
  api.query_stmt_misses = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_query_stmt_misses");
  api.query_stmt_evictions = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_query_stmt_evictions");
  api.query_stmt_retained = (uint64_t (*)(void))require_symbol(
      module, "vectorlite_test_query_stmt_retained");
  api.force_query_readers_off = (void (*)(void))require_symbol(
      module, "vectorlite_test_force_query_readers_off");
  printf("SYMBOLS resolved %d Debug-only instrumentation exports from %s\n",
         TEST_API_SYMBOL_COUNT, extension);
  return api;
}

/* --- C3 statement-execution trace and counter snapshots ------------------ */

/* All exported query counters for one measurement window. The host trace
 * observes total statement executions; every other field is a Debug-only
 * exported counter. */
typedef struct QueryCounters {
  uint64_t identity_3table;
  uint64_t fallback_3table;
  uint64_t node_expand;
  uint64_t rerank_point;
  uint64_t node_identity;
  uint64_t setup;
  uint64_t retired_admissions;
  uint64_t retired_fallbacks;
  uint64_t retired_size;
  uint64_t retired_cache_hits;
  uint64_t rowid_map_hits;
  uint64_t rowid_map_loads;
  uint64_t decision;
  uint64_t expansions;
  uint64_t scored;
  uint64_t projection;
  uint64_t carry_hits;
  uint64_t carry_misses;
  uint64_t carry_admissions;
  uint64_t carry_bytes;
  uint64_t code_bulk;
  uint64_t code_blob;
  uint64_t code_sql;
  uint64_t rerank;
  uint64_t point_node_score;
  uint64_t point_rerank_point;
  uint64_t memused;
  uint64_t blob_opens;
  uint64_t blob_closes;
  uint64_t owner_visits;
  uint64_t last_query_visits;
  /* Phase-3 D7 navigation-cache counters. The eight monotonic counters are read
   * as deltas; nav_bytes is the post-query retained-byte gauge, not a delta. */
  uint64_t nav_hits;
  uint64_t nav_misses;
  uint64_t nav_evictions;
  uint64_t nav_slab_hits;
  uint64_t nav_slab_misses;
  uint64_t nav_adj_hits;
  uint64_t nav_adj_misses;
  uint64_t nav_bytes;
  uint64_t executions;
  /* Phase-4 D5 per-window retained-statement counters (deltas; the retained
   * gauge itself is read separately because it is a live value). */
  uint64_t stmt_hits;
  uint64_t stmt_misses;
  uint64_t stmt_evictions;
} QueryCounters;

static QueryCounters read_query_counters(void) {
  QueryCounters counters;
  counters.identity_3table = test_api.identity_3table_executions();
  counters.fallback_3table = test_api.fallback_3table_executions();
  counters.node_expand = test_api.node_expand_executions();
  counters.rerank_point = test_api.rerank_point_executions();
  counters.node_identity = test_api.node_identity_executions();
  counters.setup = test_api.setup_reads();
  counters.retired_admissions = test_api.retired_admissions();
  counters.retired_fallbacks = test_api.retired_fallbacks();
  counters.retired_size = test_api.retired_size();
  counters.retired_cache_hits = test_api.retired_cache_hits();
  counters.rowid_map_hits = test_api.rowid_map_hits();
  counters.rowid_map_loads = test_api.rowid_map_loads();
  counters.decision = test_api.decision_reads();
  counters.expansions = test_api.expansions();
  counters.scored = test_api.scored_candidates();
  counters.projection = test_api.projection_reads();
  counters.carry_hits = test_api.carry_hits();
  counters.carry_misses = test_api.carry_misses();
  counters.carry_admissions = test_api.carry_admissions();
  counters.carry_bytes = test_api.carry_bytes();
  counters.code_bulk = test_api.code_bulk_loads();
  counters.code_blob = test_api.code_slab_blob_reads();
  counters.code_sql = test_api.code_slab_sql_reads();
  counters.rerank = test_api.rerank_reads();
  counters.point_node_score = test_api.point_slot_node_score();
  counters.point_rerank_point = test_api.point_slot_rerank_point();
  counters.memused = test_api.memused_samples();
  counters.blob_opens = test_api.blob_opens();
  counters.blob_closes = test_api.blob_closes();
  counters.owner_visits = test_api.owner_visit_total();
  counters.last_query_visits = test_api.last_query_visits();
  counters.nav_hits = test_api.nav_cache_hits();
  counters.nav_misses = test_api.nav_cache_misses();
  counters.nav_evictions = test_api.nav_cache_evictions();
  counters.nav_slab_hits = test_api.nav_cache_slab_hits();
  counters.nav_slab_misses = test_api.nav_cache_slab_misses();
  counters.nav_adj_hits = test_api.nav_cache_adj_hits();
  counters.nav_adj_misses = test_api.nav_cache_adj_misses();
  counters.nav_bytes = test_api.nav_cache_bytes();
  counters.executions = 0;
  counters.stmt_hits = test_api.query_stmt_hits();
  counters.stmt_misses = test_api.query_stmt_misses();
  counters.stmt_evictions = test_api.query_stmt_evictions();
  return counters;
}

static QueryCounters counter_delta(QueryCounters before, QueryCounters after) {
  QueryCounters delta;
  delta.identity_3table = after.identity_3table - before.identity_3table;
  delta.fallback_3table = after.fallback_3table - before.fallback_3table;
  delta.node_expand = after.node_expand - before.node_expand;
  delta.rerank_point = after.rerank_point - before.rerank_point;
  delta.node_identity = after.node_identity - before.node_identity;
  delta.setup = after.setup - before.setup;
  delta.retired_admissions = after.retired_admissions - before.retired_admissions;
  delta.retired_fallbacks = after.retired_fallbacks - before.retired_fallbacks;
  delta.retired_size = after.retired_size;
  delta.retired_cache_hits = after.retired_cache_hits - before.retired_cache_hits;
  delta.rowid_map_hits = after.rowid_map_hits - before.rowid_map_hits;
  delta.rowid_map_loads = after.rowid_map_loads - before.rowid_map_loads;
  delta.decision = after.decision - before.decision;
  delta.expansions = after.expansions - before.expansions;
  delta.scored = after.scored - before.scored;
  delta.projection = after.projection - before.projection;
  delta.carry_hits = after.carry_hits - before.carry_hits;
  delta.carry_misses = after.carry_misses - before.carry_misses;
  delta.carry_admissions = after.carry_admissions - before.carry_admissions;
  delta.carry_bytes = after.carry_bytes;
  delta.code_bulk = after.code_bulk - before.code_bulk;
  delta.code_blob = after.code_blob - before.code_blob;
  delta.code_sql = after.code_sql - before.code_sql;
  delta.rerank = after.rerank - before.rerank;
  delta.point_node_score = after.point_node_score - before.point_node_score;
  delta.point_rerank_point = after.point_rerank_point - before.point_rerank_point;
  /* The statement reset zeroes the MEMUSED counter, so the caller reads it
   * absolutely after exactly one reset per measured query. */
  delta.memused = after.memused;
  delta.blob_opens = after.blob_opens - before.blob_opens;
  delta.blob_closes = after.blob_closes - before.blob_closes;
  delta.owner_visits = after.owner_visits - before.owner_visits;
  delta.last_query_visits = after.last_query_visits;
  delta.nav_hits = after.nav_hits - before.nav_hits;
  delta.nav_misses = after.nav_misses - before.nav_misses;
  delta.nav_evictions = after.nav_evictions - before.nav_evictions;
  delta.nav_slab_hits = after.nav_slab_hits - before.nav_slab_hits;
  delta.nav_slab_misses = after.nav_slab_misses - before.nav_slab_misses;
  delta.nav_adj_hits = after.nav_adj_hits - before.nav_adj_hits;
  delta.nav_adj_misses = after.nav_adj_misses - before.nav_adj_misses;
  /* nav_bytes is the retained-byte gauge after the query, so it is copied as a
   * snapshot instead of being differenced. */
  delta.nav_bytes = after.nav_bytes;
  delta.executions = after.executions - before.executions;
  delta.stmt_hits = after.stmt_hits - before.stmt_hits;
  delta.stmt_misses = after.stmt_misses - before.stmt_misses;
  delta.stmt_evictions = after.stmt_evictions - before.stmt_evictions;
  return delta;
}

static int trace_counting;
static uint64_t trace_statements;
/* The per-generation adjacency bound baked into a NodeExpand/graph-node SQL
 * text during the current measured window (0 when none carried a literal). */
static int trace_node_bound_seen;
static uint64_t trace_node_bound_bytes;

/* Counts every statement SQLite starts executing while a measured query runs.
 * The host's own public KNN statement is the only non-extension execution and is
 * excluded by its SQL text, so the remainder is exactly the extension's
 * per-shape statement work (setup reads, expansions, scored candidates,
 * decisions and projections). */
static int trace_callback(unsigned type, void *unused, void *statement,
                          void *sql_text) {
  const char *sql = (const char *)sql_text;
  (void)unused;
  (void)statement;
  if (type == SQLITE_TRACE_STMT && trace_counting) {
    if (sql == NULL || strncmp(sql, "SELECT rowid", 12) != 0) {
      ++trace_statements;
    }
    if (sql != NULL) {
      const char *bound = strstr(sql, "length(neighbors)<=");
      if (bound != NULL) {
        uint64_t value = 0;
        int digits = 0;
        bound += strlen("length(neighbors)<=");
        while (*bound >= '0' && *bound <= '9') {
          value = value * 10 + (uint64_t)(*bound - '0');
          ++bound;
          ++digits;
        }
        if (digits > 0) {
          trace_node_bound_seen = 1;
          trace_node_bound_bytes = value;
        }
      }
    }
  }
  return 0;
}

static Counters read_counters(void) {
  uint64_t out[2] = {0, 0};
  Counters counters;
  test_api.read_counters(out);
  counters.prepares = out[0];
  counters.finalizes = out[1];
  return counters;
}

/* --- fixed-shape JSON scanners ------------------------------------------- */

/* The public control/build results are small fixed-shape JSON documents. The
 * host scans them for one exact key, so it needs no JSON library. */
static const char *json_value(const char *json, const char *key) {
  const char *found = strstr(json, key);
  return found == NULL ? NULL : found + strlen(key);
}

static int json_u64(const char *json, const char *key, uint64_t *out) {
  const char *value = json_value(json, key);
  uint64_t parsed = 0;
  if (value == NULL || *value < '0' || *value > '9') return 0;
  while (*value >= '0' && *value <= '9') {
    if (parsed > (UINT64_MAX - 9) / 10) return 0;
    parsed = parsed * 10 + (uint64_t)(*value - '0');
    ++value;
  }
  *out = parsed;
  return 1;
}

/* key ends with the opening quote of the string value. */
static int json_text(const char *json, const char *key, char *out,
                     size_t capacity) {
  const char *value = json_value(json, key);
  size_t length = 0;
  if (value == NULL) return 0;
  while (value[length] != '\0' && value[length] != '"') ++length;
  if (value[length] != '"' || length + 1 > capacity) return 0;
  memcpy(out, value, length);
  out[length] = '\0';
  return 1;
}

static uint64_t query_u64(sqlite3 *db, const char *sql) {
  sqlite3_stmt *statement = NULL;
  REQUIRE(sqlite3_prepare_v2(db, sql, -1, &statement, NULL) == SQLITE_OK);
  REQUIRE(sqlite3_step(statement) == SQLITE_ROW);
  REQUIRE(sqlite3_column_type(statement, 0) == SQLITE_INTEGER);
  uint64_t value = (uint64_t)sqlite3_column_int64(statement, 0);
  REQUIRE(sqlite3_step(statement) == SQLITE_DONE);
  REQUIRE(sqlite3_finalize(statement) == SQLITE_OK);
  return value;
}

static char *status_json(sqlite3 *db, const char *table) {
  char sql[256];
  int written = snprintf(sql, sizeof(sql),
                         "SELECT vectorlite_index_status('main','%s')", table);
  REQUIRE(written > 0 && (size_t)written < sizeof(sql));
  return query_text(db, sql);
}

typedef struct Job {
  uint64_t job_id;
  uint64_t fence;
  uint64_t phase;
  uint64_t import_cursor;
  uint64_t validation_cursor;
} Job;

static Job read_job(sqlite3 *db, const char *table) {
  Job job;
  char *json = status_json(db, table);
  REQUIRE(json_u64(json, "\"job_id\":", &job.job_id));
  REQUIRE(json_u64(json, "\"fence\":", &job.fence));
  REQUIRE(json_u64(json, "\"phase\":", &job.phase));
  sqlite3_free(json);
  json = status_json(db, table);
  char *cursor = strstr(json, "\"current_job\":");
  job.import_cursor = 0;
  job.validation_cursor = 0;
  if (cursor != NULL) {
    uint64_t value = 0;
    if (json_u64(cursor, "\"import_cursor\":", &value)) job.import_cursor = value;
    if (json_u64(cursor, "\"validation_cursor\":", &value)) {
      job.validation_cursor = value;
    }
  }
  sqlite3_free(json);
  return job;
}

static uint64_t status_u64(sqlite3 *db, const char *table, const char *key) {
  uint64_t value = 0;
  char *json = status_json(db, table);
  REQUIRE(json_u64(json, key, &value));
  sqlite3_free(json);
  return value;
}

/* --- public deferred lifecycle ------------------------------------------- */

static void control(sqlite3 *db, const char *table, const char *operation,
                    const char *options) {
  char sql[OPTIONS_BYTES + 128];
  int written = snprintf(sql, sizeof(sql),
                         "INSERT INTO %s(operation,path) VALUES('%s','%s')",
                         table, operation, options);
  REQUIRE(written > 0 && (size_t)written < sizeof(sql));
  execute(db, sql);
}

static void ids_options(char *out, size_t capacity, Job job) {
  int written = snprintf(out, capacity,
                         "{\"job_id\":%" PRIu64 ",\"fence\":%" PRIu64 "}",
                         job.job_id, job.fence);
  REQUIRE(written > 0 && (size_t)written < capacity);
}

static void step_options(char *out, size_t capacity, Job job,
                         const char *token) {
  int written;
  if (token == NULL) {
    written = snprintf(out, capacity,
                       "{\"job_id\":%" PRIu64 ",\"fence\":%" PRIu64
                       ",\"max_records\":%d,\"max_bytes\":%d}",
                       job.job_id, job.fence, STEP_RECORDS, STEP_BYTES);
  } else {
    written = snprintf(out, capacity,
                       "{\"job_id\":%" PRIu64 ",\"fence\":%" PRIu64
                       ",\"candidate_token\":\"%s\",\"max_records\":%d,"
                       "\"max_bytes\":%d}",
                       job.job_id, job.fence, token, STEP_RECORDS, STEP_BYTES);
  }
  REQUIRE(written > 0 && (size_t)written < capacity);
}

static void publish_options(char *out, size_t capacity, Job job,
                            const char *token) {
  int written = snprintf(out, capacity,
                         "{\"job_id\":%" PRIu64 ",\"fence\":%" PRIu64
                         ",\"candidate_token\":\"%s\"}",
                         job.job_id, job.fence, token);
  REQUIRE(written > 0 && (size_t)written < capacity);
}

/* Opaque candidate tokens are only ever embedded in a single-quoted SQL literal,
 * so an unexpected byte must fail the test rather than reach the parser. */
static int candidate_token_valid(const char *token) {
  if (strncmp(token, "cand:", 5) != 0 || token[5] == '\0') return 0;
  for (const char *byte = token + 5; *byte != '\0'; ++byte) {
    unsigned char value = (unsigned char)*byte;
    if (!((value >= 'a' && value <= 'z') || (value >= 'A' && value <= 'Z') ||
          (value >= '0' && value <= '9') || value == ':' || value == '.' ||
          value == '_' || value == '-')) {
      return 0;
    }
  }
  return 1;
}

typedef struct Candidate {
  uint64_t population;
  uint64_t node_count;
  uint64_t code_row_count;
  uint64_t total_units;
  uint64_t effective_quantizer;
} Candidate;

/* Runs the bounded public lifecycle with one JSON build-parameter override.
 * An empty object inherits the table declaration exactly like before. */
static Candidate publish_index_params(sqlite3 *db, const char *table,
                                      const char *params,
                                      int64_t expected_rows) {
  char options[OPTIONS_BYTES];
  char token[256];
  char sql[512];
  char *json;
  Candidate candidate;
  Job job;
  int steps;
  int phase_index;

  memset(&candidate, 0, sizeof(candidate));
  REQUIRE(sqlite3_get_autocommit(db) != 0);
  control(db, table, "index_prepare", params);
  for (steps = 0;; ++steps) {
    REQUIRE(steps < MAX_LIFECYCLE_STEPS);
    job = read_job(db, table);
    if (job.phase != 0) break; /* CAPTURING */
    step_options(options, sizeof(options), job, NULL);
    control(db, table, "index_snapshot_step", options);
  }
  REQUIRE(job.phase == 1); /* SEALED */

  ids_options(options, sizeof(options), job);
  control(db, table, "index_claim_build", options);
  int written = snprintf(
      sql, sizeof(sql),
      "SELECT vectorlite_index_build('main','%s','{\"job_id\":%" PRIu64
      ",\"fence\":%" PRIu64 ",\"memory_budget_bytes\":%" PRIu64 "}')",
      table, job.job_id, job.fence, BUILD_BUDGET_BYTES);
  REQUIRE(written > 0 && (size_t)written < sizeof(sql));
  json = query_text(db, sql);
  REQUIRE(json_text(json, "\"candidate_token\":\"", token, sizeof(token)));
  REQUIRE(candidate_token_valid(token));
  REQUIRE(json_u64(json, "\"population\":", &candidate.population));
  REQUIRE(json_u64(json, "\"node_count\":", &candidate.node_count));
  REQUIRE(json_u64(json, "\"code_row_count\":", &candidate.code_row_count));
  REQUIRE(json_u64(json, "\"total_units\":", &candidate.total_units));
  REQUIRE(json_u64(json, "\"effective_quantizer\":",
                   &candidate.effective_quantizer));
  sqlite3_free(json);
  REQUIRE(candidate.population == (uint64_t)expected_rows);
  /* T3 invariant: total_units = node_count + code_row_count. */
  REQUIRE(candidate.total_units ==
          candidate.node_count + candidate.code_row_count);
  REQUIRE(candidate.node_count == candidate.population +
                                      (candidate.population ? 1 : 0));

  /* BUILDING (2) -> VALIDATING (3) -> VALIDATED (4), one bounded step each. */
  for (phase_index = 0; phase_index < 2; ++phase_index) {
    const uint64_t wanted = phase_index == 0 ? 2 : 3;
    const char *operation =
        phase_index == 0 ? "index_import_step" : "index_validate_step";
    for (steps = 0;; ++steps) {
      REQUIRE(steps < MAX_LIFECYCLE_STEPS);
      job = read_job(db, table);
      if (job.phase != wanted) break;
      step_options(options, sizeof(options), job, token);
      control(db, table, operation, options);
    }
    REQUIRE(job.phase == wanted + 1);
  }
  REQUIRE(job.phase == 4); /* VALIDATED */
  /* Both cursors advanced over the whole node + code unit set. */
  REQUIRE(job.import_cursor == candidate.total_units);
  REQUIRE(job.validation_cursor == candidate.total_units);

  publish_options(options, sizeof(options), job, token);
  control(db, table, "index_publish", options);
  json = status_json(db, table);
  REQUIRE(strstr(json, "\"current_job\":null") != NULL);
  sqlite3_free(json);
  REQUIRE(status_u64(db, table, "\"pending_count\":") == 0);
  REQUIRE(status_u64(db, table, "\"published_count\":") ==
          (uint64_t)expected_rows);
  return candidate;
}

/* --- population ----------------------------------------------------------- */

static void generate_vector(int64_t rowid, int dimension, float *out) {
  for (int index = 0; index < dimension; ++index) {
    out[index] = (float)sin((double)rowid * 0.01 + (double)index);
  }
}

static void populate(sqlite3 *db, const char *table, int64_t rows,
                     int dimension) {
  char sql[256];
  sqlite3_stmt *statement = NULL;
  float *vector = (float *)malloc((size_t)dimension * sizeof(float));
  REQUIRE(vector != NULL);
  int written = snprintf(sql, sizeof(sql),
                         "INSERT INTO %s(rowid,embedding) VALUES(?1,?2)",
                         table);
  REQUIRE(written > 0 && (size_t)written < sizeof(sql));
  REQUIRE(sqlite3_prepare_v2(db, sql, -1, &statement, NULL) == SQLITE_OK);
  execute(db, "BEGIN");
  for (int64_t rowid = 1; rowid <= rows; ++rowid) {
    generate_vector(rowid, dimension, vector);
    REQUIRE(sqlite3_bind_int64(statement, 1, rowid) == SQLITE_OK);
    REQUIRE(sqlite3_bind_blob(statement, 2, vector,
                              (int)((size_t)dimension * sizeof(float)),
                              SQLITE_TRANSIENT) == SQLITE_OK);
    REQUIRE(sqlite3_step(statement) == SQLITE_DONE);
    REQUIRE(sqlite3_reset(statement) == SQLITE_OK);
  }
  REQUIRE(sqlite3_finalize(statement) == SQLITE_OK);
  execute(db, "COMMIT");
  REQUIRE(sqlite3_get_autocommit(db) != 0);
  free(vector);
}

/* --- supported churn ------------------------------------------------------ */

/* Deletes [first, last] through the public virtual table so retire() maintains
 * the canonical and published state exactly as an application DELETE would. */
static void churn_rows(sqlite3 *db, const char *table, int64_t first,
                       int64_t last) {
  char sql[256];
  sqlite3_stmt *statement = NULL;
  int written = snprintf(sql, sizeof(sql), "DELETE FROM %s WHERE rowid=?1",
                         table);
  REQUIRE(written > 0 && (size_t)written < sizeof(sql));
  REQUIRE(sqlite3_prepare_v2(db, sql, -1, &statement, NULL) == SQLITE_OK);
  for (int64_t rowid = first; rowid <= last; ++rowid) {
    REQUIRE(sqlite3_bind_int64(statement, 1, rowid) == SQLITE_OK);
    REQUIRE(sqlite3_step(statement) == SQLITE_DONE);
    REQUIRE(sqlite3_reset(statement) == SQLITE_OK);
  }
  REQUIRE(sqlite3_finalize(statement) == SQLITE_OK);
}

/* Stages one row through the public virtual table (a plain application INSERT),
 * which moves the connection's committed mutation stamp without touching the
 * published generation. */
static void insert_extra_row(sqlite3 *db, const char *table, int64_t rowid,
                             const float *vector, int dimension) {
  char sql[256];
  sqlite3_stmt *statement = NULL;
  int written = snprintf(sql, sizeof(sql),
                         "INSERT INTO %s(rowid,embedding) VALUES(?1,?2)", table);
  REQUIRE(written > 0 && (size_t)written < sizeof(sql));
  REQUIRE(sqlite3_prepare_v2(db, sql, -1, &statement, NULL) == SQLITE_OK);
  REQUIRE(sqlite3_bind_int64(statement, 1, rowid) == SQLITE_OK);
  REQUIRE(sqlite3_bind_blob(statement, 2, vector,
                            (int)((size_t)dimension * sizeof(float)),
                            SQLITE_STATIC) == SQLITE_OK);
  REQUIRE(sqlite3_step(statement) == SQLITE_DONE);
  REQUIRE(sqlite3_finalize(statement) == SQLITE_OK);
  REQUIRE(sqlite3_get_autocommit(db) != 0);
}

/* --- measured public KNN queries ----------------------------------------- */

static void knn_sql(char *out, size_t capacity, const char *table, int k,
                    int l) {
  int written = snprintf(
      out, capacity,
      "SELECT rowid FROM %s WHERE knn_search(embedding, "
      "knn_param(?1,%d,'{\"search_list_size\":%d}'))",
      table, k, l);
  REQUIRE(written > 0 && (size_t)written < capacity);
}

typedef struct ErrorMeasurement {
  int k;
  int l;
  size_t rows;
  int step_code;
  int finalize_code;
  int primary_code;
  int extended_code;
  char message[256];
  Counters before_finalize;
  Counters after_finalize;
  uint64_t retained_before;
  uint64_t retained_after;
  uint64_t last_search_l;
  uint64_t reader_executions_delta;
  uint64_t batch_calls_delta;
  QueryCounters query;
  char sql[512];
} ErrorMeasurement;

static ErrorMeasurement measure_forced_error(sqlite3 *db, const char *table,
                                             int k, int l, const float *vector,
                                             int dimension) {
  ErrorMeasurement measurement;
  sqlite3_stmt *statement = NULL;
  uint64_t readers_before;
  uint64_t batches_before;
  QueryCounters before;
  int rc;
  memset(&measurement, 0, sizeof(measurement));
  measurement.k = k;
  measurement.l = l;
  knn_sql(measurement.sql, sizeof(measurement.sql), table, k, l);
  test_api.reset_counters();
  readers_before = test_api.reader_executions();
  batches_before = test_api.batch_calls();
  measurement.retained_before = test_api.query_stmt_retained();
  before = read_query_counters();
  REQUIRE(sqlite3_prepare_v2(db, measurement.sql, -1, &statement, NULL) ==
          SQLITE_OK);
  REQUIRE(sqlite3_bind_blob(statement, 1, vector,
                            (int)((size_t)dimension * sizeof(float)),
                            SQLITE_STATIC) == SQLITE_OK);
  rc = sqlite3_step(statement);
  while (rc == SQLITE_ROW) {
    ++measurement.rows;
    rc = sqlite3_step(statement);
  }
  measurement.step_code = rc;
  measurement.primary_code = sqlite3_errcode(db);
  measurement.extended_code = sqlite3_extended_errcode(db);
  snprintf(measurement.message, sizeof(measurement.message), "%s",
           sqlite3_errmsg(db));
  measurement.before_finalize = read_counters();
  /* Finalizing a failed statement repeats its error; the counters are what
   * matters, so the finalize status is recorded rather than required OK. */
  measurement.finalize_code = sqlite3_finalize(statement);
  measurement.after_finalize = read_counters();
  measurement.last_search_l = test_api.last_search_l();
  measurement.reader_executions_delta =
      test_api.reader_executions() - readers_before;
  measurement.batch_calls_delta = test_api.batch_calls() - batches_before;
  measurement.retained_after = test_api.query_stmt_retained();
  measurement.query = counter_delta(before, read_query_counters());
  return measurement;
}

/* --- result-capturing measurements for the Debug-hook checks -------------- */

typedef struct KnnResult {
  int64_t rowid;
  double distance;
  /* Populated only by a projected window: the exact committed blob SQLite
   * returned for COL_VECTOR on this row. */
  size_t vector_bytes;
  unsigned char vector[PROJECTED_VECTOR_BYTES];
} KnnResult;

typedef struct KnnList {
  size_t count;
  KnnResult rows[RESULT_SLOTS];
} KnnList;

static int knn_lists_identical(const KnnList *expected, const KnnList *actual) {
  if (expected->count != actual->count) return 0;
  for (size_t index = 0; index < expected->count; ++index) {
    if (expected->rows[index].rowid != actual->rows[index].rowid) return 0;
    if (memcmp(&expected->rows[index].distance, &actual->rows[index].distance,
               sizeof(double)) != 0) {
      return 0;
    }
  }
  return 1;
}

/* Byte-for-byte parity of the vectors two projected windows returned, in the
 * same rowid order. This is the Phase-4 lazy-projection parity check. */
static int projected_vectors_identical(const KnnList *expected,
                                       const KnnList *actual) {
  if (expected->count != actual->count) return 0;
  for (size_t index = 0; index < expected->count; ++index) {
    const KnnResult *left = &expected->rows[index];
    const KnnResult *right = &actual->rows[index];
    if (left->rowid != right->rowid) return 0;
    if (left->vector_bytes != right->vector_bytes) return 0;
    if (left->vector_bytes == 0) return 0;
    if (memcmp(left->vector, right->vector, left->vector_bytes) != 0) return 0;
  }
  return 1;
}

/* Captures one already-projected row from an open host cursor with explicit
 * column indexes, so a host may select distance before embedding. */
static void capture_projected_row_columns(sqlite3_stmt *statement,
                                          int rowid_column, int distance_column,
                                          int vector_column, int dimension,
                                          KnnList *list) {
  KnnResult *result;
  const void *blob;
  int bytes;
  REQUIRE(list->count < RESULT_SLOTS);
  result = &list->rows[list->count];
  result->rowid = sqlite3_column_int64(statement, rowid_column);
  bytes = sqlite3_column_bytes(statement, vector_column);
  REQUIRE(bytes == dimension * (int)sizeof(float));
  REQUIRE(bytes > 0 && (size_t)bytes <= PROJECTED_VECTOR_BYTES);
  blob = sqlite3_column_blob(statement, vector_column);
  REQUIRE(blob != NULL);
  memcpy(result->vector, blob, (size_t)bytes);
  result->vector_bytes = (size_t)bytes;
  result->distance = sqlite3_column_double(statement, distance_column);
  ++list->count;
}

typedef struct KnnMeasurement {
  int k;
  int l;
  size_t rows;
  int step_code;
  int extended_code;
  int finalize_code;
  int projected;
  char message[256];
  Counters statements_before;
  Counters after_finalize;
  uint64_t retained_before;
  uint64_t retained_after;
  uint64_t prepare_attempts;
  /* Per-generation adjacency byte bound observed on this window's NodeExpand
   * (or graph-node) SQL text, and whether one was seen at all. */
  int node_bound_seen;
  uint64_t node_bound_bytes;
  uint64_t last_search_l;
  uint64_t reader_executions_delta;
  QueryCounters query;
  KnnList list;
  char sql[4096];
} KnnMeasurement;

typedef struct MeasureSpec {
  int k;
  int l;
  const float *vector;
  int dimension;
  int reset;
  int projected;
  const char *sql_override;
  const QueryCounters *before;
  int retained_known;
  uint64_t retained_before;
  int statements_known;
  Counters statements_before;
} MeasureSpec;

static void knn_columns_sql(char *out, size_t capacity, const char *table,
                            int k, int l, int projected) {
  int written;
  if (projected) {
    written = snprintf(
        out, capacity,
        "SELECT rowid, embedding, distance FROM %s WHERE knn_search(embedding, "
        "knn_param(?1,%d,'{\"search_list_size\":%d}'))",
        table, k, l);
  } else {
    written = snprintf(
        out, capacity,
        "SELECT rowid, distance FROM %s WHERE knn_search(embedding, "
        "knn_param(?1,%d,'{\"search_list_size\":%d}'))",
        table, k, l);
  }
  REQUIRE(written > 0 && (size_t)written < capacity);
}

/* Resets the statement counters (unless the window spans a preceding DML),
 * runs exactly the public result-capturing query, records every returned
 * (rowid, distance[, embedding]) row even on a failing step, and reads the
 * final counters and the live retained gauge after the host statement is
 * finalized, so the conservation law is measured after the cursor closes. */
static KnnMeasurement measure_knn_window(sqlite3 *db, const char *table,
                                         MeasureSpec spec) {
  KnnMeasurement measurement;
  sqlite3_stmt *statement = NULL;
  uint64_t readers_before;
  QueryCounters before;
  int rc;
  memset(&measurement, 0, sizeof(measurement));
  REQUIRE(spec.k > 0 && spec.k <= RESULT_SLOTS);
  measurement.k = spec.k;
  measurement.l = spec.l;
  measurement.projected = spec.projected;
  if (spec.sql_override != NULL) {
    int written = snprintf(measurement.sql, sizeof(measurement.sql), "%s",
                           spec.sql_override);
    REQUIRE(written > 0 && (size_t)written < sizeof(measurement.sql));
  } else {
    knn_columns_sql(measurement.sql, sizeof(measurement.sql), table, spec.k,
                    spec.l, spec.projected);
  }
  if (spec.reset) test_api.reset_counters();
  measurement.statements_before =
      spec.statements_known ? spec.statements_before : read_counters();
  readers_before = test_api.reader_executions();
  before = spec.before != NULL ? *spec.before : read_query_counters();
  measurement.retained_before = spec.retained_known
                                    ? spec.retained_before
                                    : test_api.query_stmt_retained();
  trace_statements = 0;
  trace_node_bound_seen = 0;
  trace_node_bound_bytes = 0;
  trace_counting = 1;
  REQUIRE(sqlite3_trace_v2(db, SQLITE_TRACE_STMT, trace_callback, NULL) ==
          SQLITE_OK);
  REQUIRE(sqlite3_prepare_v2(db, measurement.sql, -1, &statement, NULL) ==
          SQLITE_OK);
  REQUIRE(sqlite3_bind_blob(statement, 1, spec.vector,
                            (int)((size_t)spec.dimension * sizeof(float)),
                            SQLITE_STATIC) == SQLITE_OK);
  while ((rc = sqlite3_step(statement)) == SQLITE_ROW) {
    KnnResult *result;
    REQUIRE(measurement.list.count < RESULT_SLOTS);
    result = &measurement.list.rows[measurement.list.count];
    result->rowid = sqlite3_column_int64(statement, 0);
    if (spec.projected) {
      const void *blob = sqlite3_column_blob(statement, 1);
      int bytes = sqlite3_column_bytes(statement, 1);
      REQUIRE(bytes == spec.dimension * (int)sizeof(float));
      REQUIRE(bytes > 0 && (size_t)bytes <= PROJECTED_VECTOR_BYTES);
      REQUIRE(blob != NULL);
      memcpy(result->vector, blob, (size_t)bytes);
      result->vector_bytes = (size_t)bytes;
      result->distance = sqlite3_column_double(statement, 2);
    } else {
      result->distance = sqlite3_column_double(statement, 1);
    }
    ++measurement.list.count;
  }
  measurement.rows = measurement.list.count;
  measurement.step_code = rc;
  measurement.extended_code = sqlite3_extended_errcode(db);
  snprintf(measurement.message, sizeof(measurement.message), "%s",
           sqlite3_errmsg(db));
  measurement.finalize_code = sqlite3_finalize(statement);
  trace_counting = 0;
  REQUIRE(sqlite3_trace_v2(db, 0, NULL, NULL) == SQLITE_OK);
  measurement.after_finalize = read_counters();
  measurement.retained_after = test_api.query_stmt_retained();
  measurement.node_bound_seen = trace_node_bound_seen;
  measurement.node_bound_bytes = trace_node_bound_bytes;
  measurement.prepare_attempts = test_api.prepare_attempts();
  measurement.last_search_l = test_api.last_search_l();
  measurement.reader_executions_delta =
      test_api.reader_executions() - readers_before;
  measurement.query = counter_delta(before, read_query_counters());
  measurement.query.executions = trace_statements;
  return measurement;
}

/* One filtered IN window: ids first..first+count-1, above the 512-id exact
 * cutoff on the 10,000-row fixture so the quantized graph route runs. */
static KnnMeasurement measure_filtered_rows(sqlite3 *db, const char *table,
                                            int k, int l, const float *vector,
                                            int dimension, int64_t first,
                                            int count) {
  static char sql[4096];
  int written = snprintf(
      sql, sizeof(sql),
      "SELECT rowid, distance FROM %s WHERE rowid IN (", table);
  REQUIRE(written > 0 && (size_t)written < sizeof(sql));
  for (int index = 0; index < count; ++index) {
    int appended = snprintf(sql + written, sizeof(sql) - (size_t)written,
                            "%s%" PRId64, index == 0 ? "" : ",", first + index);
    REQUIRE(appended > 0 && (size_t)appended < sizeof(sql) - (size_t)written);
    written += appended;
  }
  int appended = snprintf(sql + written, sizeof(sql) - (size_t)written,
                          ") AND knn_search(embedding, "
                          "knn_param(?1,%d,'{\"search_list_size\":%d}'))",
                          k, l);
  REQUIRE(appended > 0 && (size_t)appended < sizeof(sql) - (size_t)written);
  MeasureSpec spec;
  memset(&spec, 0, sizeof(spec));
  spec.k = k;
  spec.l = l;
  spec.vector = vector;
  spec.dimension = dimension;
  spec.reset = 1;
  spec.sql_override = sql;
  return measure_knn_window(db, table, spec);
}

/* Every ordinary window resets the Debug counters first. */
static KnnMeasurement measure_knn_rows(sqlite3 *db, const char *table, int k,
                                       int l, const float *vector,
                                       int dimension) {
  MeasureSpec spec;
  memset(&spec, 0, sizeof(spec));
  spec.k = k;
  spec.l = l;
  spec.vector = vector;
  spec.dimension = dimension;
  spec.reset = 1;
  return measure_knn_window(db, table, spec);
}

/* A projected window selects COL_VECTOR, so SQLite dispatches x_column and the
 * lazy projection runs inside the live cursor snapshot. */
static KnnMeasurement measure_knn_projected(sqlite3 *db, const char *table,
                                            int k, int l, const float *vector,
                                            int dimension) {
  MeasureSpec spec;
  memset(&spec, 0, sizeof(spec));
  spec.k = k;
  spec.l = l;
  spec.vector = vector;
  spec.dimension = dimension;
  spec.reset = 1;
  spec.projected = 1;
  return measure_knn_window(db, table, spec);
}

/* --- C3 identity checks --------------------------------------------------- */

/* The three Phase-3 windows measured for one public query shape. A cold window
 * starts on a freshly published or freshly invalidated table, a warm window
 * repeats the exact same (k, L) query on the same connection so the whole
 * traversal is resident, and an uncached window arms the Debug
 * force_nav_cache_off() hook so Format 6's operation-local code path (bulk
 * InMemory / MemoizedBlob) stays covered. */
typedef enum MeasuredRoute {
  ROUTE_COLD = 0,
  ROUTE_WARM = 1,
  ROUTE_UNCACHED = 2
} MeasuredRoute;

static const char *route_name(MeasuredRoute route) {
  if (route == ROUTE_COLD) return "cold";
  if (route == ROUTE_WARM) return "warm";
  return "uncached";
}

/* Right-sized R (D10 section 3), capped at the eligible set by the extension:
 * SQ8 (effective_kind 1) -> (2*k).max(20), SQ4 (3) -> (3*k).max(24),
 * PQ (2) -> (4*k).max(L). */
static uint64_t rerank_bound(int quantized_kind, int k, int l) {
  if (quantized_kind == 3) {
    uint64_t scaled = 3 * (uint64_t)k;
    return scaled > 24 ? scaled : 24;
  }
  if (quantized_kind == 1) {
    uint64_t scaled = 2 * (uint64_t)k;
    return scaled > 20 ? scaled : 20;
  }
  uint64_t scaled = 4 * (uint64_t)k;
  return scaled > (uint64_t)l ? scaled : (uint64_t)l;
}

/* D10 section 3 owner-visit identities, Phase 4 (lazy projection).
 *
 * A plain "SELECT rowid, distance" never invokes x_column(COL_VECTOR), so no
 * projection visit is charged at all:
 *   quantized: expansions + 2*scored + decision + rerank_reads
 *   none:      expansions + 2*scored + decision + 2*k
 *
 * A projected "SELECT rowid, embedding, distance" charges exactly k extra
 * visits on a quantized route (one lazy ExactPoint per projected row) and zero
 * extra on quantization=none: x_filter's QSLOT_CURRENT_VERIFY already charged
 * one visit per winner, so the identity stays 2*k and never becomes 3*k.
 */
static uint64_t expected_owner_visits(const QueryCounters *q, int k,
                                      int quantized, int projected) {
  uint64_t terms = q->expansions + 2 * q->scored + q->decision;
  if (quantized) {
    terms += q->rerank;
    if (projected) terms += (uint64_t)k;
  } else {
    terms += 2 * (uint64_t)k;
  }
  return terms;
}

/* Reports the full Phase-4 evidence of one measured query. Every number is
 * printed before any verdict so a failing gate still records its measurements. */
static void report_nav_cache(const char *label, MeasuredRoute route,
                             const KnnMeasurement *m) {
  const QueryCounters *q = &m->query;
  uint64_t terms = q->setup + q->expansions + q->scored + q->decision +
                   q->projection;
  printf("C3_NAV_CACHE %s route=%s projected=%d executions=%" PRIu64
         " terms=%" PRIu64 " setup=%" PRIu64 " expansions=%" PRIu64
         " scored=%" PRIu64 " decision=%" PRIu64 " projection=%" PRIu64
         " rerank_reads=%" PRIu64 " node_expand=%" PRIu64 " nav_hits=%" PRIu64
         " nav_misses=%" PRIu64 " nav_evictions=%" PRIu64
         " nav_slab_hits=%" PRIu64 " nav_slab_misses=%" PRIu64
         " nav_adj_hits=%" PRIu64 " nav_adj_misses=%" PRIu64
         " nav_bytes=%" PRIu64 " code_bulk=%" PRIu64 " code_blob=%" PRIu64
         " code_sql=%" PRIu64 " blob_opens=%" PRIu64 " blob_closes=%" PRIu64
         " memused=%" PRIu64 " last_query_visits=%" PRIu64
         " prepares=%" PRIu64 " finalizes=%" PRIu64 " rows=%zu\n",
         label, route_name(route), m->projected, q->executions, terms, q->setup,
         q->expansions, q->scored, q->decision, q->projection, q->rerank,
         q->node_expand, q->nav_hits, q->nav_misses, q->nav_evictions,
         q->nav_slab_hits, q->nav_slab_misses, q->nav_adj_hits,
         q->nav_adj_misses, q->nav_bytes, q->code_bulk, q->code_blob,
         q->code_sql, q->blob_opens, q->blob_closes, q->memused,
         q->last_query_visits, m->after_finalize.prepares,
         m->after_finalize.finalizes, m->rows);
}

/* C3/D6.1 exact statement conservation law for one measured window:
 *   prepares + retained_before == finalizes + retained_after
 * plus the independent BLOB-handle balance. retained_before is captured from
 * the live gauge before the window and retained_after after the host cursor
 * closes, so every retained statement the window admitted or finalized is
 * accounted for exactly once. */
static void check_statement_balance(const char *label, MeasuredRoute route,
                                    const KnnMeasurement *m) {
  uint64_t prepares = m->after_finalize.prepares - m->statements_before.prepares;
  uint64_t finalizes =
      m->after_finalize.finalizes - m->statements_before.finalizes;
  printf("C3_STMT_BALANCE %s route=%s prepares=%" PRIu64 " finalizes=%" PRIu64
         " retained_before=%" PRIu64 " retained_after=%" PRIu64
         " stmt_hits=%" PRIu64 " stmt_misses=%" PRIu64
         " stmt_evictions=%" PRIu64 " conserved=%d blob_balanced=%d\n",
         label, route_name(route), prepares, finalizes, m->retained_before,
         m->retained_after, m->query.stmt_hits, m->query.stmt_misses,
         m->query.stmt_evictions,
         prepares + m->retained_before == finalizes + m->retained_after,
         m->query.blob_opens == m->query.blob_closes);
  CHECK(prepares + m->retained_before == finalizes + m->retained_after);
  CHECK(m->query.blob_opens == m->query.blob_closes);
}

/* Phase-4 C3.2: cold query #1 on a freshly published or freshly invalidated
 * table misses the navigation entry, populates slabs and adjacency lazily and
 * admits its setup/reader statements into the retained pool. */
static void check_nav_cold(const KnnMeasurement *m, int quantized) {
  const QueryCounters *q = &m->query;
  CHECK(q->nav_misses == 1);
  CHECK(q->nav_hits == 0);
  CHECK(q->nav_adj_misses > 0);
  CHECK(q->nav_bytes > 0);
  CHECK(q->setup == 9);
  /* A cold window always admits at least one retained statement. */
  CHECK(q->stmt_misses > 0);
  CHECK(q->blob_opens == q->blob_closes);
  if (quantized) {
    /* One lazy operation-local miss reader at most. */
    CHECK(q->blob_opens <= 1);
  } else {
    CHECK(q->nav_slab_hits == 0);
    CHECK(q->nav_slab_misses == 0);
  }
}

/* Phase-4 C3.3 / D6.1: warm query #2 repeating the same (k, L) query. Every
 * slab and adjacency entry the traversal touches is resident, and every
 * statement the previous window admitted is still retained, so the operation
 * prepares and finalizes nothing, samples no MEMUSED and only reuses slots. */
static void check_nav_warm(const KnnMeasurement *m, int quantized) {
  const QueryCounters *q = &m->query;
  CHECK(q->nav_hits == 1);
  CHECK(q->nav_misses == 0);
  CHECK(q->nav_adj_hits == q->expansions);
  CHECK(q->nav_adj_misses == 0);
  CHECK(q->node_expand == 0);
  CHECK(q->setup == 8);
  CHECK(q->nav_bytes > 0);
  CHECK(q->code_bulk == 0);
  CHECK(q->code_blob == 0);
  CHECK(q->code_sql == 0);
  CHECK(q->blob_opens == 0);
  CHECK(q->blob_closes == 0);
  /* Zero new SQL, zero admission and zero reprepare-gated MEMUSED sample. */
  CHECK(m->after_finalize.prepares == 0);
  CHECK(m->after_finalize.finalizes == 0);
  CHECK(m->retained_before > 0);
  CHECK(m->retained_after == m->retained_before);
  CHECK(q->memused == 0);
  CHECK(q->stmt_hits > 0);
  CHECK(q->stmt_misses == 0);
  if (quantized) {
    CHECK(q->nav_slab_hits > 0);
    CHECK(q->nav_slab_misses == 0);
  } else {
    CHECK(q->nav_slab_hits == 0);
    CHECK(q->nav_slab_misses == 0);
  }
}

/* Phase-4 C3.6: the Debug force_nav_cache_off() hook takes the live entry,
 * drops it and runs Format 6's operation-local path, so the cache gauge starts
 * empty and no navigation-cache read is recorded. The window also arms
 * force_query_readers_off(), so it exercises exactly the per-query
 * prepare/finalize path: every retained slot is evicted first and nothing is
 * re-admitted. The caller must run this window right after a warm query so a
 * live entry exists to evict. */
static void check_nav_uncached(const KnnMeasurement *m) {
  const QueryCounters *q = &m->query;
  CHECK(q->nav_hits == 0);
  CHECK(q->nav_misses == 0);
  CHECK(q->nav_evictions == 1);
  CHECK(q->nav_bytes == 0);
  CHECK(q->nav_slab_hits == 0);
  CHECK(q->nav_slab_misses == 0);
  CHECK(q->nav_adj_hits == 0);
  CHECK(q->nav_adj_misses == 0);
  CHECK(q->setup == 9);
  CHECK(m->retained_before > 0);
  /* The bypass evicts exactly this table's retained slots, so the global gauge
   * falls and nothing is re-admitted; the conservation law accounts for every
   * evicted statement as a finalize. */
  CHECK(m->retained_after <= m->retained_before);
  CHECK(q->stmt_evictions >= 1);
  CHECK(q->stmt_misses == 0);
}

/* Asserts the Phase-4 route evidence and the D10 owner-visit identity on one
 * measured quantized success query. The host trace supplies total statement
 * executions; every other term is an exported Debug-only counter. */
static void check_c3_quantized_identity(const char *label,
                                        const KnnMeasurement *m,
                                        int quantized_kind,
                                        MeasuredRoute route) {
  const QueryCounters *q = &m->query;
  uint64_t terms = q->setup + q->expansions + q->scored + q->decision +
                   q->projection;
  uint64_t owner_visits = expected_owner_visits(q, m->k, 1, m->projected);
  uint64_t bound = rerank_bound(quantized_kind, m->k, m->l);
  report_nav_cache(label, route, m);
  check_statement_balance(label, route, m);
  CHECK(m->step_code == SQLITE_DONE);
  CHECK(m->rows == (size_t)m->k);
  CHECK(q->identity_3table == 0);
  CHECK(q->fallback_3table == 0);
  CHECK(q->scored > 0);
  CHECK(q->decision == (uint64_t)m->l);
  /* Lazy projection: zero COL_VECTOR reads unless the window selects it. */
  CHECK(q->projection == (m->projected ? (uint64_t)m->k : 0));
  CHECK(q->carry_admissions == 1);
  CHECK(q->carry_bytes > 0);
  /* Slot 1 is the three-table RerankPoint form on every quantized table. */
  CHECK(q->point_rerank_point == 1);
  CHECK(q->point_node_score == 0);
  /* The quantized route resolves the final answer through the bounded rerank,
   * so the carry resolves nothing and the run never exceeds R. */
  CHECK(q->carry_hits == 0);
  CHECK(q->rerank <= bound);
  CHECK(q->rerank > 0);
  /* Warm query #2 samples no MEMUSED at all; any other window stays bounded
   * and must sample once when it starts from an empty retained pool. */
  if (route == ROUTE_WARM) {
    CHECK(q->memused == 0);
  } else {
    CHECK(q->memused <= (uint64_t)MEMUSED_MAX_PER_QUERY);
    if (m->retained_before == 0) {
      CHECK(q->memused >= (uint64_t)MEMUSED_MIN_PER_QUERY);
    }
  }
  /* The D10 owner-visit identity is route-independent and must hold bit for
   * bit on the cold, warm, uncached and projected windows alike. */
  CHECK(q->last_query_visits == owner_visits);
  CHECK(m->last_search_l == (uint64_t)m->l);
  if (route == ROUTE_WARM) {
    check_nav_warm(m, 1);
    /* Format 6 scores through the pre-scored batch hook, so the host-observed
     * execution count stays bounded by the per-shape term count, and every
     * expansion not executed as NodeExpand is served from the adjacency cache. */
    CHECK(q->executions <= terms);
    CHECK(q->executions + q->nav_adj_hits >= q->setup + q->expansions);
  } else if (route == ROUTE_COLD) {
    check_nav_cold(m, 1);
    /* Cold populates the slabs lazily through the operation-local miss reader
     * and never bulk-loads the generation. */
    CHECK(q->nav_slab_misses > 0);
    CHECK(q->code_bulk == 0);
    CHECK(q->code_blob > 0);
    CHECK(q->code_sql == 0);
    CHECK(q->executions <= terms);
    CHECK(q->executions + q->nav_adj_hits >= q->setup + q->expansions);
  } else {
    check_nav_uncached(m);
    /* The uncached window is Format 6 exactly: no pragma statements, and the
     * pre-scored batch hook keeps the host-observed count inside the per-shape
     * term count while still covering every setup read and expansion. */
    CHECK(q->executions <= terms);
    CHECK(q->executions + q->nav_adj_hits >= q->setup + q->expansions);
    if (quantized_kind == 3) {
      /* SQ4 above the bulk threshold: the MemoizedBlob reader serves every
       * touched slab through one incremental-BLOB handle and never more than
       * once per slab. */
      CHECK(q->code_bulk == 0);
      CHECK(q->code_blob > 0);
      CHECK(q->code_blob <= (uint64_t)SQ4_CODE_SLABS);
      CHECK(q->code_sql == 0);
      CHECK(q->blob_opens == 1);
      CHECK(q->blob_closes == 1);
    } else {
      /* SQ8 below the bulk threshold: one in-operation bulk load, zero slab
       * reads. */
      CHECK(q->code_bulk == 1);
      CHECK(q->code_blob == 0);
      CHECK(q->code_sql == 0);
    }
  }
}

/* Asserts the Phase-4 route evidence and the C3 identity for the
 * quantization=none exact-FP32 route.
 *
 * quantization=none never reads a code slab. x_filter also runs the vector-less
 * QSLOT_CURRENT_VERIFY for the k winners (one charged visit each) and sets
 * current_verified_in_filter, so a projected window does not double-charge.
 * The host trace therefore counts:
 *   cold      setup == 9, executions == terms + 2 + k
 *   warm      setup == 8, executions + nav_cache_adj_hits == terms + 2 + k
 *   uncached  setup == 9, executions == terms + k
 * where the extra k is exactly the k QSLOT_CURRENT_VERIFY executions, and the
 * two cold/warm pragmas are the cache-key data_version/schema_version reads.
 */
static void check_c3_exact_identity(const char *label,
                                    const KnnMeasurement *m,
                                    MeasuredRoute route) {
  const QueryCounters *q = &m->query;
  uint64_t terms = q->setup + q->expansions + q->scored + q->decision +
                   q->projection;
  uint64_t owner_visits = expected_owner_visits(q, m->k, 0, m->projected);
  report_nav_cache(label, route, m);
  check_statement_balance(label, route, m);
  CHECK(m->step_code == SQLITE_DONE);
  CHECK(m->rows == (size_t)m->k);
  CHECK(q->identity_3table == 0);
  CHECK(q->fallback_3table == 0);
  CHECK(q->decision == (uint64_t)m->l);
  CHECK(q->projection == (m->projected ? (uint64_t)m->k : 0));
  CHECK(q->carry_admissions == 1);
  CHECK(q->carry_hits == (uint64_t)m->k);
  /* quantization=none prepares the two-table NodeScore form: no current join. */
  CHECK(q->point_node_score == 1);
  CHECK(q->point_rerank_point == 0);
  CHECK(q->rerank == 0);
  CHECK(q->rerank_point > 0);
  /* quantization=none traverses exact canonical FP32 vectors: zero code reads. */
  CHECK(q->code_bulk == 0);
  CHECK(q->code_blob == 0);
  CHECK(q->code_sql == 0);
  if (route == ROUTE_WARM) {
    CHECK(q->memused == 0);
  } else {
    CHECK(q->memused <= (uint64_t)MEMUSED_MAX_PER_QUERY);
    if (m->retained_before == 0) {
      CHECK(q->memused >= (uint64_t)MEMUSED_MIN_PER_QUERY);
    }
  }
  /* Lazy projection must not double-charge visits: the identity is 2*k on both
   * SELECT rowid, distance and SELECT rowid, embedding, distance. */
  CHECK(q->last_query_visits == owner_visits);
  CHECK(m->last_search_l == (uint64_t)m->l);
  if (route == ROUTE_WARM) {
    check_nav_warm(m, 0);
    /* Every projected row also runs one fast-path PRAGMA schema_version
     * execution, so the exact statement-count identity is pinned on the plain
     * SELECT rowid, distance window (D6.1) and only bounded when projected. */
    if (m->projected) {
      CHECK(q->executions + q->nav_adj_hits >= terms + 2);
    } else {
      CHECK(q->executions + q->nav_adj_hits == terms + 2 + (uint64_t)m->k);
    }
  } else if (route == ROUTE_COLD) {
    check_nav_cold(m, 0);
    if (m->projected) {
      CHECK(q->executions >= terms + 2);
    } else {
      CHECK(q->executions == terms + 2 + (uint64_t)m->k);
    }
  } else {
    check_nav_uncached(m);
    if (m->projected) {
      CHECK(q->executions >= terms);
    } else {
      CHECK(q->executions == terms + (uint64_t)m->k);
    }
  }
}

/* --- test body ------------------------------------------------------------ */

static int64_t create_and_publish_params(sqlite3 *db, const char *table,
                                         const char *options, int64_t rows,
                                         int dimension, const char *params,
                                         Candidate *candidate) {
  char ddl[768];
  int written = snprintf(
      ddl, sizeof(ddl),
      "CREATE VIRTUAL TABLE %s USING vectorlite(embedding float32[%d] "
      "l2,diskann(%s))",
      table, dimension, options);
  REQUIRE(written > 0 && (size_t)written < sizeof(ddl));
  printf("DDL %s\n", ddl);
  execute(db, ddl);
  populate(db, table, rows, dimension);
  REQUIRE(status_u64(db, table, "\"pending_count\":") == (uint64_t)rows);
  Candidate created = publish_index_params(db, table, params, rows);
  if (candidate != NULL) *candidate = created;
  return (int64_t)created.population;
}

static int64_t create_and_publish(sqlite3 *db, const char *table,
                                  const char *options, int64_t rows,
                                  int dimension, Candidate *candidate) {
  return create_and_publish_params(db, table, options, rows, dimension, "{}",
                                   candidate);
}

/* --- streaming code-store fixtures --------------------------------------- */

/* One cache_bytes candidate: creates, publishes and measures the 256 x 128 SQ8
 * fixture, reporting which code-access path the operation admitted. */
typedef struct StreamProbe {
  int ok;
  uint64_t bulk;
  uint64_t blob;
  uint64_t sql;
  uint64_t rerank;
  uint64_t opens;
  uint64_t closes;
  /* Phase-4 statement conservation for the same measured query window. */
  Counters statements_before;
  Counters statements_after;
  uint64_t retained_before;
  uint64_t retained_after;
  uint64_t stmt_evictions;
  /* Phase-3 navigation-cache evidence for the same measured query. */
  uint64_t nav_hits;
  uint64_t nav_misses;
  uint64_t nav_slab_misses;
  uint64_t nav_bytes;
  KnnList list;
} StreamProbe;

static int stream_probe_balanced(const StreamProbe *probe) {
  return probe->statements_after.prepares + probe->retained_before ==
         probe->statements_after.finalizes + probe->retained_after;
}

/* bypass_nav_cache arms the Debug force_nav_cache_off() hook so the probe keeps
 * observing Format 6's exact InMemory -> BlobStreaming -> SqlStreaming ladder;
 * it also arms force_query_readers_off() so the same window proves Format 6's
 * per-query prepare/finalize behaviour, while the 0 arm exercises the default
 * cached-lazy retained reader on the same fixture. */
static StreamProbe probe_stream_budget(sqlite3 *db, uint64_t cache_bytes,
                                       int force_blob_open_fail,
                                       int bypass_nav_cache) {
  StreamProbe probe;
  char options[OPTIONS_BYTES];
  char sql[256];
  QueryCounters before;
  QueryCounters after;
  uint64_t opens_before;
  uint64_t closes_before;
  sqlite3_stmt *statement = NULL;
  int rc;
  memset(&probe, 0, sizeof(probe));
  execute(db, "DROP TABLE IF EXISTS cs");
  int written = snprintf(options, sizeof(options), "%s%" PRIu64,
                         STREAM_OPTIONS_BASE, cache_bytes);
  REQUIRE(written > 0 && (size_t)written < sizeof(options));
  create_and_publish(db, STREAM_TABLE, options, STREAM_ROWS, STREAM_DIMENSION,
                     NULL);
  if (force_blob_open_fail) test_api.force_blob_open_fail();
  if (bypass_nav_cache) {
    test_api.force_nav_cache_off();
    test_api.force_query_readers_off();
  }
  before = read_query_counters();
  probe.statements_before = read_counters();
  probe.retained_before = test_api.query_stmt_retained();
  opens_before = test_api.blob_opens();
  closes_before = test_api.blob_closes();
  written = snprintf(sql, sizeof(sql),
                     "SELECT rowid,distance FROM %s WHERE knn_search(embedding,"
                     "knn_param(?1,%d,'{\"search_list_size\":%d}'))",
                     STREAM_TABLE, STREAM_K, STREAM_L);
  REQUIRE(written > 0 && (size_t)written < sizeof(sql));
  if (sqlite3_prepare_v2(db, sql, -1, &statement, NULL) != SQLITE_OK) {
    return probe;
  }
  if (sqlite3_bind_blob(statement, 1, stream_query_vector,
                        (int)((size_t)STREAM_DIMENSION * sizeof(float)),
                        SQLITE_STATIC) != SQLITE_OK) {
    sqlite3_finalize(statement);
    return probe;
  }
  while ((rc = sqlite3_step(statement)) == SQLITE_ROW) {
    if (probe.list.count < RESULT_SLOTS) {
      KnnResult *result = &probe.list.rows[probe.list.count];
      result->rowid = sqlite3_column_int64(statement, 0);
      result->distance = sqlite3_column_double(statement, 1);
      ++probe.list.count;
    }
  }
  if (sqlite3_finalize(statement) != SQLITE_OK) return probe;
  if (rc != SQLITE_DONE) return probe;
  after = read_query_counters();
  probe.statements_after = read_counters();
  probe.retained_after = test_api.query_stmt_retained();
  probe.stmt_evictions = after.stmt_evictions - before.stmt_evictions;
  probe.bulk = after.code_bulk - before.code_bulk;
  probe.blob = after.code_blob - before.code_blob;
  probe.sql = after.code_sql - before.code_sql;
  probe.rerank = after.rerank - before.rerank;
  probe.opens = test_api.blob_opens() - opens_before;
  probe.closes = test_api.blob_closes() - closes_before;
  probe.nav_hits = after.nav_hits - before.nav_hits;
  probe.nav_misses = after.nav_misses - before.nav_misses;
  probe.nav_slab_misses = after.nav_slab_misses - before.nav_slab_misses;
  /* The retained-byte gauge after the query (a snapshot, not a delta). */
  probe.nav_bytes = after.nav_bytes;
  probe.ok = 1;
  return probe;
}

static int stream_probe_identical(const StreamProbe *expected,
                                  const StreamProbe *actual) {
  return knn_lists_identical(&expected->list, &actual->list);
}

/* --- T5 cross-generation WAL publish and pinned-cursor gauge test --------- */

/* One file-backed WAL database with a reader connection and a writer/maintainer
 * connection. Gen 1 is built with an SQ4 override, a lazy-projection cursor is
 * pinned across the Gen 2 (quantization=none, raised degree) publish, and the
 * reader then proves the generation switch evicts the stale Gen-1 statement
 * pool and navigation entry, re-prepares Slot 0/Slot 1 with Gen 2's bounds and
 * two-table NodeScore shape, converges to 0-prepare warm hits, switches back to
 * a quantized generation, and closes with an exactly conserved global gauge. */
static void test_cross_generation_wal(const char *extension,
                                      const char *database) {
  char path[1024];
  char sql[512];
  Candidate gen1;
  Candidate gen2;
  Candidate gen3;
  sqlite3 *reader;
  sqlite3 *writer;
  sqlite3_stmt *cursor = NULL;
  KnnMeasurement gen1_cold;
  KnnMeasurement gen1_warm;
  KnnMeasurement gen1_projected;
  KnnMeasurement gen2_first;
  KnnMeasurement gen2_second;
  KnnMeasurement gen2_third;
  KnnMeasurement gen3_first;
  KnnMeasurement gen3_second;
  KnnMeasurement gen3_third;
  KnnList pinned;
  Counters pinned_before;
  Counters pinned_after;
  Counters close_before;
  Counters close_after;
  uint64_t pinned_retained_before;
  uint64_t pinned_retained_after;
  uint64_t close_retained_before;
  uint64_t close_retained_after;
  int64_t population;
  int pinned_step_code;
  int pinned_finalize_code;
  int written;
  int rc;

  memset(&pinned, 0, sizeof(pinned));
  written = snprintf(path, sizeof(path), "%s.wal", database);
  REQUIRE(written > 0 && (size_t)written < sizeof(path));
  reserve_database_file(path);
  reader = open_host(extension, path);
  writer = open_host(extension, path);
  /* WAL is what lets the writer publish while the reader's lazy-projection
   * cursor keeps its snapshot anchor open. Loading the extension reads the
   * database header on each connection, so both explicitly switch (and then
   * observe) the same persistent WAL mode. */
  execute(writer, "PRAGMA journal_mode=WAL");
  execute(reader, "PRAGMA journal_mode=WAL");
  {
    char *mode = query_text(writer, "PRAGMA journal_mode");
    REQUIRE(strcmp(mode, "wal") == 0);
    sqlite3_free(mode);
    mode = query_text(reader, "PRAGMA journal_mode");
    REQUIRE(strcmp(mode, "wal") == 0);
    sqlite3_free(mode);
  }
  test_api.reset_counters();
  REQUIRE(test_api.query_stmt_retained() == 0);

  /* --- Gen 1: the writer builds and publishes an SQ4 graph. --- */
  population = create_and_publish_params(writer, WAL_TABLE, WAL_OPTIONS,
                                         WAL_ROWS, WAL_DIMENSION,
                                         WAL_GEN1_PARAMS, &gen1);
  REQUIRE(population == WAL_ROWS);
  REQUIRE(gen1.effective_quantizer == 3);
  {
    char *json = status_json(writer, WAL_TABLE);
    CHECK(strstr(json, "\"published_config\":{") != NULL);
    CHECK(strstr(json, "\"degree\":8") != NULL);
    CHECK(strstr(json, "\"build_list_size\":24") != NULL);
    CHECK(strstr(json, "\"quantization\":\"sq4\"") != NULL);
    sqlite3_free(json);
  }
  printf("WAL_GEN1 table=%s rows=%" PRIu64
         " degree=8 build_list_size=24 quantization=sq4\n",
         WAL_TABLE, (uint64_t)population);

  /* Prime the reader's lazy vtab xConnect (the table was created by the other
   * connection) so the measured cold window starts on an already-open table
   * and the one-shot schema validation never skews its statement counts. */
  {
    char prime_sql[128];
    sqlite3_stmt *prime = NULL;
    int prime_rc;
    written = snprintf(prime_sql, sizeof(prime_sql),
                       "SELECT rowid FROM %s WHERE rowid=0", WAL_TABLE);
    REQUIRE(written > 0 && (size_t)written < sizeof(prime_sql));
    REQUIRE(sqlite3_prepare_v2(reader, prime_sql, -1, &prime, NULL) ==
            SQLITE_OK);
    while ((prime_rc = sqlite3_step(prime)) == SQLITE_ROW) {
    }
    REQUIRE(prime_rc == SQLITE_DONE);
    REQUIRE(sqlite3_finalize(prime) == SQLITE_OK);
  }

  /* --- Gen 1 on the reader: cold + warm quantized windows. The warm window
   * proves the retained pool and the three-table RerankPoint Slot-1 form. --- */
  gen1_cold = measure_knn_rows(reader, WAL_TABLE, WAL_K, WAL_L,
                               wal_query_vector, WAL_DIMENSION);
  gen1_warm = measure_knn_rows(reader, WAL_TABLE, WAL_K, WAL_L,
                               wal_query_vector, WAL_DIMENSION);
  check_c3_quantized_identity("wal-gen1-cold", &gen1_cold, 3, ROUTE_COLD);
  check_c3_quantized_identity("wal-gen1-warm", &gen1_warm, 3, ROUTE_WARM);
  CHECK(gen1_cold.rows == (size_t)WAL_K);
  CHECK(gen1_warm.rows == (size_t)WAL_K);
  /* degree=8 -> physical degree 10 -> a 40-byte adjacency bound. */
  CHECK(gen1_cold.node_bound_seen == 1);
  CHECK(gen1_cold.node_bound_bytes == 40);
  CHECK(knn_lists_identical(&gen1_cold.list, &gen1_warm.list));
  gen1_projected = measure_knn_projected(reader, WAL_TABLE, WAL_K, WAL_L,
                                         wal_query_vector, WAL_DIMENSION);
  CHECK(gen1_projected.step_code == SQLITE_DONE);
  CHECK(gen1_projected.rows == (size_t)WAL_K);
  CHECK(gen1_projected.query.projection == (uint64_t)WAL_K);
  CHECK(knn_lists_identical(&gen1_cold.list, &gen1_projected.list));
  check_statement_balance("wal-gen1-projected", ROUTE_WARM, &gen1_projected);
  printf("WAL_GEN1_QUERY cold_prepares=%" PRIu64 " warm_prepares=%" PRIu64
         " warm_rerank_point=%" PRIu64 " warm_node_score=%" PRIu64
         " warm_retained=%" PRIu64 " projected_rows=%zu projection=%" PRIu64
         " cold_node_bound=%" PRIu64 "\n",
         gen1_cold.after_finalize.prepares, gen1_warm.after_finalize.prepares,
         gen1_warm.query.point_rerank_point, gen1_warm.query.point_node_score,
         gen1_warm.retained_after, gen1_projected.rows,
         gen1_projected.query.projection, gen1_cold.node_bound_bytes);

  /* --- Pin a lazy-projection cursor on Gen 1: step exactly one row and keep
   * the cursor (and its snapshot anchor) open across the Gen 2 publish. The
   * host asks for distance before embedding here, so xColumn must resolve the
   * lazy COL_VECTOR projection independently of the column order. --- */
  written = snprintf(sql, sizeof(sql),
                     "SELECT rowid, distance, embedding FROM %s WHERE "
                     "knn_search(embedding, knn_param(?1,%d,"
                     "'{\"search_list_size\":%d}'))",
                     WAL_TABLE, WAL_K, WAL_L);
  REQUIRE(written > 0 && (size_t)written < sizeof(sql));
  test_api.reset_counters();
  pinned_before = read_counters();
  pinned_retained_before = test_api.query_stmt_retained();
  REQUIRE(sqlite3_prepare_v2(reader, sql, -1, &cursor, NULL) == SQLITE_OK);
  REQUIRE(sqlite3_bind_blob(cursor, 1, wal_query_vector,
                            (int)((size_t)WAL_DIMENSION * sizeof(float)),
                            SQLITE_STATIC) == SQLITE_OK);
  REQUIRE(sqlite3_step(cursor) == SQLITE_ROW);
  capture_projected_row_columns(cursor, 0, 1, 2, WAL_DIMENSION, &pinned);

  /* --- Gen 2: the writer publishes quantization=none at degree=32 while the
   * reader's cursor still holds its Gen-1 snapshot anchor. --- */
  gen2 = publish_index_params(writer, WAL_TABLE, WAL_GEN2_PARAMS, WAL_ROWS);
  REQUIRE(gen2.population == (uint64_t)WAL_ROWS);
  population = (int64_t)gen2.population;
  REQUIRE(gen2.effective_quantizer == 0);
  REQUIRE(gen2.code_row_count == 0);
  {
    char *json = status_json(writer, WAL_TABLE);
    CHECK(strstr(json, "\"degree\":32") != NULL);
    CHECK(strstr(json, "\"build_list_size\":48") != NULL);
    CHECK(strstr(json, "\"quantization\":\"none\"") != NULL);
    sqlite3_free(json);
  }
  printf("WAL_GEN2 table=%s rows=%" PRIu64
         " degree=32 build_list_size=48 quantization=none\n",
         WAL_TABLE, (uint64_t)population);

  /* --- Drain the pinned cursor: the remaining rows must still project their
   * Gen-1 canonical vectors byte for byte. --- */
  while ((rc = sqlite3_step(cursor)) == SQLITE_ROW) {
    capture_projected_row_columns(cursor, 0, 1, 2, WAL_DIMENSION, &pinned);
  }
  pinned_step_code = rc;
  pinned_finalize_code = sqlite3_finalize(cursor);
  pinned_after = read_counters();
  pinned_retained_after = test_api.query_stmt_retained();
  printf("WAL_PINNED rows=%zu step_code=%d finalize_code=%d prepares=%" PRIu64
         " finalizes=%" PRIu64 " retained_before=%" PRIu64
         " retained_after=%" PRIu64 " rows_equal_gen1=%d"
         " vectors_equal_gen1=%d\n",
         pinned.count, pinned_step_code, pinned_finalize_code,
         pinned_after.prepares - pinned_before.prepares,
         pinned_after.finalizes - pinned_before.finalizes,
         pinned_retained_before, pinned_retained_after,
         knn_lists_identical(&gen1_projected.list, &pinned),
         projected_vectors_identical(&gen1_projected.list, &pinned));
  CHECK(pinned.count == (size_t)WAL_K);
  CHECK(pinned_step_code == SQLITE_DONE);
  CHECK(pinned_finalize_code == SQLITE_OK);
  CHECK(pinned_retained_before > 0);
  CHECK(knn_lists_identical(&gen1_projected.list, &pinned));
  CHECK(projected_vectors_identical(&gen1_projected.list, &pinned));
  /* Exact conservation across the pinned window, which also spans the writer's
   * entire Gen-2 publication on the other connection. */
  CHECK(pinned_after.prepares - pinned_before.prepares +
            pinned_retained_before ==
        pinned_after.finalizes - pinned_before.finalizes +
            pinned_retained_after);

  /* --- Query 1 on Gen 2 observes the generation change: the stale Gen-1
   * QueryStatements and navigation entry are evicted, Slot 0 re-prepares with
   * Gen-2's adjacency bound and Slot 1 re-prepares as the two-table NodeScore
   * form (never the three-table RerankPoint form). --- */
  gen2_first = measure_knn_rows(reader, WAL_TABLE, WAL_K, WAL_L,
                                wal_query_vector, WAL_DIMENSION);
  check_c3_exact_identity("wal-gen2-q1", &gen2_first, ROUTE_COLD);
  CHECK(gen2_first.rows == (size_t)WAL_K);
  CHECK(gen2_first.query.stmt_evictions >= 1);
  CHECK(gen2_first.query.nav_evictions == 1);
  CHECK(gen2_first.query.point_node_score == 1);
  CHECK(gen2_first.query.point_rerank_point == 0);
  /* Slot 0 re-prepared with Gen-2's degree: 32 -> physical degree 41 -> 164. */
  CHECK(gen2_first.node_bound_seen == 1);
  CHECK(gen2_first.node_bound_bytes == 164);

  /* Query 2 finalizes nothing and re-admits the generation's metadata anchor
   * that Query 1's stale epoch lease had to release at close. */
  gen2_second = measure_knn_rows(reader, WAL_TABLE, WAL_K, WAL_L,
                                 wal_query_vector, WAL_DIMENSION);
  check_statement_balance("wal-gen2-q2", ROUTE_WARM, &gen2_second);
  CHECK(gen2_second.step_code == SQLITE_DONE);
  CHECK(gen2_second.rows == (size_t)WAL_K);
  CHECK(knn_lists_identical(&gen2_first.list, &gen2_second.list));
  CHECK(gen2_second.query.nav_hits == 1);
  CHECK(gen2_second.after_finalize.prepares >= 1);
  CHECK(gen2_second.query.stmt_misses >= 1);
  CHECK(gen2_second.retained_after > gen2_second.retained_before);
  CHECK(gen2_second.query.point_node_score == 1);
  CHECK(gen2_second.query.point_rerank_point == 0);

  /* Query 3 on Gen 2 is the 0-prepare retained warm hit. */
  gen2_third = measure_knn_rows(reader, WAL_TABLE, WAL_K, WAL_L,
                                wal_query_vector, WAL_DIMENSION);
  check_c3_exact_identity("wal-gen2-q3", &gen2_third, ROUTE_WARM);
  CHECK(gen2_third.rows == (size_t)WAL_K);
  CHECK(knn_lists_identical(&gen2_first.list, &gen2_third.list));
  printf("WAL_GEN2_QUERY q1_prepares=%" PRIu64 " q2_prepares=%" PRIu64
         " q3_prepares=%" PRIu64 " q1_evictions=%" PRIu64
         " q1_nav_evictions=%" PRIu64 " q1_node_score=%" PRIu64
         " q1_rerank_point=%" PRIu64 " q2_retained_before=%" PRIu64
         " q2_retained_after=%" PRIu64 " q3_retained=%" PRIu64 "\n",
         gen2_first.after_finalize.prepares, gen2_second.after_finalize.prepares,
         gen2_third.after_finalize.prepares, gen2_first.query.stmt_evictions,
         gen2_first.query.nav_evictions, gen2_first.query.point_node_score,
         gen2_first.query.point_rerank_point, gen2_second.retained_before,
         gen2_second.retained_after, gen2_third.retained_after);
  printf("WAL_GEN2_BOUND node_expand_adjacency_bytes=%" PRIu64 "\n",
         gen2_first.node_bound_bytes);

  /* --- Gen 3: switch back to a quantized graph at the declared degree. --- */
  gen3 = publish_index_params(writer, WAL_TABLE, WAL_GEN3_PARAMS, WAL_ROWS);
  REQUIRE(gen3.population == (uint64_t)WAL_ROWS);
  population = (int64_t)gen3.population;
  REQUIRE(gen3.effective_quantizer == 1);
  {
    char *json = status_json(writer, WAL_TABLE);
    CHECK(strstr(json, "\"degree\":16") != NULL);
    CHECK(strstr(json, "\"build_list_size\":32") != NULL);
    CHECK(strstr(json, "\"quantization\":\"sq8\"") != NULL);
    sqlite3_free(json);
  }
  printf("WAL_GEN3 table=%s rows=%" PRIu64
         " degree=16 build_list_size=32 quantization=sq8\n",
         WAL_TABLE, (uint64_t)population);

  gen3_first = measure_knn_rows(reader, WAL_TABLE, WAL_K, WAL_L,
                                wal_query_vector, WAL_DIMENSION);
  check_c3_quantized_identity("wal-gen3-q1", &gen3_first, 1, ROUTE_COLD);
  CHECK(gen3_first.rows == (size_t)WAL_K);
  CHECK(gen3_first.query.stmt_evictions >= 1);
  CHECK(gen3_first.query.nav_evictions == 1);
  CHECK(gen3_first.query.point_rerank_point == 1);
  CHECK(gen3_first.query.point_node_score == 0);
  /* Slot 0 switches back to the quantized generation: 16 -> 20 -> 80. */
  CHECK(gen3_first.node_bound_seen == 1);
  CHECK(gen3_first.node_bound_bytes == 80);

  gen3_second = measure_knn_rows(reader, WAL_TABLE, WAL_K, WAL_L,
                                 wal_query_vector, WAL_DIMENSION);
  check_statement_balance("wal-gen3-q2", ROUTE_WARM, &gen3_second);
  CHECK(gen3_second.step_code == SQLITE_DONE);
  CHECK(gen3_second.rows == (size_t)WAL_K);
  CHECK(knn_lists_identical(&gen3_first.list, &gen3_second.list));
  CHECK(gen3_second.query.nav_hits == 1);
  CHECK(gen3_second.after_finalize.prepares >= 1);
  CHECK(gen3_second.retained_after > gen3_second.retained_before);
  CHECK(gen3_second.query.point_rerank_point == 1);
  CHECK(gen3_second.query.point_node_score == 0);

  gen3_third = measure_knn_rows(reader, WAL_TABLE, WAL_K, WAL_L,
                                wal_query_vector, WAL_DIMENSION);
  check_c3_quantized_identity("wal-gen3-q3", &gen3_third, 1, ROUTE_WARM);
  CHECK(gen3_third.rows == (size_t)WAL_K);
  CHECK(knn_lists_identical(&gen3_first.list, &gen3_third.list));
  printf("WAL_GEN3_QUERY q1_prepares=%" PRIu64 " q2_prepares=%" PRIu64
         " q3_prepares=%" PRIu64 " q1_evictions=%" PRIu64
         " q1_nav_evictions=%" PRIu64 " q1_rerank_point=%" PRIu64
         " q1_node_score=%" PRIu64 " q3_retained=%" PRIu64 "\n",
         gen3_first.after_finalize.prepares, gen3_second.after_finalize.prepares,
         gen3_third.after_finalize.prepares, gen3_first.query.stmt_evictions,
         gen3_first.query.nav_evictions, gen3_first.query.point_rerank_point,
         gen3_first.query.point_node_score, gen3_third.retained_after);
  printf("WAL_GEN3_BOUND node_expand_adjacency_bytes=%" PRIu64 "\n",
         gen3_first.node_bound_bytes);

  /* --- Closing both connections must finalize every retained statement and
   * leave the global gauge exactly at zero. --- */
  close_retained_before = test_api.query_stmt_retained();
  close_before = read_counters();
  REQUIRE(sqlite3_close(reader) == SQLITE_OK);
  REQUIRE(sqlite3_close(writer) == SQLITE_OK);
  close_after = read_counters();
  close_retained_after = test_api.query_stmt_retained();
  printf("WAL_CLOSE_GAUGE prepares=%" PRIu64 " finalizes=%" PRIu64
         " retained_before=%" PRIu64 " retained_after=%" PRIu64
         " balanced=%d\n",
         close_after.prepares - close_before.prepares,
         close_after.finalizes - close_before.finalizes, close_retained_before,
         close_retained_after,
         close_after.prepares - close_before.prepares + close_retained_before ==
             close_after.finalizes - close_before.finalizes +
                 close_retained_after);
  CHECK(close_after.prepares - close_before.prepares + close_retained_before ==
        close_after.finalizes - close_before.finalizes + close_retained_after);
  CHECK(close_retained_after == 0);
  remove_database_files(path);
}

/* --- T5 oversized build-parameter payload tamper test -------------------- */

static void tamper_generation_column(sqlite3 *db, const char *table,
                                     const char *column, const char *payload,
                                     int payload_bytes) {
  char sql[512];
  sqlite3_stmt *statement = NULL;
  int written = snprintf(sql, sizeof(sql),
                         "UPDATE %s_diskann_generations SET %s=?1 "
                         "WHERE generation_id=1",
                         table, column);
  REQUIRE(written > 0 && (size_t)written < sizeof(sql));
  REQUIRE(sqlite3_prepare_v2(db, sql, -1, &statement, NULL) == SQLITE_OK);
  REQUIRE(sqlite3_bind_text(statement, 1, payload, payload_bytes,
                            SQLITE_STATIC) == SQLITE_OK);
  REQUIRE(sqlite3_step(statement) == SQLITE_DONE);
  REQUIRE(sqlite3_finalize(statement) == SQLITE_OK);
}

static void restore_generation_column(sqlite3 *db, const char *table,
                                      const char *column, int64_t value) {
  char sql[512];
  sqlite3_stmt *statement = NULL;
  int written = snprintf(sql, sizeof(sql),
                         "UPDATE %s_diskann_generations SET %s=?1 "
                         "WHERE generation_id=1",
                         table, column);
  REQUIRE(written > 0 && (size_t)written < sizeof(sql));
  REQUIRE(sqlite3_prepare_v2(db, sql, -1, &statement, NULL) == SQLITE_OK);
  REQUIRE(sqlite3_bind_int64(statement, 1, value) == SQLITE_OK);
  REQUIRE(sqlite3_step(statement) == SQLITE_DONE);
  REQUIRE(sqlite3_finalize(statement) == SQLITE_OK);
}

/* T5.5: a Format-7 generation whose degree, build_list_size, alpha_bits or
 * quantization column stores an oversized TEXT payload must fail closed as
 * SQLITE_CORRUPT, never SQLITE_TOOBIG, even when the reading connection lowers
 * SQLITE_LIMIT_LENGTH to 8 KiB. The four INTEGER-affinity columns are read
 * through the typeof pre-copy projection, so SQLite never materializes the
 * 2 MiB value and Rust rejects the SQL NULL projection as corruption. */
static void test_oversized_build_param_tamper(const char *extension,
                                              const char *database) {
  static const char *const columns[] = {"degree", "build_list_size",
                                        "alpha_bits", "quantization"};
  char path[1024];
  char sql[512];
  char type_sql[256];
  char *payload;
  int64_t original[4];
  sqlite3 *db;
  sqlite3 *raw;
  size_t index;
  int written;

  written = snprintf(path, sizeof(path), "%s.tamper", database);
  REQUIRE(written > 0 && (size_t)written < sizeof(path));
  reserve_database_file(path);
  db = open_host(extension, path);
  create_and_publish(db, TAMPER_TABLE, TAMPER_OPTIONS, TAMPER_ROWS, DIMENSION,
                     NULL);
  written = snprintf(sql, sizeof(sql),
                     "SELECT degree,build_list_size,alpha_bits,quantization "
                     "FROM %s_diskann_generations WHERE generation_id=1",
                     TAMPER_TABLE);
  REQUIRE(written > 0 && (size_t)written < sizeof(sql));
  {
    sqlite3_stmt *statement = NULL;
    REQUIRE(sqlite3_prepare_v2(db, sql, -1, &statement, NULL) == SQLITE_OK);
    REQUIRE(sqlite3_step(statement) == SQLITE_ROW);
    for (index = 0; index < 4; ++index) {
      REQUIRE(sqlite3_column_type(statement, (int)index) == SQLITE_INTEGER);
      original[index] = sqlite3_column_int64(statement, (int)index);
    }
    REQUIRE(sqlite3_step(statement) == SQLITE_DONE);
    REQUIRE(sqlite3_finalize(statement) == SQLITE_OK);
  }
  REQUIRE(sqlite3_close(db) == SQLITE_OK);

  payload = (char *)malloc((size_t)TAMPER_PAYLOAD_BYTES);
  REQUIRE(payload != NULL);
  memset(payload, 'A', (size_t)TAMPER_PAYLOAD_BYTES);

  for (index = 0; index < sizeof(columns) / sizeof(columns[0]); ++index) {
    ErrorProbe status_probe;
    ErrorProbe knn_probe;
    char *type;

    /* The tamper runs on a plain SQLite handle at the default length limit.
     * INTEGER affinity leaves a non-numeric 2 MiB TEXT payload as TEXT, and
     * ignore_check_constraints bypasses the range CHECK constraints. */
    REQUIRE(sqlite3_open(path, &raw) == SQLITE_OK);
    REQUIRE(sqlite3_extended_result_codes(raw, 1) == SQLITE_OK);
    execute(raw, "PRAGMA ignore_check_constraints=ON");
    tamper_generation_column(raw, TAMPER_TABLE, columns[index], payload,
                             TAMPER_PAYLOAD_BYTES);
    written = snprintf(type_sql, sizeof(type_sql),
                       "SELECT typeof(%s) FROM %s_diskann_generations "
                       "WHERE generation_id=1",
                       columns[index], TAMPER_TABLE);
    REQUIRE(written > 0 && (size_t)written < sizeof(type_sql));
    type = query_text(raw, type_sql);
    REQUIRE(strcmp(type, "text") == 0);
    sqlite3_free(type);
    REQUIRE(sqlite3_close(raw) == SQLITE_OK);

    /* Reopen with the tight length limit before any table read. */
    db = open_host(extension, path);
    REQUIRE(sqlite3_limit(db, SQLITE_LIMIT_LENGTH, TAMPER_LENGTH_LIMIT) >
            TAMPER_LENGTH_LIMIT);
    written = snprintf(sql, sizeof(sql),
                       "SELECT vectorlite_index_status('main','%s')",
                       TAMPER_TABLE);
    REQUIRE(written > 0 && (size_t)written < sizeof(sql));
    status_probe = probe_sql_error(db, sql, NULL, 0);
    knn_sql(sql, sizeof(sql), TAMPER_TABLE, TAMPER_K, TAMPER_L);
    knn_probe = probe_sql_error(db, sql, query_vector, DIMENSION);
    printf("TAMPER column=%s limit=%d status_step=%d status_primary=%d "
           "status_extended=%d status_rows=%zu knn_step=%d knn_primary=%d "
           "knn_extended=%d knn_rows=%zu message=\"%s\"\n",
           columns[index], TAMPER_LENGTH_LIMIT, status_probe.step_code,
           status_probe.primary_code, status_probe.extended_code,
           status_probe.rows, knn_probe.step_code, knn_probe.primary_code,
           knn_probe.extended_code, knn_probe.rows, knn_probe.message);
    CHECK((status_probe.step_code & 0xff) == SQLITE_CORRUPT);
    CHECK(status_probe.primary_code == SQLITE_CORRUPT);
    CHECK(status_probe.extended_code == SQLITE_CORRUPT);
    CHECK(status_probe.rows == 0);
    CHECK((status_probe.step_code & 0xff) != SQLITE_TOOBIG);
    CHECK((knn_probe.step_code & 0xff) == SQLITE_CORRUPT);
    CHECK(knn_probe.primary_code == SQLITE_CORRUPT);
    CHECK(knn_probe.extended_code == SQLITE_CORRUPT);
    CHECK(knn_probe.rows == 0);
    CHECK((knn_probe.step_code & 0xff) != SQLITE_TOOBIG);
    REQUIRE(sqlite3_close(db) == SQLITE_OK);

    /* Restore the legitimate value so the next column is tested alone. */
    REQUIRE(sqlite3_open(path, &raw) == SQLITE_OK);
    execute(raw, "PRAGMA ignore_check_constraints=ON");
    restore_generation_column(raw, TAMPER_TABLE, columns[index],
                              original[index]);
    REQUIRE(sqlite3_close(raw) == SQLITE_OK);
  }
  free(payload);

  /* Every restored column serves again, proving the failure was the payload. */
  db = open_host(extension, path);
  knn_sql(sql, sizeof(sql), TAMPER_TABLE, TAMPER_K, TAMPER_L);
  {
    ErrorProbe healthy = probe_sql_error(db, sql, query_vector, DIMENSION);
    printf("TAMPER_RESTORED step_code=%d rows=%zu\n", healthy.step_code,
           healthy.rows);
    CHECK(healthy.step_code == SQLITE_DONE);
    CHECK(healthy.rows == 1);
  }
  REQUIRE(sqlite3_close(db) == SQLITE_OK);
  remove_database_files(path);
}

/* --- main ----------------------------------------------------------------- */

int main(int argc, char **argv) {
  const char *extension;
  const char *database;
  sqlite3 *db;
  int64_t success_population;
  int64_t none_population;
  int64_t sq4_population;
  int64_t error_population;
  int64_t partial_population;
  int64_t fallback_population;
  int64_t reference_population;
  KnnMeasurement ok_cold_l10;
  KnnMeasurement ok_warm_l10;
  KnnMeasurement ok_uncached_l10;
  KnnMeasurement filtered_cold;
  KnnMeasurement filtered_warm;
  KnnMeasurement ok_cold_l100;
  KnnMeasurement ok_warm_l100;
  KnnMeasurement none_cold_l10;
  KnnMeasurement none_warm_l10;
  KnnMeasurement none_uncached_l10;
  KnnMeasurement none_cold_l100;
  KnnMeasurement none_warm_l100;
  KnnMeasurement sq4_cold_l10;
  KnnMeasurement sq4_warm_l10;
  KnnMeasurement sq4_uncached_l10;
  KnnMeasurement sq4_cold_l100;
  KnnMeasurement sq4_warm_l100;
  KnnMeasurement ok_proj_cold;
  KnnMeasurement ok_proj_warm;
  KnnMeasurement ok_proj_uncached;
  KnnMeasurement none_proj_cold;
  KnnMeasurement none_proj_warm;
  KnnMeasurement none_proj_uncached;
  KnnMeasurement construction_exact;
  KnnMeasurement construction_clean;
  KnnMeasurement invalidated_warm;
  KnnMeasurement invalidated;
  ErrorMeasurement forced;
  KnnMeasurement normal_result;
  KnnMeasurement demoted;
  KnnMeasurement recovered;
  KnnMeasurement construction_all;
  KnnMeasurement construction_identity;
  KnnMeasurement partial;
  KnnMeasurement fallback;
  KnnMeasurement reference;
  KnnMeasurement reference_warm;
  KnnMeasurement high_churn_cold;
  KnnMeasurement high_churn_warm;
  uint64_t high_churn_population;
  Candidate success_candidate;
  Candidate none_candidate;
  Candidate sq4_candidate;
  QueryCounters invalidation_before;
  Counters invalidation_statements;
  uint64_t invalidation_retained;
  uint64_t lifecycle_prepares;
  uint64_t lifecycle_finalizes;
  uint64_t lifecycle_retained;
  FILE *reserved;

  REQUIRE(argc == 3);
  extension = argv[1];
  database = argv[2];
  REQUIRE(database[0] == '/' || (strlen(database) > 2 && database[1] == ':'));
  reserved = fopen(database, "wx");
  REQUIRE(reserved != NULL);
  REQUIRE(fclose(reserved) == 0);

  REQUIRE(sqlite3_libversion_number() >= 3038000);
  printf("HOST sqlite=%s extension=%s database=%s\n", sqlite3_libversion(),
         extension, database);
  for (int index = 0; index < DIMENSION; ++index) {
    query_vector[index] = (float)cos((double)index * 0.25);
  }
  for (int index = 0; index < STREAM_DIMENSION; ++index) {
    stream_query_vector[index] = (float)cos((double)index * 0.125);
  }
  for (int index = 0; index < SQ4_DIMENSION; ++index) {
    sq4_query_vector[index] = (float)cos((double)index * 0.0625);
  }
  for (int index = 0; index < WAL_DIMENSION; ++index) {
    wal_query_vector[index] = (float)cos((double)index * 0.125);
  }

  db = open_host(extension, database);
  test_api = resolve_test_api(extension);
  success_population = create_and_publish(db, SUCCESS_TABLE, SUCCESS_OPTIONS,
                                          SUCCESS_ROWS, DIMENSION,
                                          &success_candidate);
  REQUIRE(success_population == SUCCESS_ROWS);
  printf("PUBLISHED table=%s rows=%" PRIu64 " quantizer=%" PRIu64
         " code_rows=%" PRIu64 " total_units=%" PRIu64 "\n",
         SUCCESS_TABLE, (uint64_t)success_population,
         success_candidate.effective_quantizer,
         success_candidate.code_row_count, success_candidate.total_units);
  /* dim 8 with quantization=auto resolves to the SQ8 plan. */
  REQUIRE(success_candidate.effective_quantizer == 1);
  REQUIRE(success_candidate.code_row_count ==
          success_candidate.total_units - success_candidate.node_count);

  none_population = create_and_publish(db, NONE_TABLE, NONE_OPTIONS,
                                       SUCCESS_ROWS, DIMENSION, &none_candidate);
  REQUIRE(none_population == SUCCESS_ROWS);
  printf("PUBLISHED table=%s rows=%" PRIu64 " quantizer=%" PRIu64
         " code_rows=%" PRIu64 "\n",
         NONE_TABLE, (uint64_t)none_population,
         none_candidate.effective_quantizer, none_candidate.code_row_count);
  /* quantization=none writes no code artifact at all. */
  REQUIRE(none_candidate.effective_quantizer == 0);
  REQUIRE(none_candidate.code_row_count == 0);
  REQUIRE(db != NULL);
  {
    char query[256];
    int written = snprintf(query, sizeof(query),
                           "SELECT count(*) FROM %s_diskann_generation_codes "
                           "WHERE generation_id=1",
                           NONE_TABLE);
    REQUIRE(written > 0 && (size_t)written < sizeof(query));
    REQUIRE(query_u64(db, query) == 0);
  }

  error_population = create_and_publish(db, FORCED_ERROR_TABLE,
                                        FORCED_ERROR_OPTIONS, FORCED_ERROR_ROWS,
                                        DIMENSION, NULL);
  REQUIRE(error_population == FORCED_ERROR_ROWS);
  printf("PUBLISHED table=%s rows=%" PRIu64 "\n", FORCED_ERROR_TABLE,
         (uint64_t)error_population);
  partial_population =
      create_and_publish(db, PARTIAL_ADMISSION_TABLE,
                         PARTIAL_ADMISSION_OPTIONS, PARTIAL_ADMISSION_ROWS,
                         DIMENSION, NULL);
  REQUIRE(partial_population == PARTIAL_ADMISSION_ROWS);
  printf("PUBLISHED table=%s rows=%" PRIu64 "\n", PARTIAL_ADMISSION_TABLE,
         (uint64_t)partial_population);
  fallback_population = create_and_publish(db, FALLBACK_TABLE, FALLBACK_OPTIONS,
                                           FALLBACK_ROWS, DIMENSION, NULL);
  REQUIRE(fallback_population == FALLBACK_ROWS);
  printf("PUBLISHED table=%s rows=%" PRIu64 " fallback_cache_bytes=%" PRIu64
         "\n",
         FALLBACK_TABLE, (uint64_t)fallback_population, FALLBACK_CACHE_BYTES);
  reference_population =
      create_and_publish(db, FALLBACK_REFERENCE_TABLE,
                         FALLBACK_REFERENCE_OPTIONS, FALLBACK_ROWS, DIMENSION,
                         NULL);
  REQUIRE(reference_population == FALLBACK_ROWS);
  printf("PUBLISHED table=%s rows=%" PRIu64 "\n", FALLBACK_REFERENCE_TABLE,
         (uint64_t)reference_population);
  /* Supported churn: ten application DELETEs on both twins. */
  churn_rows(db, FALLBACK_TABLE, FALLBACK_ROWS - 9, FALLBACK_ROWS);
  churn_rows(db, FALLBACK_REFERENCE_TABLE, FALLBACK_ROWS - 9, FALLBACK_ROWS);
  REQUIRE(status_u64(db, FALLBACK_TABLE, "\"eligible_count\":") ==
          (uint64_t)(FALLBACK_ROWS - 10));
  REQUIRE(status_u64(db, FALLBACK_REFERENCE_TABLE, "\"eligible_count\":") ==
          (uint64_t)(FALLBACK_ROWS - 10));
  REQUIRE(sqlite3_get_autocommit(db) != 0);
  /* H3: a 25,000-row generation with 22,000 retired rows keeps the fast graph
   * route and caches the dense bitmap across the warm query. */
  high_churn_population =
      create_and_publish(db, HIGH_CHURN_TABLE, HIGH_CHURN_OPTIONS,
                         HIGH_CHURN_ROWS, DIMENSION, NULL);
  REQUIRE(high_churn_population == HIGH_CHURN_ROWS);
  churn_rows(db, HIGH_CHURN_TABLE, HIGH_CHURN_ROWS - HIGH_CHURN_RETIRED + 1,
             HIGH_CHURN_ROWS);
  REQUIRE(status_u64(db, HIGH_CHURN_TABLE, "\"eligible_count\":") ==
          (uint64_t)(HIGH_CHURN_ROWS - HIGH_CHURN_RETIRED));
  REQUIRE(sqlite3_get_autocommit(db) != 0);

  /* --- Phase-4 C3, counts_ok (SQ8): cold query #1 on the freshly published
   * table, warm query #2 repeating the exact same (k, L) on the same connection,
   * the force_nav_cache_off() + force_query_readers_off() window that keeps
   * Format 6's InMemory bulk load and per-query prepare/finalize path covered,
   * and a second cold/warm pair at L=100. The uncached window drops the live
   * entry and every retained statement, so the following L=100 query starts
   * fully cold. --- */
  ok_cold_l10 = measure_knn_rows(db, SUCCESS_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                                 query_vector, DIMENSION);
  ok_warm_l10 = measure_knn_rows(db, SUCCESS_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                                 query_vector, DIMENSION);
  test_api.force_query_readers_off();
  test_api.force_nav_cache_off();
  ok_uncached_l10 = measure_knn_rows(db, SUCCESS_TABLE, SUCCESS_K,
                                     SUCCESS_LOW_L, query_vector, DIMENSION);
  ok_cold_l100 = measure_knn_rows(db, SUCCESS_TABLE, SUCCESS_K,
                                  SUCCESS_HIGH_L, query_vector, DIMENSION);
  ok_warm_l100 = measure_knn_rows(db, SUCCESS_TABLE, SUCCESS_K,
                                  SUCCESS_HIGH_L, query_vector, DIMENSION);
  printf("SQL_L10 %s\n", ok_cold_l10.sql);
  printf("SQL_L100 %s\n", ok_cold_l100.sql);
  printf("MEASURED_L10 prepares=%" PRIu64 " finalizes=%" PRIu64
         " rows=%zu last_search_l=%" PRIu64 " reader_executions_delta=%" PRIu64
         " memused=%" PRIu64 " rerank_reads=%" PRIu64 " code_bulk=%" PRIu64
         "\n",
         ok_cold_l10.after_finalize.prepares,
         ok_cold_l10.after_finalize.finalizes, ok_cold_l10.rows,
         ok_cold_l10.last_search_l, ok_cold_l10.reader_executions_delta,
         ok_cold_l10.query.memused, ok_cold_l10.query.rerank,
         ok_cold_l10.query.code_bulk);
  printf("MEASURED_L100 prepares=%" PRIu64 " finalizes=%" PRIu64
         " rows=%zu last_search_l=%" PRIu64 " reader_executions_delta=%" PRIu64
         " memused=%" PRIu64 " rerank_reads=%" PRIu64 " code_bulk=%" PRIu64
         "\n",
         ok_cold_l100.after_finalize.prepares,
         ok_cold_l100.after_finalize.finalizes, ok_cold_l100.rows,
         ok_cold_l100.last_search_l, ok_cold_l100.reader_executions_delta,
         ok_cold_l100.query.memused, ok_cold_l100.query.rerank,
         ok_cold_l100.query.code_bulk);
  CHECK(ok_cold_l10.rows == (size_t)SUCCESS_K);
  CHECK(ok_warm_l10.rows == (size_t)SUCCESS_K);
  CHECK(ok_uncached_l10.rows == (size_t)SUCCESS_K);
  CHECK(ok_cold_l100.rows == (size_t)SUCCESS_K);
  CHECK(ok_warm_l100.rows == (size_t)SUCCESS_K);
  /* The coldest retained window prepares the setup + route readers + Tier-B
   * statements; the forced-uncached window evicts everything first, so both
   * stay inside the absolute limit while the warm retained hit prepares zero. */
  CHECK(ok_cold_l10.after_finalize.prepares <= PREPARE_LIMIT);
  CHECK(ok_cold_l100.after_finalize.prepares <= PREPARE_LIMIT);
  CHECK(ok_warm_l10.after_finalize.prepares == 0);
  CHECK(ok_warm_l100.after_finalize.prepares == 0);
  /* The forced-uncached window runs the per-use Format-6 path, so it prepares
   * once per executed reader rather than once per retained slot. */
  CHECK(ok_uncached_l10.after_finalize.prepares > 0);
  CHECK(ok_uncached_l10.query.stmt_evictions == 1);
  CHECK(ok_cold_l10.last_search_l == (uint64_t)SUCCESS_LOW_L);
  CHECK(ok_cold_l100.last_search_l == (uint64_t)SUCCESS_HIGH_L);
  CHECK(ok_cold_l10.reader_executions_delta > 0);
  CHECK(ok_cold_l100.reader_executions_delta > 0);
  CHECK(test_api.reader_executions() > 0);
  /* Format 6 scores quantized neighbours through score_vectors_batch instead of
   * the Format-5 with_vectors_batch override, so the per-shape reader execution
   * counters (NodeExpand / RerankPoint / NodeIdentity) are the mechanism proof.
   * Cold executes NodeExpand; warm resolves every expansion from AdjCache. */
  CHECK(ok_cold_l10.query.node_expand > 0);
  CHECK(ok_cold_l100.query.node_expand > 0);
  CHECK(ok_uncached_l10.query.code_bulk == 1);
  check_c3_quantized_identity("ok-cold-L10", &ok_cold_l10, 1, ROUTE_COLD);
  check_c3_quantized_identity("ok-warm-L10", &ok_warm_l10, 1, ROUTE_WARM);
  check_c3_quantized_identity("ok-uncached-L10", &ok_uncached_l10, 1,
                              ROUTE_UNCACHED);
  check_c3_quantized_identity("ok-cold-L100", &ok_cold_l100, 1, ROUTE_COLD);
  check_c3_quantized_identity("ok-warm-L100", &ok_warm_l100, 1, ROUTE_WARM);
  /* 0-ULP parity: the warm entry and the uncached Format-6 path both return the
   * exact rowids, order and distance bits the cold query returned. */
  CHECK(knn_lists_identical(&ok_cold_l10.list, &ok_warm_l10.list));
  CHECK(knn_lists_identical(&ok_cold_l10.list, &ok_uncached_l10.list));
  CHECK(knn_lists_identical(&ok_cold_l100.list, &ok_warm_l100.list));

  /* --- H2 lazy RowidMap: a 1,000-id rowid IN filter on the 10,000-row SQ8
   * fixture is above the 512-id exact cutoff, so the quantized graph route runs.
   * The cold window loads the dense map once; the warm repeat answers every
   * per-candidate filter check in RAM, leaving only the two frozen-root
   * NodeIdentity reads. --- */
  filtered_cold = measure_filtered_rows(db, SUCCESS_TABLE, SUCCESS_K,
                                        SUCCESS_LOW_L, query_vector, DIMENSION,
                                        1, 1000);
  filtered_warm = measure_filtered_rows(db, SUCCESS_TABLE, SUCCESS_K,
                                        SUCCESS_LOW_L, query_vector, DIMENSION,
                                        1, 1000);
  printf("MEASURED_FILTERED cold_rows=%zu cold_map_loads=%" PRIu64
         " cold_map_hits=%" PRIu64 " cold_node_identity=%" PRIu64
         " warm_rows=%zu warm_map_loads=%" PRIu64 " warm_map_hits=%" PRIu64
         " warm_node_identity=%" PRIu64 " warm_prepares=%" PRIu64
         " warm_finalizes=%" PRIu64 " rows_equal=%d\n",
         filtered_cold.rows, filtered_cold.query.rowid_map_loads,
         filtered_cold.query.rowid_map_hits,
         filtered_cold.query.node_identity, filtered_warm.rows,
         filtered_warm.query.rowid_map_loads, filtered_warm.query.rowid_map_hits,
         filtered_warm.query.node_identity,
         filtered_warm.after_finalize.prepares,
         filtered_warm.after_finalize.finalizes,
         knn_lists_identical(&filtered_cold.list, &filtered_warm.list));
  CHECK(filtered_cold.step_code == SQLITE_DONE);
  CHECK(filtered_warm.step_code == SQLITE_DONE);
  CHECK(filtered_cold.rows == (size_t)SUCCESS_K);
  CHECK(filtered_warm.rows == (size_t)SUCCESS_K);
  CHECK(knn_lists_identical(&filtered_cold.list, &filtered_warm.list));
  check_statement_balance("filtered-cold", ROUTE_COLD, &filtered_cold);
  check_statement_balance("filtered-warm", ROUTE_WARM, &filtered_warm);
  CHECK(filtered_cold.query.rowid_map_loads == 1);
  CHECK(filtered_cold.query.rowid_map_hits == 1);
  CHECK(filtered_warm.query.rowid_map_loads == 0);
  CHECK(filtered_warm.query.rowid_map_hits == 1);
  CHECK(filtered_warm.query.node_identity == 2);
  CHECK(filtered_warm.after_finalize.prepares == 0);
  CHECK(filtered_warm.after_finalize.finalizes == 0);

  /* --- T4(c) mixed exact_route + graph workload: an exact `rowid = ?` query
   * leases the resident entry, keeps it when the key matches and it fits the
   * exact envelope, and therefore commits it back. The entry is never evicted
   * (nav_evictions == 0, nav_bytes > 0) and the next graph query is still a warm
   * hit with bit-identical rows and a conserved statement window. The uncached
   * exact window that precedes the warm graph window is the 0-ULP reference, and
   * its forced hooks also drop the entry the previous filtered window left, so
   * this block starts from a known-cold table. --- */
  {
    KnnMeasurement exact_reference;
    KnnMeasurement mixed_graph_cold;
    KnnMeasurement mixed_exact;
    KnnMeasurement mixed_graph_warm;
    static char mixed_exact_sql[512];
    MeasureSpec spec;
    int written;

    test_api.force_query_readers_off();
    test_api.force_nav_cache_off();
    written = snprintf(mixed_exact_sql, sizeof(mixed_exact_sql),
                       "SELECT rowid, embedding, distance FROM %s WHERE "
                       "rowid=7 AND knn_search(embedding, "
                       "knn_param(?1,%d,'{\"search_list_size\":%d}'))",
                       SUCCESS_TABLE, SUCCESS_K, SUCCESS_LOW_L);
    REQUIRE(written > 0 && (size_t)written < sizeof(mixed_exact_sql));
    memset(&spec, 0, sizeof(spec));
    spec.k = SUCCESS_K;
    spec.l = SUCCESS_LOW_L;
    spec.vector = query_vector;
    spec.dimension = DIMENSION;
    spec.reset = 1;
    spec.projected = 1;
    spec.sql_override = mixed_exact_sql;
    exact_reference = measure_knn_window(db, SUCCESS_TABLE, spec);
    mixed_graph_cold = measure_knn_rows(db, SUCCESS_TABLE, SUCCESS_K,
                                        SUCCESS_LOW_L, query_vector, DIMENSION);
    mixed_exact = measure_knn_window(db, SUCCESS_TABLE, spec);
    mixed_graph_warm = measure_knn_rows(db, SUCCESS_TABLE, SUCCESS_K,
                                        SUCCESS_LOW_L, query_vector, DIMENSION);
    printf("MEASURED_MIXED_EXACT cold_nav_misses=%" PRIu64
           " cold_nav_bytes=%" PRIu64 " exact_rows=%zu"
           " exact_projection=%" PRIu64 " exact_nav_hits=%" PRIu64
           " exact_nav_misses=%" PRIu64 " exact_nav_evictions=%" PRIu64
           " exact_nav_bytes=%" PRIu64 " warm_nav_hits=%" PRIu64
           " warm_nav_misses=%" PRIu64 " warm_nav_bytes=%" PRIu64
           " rows_equal=%d exact_equal_ref=%d\n",
           mixed_graph_cold.query.nav_misses,
           mixed_graph_cold.query.nav_bytes, mixed_exact.rows,
           mixed_exact.query.projection, mixed_exact.query.nav_hits,
           mixed_exact.query.nav_misses, mixed_exact.query.nav_evictions,
           mixed_exact.query.nav_bytes, mixed_graph_warm.query.nav_hits,
           mixed_graph_warm.query.nav_misses, mixed_graph_warm.query.nav_bytes,
           knn_lists_identical(&mixed_graph_cold.list, &mixed_graph_warm.list),
           knn_lists_identical(&exact_reference.list, &mixed_exact.list));
    CHECK(exact_reference.step_code == SQLITE_DONE);
    CHECK(exact_reference.rows == 1);
    CHECK(mixed_graph_cold.step_code == SQLITE_DONE);
    CHECK(mixed_graph_cold.query.nav_misses == 1);
    CHECK(mixed_graph_cold.query.nav_bytes > 0);
    /* The exact route preserved the resident entry: no eviction at all. */
    CHECK(mixed_exact.step_code == SQLITE_DONE);
    CHECK(mixed_exact.rows == 1);
    CHECK(mixed_exact.list.count == 1);
    CHECK(mixed_exact.list.rows[0].rowid == 7);
    CHECK(mixed_exact.list.rows[0].vector_bytes ==
          (size_t)DIMENSION * sizeof(float));
    CHECK(mixed_exact.query.projection == 1);
    CHECK(mixed_exact.query.nav_hits == 0);
    CHECK(mixed_exact.query.nav_misses == 0);
    CHECK(mixed_exact.query.nav_evictions == 0);
    CHECK(mixed_exact.query.nav_bytes > 0);
    check_statement_balance("mixed-exact-route", ROUTE_COLD, &mixed_exact);
    CHECK(knn_lists_identical(&exact_reference.list, &mixed_exact.list));
    CHECK(projected_vectors_identical(&exact_reference.list,
                                      &mixed_exact.list));
    /* The next graph query is still a warm hit on the preserved entry. */
    CHECK(mixed_graph_warm.step_code == SQLITE_DONE);
    CHECK(mixed_graph_warm.rows == (size_t)SUCCESS_K);
    CHECK(mixed_graph_warm.query.nav_hits == 1);
    CHECK(mixed_graph_warm.query.nav_misses == 0);
    CHECK(mixed_graph_warm.query.nav_bytes > 0);
    check_statement_balance("mixed-graph-warm", ROUTE_WARM, &mixed_graph_warm);
    CHECK(knn_lists_identical(&mixed_graph_cold.list,
                              &mixed_graph_warm.list));
  }

  /* --- Phase-4 C3.3, counts_ok projected query: SELECT rowid, embedding,
   * distance forces the lazy x_column(COL_VECTOR) ExactPoint path. The uncached
   * window (both Debug hooks) is the byte-for-byte Format-6 reference; the cold
   * re-run repopulates the retained pool and the warm repeat must run ExactPoint
   * from the retained QueryStatements with zero prepares and zero MEMUSED. --- */
  test_api.force_query_readers_off();
  test_api.force_nav_cache_off();
  ok_proj_uncached =
      measure_knn_projected(db, SUCCESS_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                            query_vector, DIMENSION);
  ok_proj_cold = measure_knn_projected(db, SUCCESS_TABLE, SUCCESS_K,
                                       SUCCESS_LOW_L, query_vector, DIMENSION);
  ok_proj_warm = measure_knn_projected(db, SUCCESS_TABLE, SUCCESS_K,
                                       SUCCESS_LOW_L, query_vector, DIMENSION);
  printf("SQL_PROJECTED %s\n", ok_proj_cold.sql);
  printf("MEASURED_PROJECTED_L10 cold_prepares=%" PRIu64
         " warm_prepares=%" PRIu64 " warm_finalizes=%" PRIu64
         " warm_memused=%" PRIu64 " warm_retained=%" PRIu64
         " cold_projection=%" PRIu64 " warm_projection=%" PRIu64 "\n",
         ok_proj_cold.after_finalize.prepares,
         ok_proj_warm.after_finalize.prepares,
         ok_proj_warm.after_finalize.finalizes, ok_proj_warm.query.memused,
         ok_proj_warm.retained_after, ok_proj_cold.query.projection,
         ok_proj_warm.query.projection);
  CHECK(ok_proj_uncached.step_code == SQLITE_DONE);
  CHECK(ok_proj_cold.step_code == SQLITE_DONE);
  CHECK(ok_proj_warm.step_code == SQLITE_DONE);
  CHECK(ok_proj_uncached.rows == (size_t)SUCCESS_K);
  CHECK(ok_proj_cold.rows == (size_t)SUCCESS_K);
  CHECK(ok_proj_warm.rows == (size_t)SUCCESS_K);
  /* The projected rows are the same rowids and 0-ULP distances as the plain
   * window, and every projected vector is byte-identical to the uncached
   * Format-6 run. */
  CHECK(knn_lists_identical(&ok_cold_l10.list, &ok_proj_cold.list));
  CHECK(knn_lists_identical(&ok_cold_l10.list, &ok_proj_warm.list));
  CHECK(projected_vectors_identical(&ok_proj_uncached.list,
                                    &ok_proj_cold.list));
  CHECK(projected_vectors_identical(&ok_proj_uncached.list,
                                    &ok_proj_warm.list));
  check_c3_quantized_identity("ok-proj-uncached-L10", &ok_proj_uncached, 1,
                              ROUTE_UNCACHED);
  check_c3_quantized_identity("ok-proj-cold-L10", &ok_proj_cold, 1, ROUTE_COLD);
  check_c3_quantized_identity("ok-proj-warm-L10", &ok_proj_warm, 1, ROUTE_WARM);
  CHECK(ok_proj_warm.after_finalize.prepares == 0);
  CHECK(ok_proj_warm.after_finalize.finalizes == 0);
  CHECK(ok_proj_warm.retained_after == ok_proj_warm.retained_before);
  CHECK(ok_proj_warm.query.memused == 0);
  CHECK(ok_proj_warm.query.projection == (uint64_t)SUCCESS_K);

  /* --- Phase-3 C3, counts_none: the same cold/warm/uncached windows on the
   * exact-FP32 route. The table stores no code artifact, so the only statement
   * difference is the two cache-key pragmas counted in executions. --- */
  none_cold_l10 = measure_knn_rows(db, NONE_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                                   query_vector, DIMENSION);
  none_warm_l10 = measure_knn_rows(db, NONE_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                                   query_vector, DIMENSION);
  test_api.force_query_readers_off();
  test_api.force_nav_cache_off();
  none_uncached_l10 = measure_knn_rows(db, NONE_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                                       query_vector, DIMENSION);
  none_cold_l100 = measure_knn_rows(db, NONE_TABLE, SUCCESS_K, SUCCESS_HIGH_L,
                                    query_vector, DIMENSION);
  none_warm_l100 = measure_knn_rows(db, NONE_TABLE, SUCCESS_K, SUCCESS_HIGH_L,
                                    query_vector, DIMENSION);
  check_c3_exact_identity("none-cold-L10", &none_cold_l10, ROUTE_COLD);
  check_c3_exact_identity("none-warm-L10", &none_warm_l10, ROUTE_WARM);
  check_c3_exact_identity("none-uncached-L10", &none_uncached_l10,
                          ROUTE_UNCACHED);
  check_c3_exact_identity("none-cold-L100", &none_cold_l100, ROUTE_COLD);
  check_c3_exact_identity("none-warm-L100", &none_warm_l100, ROUTE_WARM);
  CHECK(knn_lists_identical(&none_cold_l10.list, &none_warm_l10.list));
  CHECK(knn_lists_identical(&none_cold_l10.list, &none_uncached_l10.list));
  CHECK(knn_lists_identical(&none_cold_l100.list, &none_warm_l100.list));

  /* --- Phase-4 C3.3, counts_none projected query: x_filter already verified
   * the k winners through QSLOT_CURRENT_VERIFY (one charged visit each), so
   * x_column must add zero visits and the identity stays 2*k. The vectors are
   * byte-identical to the uncached reference and the warm repeat prepares
   * nothing. --- */
  test_api.force_query_readers_off();
  test_api.force_nav_cache_off();
  none_proj_uncached =
      measure_knn_projected(db, NONE_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                            query_vector, DIMENSION);
  none_proj_cold = measure_knn_projected(db, NONE_TABLE, SUCCESS_K,
                                         SUCCESS_LOW_L, query_vector, DIMENSION);
  none_proj_warm = measure_knn_projected(db, NONE_TABLE, SUCCESS_K,
                                         SUCCESS_LOW_L, query_vector, DIMENSION);
  printf("SQL_PROJECTED_NONE %s\n", none_proj_cold.sql);
  printf("MEASURED_PROJECTED_NONE cold_prepares=%" PRIu64
         " warm_prepares=%" PRIu64 " warm_finalizes=%" PRIu64
         " warm_memused=%" PRIu64 " cold_projection=%" PRIu64
         " warm_projection=%" PRIu64 " cold_visits=%" PRIu64
         " warm_visits=%" PRIu64 "\n",
         none_proj_cold.after_finalize.prepares,
         none_proj_warm.after_finalize.prepares,
         none_proj_warm.after_finalize.finalizes, none_proj_warm.query.memused,
         none_proj_cold.query.projection, none_proj_warm.query.projection,
         none_proj_cold.query.last_query_visits,
         none_proj_warm.query.last_query_visits);
  CHECK(none_proj_uncached.step_code == SQLITE_DONE);
  CHECK(none_proj_cold.step_code == SQLITE_DONE);
  CHECK(none_proj_warm.step_code == SQLITE_DONE);
  CHECK(none_proj_uncached.rows == (size_t)SUCCESS_K);
  CHECK(none_proj_cold.rows == (size_t)SUCCESS_K);
  CHECK(none_proj_warm.rows == (size_t)SUCCESS_K);
  CHECK(knn_lists_identical(&none_cold_l10.list, &none_proj_cold.list));
  CHECK(knn_lists_identical(&none_cold_l10.list, &none_proj_warm.list));
  CHECK(projected_vectors_identical(&none_proj_uncached.list,
                                    &none_proj_cold.list));
  CHECK(projected_vectors_identical(&none_proj_uncached.list,
                                    &none_proj_warm.list));
  check_c3_exact_identity("none-proj-uncached-L10", &none_proj_uncached,
                          ROUTE_UNCACHED);
  check_c3_exact_identity("none-proj-cold-L10", &none_proj_cold, ROUTE_COLD);
  check_c3_exact_identity("none-proj-warm-L10", &none_proj_warm, ROUTE_WARM);
  CHECK(none_proj_cold.query.projection == (uint64_t)SUCCESS_K);
  CHECK(none_proj_warm.query.projection == (uint64_t)SUCCESS_K);
  CHECK(none_proj_warm.after_finalize.prepares == 0);
  CHECK(none_proj_warm.after_finalize.finalizes == 0);
  CHECK(none_proj_warm.query.memused == 0);

  /* --- SQ4 + MemoizedBlob: 1,050 x 3,000D resolves to the SQ4 plan with
   * 1,575,000 total code bytes, which is above the 1,500,000 bulk threshold, so
   * the operation admits the lazy memoized incremental-BLOB reader. --- */
  sq4_population = create_and_publish(db, SQ4_TABLE, SQ4_OPTIONS, SQ4_ROWS,
                                      SQ4_DIMENSION, &sq4_candidate);
  REQUIRE(sq4_population == SQ4_ROWS);
  printf("PUBLISHED table=%s rows=%" PRIu64 " quantizer=%" PRIu64
         " code_rows=%" PRIu64 " total_units=%" PRIu64 "\n",
         SQ4_TABLE, (uint64_t)sq4_population, sq4_candidate.effective_quantizer,
         sq4_candidate.code_row_count, sq4_candidate.total_units);
  /* effective_kind 3 is SQ4; the plan is header + 4 param chunks + 525 slabs. */
  REQUIRE(sq4_candidate.effective_quantizer == 3);
  REQUIRE(sq4_candidate.code_row_count == 1 + 4 + (uint64_t)SQ4_CODE_SLABS);
  /* --- Phase-3 C3 on the SQ4 plan: the same cold/warm/uncached windows. The
   * uncached window is Format 6's MemoizedBlob reader (the generation's 1,575,000
   * code bytes are above the 1,500,000 bulk threshold), while the cold and warm
   * windows serve the same slabs from SlabCache. --- */
  sq4_cold_l10 = measure_knn_rows(db, SQ4_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                                  sq4_query_vector, SQ4_DIMENSION);
  sq4_warm_l10 = measure_knn_rows(db, SQ4_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                                  sq4_query_vector, SQ4_DIMENSION);
  test_api.force_query_readers_off();
  test_api.force_nav_cache_off();
  sq4_uncached_l10 = measure_knn_rows(db, SQ4_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                                      sq4_query_vector, SQ4_DIMENSION);
  sq4_cold_l100 = measure_knn_rows(db, SQ4_TABLE, SUCCESS_K, SUCCESS_HIGH_L,
                                   sq4_query_vector, SQ4_DIMENSION);
  sq4_warm_l100 = measure_knn_rows(db, SQ4_TABLE, SUCCESS_K, SUCCESS_HIGH_L,
                                   sq4_query_vector, SQ4_DIMENSION);
  printf("MEASURED_SQ4_L10 rows=%zu prepares=%" PRIu64 " finalizes=%" PRIu64
         " rerank_reads=%" PRIu64 " code_bulk=%" PRIu64 " code_blob=%" PRIu64
         " code_sql=%" PRIu64 " blob_opens=%" PRIu64 " blob_closes=%" PRIu64
         " nav_hits=%" PRIu64 " nav_misses=%" PRIu64 "\n",
         sq4_cold_l10.rows, sq4_cold_l10.after_finalize.prepares,
         sq4_cold_l10.after_finalize.finalizes, sq4_cold_l10.query.rerank,
         sq4_cold_l10.query.code_bulk, sq4_cold_l10.query.code_blob,
         sq4_cold_l10.query.code_sql, sq4_cold_l10.query.blob_opens,
         sq4_cold_l10.query.blob_closes, sq4_cold_l10.query.nav_hits,
         sq4_cold_l10.query.nav_misses);
  printf("MEASURED_SQ4_L100 rows=%zu prepares=%" PRIu64 " finalizes=%" PRIu64
         " rerank_reads=%" PRIu64 " code_bulk=%" PRIu64 " code_blob=%" PRIu64
         " code_sql=%" PRIu64 " blob_opens=%" PRIu64 " blob_closes=%" PRIu64
         " nav_hits=%" PRIu64 " nav_misses=%" PRIu64 "\n",
         sq4_cold_l100.rows, sq4_cold_l100.after_finalize.prepares,
         sq4_cold_l100.after_finalize.finalizes, sq4_cold_l100.query.rerank,
         sq4_cold_l100.query.code_bulk, sq4_cold_l100.query.code_blob,
         sq4_cold_l100.query.code_sql, sq4_cold_l100.query.blob_opens,
         sq4_cold_l100.query.blob_closes, sq4_cold_l100.query.nav_hits,
         sq4_cold_l100.query.nav_misses);
  printf("MEASURED_SQ4_UNCACHED rows=%zu code_bulk=%" PRIu64 " code_blob=%" PRIu64
         " code_sql=%" PRIu64 " blob_opens=%" PRIu64 " blob_closes=%" PRIu64
         " nav_hits=%" PRIu64 " nav_misses=%" PRIu64 " nav_bytes=%" PRIu64
         "\n",
         sq4_uncached_l10.rows, sq4_uncached_l10.query.code_bulk,
         sq4_uncached_l10.query.code_blob, sq4_uncached_l10.query.code_sql,
         sq4_uncached_l10.query.blob_opens, sq4_uncached_l10.query.blob_closes,
         sq4_uncached_l10.query.nav_hits, sq4_uncached_l10.query.nav_misses,
         sq4_uncached_l10.query.nav_bytes);
  CHECK(sq4_cold_l10.rows == (size_t)SUCCESS_K);
  CHECK(sq4_warm_l10.rows == (size_t)SUCCESS_K);
  CHECK(sq4_uncached_l10.rows == (size_t)SUCCESS_K);
  CHECK(sq4_cold_l100.rows == (size_t)SUCCESS_K);
  CHECK(sq4_warm_l100.rows == (size_t)SUCCESS_K);
  check_c3_quantized_identity("sq4-cold-L10", &sq4_cold_l10, 3, ROUTE_COLD);
  check_c3_quantized_identity("sq4-warm-L10", &sq4_warm_l10, 3, ROUTE_WARM);
  check_c3_quantized_identity("sq4-uncached-L10", &sq4_uncached_l10, 3,
                              ROUTE_UNCACHED);
  check_c3_quantized_identity("sq4-cold-L100", &sq4_cold_l100, 3, ROUTE_COLD);
  check_c3_quantized_identity("sq4-warm-L100", &sq4_warm_l100, 3, ROUTE_WARM);
  CHECK(knn_lists_identical(&sq4_cold_l10.list, &sq4_warm_l10.list));
  CHECK(knn_lists_identical(&sq4_cold_l10.list, &sq4_uncached_l10.list));
  CHECK(knn_lists_identical(&sq4_cold_l100.list, &sq4_warm_l100.list));

  /* --- H3 decoupled cached RetiredBitmap: 22,000 retired rows (past the old
   * ~20.5k cliff) must still admit the graph route and cache the bitmap. The
   * warm query runs only the bounded 1-row authentication probe. --- */
  high_churn_cold =
      measure_knn_rows(db, HIGH_CHURN_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                       query_vector, DIMENSION);
  high_churn_warm =
      measure_knn_rows(db, HIGH_CHURN_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                       query_vector, DIMENSION);
  printf("MEASURED_HIGH_CHURN cold_rows=%zu cold_admissions=%" PRIu64
         " cold_fallbacks=%" PRIu64 " cold_size=%" PRIu64
         " warm_rows=%zu warm_cache_hits=%" PRIu64 " warm_admissions=%" PRIu64
         " warm_fallbacks=%" PRIu64 " warm_size=%" PRIu64
         " warm_prepares=%" PRIu64 " warm_finalizes=%" PRIu64
         " rows_equal=%d\n",
         high_churn_cold.rows, high_churn_cold.query.retired_admissions,
         high_churn_cold.query.retired_fallbacks,
         high_churn_cold.query.retired_size, high_churn_warm.rows,
         high_churn_warm.query.retired_cache_hits,
         high_churn_warm.query.retired_admissions,
         high_churn_warm.query.retired_fallbacks,
         high_churn_warm.query.retired_size,
         high_churn_warm.after_finalize.prepares,
         high_churn_warm.after_finalize.finalizes,
         knn_lists_identical(&high_churn_cold.list, &high_churn_warm.list));
  CHECK(high_churn_cold.step_code == SQLITE_DONE);
  CHECK(high_churn_warm.step_code == SQLITE_DONE);
  CHECK(high_churn_cold.rows == (size_t)SUCCESS_K);
  CHECK(high_churn_warm.rows == (size_t)SUCCESS_K);
  CHECK(knn_lists_identical(&high_churn_cold.list, &high_churn_warm.list));
  check_statement_balance("high-churn-cold", ROUTE_COLD, &high_churn_cold);
  check_statement_balance("high-churn-warm", ROUTE_WARM, &high_churn_warm);
  CHECK(high_churn_cold.query.retired_admissions == 1);
  CHECK(high_churn_cold.query.retired_fallbacks == 0);
  CHECK(high_churn_cold.query.retired_size == (uint64_t)HIGH_CHURN_RETIRED);
  CHECK(high_churn_warm.query.retired_cache_hits == 1);
  CHECK(high_churn_warm.query.retired_admissions == 0);
  CHECK(high_churn_warm.query.retired_fallbacks == 0);
  CHECK(high_churn_warm.query.retired_size == (uint64_t)HIGH_CHURN_RETIRED);
  CHECK(high_churn_warm.query.nav_hits == 1);
  CHECK(high_churn_warm.after_finalize.prepares == 1);
  CHECK(high_churn_warm.after_finalize.finalizes == 1);

  /* --- D3 three-table fallback route: the churned generation at the pinned
   * minimum budget cannot admit its retired set, so the whole query keeps the
   * three-table fallback reader. The twin table at the default budget is the
   * graph-route reference over the same churned population. --- */
  fallback = measure_knn_rows(db, FALLBACK_TABLE, FALLBACK_K, FALLBACK_L,
                              query_vector, DIMENSION);
  reference = measure_knn_rows(db, FALLBACK_REFERENCE_TABLE, FALLBACK_K,
                               FALLBACK_L, query_vector, DIMENSION);
  reference_warm = measure_knn_rows(db, FALLBACK_REFERENCE_TABLE, FALLBACK_K,
                                    FALLBACK_L, query_vector, DIMENSION);
  printf("MEASURED_FALLBACK step_code=%d rows=%zu prepares=%" PRIu64
         " finalizes=%" PRIu64 " identity_3table=%" PRIu64
         " fallback_3table=%" PRIu64 " retired_admissions=%" PRIu64
         " retired_fallbacks=%" PRIu64 " retired_size=%" PRIu64
         " memused=%" PRIu64 " blob_opens=%" PRIu64 " blob_closes=%" PRIu64
         " last_query_visits=%" PRIu64 " rows_equal_ref=%d\n",
         fallback.step_code, fallback.rows, fallback.after_finalize.prepares,
         fallback.after_finalize.finalizes, fallback.query.identity_3table,
         fallback.query.fallback_3table, fallback.query.retired_admissions,
         fallback.query.retired_fallbacks, fallback.query.retired_size,
         fallback.query.memused, fallback.query.blob_opens,
         fallback.query.blob_closes, fallback.query.last_query_visits,
         knn_lists_identical(&reference.list, &fallback.list));
  printf("MEASURED_FALLBACK_REFERENCE step_code=%d rows=%zu identity_3table=%"
         PRIu64 " fallback_3table=%" PRIu64 " retired_admissions=%" PRIu64
         " retired_fallbacks=%" PRIu64 " retired_cache_hits=%" PRIu64
         " last_query_visits=%" PRIu64 "\n",
         reference.step_code, reference.rows, reference.query.identity_3table,
         reference.query.fallback_3table, reference.query.retired_admissions,
         reference.query.retired_fallbacks, reference.query.retired_cache_hits,
         reference.query.last_query_visits);
  printf("MEASURED_FALLBACK_REFERENCE_WARM rows=%zu prepares=%" PRIu64
         " finalizes=%" PRIu64 " retired_admissions=%" PRIu64
         " retired_fallbacks=%" PRIu64 " retired_cache_hits=%" PRIu64
         " retired_size=%" PRIu64 " nav_hits=%" PRIu64 " nav_misses=%" PRIu64
         " rows_equal=%d\n",
         reference_warm.rows, reference_warm.after_finalize.prepares,
         reference_warm.after_finalize.finalizes,
         reference_warm.query.retired_admissions,
         reference_warm.query.retired_fallbacks,
         reference_warm.query.retired_cache_hits,
         reference_warm.query.retired_size, reference_warm.query.nav_hits,
         reference_warm.query.nav_misses,
         knn_lists_identical(&reference.list, &reference_warm.list));
  CHECK(fallback.step_code == SQLITE_DONE);
  CHECK(fallback.rows == (size_t)FALLBACK_K);
  CHECK(reference.step_code == SQLITE_DONE);
  CHECK(reference.rows == (size_t)FALLBACK_K);
  CHECK(knn_lists_identical(&reference.list, &fallback.list));
  check_statement_balance("fallback", ROUTE_COLD, &fallback);
  check_statement_balance("fallback-reference", ROUTE_COLD, &reference);
  CHECK(fallback.query.identity_3table > 0);
  CHECK(fallback.query.fallback_3table > 0);
  CHECK(fallback.query.retired_fallbacks == 1);
  CHECK(fallback.query.retired_admissions == 0);
  CHECK(fallback.query.retired_size == 10);
  CHECK(fallback.query.decision == (uint64_t)FALLBACK_L);
  /* Lazy projection: the plain window reads no COL_VECTOR at all. */
  CHECK(fallback.query.projection == 0);
  CHECK(fallback.query.blob_opens == fallback.query.blob_closes);
  /* The fallback keeps HEAD's three-table reader, so its visit accounting is its
   * own; the shared contract is the identical answer above plus balanced
   * finalization on both routes. */
  CHECK(fallback.query.last_query_visits > 0);
  CHECK(reference.query.last_query_visits > 0);
  CHECK(reference.query.identity_3table == 0);
  CHECK(reference.query.fallback_3table == 0);
  CHECK(reference.query.retired_admissions == 1);
  CHECK(reference.query.retired_fallbacks == 0);
  CHECK(reference.query.retired_cache_hits == 0);
  /* Warm churned reference: the cached bitmap is authenticated by the bounded
   * 1-row probe, so the load never runs (admissions == 0) and the probe's one
   * prepare/finalize pair is the whole statement delta. */
  CHECK(reference_warm.step_code == SQLITE_DONE);
  CHECK(reference_warm.rows == (size_t)FALLBACK_K);
  CHECK(knn_lists_identical(&reference.list, &reference_warm.list));
  check_statement_balance("fallback-reference-warm", ROUTE_WARM,
                          &reference_warm);
  CHECK(reference_warm.query.retired_cache_hits == 1);
  CHECK(reference_warm.query.retired_admissions == 0);
  CHECK(reference_warm.query.retired_fallbacks == 0);
  CHECK(reference_warm.query.retired_size == 10);
  CHECK(reference_warm.query.nav_hits == 1);
  CHECK(reference_warm.after_finalize.prepares == 1);
  CHECK(reference_warm.after_finalize.finalizes == 1);
  /* The fallback route retains nothing; its own answer is identical and its
   * window balances exactly through the conservation law above. */
  CHECK(reference.query.projection == 0);

  forced = measure_forced_error(db, FORCED_ERROR_TABLE, FORCED_ERROR_K,
                                FORCED_ERROR_L, query_vector, DIMENSION);
  printf("SQL_FORCED_ERROR %s\n", forced.sql);
  printf("ERROR_POINT step_code=%d extended_code=%d primary_code=%d "
         "finalize_code=%d rows=%zu message=\"%s\" memused=%" PRIu64
         " blob_opens=%" PRIu64 " blob_closes=%" PRIu64
         " retained_before=%" PRIu64 " retained_after=%" PRIu64 "\n",
         forced.step_code, forced.extended_code, forced.primary_code,
         forced.finalize_code, forced.rows, forced.message,
         forced.query.memused, forced.query.blob_opens, forced.query.blob_closes,
         forced.retained_before, forced.retained_after);
  CHECK(forced.rows == 0);
  CHECK(forced.step_code != SQLITE_DONE);
  CHECK((forced.step_code & 0xff) == SQLITE_TOOBIG);
  CHECK(forced.extended_code == SQLITE_TOOBIG);
  CHECK(forced.primary_code == SQLITE_TOOBIG);
  CHECK(forced.reader_executions_delta > 0);
  CHECK(forced.before_finalize.prepares >= forced.before_finalize.finalizes);
  /* An error path evicts the retained pool instead of returning a half-used
   * statement, so the window still conserves every prepare and finalize. */
  CHECK(forced.after_finalize.prepares + forced.retained_before ==
        forced.after_finalize.finalizes + forced.retained_after);
  CHECK(forced.retained_after <= forced.retained_before);
  CHECK(forced.query.blob_opens == forced.query.blob_closes);
  CHECK(forced.query.memused <= (uint64_t)MEMUSED_MAX_PER_QUERY);
  printf("MEASURED_FORCED_ERROR prepares=%" PRIu64 " finalizes=%" PRIu64
         " last_search_l=%" PRIu64 " reader_executions_delta=%" PRIu64
         " batch_calls_delta=%" PRIu64 "\n",
         forced.after_finalize.prepares, forced.after_finalize.finalizes,
         forced.last_search_l, forced.reader_executions_delta,
         forced.batch_calls_delta);

  /* --- forced demotion: the next query demotes every admitted reader after its
   * first completed read, so it must answer the identical public query
   * bit-identically while preparing far more statements than the retained
   * reader set. The hook is one-shot. All three windows bypass the navigation
   * cache so they keep measuring Format 6's retained-reader behaviour. --- */
  test_api.force_nav_cache_off();
  normal_result = measure_knn_rows(db, SUCCESS_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                                   query_vector, DIMENSION);
  test_api.force_nav_cache_off();
  test_api.force_demote();
  demoted = measure_knn_rows(db, SUCCESS_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                             query_vector, DIMENSION);
  test_api.force_nav_cache_off();
  recovered = measure_knn_rows(db, SUCCESS_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                               query_vector, DIMENSION);
  printf("SQL_RESULT_L10 %s\n", normal_result.sql);
  printf("MEASURED_NORMAL_RESULT step_code=%d rows=%zu prepares=%" PRIu64
         " finalizes=%" PRIu64 " attempts=%" PRIu64 " memused=%" PRIu64
         " rerank_reads=%" PRIu64 "\n",
         normal_result.step_code, normal_result.rows,
         normal_result.after_finalize.prepares,
         normal_result.after_finalize.finalizes, normal_result.prepare_attempts,
         normal_result.query.memused, normal_result.query.rerank);
  printf("MEASURED_FORCED_DEMOTE step_code=%d rows=%zu prepares=%" PRIu64
         " finalizes=%" PRIu64 " attempts=%" PRIu64
         " reader_executions_delta=%" PRIu64 " rows_equal=%d\n",
         demoted.step_code, demoted.rows, demoted.after_finalize.prepares,
         demoted.after_finalize.finalizes, demoted.prepare_attempts,
         demoted.reader_executions_delta,
         knn_lists_identical(&normal_result.list, &demoted.list));
  printf("MEASURED_RECOVERED step_code=%d rows=%zu prepares=%" PRIu64
         " finalizes=%" PRIu64 " attempts=%" PRIu64 "\n",
         recovered.step_code, recovered.rows,
         recovered.after_finalize.prepares, recovered.after_finalize.finalizes,
         recovered.prepare_attempts);
  CHECK(normal_result.step_code == SQLITE_DONE);
  CHECK(normal_result.rows == (size_t)SUCCESS_K);
  CHECK(normal_result.query.rerank <=
        rerank_bound(1, SUCCESS_K, SUCCESS_LOW_L));
  check_statement_balance("forced-demote-baseline", ROUTE_UNCACHED,
                          &normal_result);
  CHECK(normal_result.retained_after > 0);
  CHECK(demoted.step_code == SQLITE_DONE);
  CHECK(demoted.rows == (size_t)SUCCESS_K);
  CHECK(knn_lists_identical(&normal_result.list, &demoted.list));
  check_statement_balance("forced-demote", ROUTE_UNCACHED, &demoted);
  /* Demotion finalizes the retained reader set instead of returning it, so the
   * gauge can only fall, and the run prepares far more than the retained set. */
  CHECK(demoted.retained_after <= demoted.retained_before);
  CHECK(demoted.after_finalize.prepares >
        normal_result.after_finalize.prepares +
            (uint64_t)FORCED_DEMOTE_MIN_EXTRA_PREPARES);
  CHECK(recovered.step_code == SQLITE_DONE);
  CHECK(recovered.rows == (size_t)SUCCESS_K);
  CHECK(knn_lists_identical(&normal_result.list, &recovered.list));
  check_statement_balance("forced-demote-recovered", ROUTE_UNCACHED, &recovered);
  CHECK(recovered.retained_after > 0);

  /* --- construction failure: every selected reader shape fails its next real
   * sqlite3_prepare_v2 dispatch and silently falls back to scalar. The windows
   * arm force_query_readers_off() as well, because a reused retained slot never
   * prepares a statement and would leave the one-shot failure bit armed. --- */
  test_api.reset_counters();
  test_api.fail_reader_prepare((uint64_t)READER_SHAPE_ALL);
  test_api.force_query_readers_off();
  test_api.force_nav_cache_off();
  construction_all = measure_knn_rows(db, SUCCESS_TABLE, SUCCESS_K,
                                      SUCCESS_LOW_L, query_vector, DIMENSION);
  /* The eager graph plan no longer prepares ExactUnfiltered/ExactPoint, so an
   * exact projected query consumes their still-armed bits and proves the lazy
   * exact readers fail closed and then prepare normally on retry. */
  test_api.force_query_readers_off();
  test_api.force_nav_cache_off();
  construction_exact = measure_knn_projected(db, FALLBACK_REFERENCE_TABLE, 1,
                                             FALLBACK_ROWS, query_vector,
                                             DIMENSION);
  test_api.reset_counters();
  test_api.fail_reader_prepare((uint64_t)READER_SHAPE_NODE_IDENTITY);
  test_api.force_query_readers_off();
  test_api.force_nav_cache_off();
  construction_identity = measure_knn_rows(db, SUCCESS_TABLE, SUCCESS_K,
                                           SUCCESS_LOW_L, query_vector,
                                           DIMENSION);
  /* No failure bit may survive: a fresh per-query path must prepare cleanly. */
  test_api.reset_counters();
  test_api.force_query_readers_off();
  test_api.force_nav_cache_off();
  construction_clean = measure_knn_rows(db, SUCCESS_TABLE, SUCCESS_K,
                                        SUCCESS_LOW_L, query_vector, DIMENSION);
  printf("MEASURED_CONSTRUCTION_FAILURE mask=0x%02X step_code=%d rows=%zu "
         "prepares=%" PRIu64 " finalizes=%" PRIu64 " attempts=%" PRIu64
         " retained_before=%" PRIu64 " retained_after=%" PRIu64
         " reader_executions_delta=%" PRIu64 " message=\"%s\" rows_equal=%d\n",
         (unsigned)READER_SHAPE_ALL, construction_all.step_code,
         construction_all.rows, construction_all.after_finalize.prepares,
         construction_all.after_finalize.finalizes,
         construction_all.prepare_attempts, construction_all.retained_before,
         construction_all.retained_after,
         construction_all.reader_executions_delta, construction_all.message,
         knn_lists_identical(&normal_result.list, &construction_all.list));
  printf("MEASURED_CONSTRUCTION_FAILURE mask=0x%02X step_code=%d rows=%zu "
         "prepares=%" PRIu64 " finalizes=%" PRIu64 " attempts=%" PRIu64
         " retained_before=%" PRIu64 " retained_after=%" PRIu64
         " vector_bytes=%zu\n",
         (unsigned)(READER_SHAPE_EXACT_UNFILTERED | READER_SHAPE_EXACT_POINT),
         construction_exact.step_code, construction_exact.rows,
         construction_exact.after_finalize.prepares,
         construction_exact.after_finalize.finalizes,
         construction_exact.prepare_attempts,
         construction_exact.retained_before, construction_exact.retained_after,
         construction_exact.list.count > 0
             ? construction_exact.list.rows[0].vector_bytes
             : (size_t)0);
  printf("MEASURED_CONSTRUCTION_FAILURE mask=0x%02X step_code=%d rows=%zu "
         "prepares=%" PRIu64 " finalizes=%" PRIu64 " attempts=%" PRIu64
         " reader_executions_delta=%" PRIu64 " rows_equal=%d\n",
         (unsigned)READER_SHAPE_NODE_IDENTITY, construction_identity.step_code,
         construction_identity.rows,
         construction_identity.after_finalize.prepares,
         construction_identity.after_finalize.finalizes,
         construction_identity.prepare_attempts,
         construction_identity.reader_executions_delta,
         knn_lists_identical(&normal_result.list,
                             &construction_identity.list));
  CHECK(construction_all.step_code == SQLITE_DONE);
  CHECK(construction_all.rows == (size_t)SUCCESS_K);
  CHECK(knn_lists_identical(&normal_result.list, &construction_all.list));
  check_statement_balance("construction-all", ROUTE_UNCACHED, &construction_all);
  CHECK(construction_all.prepare_attempts >
        construction_all.after_finalize.prepares);
  CHECK(construction_exact.step_code == SQLITE_DONE);
  CHECK(construction_exact.rows == 1);
  CHECK(construction_exact.list.count == 1);
  CHECK(construction_exact.list.rows[0].vector_bytes ==
        (size_t)DIMENSION * sizeof(float));
  check_statement_balance("construction-exact", ROUTE_COLD,
                          &construction_exact);
  CHECK(construction_exact.prepare_attempts >
        construction_exact.after_finalize.prepares);
  CHECK(knn_lists_identical(&normal_result.list,
                            &construction_identity.list));
  check_statement_balance("construction-identity", ROUTE_UNCACHED,
                          &construction_identity);
  CHECK(construction_identity.prepare_attempts >=
        construction_identity.after_finalize.prepares + 1);
  /* This table's retained pool was already empty, so the bypass window is a
   * pure per-query prepare/finalize pair: nothing is left behind. */
  CHECK(construction_identity.after_finalize.prepares ==
        construction_identity.after_finalize.finalizes);
  CHECK(construction_clean.step_code == SQLITE_DONE);
  CHECK(construction_clean.rows == (size_t)SUCCESS_K);
  CHECK(knn_lists_identical(&normal_result.list, &construction_clean.list));
  check_statement_balance("construction-clean", ROUTE_UNCACHED,
                          &construction_clean);
  CHECK(construction_clean.after_finalize.prepares ==
        construction_clean.after_finalize.finalizes);
  /* No failure bit survived the two construction windows. */
  CHECK(construction_clean.prepare_attempts ==
        construction_clean.after_finalize.prepares);

  /* --- partial admission: the scratch floor exceeds the whole owner remainder,
   * so admission closes on the first reader and no lower-priority shape may be
   * prepared. Core must reject the copied allowance exactly as HEAD does. --- */
  partial = measure_knn_rows(db, PARTIAL_ADMISSION_TABLE,
                             PARTIAL_ADMISSION_K, PARTIAL_ADMISSION_L,
                             query_vector, DIMENSION);
  printf("MEASURED_PARTIAL_ADMISSION attempts=%" PRIu64 " prepares=%" PRIu64
         " finalizes=%" PRIu64 " rows=%zu step_code=%d extended_code=%d "
         "finalize_code=%d last_search_l=%" PRIu64 " message=\"%s\"\n",
         partial.prepare_attempts, partial.after_finalize.prepares,
         partial.after_finalize.finalizes, partial.rows, partial.step_code,
         partial.extended_code, partial.finalize_code, partial.last_search_l,
         partial.message);
  CHECK(partial.rows == 0);
  CHECK((partial.step_code & 0xff) == SQLITE_TOOBIG);
  CHECK(strcmp(partial.message, PARTIAL_ADMISSION_MESSAGE) == 0);
  check_statement_balance("partial-admission", ROUTE_COLD, &partial);
  /* cache_bytes=71000 closes the review allowance entirely: the cap retains
   * zero statements, so the window both starts and ends at the same gauge and
   * prepares == finalizes exactly. */
  CHECK(partial.retained_after == partial.retained_before);
  CHECK(partial.after_finalize.prepares == partial.after_finalize.finalizes);
  /* Nine setup/header prepares before the reader allowance closes (metadata,
   * generation, root, retired count, identity/state probes, schema stamp, the
   * cache-key pragmas) plus the one admission-closing reader try. Pinned so a
   * new eager read cannot hide here. */
  CHECK(partial.prepare_attempts == (uint64_t)PARTIAL_ADMISSION_MAX_ATTEMPTS);

  /* --- Phase-4 same-connection invalidation: a supported DML through the
   * virtual table arms the writer and evicts the retained pool. The next query
   * must be a cold miss that still balances every prepared statement and every
   * BLOB handle, and re-admits its own retained set. --- */
  invalidated_warm = measure_knn_rows(db, SUCCESS_TABLE, SUCCESS_K,
                                      SUCCESS_LOW_L, query_vector, DIMENSION);
  /* One counter window spans the DML and the query it invalidated, so the
   * writer-retention statements the INSERT admits, the statements it evicts and
   * the query's own re-arm must net out exactly. retained_before is the gauge
   * from before the INSERT, which is what makes the law span the whole window. */
  invalidation_retained = test_api.query_stmt_retained();
  test_api.reset_counters();
  invalidation_before = read_query_counters();
  invalidation_statements = read_counters();
  insert_extra_row(db, SUCCESS_TABLE, SUCCESS_ROWS + 1, query_vector,
                   DIMENSION);
  {
    MeasureSpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.k = SUCCESS_K;
    spec.l = SUCCESS_LOW_L;
    spec.vector = query_vector;
    spec.dimension = DIMENSION;
    spec.reset = 0;
    spec.projected = 0;
    spec.before = &invalidation_before;
    spec.retained_known = 1;
    spec.retained_before = invalidation_retained;
    spec.statements_known = 1;
    spec.statements_before = invalidation_statements;
    invalidated = measure_knn_window(db, SUCCESS_TABLE, spec);
  }
  printf("MEASURED_INVALIDATION warm_nav_bytes=%" PRIu64 " nav_hits=%" PRIu64
         " nav_misses=%" PRIu64 " nav_evictions=%" PRIu64 " setup=%" PRIu64
         " prepares=%" PRIu64 " finalizes=%" PRIu64 " blob_opens=%" PRIu64
         " blob_closes=%" PRIu64 " retained_before=%" PRIu64
         " retained_after=%" PRIu64 " stmt_evictions=%" PRIu64
         " step_code=%d extended_code=%d rows=%zu message=\"%s\""
         " rows_equal_warm=%d\n",
         invalidated_warm.query.nav_bytes, invalidated.query.nav_hits,
         invalidated.query.nav_misses, invalidated.query.nav_evictions,
         invalidated.query.setup, invalidated.after_finalize.prepares,
         invalidated.after_finalize.finalizes, invalidated.query.blob_opens,
         invalidated.query.blob_closes, invalidated.retained_before,
         invalidated.retained_after, invalidated.query.stmt_evictions,
         invalidated.step_code, invalidated.extended_code, invalidated.rows,
         invalidated.message,
         knn_lists_identical(&invalidated_warm.list, &invalidated.list));
  CHECK(invalidated_warm.query.nav_bytes > 0);
  CHECK(invalidated.step_code == SQLITE_DONE);
  CHECK(invalidated.rows == (size_t)SUCCESS_K);
  /* The committed write evicted the navigation entry, so the next query misses
   * exactly once and repopulates from the new generation state. */
  CHECK(invalidated.query.nav_misses == 1);
  CHECK(invalidated.query.nav_hits == 0);
  CHECK(invalidated.query.setup == 9);
  CHECK(invalidated.query.nav_bytes > 0);
  /* The INSERT evicted the retained slots (at least one eviction) and the query
   * re-admitted its own set, all inside one conserved window. */
  check_statement_balance("same-connection-invalidation", ROUTE_COLD,
                          &invalidated);
  CHECK(invalidated.query.stmt_evictions >= 1);
  CHECK(invalidated.retained_before > 0);
  CHECK(invalidated.retained_after > 0);
  CHECK(invalidated.retained_after <= invalidated.retained_before);
  /* The staged row is not published, so the answer is unchanged bit for bit. */
  CHECK(knn_lists_identical(&invalidated_warm.list, &invalidated.list));

  /* --- Phase-3 cross-connection invalidation: a second sqlite3 handle on the
   * same database stages one row and commits it, which moves PRAGMA
   * main.data_version without touching this connection's mutation stamp. The
   * primary connection's next query must therefore miss, evict the entry its warm
   * query committed, and re-read the new generation state, while the whole window
   * (second handle's write plus this query) balances every prepared statement and
   * every BLOB handle. --- */
  {
    KnnMeasurement cross_warm;
    KnnMeasurement cross_invalidated;
    QueryCounters cross_before;
    Counters cross_statements;
    uint64_t cross_retained;
    sqlite3 *other;

    cross_warm = measure_knn_rows(db, SUCCESS_TABLE, SUCCESS_K, SUCCESS_LOW_L,
                                  query_vector, DIMENSION);
    cross_retained = test_api.query_stmt_retained();
    test_api.reset_counters();
    cross_before = read_query_counters();
    cross_statements = read_counters();
    other = open_host(extension, database);
    insert_extra_row(other, SUCCESS_TABLE, SUCCESS_ROWS + 2, query_vector,
                     DIMENSION);
    REQUIRE(sqlite3_close(other) == SQLITE_OK);
    {
      MeasureSpec spec;
      memset(&spec, 0, sizeof(spec));
      spec.k = SUCCESS_K;
      spec.l = SUCCESS_LOW_L;
      spec.vector = query_vector;
      spec.dimension = DIMENSION;
      spec.reset = 0;
      spec.projected = 0;
      spec.before = &cross_before;
      spec.retained_known = 1;
      spec.retained_before = cross_retained;
      spec.statements_known = 1;
      spec.statements_before = cross_statements;
      cross_invalidated = measure_knn_window(db, SUCCESS_TABLE, spec);
    }
    printf("MEASURED_CROSS_INVALIDATION warm_nav_bytes=%" PRIu64
           " nav_hits=%" PRIu64 " nav_misses=%" PRIu64
           " nav_evictions=%" PRIu64 " prepares=%" PRIu64
           " finalizes=%" PRIu64 " retained_before=%" PRIu64
           " retained_after=%" PRIu64 " blob_opens=%" PRIu64
           " blob_closes=%" PRIu64 " rows=%zu\n",
           cross_warm.query.nav_bytes, cross_invalidated.query.nav_hits,
           cross_invalidated.query.nav_misses,
           cross_invalidated.query.nav_evictions,
           cross_invalidated.after_finalize.prepares,
           cross_invalidated.after_finalize.finalizes,
           cross_invalidated.retained_before, cross_invalidated.retained_after,
           cross_invalidated.query.blob_opens,
           cross_invalidated.query.blob_closes, cross_invalidated.rows);
    CHECK(cross_warm.query.nav_bytes > 0);
    CHECK(cross_invalidated.step_code == SQLITE_DONE);
    CHECK(cross_invalidated.rows == (size_t)SUCCESS_K);
    /* The other connection's commit invalidated the entry: exactly one cold miss
     * and one eviction, with nothing served from the stale navigation state. */
    CHECK(cross_invalidated.query.nav_misses == 1);
    CHECK(cross_invalidated.query.nav_hits == 0);
    CHECK(cross_invalidated.query.nav_evictions == 1);
    /* A cross-connection commit never touches this connection's retained pool,
     * so the gauge is unchanged and the window still conserves every statement. */
    check_statement_balance("cross-connection-invalidation", ROUTE_COLD,
                            &cross_invalidated);
    CHECK(cross_invalidated.retained_after == cross_invalidated.retained_before);
    CHECK(cross_invalidated.retained_after > 0);
    /* The staged row is not published, so the answer is unchanged bit for bit. */
    CHECK(knn_lists_identical(&cross_warm.list, &cross_invalidated.list));
  }

  /* --- three code-access paths: bulk (InMemory), BlobStreaming under a tight
   * cache_bytes, SqlStreaming when the Debug force_blob_open_fail hook is armed.
   * Every path must answer with bit-identical rows, honour the D10 rerank bound
   * and leave blob_opens == blob_closes. --- */
  {
    StreamProbe bulk;
    StreamProbe streamed;
    StreamProbe sql_streamed;
    uint64_t cache_bytes;
    int probes = 0;
    memset(&bulk, 0, sizeof(bulk));
    memset(&streamed, 0, sizeof(streamed));
    memset(&sql_streamed, 0, sizeof(sql_streamed));
    bulk = probe_stream_budget(db, 67108864ULL, 0, 1);
    printf("STREAM_BULK ok=%d rows=%zu bulk=%" PRIu64 " blob=%" PRIu64
           " sql=%" PRIu64 " rerank=%" PRIu64 " opens=%" PRIu64
           " closes=%" PRIu64 "\n",
           bulk.ok, bulk.list.count, bulk.bulk, bulk.blob, bulk.sql,
           bulk.rerank, bulk.opens, bulk.closes);
    CHECK(bulk.ok);
    CHECK(bulk.list.count == (size_t)STREAM_K);
    CHECK(bulk.bulk > 0);
    CHECK(bulk.blob == 0 && bulk.sql == 0);
    CHECK(bulk.rerank <= rerank_bound(1, STREAM_K, STREAM_L));
    CHECK(bulk.rerank > 0);
    /* Format-6 per-query prepare/finalize: every statement prepared in the
     * window is finalized in it and the fresh table retains nothing. */
    CHECK(stream_probe_balanced(&bulk));
    CHECK(bulk.retained_after == bulk.retained_before);
    CHECK(bulk.statements_after.prepares == bulk.statements_after.finalizes);
    /* BlobStreaming: sweep a 16 KiB ladder bracketing the D10 code-surplus
     * band; the first admitted BlobStreaming budget is pinned for the SQL probe. */
    cache_bytes = 0;
    for (int step = 0; step < STREAM_LADDER; ++step) {
      /* 8640 KiB + 16 KiB * step covers the D10 code-surplus band: the fixture
       * declines quantization below it, streams inside it and flips to the bulk
       * in-memory store above it. */
      uint64_t candidate_bytes = 8847360ULL + (uint64_t)step * 16384ULL;
      StreamProbe probe = probe_stream_budget(db, candidate_bytes, 0, 1);
      ++probes;
      if (probe.ok && probe.blob > 0) {
        streamed = probe;
        cache_bytes = candidate_bytes;
        break;
      }
    }
    printf("STREAM_BLOB ok=%d rows=%zu cache_bytes=%" PRIu64 " bulk=%" PRIu64
           " blob=%" PRIu64 " sql=%" PRIu64 " rerank=%" PRIu64
           " opens=%" PRIu64 " closes=%" PRIu64 " probes=%d\n",
           streamed.ok, streamed.list.count, cache_bytes, streamed.bulk,
           streamed.blob, streamed.sql, streamed.rerank, streamed.opens,
           streamed.closes, probes);
    CHECK(streamed.ok);
    CHECK(streamed.list.count == (size_t)STREAM_K);
    CHECK(streamed.blob > 0);
    CHECK(streamed.bulk == 0 && streamed.sql == 0);
    CHECK(streamed.rerank <= rerank_bound(1, STREAM_K, STREAM_L));
    CHECK(streamed.rerank > 0);
    CHECK(streamed.opens > 0);
    CHECK(streamed.opens == streamed.closes);
    CHECK(stream_probe_balanced(&streamed));
    CHECK(streamed.retained_after == streamed.retained_before);
    CHECK(stream_probe_identical(&bulk, &streamed));
    if (streamed.ok && cache_bytes != 0) {
      sql_streamed = probe_stream_budget(db, cache_bytes, 1, 1);
      printf("STREAM_SQL ok=%d rows=%zu cache_bytes=%" PRIu64 " bulk=%" PRIu64
             " blob=%" PRIu64 " sql=%" PRIu64 " rerank=%" PRIu64
             " opens=%" PRIu64 " closes=%" PRIu64 "\n",
             sql_streamed.ok, sql_streamed.list.count, cache_bytes,
             sql_streamed.bulk, sql_streamed.blob, sql_streamed.sql,
             sql_streamed.rerank, sql_streamed.opens, sql_streamed.closes);
      CHECK(sql_streamed.ok);
      CHECK(sql_streamed.list.count == (size_t)STREAM_K);
      CHECK(sql_streamed.sql > 0);
      CHECK(sql_streamed.bulk == 0 && sql_streamed.blob == 0);
      CHECK(sql_streamed.rerank <= rerank_bound(1, STREAM_K, STREAM_L));
      CHECK(sql_streamed.opens == 0 && sql_streamed.closes == 0);
      CHECK(stream_probe_balanced(&sql_streamed));
      CHECK(sql_streamed.retained_after == sql_streamed.retained_before);
      CHECK(stream_probe_identical(&bulk, &sql_streamed));
    }
    /* Phase-3 parity: the same fixture without the bypass hook runs the default
     * cached-lazy reader, which must return the exact rows the uncached
     * Format-6 InMemory window returned while never bulk-loading the codes. */
    {
      StreamProbe cached_lazy = probe_stream_budget(db, 67108864ULL, 0, 0);
      printf("STREAM_CACHED_LAZY ok=%d rows=%zu bulk=%" PRIu64 " blob=%" PRIu64
             " sql=%" PRIu64 " rerank=%" PRIu64 " opens=%" PRIu64
             " closes=%" PRIu64 " nav_hits=%" PRIu64 " nav_misses=%" PRIu64
             " nav_slab_misses=%" PRIu64 " nav_bytes=%" PRIu64 " rows_equal=%d"
             "\n",
             cached_lazy.ok, cached_lazy.list.count, cached_lazy.bulk,
             cached_lazy.blob, cached_lazy.sql, cached_lazy.rerank,
             cached_lazy.opens, cached_lazy.closes, cached_lazy.nav_hits,
             cached_lazy.nav_misses, cached_lazy.nav_slab_misses,
             cached_lazy.nav_bytes,
             stream_probe_identical(&bulk, &cached_lazy));
      CHECK(cached_lazy.ok);
      CHECK(cached_lazy.list.count == (size_t)STREAM_K);
      CHECK(cached_lazy.bulk == 0);
      CHECK(cached_lazy.blob > 0);
      CHECK(cached_lazy.sql == 0);
      CHECK(cached_lazy.nav_misses == 1);
      CHECK(cached_lazy.nav_hits == 0);
      CHECK(cached_lazy.nav_slab_misses > 0);
      CHECK(cached_lazy.nav_bytes > 0);
      CHECK(cached_lazy.opens > 0);
      CHECK(cached_lazy.opens == cached_lazy.closes);
      CHECK(cached_lazy.rerank <= rerank_bound(1, STREAM_K, STREAM_L));
      /* The default cached-lazy arm is the Phase-4 retained nature: its own
       * query admits statements into the fresh table's pool. */
      CHECK(stream_probe_balanced(&cached_lazy));
      CHECK(cached_lazy.retained_after > cached_lazy.retained_before);
      CHECK(stream_probe_identical(&bulk, &cached_lazy));
    }
    execute(db, "DROP TABLE IF EXISTS cs");
  }

  REQUIRE(sqlite3_close(db) == SQLITE_OK);
  /* Closing the only open connection dropped every DiskAnnTable, so the live
   * gauge must be back at zero before the dedicated lifecycle probe. */
  CHECK(test_api.query_stmt_retained() == 0);

  /* --- Phase-4 C3.1 full un-reset connection lifecycle: reset the counters
   * exactly once at connection open, then run the whole create -> populate ->
   * publish -> cold query -> warm query -> close sequence without another reset.
   * Every statement prepared on the way must be finalized, and the retained
   * gauge must be zero after sqlite3_close(). --- */
  {
    char lifecycle_path[1024];
    sqlite3 *life;
    Counters total;
    KnnMeasurement life_cold;
    KnnMeasurement life_warm;
    MeasureSpec spec;
    FILE *reserved_life;
    int written;

    written = snprintf(lifecycle_path, sizeof(lifecycle_path), "%s.lifecycle",
                       database);
    REQUIRE(written > 0 && (size_t)written < sizeof(lifecycle_path));
    (void)remove(lifecycle_path);
    reserved_life = fopen(lifecycle_path, "wx");
    REQUIRE(reserved_life != NULL);
    REQUIRE(fclose(reserved_life) == 0);
    life = open_host(extension, lifecycle_path);
    test_api.reset_counters();
    REQUIRE(test_api.query_stmt_retained() == 0);
    create_and_publish(life, LIFECYCLE_TABLE, LIFECYCLE_OPTIONS,
                       LIFECYCLE_ROWS, DIMENSION, NULL);
    memset(&spec, 0, sizeof(spec));
    spec.k = SUCCESS_K;
    spec.l = SUCCESS_LOW_L;
    spec.vector = query_vector;
    spec.dimension = DIMENSION;
    spec.reset = 0;
    life_cold = measure_knn_window(life, LIFECYCLE_TABLE, spec);
    life_warm = measure_knn_window(life, LIFECYCLE_TABLE, spec);
    printf("C3_LIFECYCLE cold_rows=%zu cold_prepares=%" PRIu64
           " cold_finalizes=%" PRIu64 " cold_retained=%" PRIu64
           " warm_rows=%zu warm_prepares=%" PRIu64 " warm_finalizes=%" PRIu64
           " warm_retained=%" PRIu64 "\n",
           life_cold.rows, life_cold.after_finalize.prepares,
           life_cold.after_finalize.finalizes, life_cold.retained_after,
           life_warm.rows, life_warm.after_finalize.prepares,
           life_warm.after_finalize.finalizes, life_warm.retained_after);
    CHECK(life_cold.step_code == SQLITE_DONE);
    CHECK(life_cold.rows == (size_t)SUCCESS_K);
    CHECK(life_warm.step_code == SQLITE_DONE);
    CHECK(life_warm.rows == (size_t)SUCCESS_K);
    check_statement_balance("lifecycle-cold", ROUTE_COLD, &life_cold);
    check_statement_balance("lifecycle-warm", ROUTE_WARM, &life_warm);
    CHECK(life_warm.after_finalize.prepares ==
          life_cold.after_finalize.prepares);
    CHECK(life_warm.retained_after > 0);
    REQUIRE(sqlite3_close(life) == SQLITE_OK);
    total = read_counters();
    lifecycle_prepares = total.prepares;
    lifecycle_finalizes = total.finalizes;
    lifecycle_retained = test_api.query_stmt_retained();
    printf("C3_LIFECYCLE_BALANCE prepares=%" PRIu64 " finalizes=%" PRIu64
           " retained_after_close=%" PRIu64 " balanced=%d\n",
           total.prepares, total.finalizes, lifecycle_retained,
           total.prepares == total.finalizes);
    CHECK(total.prepares == total.finalizes);
    CHECK(test_api.query_stmt_retained() == 0);
    /* The CTest wrapper only removes the four allowed database artifacts, so the
     * dedicated lifecycle file and its journal companions are deleted here. */
    REQUIRE(remove(lifecycle_path) == 0);
    {
      char companion[1100];
      static const char *const suffixes[] = {"-wal", "-shm", "-journal"};
      for (size_t index = 0; index < sizeof(suffixes) / sizeof(suffixes[0]);
           ++index) {
        written = snprintf(companion, sizeof(companion), "%s%s", lifecycle_path,
                           suffixes[index]);
        REQUIRE(written > 0 && (size_t)written < sizeof(companion));
        (void)remove(companion);
      }
    }
  }

  /* --- T5 cross-generation WAL publish, pinned-cursor gauge conservation and
   * oversized build-parameter tamper fixtures. Each owns and removes its own
   * file-backed database and journal companions. --- */
  test_cross_generation_wal(extension, database);
  test_oversized_build_param_tamper(extension, database);

  printf("SUMMARY success_table=%s success_rows=%" PRIu64
         " quantizer=%" PRIu64 " code_rows=%" PRIu64 " total_units=%" PRIu64
         " prepares_l10=%" PRIu64 " prepares_l100=%" PRIu64
         " finalizes_l10=%" PRIu64 " finalizes_l100=%" PRIu64
         " last_search_l10=%" PRIu64 " last_search_l100=%" PRIu64
         " rerank_reads_l10=%" PRIu64 " rerank_reads_l100=%" PRIu64
         " code_bulk_l10=%" PRIu64 " memused_l10=%" PRIu64 " memused_l100=%" PRIu64
         " none_table=%s none_rows=%" PRIu64 " none_code_rows=%" PRIu64
         " none_rerank_l10=%" PRIu64 " none_code_bulk_l10=%" PRIu64
         " forced_error_table=%s forced_error_rows=%" PRIu64
         " forced_error_code=%d forced_error_prepares=%" PRIu64
         " forced_error_finalizes=%" PRIu64
         " conservation_l10=%d conservation_l100=%d"
         " conservation_forced_error=%d"
         " warm_prepares_l10=%" PRIu64 " warm_retained_l10=%" PRIu64
         " proj_warm_prepares=%" PRIu64 " proj_cold_projection=%" PRIu64
         " none_proj_visits_l10=%" PRIu64
         " lifecycle_prepares=%" PRIu64 " lifecycle_finalizes=%" PRIu64
         " lifecycle_retained_after_close=%" PRIu64
         " normal_result_prepares=%" PRIu64
         " forced_demote_rows=%zu forced_demote_prepares=%" PRIu64
         " forced_demote_finalizes=%" PRIu64 " forced_demote_rows_equal=%d"
         " recovered_prepares=%" PRIu64
         " construction_failure_mask=0x%02X"
         " construction_failure_attempts=%" PRIu64
         " construction_failure_rows_equal=%d"
         " partial_admission_table=%s partial_admission_rows_published=%" PRIu64
         " partial_admission_attempts=%" PRIu64
         " partial_admission_error_code=%d partial_admission_rows=%zu"
         " nav_cold_hits_l10=%" PRIu64 " nav_cold_misses_l10=%" PRIu64
         " nav_cold_slab_misses_l10=%" PRIu64 " nav_cold_adj_misses_l10=%" PRIu64
         " nav_cold_bytes_l10=%" PRIu64 " nav_warm_hits_l10=%" PRIu64
         " nav_warm_adj_hits_l10=%" PRIu64 " nav_warm_adj_misses_l10=%" PRIu64
         " nav_uncached_misses_l10=%" PRIu64 " nav_uncached_bytes_l10=%" PRIu64
         " nav_invalidated_misses=%" PRIu64 " nav_total_evictions=%" PRIu64
         " parity_rows_cold_vs_warm_l10=%d"
         " parity_rows_cold_vs_uncached_l10=%d\n",
         SUCCESS_TABLE, (uint64_t)success_population,
         success_candidate.effective_quantizer,
         success_candidate.code_row_count, success_candidate.total_units,
         ok_cold_l10.after_finalize.prepares,
         ok_cold_l100.after_finalize.prepares,
         ok_cold_l10.after_finalize.finalizes,
         ok_cold_l100.after_finalize.finalizes, ok_cold_l10.last_search_l,
         ok_cold_l100.last_search_l, ok_cold_l10.query.rerank,
         ok_cold_l100.query.rerank, ok_cold_l10.query.code_bulk,
         ok_cold_l10.query.memused, ok_cold_l100.query.memused, NONE_TABLE,
         (uint64_t)none_population, none_candidate.code_row_count,
         none_cold_l10.query.rerank, none_cold_l10.query.code_bulk,
         FORCED_ERROR_TABLE, (uint64_t)error_population, forced.step_code,
         forced.after_finalize.prepares, forced.after_finalize.finalizes,
         ok_cold_l10.after_finalize.prepares + ok_cold_l10.retained_before ==
             ok_cold_l10.after_finalize.finalizes + ok_cold_l10.retained_after,
         ok_cold_l100.after_finalize.prepares +
                 ok_cold_l100.retained_before ==
             ok_cold_l100.after_finalize.finalizes +
                 ok_cold_l100.retained_after,
         forced.after_finalize.prepares + forced.retained_before ==
             forced.after_finalize.finalizes + forced.retained_after,
         ok_warm_l10.after_finalize.prepares, ok_warm_l10.retained_after,
         ok_proj_warm.after_finalize.prepares, ok_proj_cold.query.projection,
         none_proj_cold.query.last_query_visits, lifecycle_prepares,
         lifecycle_finalizes, lifecycle_retained,
         normal_result.after_finalize.prepares, demoted.rows,
         demoted.after_finalize.prepares, demoted.after_finalize.finalizes,
         knn_lists_identical(&normal_result.list, &demoted.list),
         recovered.after_finalize.prepares, (unsigned)READER_SHAPE_ALL,
         construction_all.prepare_attempts,
         knn_lists_identical(&normal_result.list, &construction_all.list),
         PARTIAL_ADMISSION_TABLE, (uint64_t)partial_population,
         partial.prepare_attempts, partial.step_code, partial.rows,
         ok_cold_l10.query.nav_hits, ok_cold_l10.query.nav_misses,
         ok_cold_l10.query.nav_slab_misses, ok_cold_l10.query.nav_adj_misses,
         ok_cold_l10.query.nav_bytes, ok_warm_l10.query.nav_hits,
         ok_warm_l10.query.nav_adj_hits, ok_warm_l10.query.nav_adj_misses,
         ok_uncached_l10.query.nav_misses, ok_uncached_l10.query.nav_bytes,
         invalidated.query.nav_misses, test_api.nav_cache_evictions(),
         knn_lists_identical(&ok_cold_l10.list, &ok_warm_l10.list),
         knn_lists_identical(&ok_cold_l10.list, &ok_uncached_l10.list));
  if (failures != 0) {
    printf("FAIL: %d of %d native query-count checks failed (SQLite %s)\n",
           failures, failures + checks, sqlite3_libversion());
    return 1;
  }
  printf("PASS: %d native query-count checks (SQLite %s)\n", checks,
         sqlite3_libversion());
  return 0;
}
