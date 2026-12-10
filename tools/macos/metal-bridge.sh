#!/bin/sh
# Builds the bridge to Metal for MIX_GPU=metal (crates/mix_gpu/src/metal):
#   tools/macos/metal-bridge.sh OUTPUT_DIR WINDOWS_CC [--ensure]
# It writes OUTPUT_DIR/x86_64-unix/mix_metal.so, an x86_64 macOS library
# that calls Metal, and OUTPUT_DIR/x86_64-windows/mix_metal.dll, a PE stub
# marked as a Wine builtin DLL. Wine loads the stub with the library as its
# unix side when OUTPUT_DIR is on WINEDLLPATH. Mix loads the stub by its
# full path (MIX_METAL_DLL) or from beside mix.exe; Wine then loads
# the WINEDLLPATH copy and binds the library to it.
#
# WINDOWS_CC is the llvm-mingw clang for x86_64-w64-mingw32. The sources are
# kept here because the repository's asset policy allows shell scripts but
# not C or Objective-C files. The library is x86_64 because mix.exe runs
# under Rosetta: one process, one architecture. macOS 15 is the floor: the
# backend keeps all its memory resident through one MTLResidencySet.
set -e
out="$1"
cc="$2"
mode="${3:-build}"
if [ -z "$out" ] || [ -z "$cc" ] || { [ "$mode" != build ] && [ "$mode" != --ensure ]; }; then
    echo "usage: $0 OUTPUT_DIR WINDOWS_CC [--ensure]" >&2
    exit 2
fi
mkdir -p "$out/x86_64-unix" "$out/x86_64-windows"
if [ "${4:-}" != locked ]; then
    exec /usr/bin/lockf -k "$out/.mix-metal-build.lock" /bin/sh "$0" "$out" "$cc" "$mode" locked
fi
so="$out/x86_64-unix/mix_metal.so"
dll="$out/x86_64-windows/mix_metal.dll"
receipt="$out/.mix-metal-build"
cc_file="$(command -v "$cc")"

# The receipt covers the build inputs and both outputs. Hash contents so
# restoring a file with an old timestamp or replacing one output is detected.
fingerprint() {
    for input do
        digest="$(shasum -a 256 <"$input")" || return 1
        printf '%s\n' "${digest%% *}"
    done
}

sources="$(fingerprint "$0" "$cc_file")"
if [ "$mode" = --ensure ] && [ -s "$receipt" ] && [ -s "$so" ] && [ -s "$dll" ]; then
    if built="$(fingerprint "$so" "$dll")" && [ "$(cat "$receipt")" = "$(printf '%s\n' "$sources" "$built")" ]; then
        exit 0
    fi
fi

printf '%s\n' "Preparing the native Metal bridge" >&2
so_tmp="$so.tmp.$$"
dll_tmpdir=$(mktemp -d); dll_tmp="$dll_tmpdir/mix_metal.dll"
receipt_tmp="$receipt.tmp.$$"
trap 'rm -f "$so_tmp" "$dll_tmp" "$receipt_tmp"; rmdir "$dll_tmpdir" 2>/dev/null || true' EXIT

build_commit=$(git rev-parse --short HEAD 2>/dev/null || echo "")
build_branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "")
/usr/bin/clang -arch x86_64 -mmacosx-version-min=15.0 -O2 -g -fobjc-arc -fvisibility=hidden \
    -DMIXVI_BUILD_COMMIT="\"$build_commit\"" -DMIXVI_BUILD_BRANCH="\"$build_branch\"" \
    -Wall -Wno-unused-function -dynamiclib -install_name @rpath/mix_metal.so -o "$so_tmp" \
    -x objective-c - -framework Metal -weak_framework MetalFX -framework QuartzCore -framework AppKit \
    -framework Foundation -framework IOSurface <<'OBJC'
// The unix side of Mix's Metal backend. Wine calls these entries from
// mix.exe through ntdll's __wine_unix_call with one argument pointer, on
// the calling thread's unix stack (1 MiB). Every argument struct holds only
// 64-bit words and byte arrays, so Win64 and SysV lay it out alike; the Rust
// side (crates/mix_gpu/src/metal/bridge.rs) declares the same structs.
//
// Objects are handed to the PE side as handles: a retained pointer as a
// 64-bit word, released by the release entry. Both halves share one address
// space, so the PE side's memory (command streams, argument bytes, uploads)
// is read here in place.
#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <IOSurface/IOSurface.h>
#import <QuartzCore/QuartzCore.h>
#import <QuartzCore/CAMetalLayer.h>
#include <objc/runtime.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <spawn.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <errno.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

typedef uint32_t NTSTATUS;
typedef uint64_t u64;

// Raised whenever an entry, an argument struct or a stream command changes.
#define ABI 28

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLSharedEvent> event;
static id<MTLEvent> chain_event;
// Opt-in shader converter trials for GPU cost (off by default): leave out
// bounds checks (`MIX_METAL_IR_NO_BOUNDS=1`), globally coherent views
// (`MIX_METAL_IR_NOT_COHERENT=1`) or loop yields
// (`MIX_METAL_IR_NO_YIELD=1`). Each gets its own converted-shader cache.
static int ir_trial_on(const char *name)
{
    const char *v = getenv(name);
    return v && strcmp(v, "1") == 0;
}
// Every resource is untracked, so Metal orders nothing by itself: every
// encoder waits for this fence when it starts and updates it when it ends,
// which keeps all work on the queue in order (to be relaxed later).
static id<MTLFence> fence;
#define RES_SHARDS 32
static id<MTLResidencySet> res_shards[RES_SHARDS];
static os_unfair_lock residency_lock = OS_UNFAIR_LOCK_INIT;
// Sharded residency sets: shard 0 holds pooled MTLHeaps (rarely modified after
// boot); shards 1..RES_SHARDS-1 hold individual MTLBuffers/MTLTextures using an
// active bucket so a single new span commits only a tiny <=64-allocation shard
// instead of re-validating 2,500+ allocations (~50 ms) in the kernel.
static NSMutableDictionary<NSValue *, NSNumber *> *residency_members;
static NSMutableSet *shard_pending_add[RES_SHARDS];
static NSMutableSet *shard_pending_remove[RES_SHARDS];
static int shard_added[RES_SHARDS];
static u64 shard_removed[RES_SHARDS];
static u64 shard_ops[RES_SHARDS];
static u64 shard_count[RES_SHARDS];
static int active_buf_shard = 1;
static int residency_added;
static u64 residency_removed;
static u64 residency_kept_off;   // removals of allocations the set did not hold
static u64 residency_commits;
static u64 residency_ops;
// What the set holds, by kind (bytes and allocations), so the frame line can
// say what is in it beside the wraps the budget moves: the texture copies'
// heaps (whole heaps, however little of them is used), textures of their own,
// buffers of their own. Kept at add and remove, where the object is alive and
// its kind is known.
static u64 residency_heap_bytes, residency_tex_bytes, residency_buf_bytes;
static u64 residency_heaps, residency_textures, residency_buffers;
static NSMutableSet *residency_heap_set;
// Allocations explicitly removed from the residency set via `resident_call`
// (`on=0`) that are still alive on the device (and therefore count toward
// `outside_mib` until re-added or released).
static NSMutableDictionary<NSValue *, NSNumber *> *residency_evicted;
static u64 residency_evicted_bytes;
static const u64 RESIDENCY_BATCH = 512;
/// Allocations the set may hold: past this, the backend asks for less rather
/// than grow it (the kernel's accounting of one set was where a 12,146
/// allocation set panicked).
static const u64 RESIDENCY_MAX_ALLOCATIONS = 8192;
// Metal IR (converted MTLLibrary + reflection) and sharded MTLBinaryArchive cache.
// `read_archives` is swapped under `archive_read_lock` only when a shard is opened
// on demand (see `load_archive_shard`), so all pipeline worker threads look up
// cached binaries in parallel. Cache misses compile and return immediately, then
// record asynchronously into a small <=32 MiB delta shard on a background serial
// queue (never blocking lookups or stalling on huge saves).
//
// A small Mac opens one shard at init and the others as its compiles miss
// (`MIX_METAL_ARCHIVE_SHARDS`), and keeps fewer converted programs in memory
// (`MIX_METAL_IR_CACHE_ENTRIES`): the converted libraries and their
// reflection are the pipeline state that stays in RAM with the title's shaders.
static NSString *ir_cache_dir;
static NSString *archive_root;
static NSString *write_archive_path;
static NSMutableDictionary<NSString *, NSArray *> *ir_cache;
static NSMutableArray<NSString *> *ir_order;
static os_unfair_lock ir_cache_lock = OS_UNFAIR_LOCK_INIT;
static u64 ir_cache_max;
static NSArray<id<MTLBinaryArchive>> *read_archives;
static os_unfair_lock archive_read_lock = OS_UNFAIR_LOCK_INIT;
static id<MTLBinaryArchive> write_archive;
static int write_archive_loaded;
static int write_shard_idx;
/// The first shard the writer owns: 0, or 32 when the extension is in use and
/// the first 32 belong to launchers that do not know about it.
static int write_first_shard;
static dispatch_queue_t archive_save_queue;
static _Atomic u64 archive_dirty_count, archive_save_scheduled, archive_pending;
static _Atomic u64 archive_hits, archive_misses, archive_grown;
static int archive_prebuild_report;
static int archive_prebuild;
static _Atomic u64 archive_prebuild_waits, archive_prebuild_skips;
static int gpu_family;
static id<MTLBuffer> ambient_cells, ambient_points;

static const u64 ARCHIVE_SHARD_MAX_BYTES = 32ull << 20;
/// A constant expression, so the shard tables below are plain arrays.
enum { LEGACY_LAST_SHARD = 31, EXTENDED_LAST_SHARD = 99 };
/// Upper bound for writes. Readers can use every shard preparation produced.
static int archive_last_shard = LEGACY_LAST_SHARD;
static int extended_writer_lock = -1;
/// Shards found on disk at init, whether each was opened, and how many to open
/// at init (0: all of them, as before).
static unsigned char archive_present[EXTENDED_LAST_SHARD + 1];
static unsigned char archive_open[EXTENDED_LAST_SHARD + 1];
static int archive_shards;
static int archive_eager;
static int archive_limited;

static NSString *archive_shard_path(int idx)
{
    if (!archive_root) return nil;
    if (idx <= 0) return [archive_root stringByAppendingPathComponent:@"pipelines.metallib"];
    return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-%02d.metallib", idx]];
}

static u64 file_size_bytes(NSString *path)
{
    if (!path) return 0;
    struct stat st;
    return (stat(path.UTF8String, &st) == 0 && st.st_size > 0) ? (u64)st.st_size : 0;
}

/// The shard the writer owns that was written longest ago (`except`: skip one,
/// the current write shard), or -1 when it owns none with a file. With every
/// shard at the cap this is the slot the writer retires, so the archive cycles
/// through its shards instead of rewriting the newest one from empty every run.
static int coldest_shard(int except)
{
    int best = -1;
    struct timespec best_t = {0};
    for (int idx = write_first_shard; idx <= archive_last_shard; idx++) {
        if (idx == except) continue;
        NSString *p = archive_shard_path(idx);
        if (!p) continue;
        struct stat st;
        if (stat(p.UTF8String, &st) != 0) continue;
        if (best < 0 || st.st_mtimespec.tv_sec < best_t.tv_sec
            || (st.st_mtimespec.tv_sec == best_t.tv_sec && st.st_mtimespec.tv_nsec < best_t.tv_nsec)) {
            best = idx;
            best_t = st.st_mtimespec;
        }
    }
    return best;
}

/// The Mac's memory. The driver's working set on this M3 Pro (18 GB) is 13.3 GiB
/// for a title that commits more than that, so what the backend keeps in memory
/// of its own has to be smaller there than on a large Mac; the PE side cannot
/// ask (it runs under Wine and Rosetta), so the memory is read here.
static u64 physical_memory_bytes(void)
{
    static u64 bytes;
    if (!bytes) bytes = (u64)[[NSProcessInfo processInfo] physicalMemory];
    return bytes;
}

/// A switch's value, `fallback` when unset, empty or not a number.
static u64 env_u64(const char *name, u64 fallback)
{
    const char *v = getenv(name);
    if (!v || !v[0]) return fallback;
    char *end = NULL;
    unsigned long long n = strtoull(v, &end, 10);
    return end == v ? fallback : (u64)n;
}

/// Whether this is a small Mac (under 32 GB): the switches below default on only
/// there, and leave the backend as it was on a large one.
static int small_mac(void)
{
    static int small = -1;
    if (small < 0) small = physical_memory_bytes() != 0 && physical_memory_bytes() < (32ull << 30);
    return small;
}

/// Opens archive shard `idx` and adds it to what lookups see; whether it opened.
static int load_archive_shard(int idx)
{
    NSString *p = archive_shard_path(idx);
    if (!p || !archive_present[idx] || archive_open[idx]) return 0;
    MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
    bd.url = [NSURL fileURLWithPath:p];
    NSError *err = nil;
    id<MTLBinaryArchive> a = [device newBinaryArchiveWithDescriptor:bd error:&err];
    if (!a) {
        fprintf(stderr, "mix_metal: binary archive %s reload failed (%s), skipping\n",
                p.lastPathComponent.UTF8String ?: "?", err.localizedDescription.UTF8String ?: "?");
        return 0;
    }
    os_unfair_lock_lock(&archive_read_lock);
    NSMutableArray<id<MTLBinaryArchive>> *m = [read_archives mutableCopy] ?: [NSMutableArray new];
    [m addObject:a];
    read_archives = [m copy];
    archive_open[idx] = 1;
    os_unfair_lock_unlock(&archive_read_lock);
    return 1;
}

/// The archives lookups use (0: not loaded). Read under the lock, since a shard
/// may be opened on demand by another worker thread's miss.
static NSArray<id<MTLBinaryArchive>> *archives_for_lookup(void)
{
    os_unfair_lock_lock(&archive_read_lock);
    NSArray<id<MTLBinaryArchive>> *a = read_archives;
    os_unfair_lock_unlock(&archive_read_lock);
    return a;
}

/// Opens the next shard not open yet: one more gets looked in, once its miss
/// says the shards in memory do not hold the pipeline. Returns whether one opened.
static int grow_archives(void)
{
    if (!archive_limited) return 0;
    // One worker opens the next shard; the others' misses look again after it.
    static os_unfair_lock grow_lock = OS_UNFAIR_LOCK_INIT;
    os_unfair_lock_lock(&grow_lock);
    for (int idx = 0; idx <= EXTENDED_LAST_SHARD; idx++) {
        if (load_archive_shard(idx)) {
            atomic_fetch_add(&archive_grown, 1);
            os_unfair_lock_unlock(&grow_lock);
            return 1;
        }
    }
    os_unfair_lock_unlock(&grow_lock);
    return 0;
}

static void init_cache(void)
{
    for (gpu_family = 1010; gpu_family > 1001 && ![device supportsFamily:(MTLGPUFamily)gpu_family]; gpu_family--) {}
    ir_cache = [NSMutableDictionary new];
    ir_order = [NSMutableArray new];
    // Converted programs kept in memory (`MIX_METAL_IR_CACHE_ENTRIES`): each
    // holds its MTLLibrary and the converter's reflection, about 0.2 MiB by the
    // 81 shaders of the first run on this Mac. The cache was emptied wholesale at
    // 512 entries; now the oldest half goes instead, and a small Mac keeps 96.
    // 0: no cap.
    ir_cache_max = env_u64("MIX_METAL_IR_CACHE_ENTRIES", small_mac() ? 96 : 512);
    // Archive shards opened at init (`MIX_METAL_ARCHIVE_SHARDS`): the rest are
    // opened on demand, one at a time, as compiles miss. 0: every shard, as before.
    archive_eager = (int)env_u64("MIX_METAL_ARCHIVE_SHARDS", small_mac() ? 1 : 0);
    if (getenv("MIX_METAL_NO_CACHE")) return;
    const char *raw = getenv("MIX_METAL_CACHE");
    if (!raw || !raw[0]) raw = getenv("MIX_CACHE_DIR");
    if (!raw || !raw[0]) return;
    // Convert Wine Z:\... paths to POSIX /...
    char buf[1024];
    size_t i = 0, o = 0;
    if ((raw[0] == 'Z' || raw[0] == 'z') && raw[1] == ':') i = 2;
    for (; raw[i] && o + 1 < sizeof(buf); i++) buf[o++] = raw[i] == '\\' ? '/' : raw[i];
    buf[o] = 0;
    if (buf[0] != '/') return;
    NSString *base = [NSString stringWithUTF8String:buf];
    // Converter trials (`ir_trial_*`) convert into a cache of their own so
    // shaders converted with the standard settings are never reused for them.
    NSString *tag = [NSString stringWithFormat:@"metal-cache-v1-f%d%s%s%s%s", gpu_family,
                     ir_trial_on("MIX_METAL_IR_NO_BOUNDS") ? "-nobounds" : "",
                     ir_trial_on("MIX_METAL_IR_NOT_COHERENT") ? "-notcoherent" : "",
                     ir_trial_on("MIX_METAL_IR_NO_YIELD") ? "-noyield" : "",
                     ir_trial_on("MIX_METAL_IR_NO_INVARIANCE") ? "-noinv" : ""];
    NSString *root = [base stringByAppendingPathComponent:tag];
    ir_cache_dir = [root stringByAppendingPathComponent:@"ir"];
    archive_root = root;
    NSError *err = nil;
    if (![[NSFileManager defaultManager] createDirectoryAtPath:ir_cache_dir withIntermediateDirectories:YES attributes:nil error:&err]) {
        ir_cache_dir = nil;
        archive_root = nil;
        return;
    }
    dispatch_queue_attr_t qa = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_BACKGROUND, 0);
    archive_save_queue = dispatch_queue_create("mix.metal.archive_save", qa);
    read_archives = @[];
    archive_prebuild_report = getenv("MIX_METAL_PREBUILD_ARCHIVE") != NULL;
    archive_prebuild = env_u64("MIX_METAL_PREBUILD_ARCHIVE", 0) == 1;
    const char *extend = getenv("MIX_METAL_EXTEND_ARCHIVE");
    if (extend && strcmp(extend, "1") == 0) archive_last_shard = EXTENDED_LAST_SHARD;
    int last_existing = -1;
    u64 last_size = 0;
    for (int idx = 0; idx <= EXTENDED_LAST_SHARD; idx++) {
        u64 sz = file_size_bytes(archive_shard_path(idx));
        if (!sz) continue;
        archive_present[idx] = 1;
        archive_shards++;
        if (idx <= archive_last_shard) {
            last_existing = idx;
            last_size = sz;
        }
    }
    archive_limited = archive_eager > 0 && archive_eager < archive_shards;
    for (int idx = 0, opened = 0; idx <= EXTENDED_LAST_SHARD && opened < (archive_limited ? archive_eager : archive_shards); idx++) {
        if (load_archive_shard(idx)) opened++;
    }
    if (archive_limited) {
        fprintf(stderr, "mix_metal: %d of %d binary archive shards opened at init, the rest on demand "
                        "(MIX_METAL_ARCHIVE_SHARDS)\n", archive_eager, archive_shards);
    }
    // The optional writer owns only shards 32..99. Existing launchers can
    // keep using the first 32, even while another process records additions.
    if (archive_last_shard == EXTENDED_LAST_SHARD) {
        NSString *lock_path = [archive_root stringByAppendingPathComponent:@"archive-extension.lock"];
        extended_writer_lock = open(lock_path.fileSystemRepresentation, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (extended_writer_lock < 0 || flock(extended_writer_lock, LOCK_EX | LOCK_NB) != 0) {
            if (extended_writer_lock >= 0) close(extended_writer_lock);
            extended_writer_lock = -1;
            return; // Read-only while another writer holds the extension.
        }
        // Rescan while holding the lock: a preceding writer may have just exited.
        last_existing = LEGACY_LAST_SHARD;
        last_size = ARCHIVE_SHARD_MAX_BYTES;
        write_first_shard = LEGACY_LAST_SHARD + 1;
        for (int i = LEGACY_LAST_SHARD + 1; i <= archive_last_shard; i++) {
            u64 size = file_size_bytes(archive_shard_path(i));
            if (size) { last_existing = i; last_size = size; }
        }
    }
    if (last_existing < 0) {
        write_shard_idx = 0;
    } else if (last_size < ARCHIVE_SHARD_MAX_BYTES) {
        write_shard_idx = last_existing;
    } else if (last_existing < archive_last_shard) {
        write_shard_idx = last_existing + 1;
    } else {
        // Every shard the writer owns is at the cap. Write into the one written
        // longest ago rather than the newest: rewriting the newest from empty
        // each run keeps only the run before this one and freezes the rest.
        int slot = coldest_shard(-1);
        write_shard_idx = slot >= 0 ? slot : archive_last_shard;
    }
    write_archive_path = archive_shard_path(write_shard_idx);
}

static void ensure_write_archive_on_queue(void)
{
    if (write_archive_loaded) return;
    write_archive_loaded = 1;
    if (!write_archive_path) return;
    MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
    NSError *err = nil;
    u64 sz = file_size_bytes(write_archive_path);
    if (sz > 0 && sz < ARCHIVE_SHARD_MAX_BYTES) {
        bd.url = [NSURL fileURLWithPath:write_archive_path];
        write_archive = [device newBinaryArchiveWithDescriptor:bd error:&err];
    }
    if (!write_archive && sz && archive_last_shard == EXTENDED_LAST_SHARD) {
        // Preserve an archive Metal could not reopen, even when partially full.
        if (write_shard_idx == archive_last_shard) { write_archive_path = nil; return; }
        write_archive_path = archive_shard_path(++write_shard_idx);
    }
    if (!write_archive) {
        bd.url = nil;
        write_archive = [device newBinaryArchiveWithDescriptor:bd error:&err];
    }
}

static NSMutableArray<void (^)(id<MTLBinaryArchive>)> *archive_unsaved;
static _Atomic u64 archive_dropped;
static const NSUInteger ARCHIVE_RESCUE_MAX = 256;

static id<MTLBinaryArchive> archive_rebuilt_on_queue(NSArray<void (^)(id<MTLBinaryArchive>)> *adds)
{
    MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
    NSError *err = nil;
    id<MTLBinaryArchive> a = nil;
    if (file_size_bytes(write_archive_path) > 0) {
        bd.url = [NSURL fileURLWithPath:write_archive_path];
        a = [device newBinaryArchiveWithDescriptor:bd error:&err];
    }
    if (!a) {
        bd.url = nil;
        a = [device newBinaryArchiveWithDescriptor:bd error:&err];
    }
    if (!a) return nil;
    for (void (^add)(id<MTLBinaryArchive>) in adds) add(a);
    return a;
}

static int archive_rescue_on_queue(NSString *tmp)
{
    NSArray<void (^)(id<MTLBinaryArchive>)> *adds = [archive_unsaved copy];
    if (adds.count == 0) return 0;
    NSMutableArray<void (^)(id<MTLBinaryArchive>)> *good = [NSMutableArray new];
    NSMutableArray<void (^)(id<MTLBinaryArchive>)> *dropped = [NSMutableArray new];
    NSURL *tmp_url = [NSURL fileURLWithPath:tmp];
    for (void (^add)(id<MTLBinaryArchive>) in adds) {
        if (good.count + dropped.count >= ARCHIVE_RESCUE_MAX) {
            [dropped addObject:add];
            continue;
        }
        @autoreleasepool {
            NSError *err = nil;
            id<MTLBinaryArchive> alone = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
            if (!alone) {
                [dropped addObject:add];
                continue;
            }
            add(alone);
            err = nil;
            if ([alone serializeToURL:tmp_url error:&err]) {
                [good addObject:add];
            } else {
                [dropped addObject:add];
            }
        }
    }
    unlink(tmp.UTF8String);
    if (good.count == 0) {
        atomic_fetch_add(&archive_dropped, dropped.count);
        [archive_unsaved removeAllObjects];
        return 0;
    }
    id<MTLBinaryArchive> rebuilt = archive_rebuilt_on_queue(good);
    NSError *err = nil;
    if (!rebuilt || ![rebuilt serializeToURL:tmp_url error:&err]) {
        unlink(tmp.UTF8String);
        return 0;
    }
    if (rename(tmp.UTF8String, write_archive_path.UTF8String) != 0) {
        unlink(tmp.UTF8String);
        return 0;
    }
    write_archive = rebuilt;
    [archive_unsaved removeAllObjects];
    atomic_fetch_add(&archive_dropped, dropped.count);
    fprintf(stderr, "mix_metal: binary archive %s: kept %lu of %lu new pipelines, dropped %lu it cannot serialize\n",
            write_archive_path.lastPathComponent.UTF8String ?: "?", (unsigned long)good.count,
            (unsigned long)adds.count, (unsigned long)dropped.count);
    return 1;
}

static void archive_roll_on_queue(void)
{
    if (file_size_bytes(write_archive_path) < ARCHIVE_SHARD_MAX_BYTES) return;
    // The next shard, or with the last one full the coldest of the others: the
    // shard just written keeps its file, so a run's pipelines survive the runs
    // after it instead of being rewritten from empty again and again.
    int next = write_shard_idx < archive_last_shard ? write_shard_idx + 1
                                                    : coldest_shard(write_shard_idx);
    if (next < 0 || next == write_shard_idx) return;
    write_shard_idx = next;
    write_archive_path = archive_shard_path(write_shard_idx);
    MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
    write_archive = [device newBinaryArchiveWithDescriptor:bd error:nil];
}

static void save_archive_on_queue(void)
{
    if (!write_archive || !write_archive_path) return;
    u64 dirty = atomic_exchange(&archive_dirty_count, 0);
    if (!dirty) return;
    NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d", write_archive_path, (int)getpid()];
    NSURL *tmp_url = [NSURL fileURLWithPath:tmp];
    NSError *err = nil;
    BOOL ok = [write_archive serializeToURL:tmp_url error:&err];
    if (ok) {
        if (rename(tmp.UTF8String, write_archive_path.UTF8String) != 0) {
            unlink(tmp.UTF8String);
            return;
        }
        [archive_unsaved removeAllObjects];
        archive_roll_on_queue();
    } else {
        unlink(tmp.UTF8String);
        if (archive_rescue_on_queue(tmp)) {
            archive_roll_on_queue();
            return;
        }
        // Reset a poisoned write archive so future pipelines still serialize cleanly.
        write_archive = nil;
        write_archive_loaded = 0;
        [archive_unsaved removeAllObjects];
        if (write_shard_idx < archive_last_shard) {
            write_shard_idx++;
            write_archive_path = archive_shard_path(write_shard_idx);
        }
    }
}

static void mark_archive_dirty_on_queue(void)
{
    u64 n = atomic_fetch_add(&archive_dirty_count, 1) + 1;
    if (!archive_save_queue) return;
    // Each save serializes the whole shard, and the system's archiver leaves
    // a gpuarchiver-* folder of its own in the app's cache folder per save
    // that is never reused: at 64 adds a save, a long session left about
    // 7,000 of them a day (gigabytes). Saving in bigger batches
    // (`MIX_METAL_ARCHIVE_SAVE_EVERY`, 256 by default) cuts that; the 15 s
    // timer below still saves a smaller batch.
    static u64 save_every;
    if (!save_every) {
        u64 v = env_u64("MIX_METAL_ARCHIVE_SAVE_EVERY", 256);
        save_every = v ? v : 256;
    }
    if (n >= save_every) {
        save_archive_on_queue();
        return;
    }
    if (atomic_exchange(&archive_save_scheduled, 1) == 0) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 15LL * NSEC_PER_SEC), archive_save_queue, ^{
            @autoreleasepool {
                save_archive_on_queue();
            }
            atomic_store(&archive_save_scheduled, 0);
        });
    }
}

static int archive_write_enabled(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("MTL_SHADER_VALIDATION");
    return on && archive_save_queue != nil;
}

static void add_archive_on_queue(void (^add_fn)(id<MTLBinaryArchive>))
{
    @autoreleasepool {
        ensure_write_archive_on_queue();
        if (!write_archive) return;
        add_fn(write_archive);
        if (!archive_unsaved) archive_unsaved = [NSMutableArray new];
        [archive_unsaved addObject:[add_fn copy]];
        mark_archive_dirty_on_queue();
    }
}

static void enqueue_archive_add(void (^add_fn)(id<MTLBinaryArchive>))
{
    if (!archive_write_enabled()) return;
    if (atomic_fetch_add(&archive_pending, 1) >= 128) {
        atomic_fetch_sub(&archive_pending, 1);
        // Preparation must keep each compiled addition. Wait behind pending
        // saves rather than adding to the asynchronous backlog.
        if (archive_prebuild) {
            atomic_fetch_add(&archive_prebuild_waits, 1);
            dispatch_sync(archive_save_queue, ^{ add_archive_on_queue(add_fn); });
        } else if (archive_prebuild_report) {
            atomic_fetch_add(&archive_prebuild_skips, 1);
        }
        return;
    }
    dispatch_async(archive_save_queue, ^{
        add_archive_on_queue(add_fn);
        atomic_fetch_sub(&archive_pending, 1);
    });
}

// 20: persist every pipeline archive addition queued before this call.
static NTSTATUS flush_archives(void *p)
{
    (void)p;
    if (!archive_save_queue) return 0;
    dispatch_sync(archive_save_queue, ^{
        @autoreleasepool {
            ensure_write_archive_on_queue();
            save_archive_on_queue();
        }
    });
    if (archive_prebuild_report) {
        fprintf(stderr, "mix_metal: prebuild archive queue waits=%llu saturated_skips=%llu rescue_dropped=%llu hits=%llu misses=%llu\n",
                (unsigned long long)atomic_exchange(&archive_prebuild_waits, 0),
                (unsigned long long)atomic_exchange(&archive_prebuild_skips, 0),
                (unsigned long long)atomic_load(&archive_dropped),
                (unsigned long long)atomic_load(&archive_hits),
                (unsigned long long)atomic_load(&archive_misses));
    }
    return 0;
}
// Serials are taken and committed under this lock, so they rise in the
// queue's order.
static pthread_mutex_t submit_lock = PTHREAD_MUTEX_INITIALIZER;
static u64 last_serial;
// PE memory: the last serial the GPU finished, and how many command buffers
// ended in an error.
static _Atomic u64 *completion_word;
static _Atomic u64 *error_word;
// Nanoseconds the GPU spent running command buffers, summed.
static _Atomic u64 *gpu_word;
// Nanoseconds the GPU sat idle between one command buffer's end and the next
// one's start, summed, and how many gaps that is: counted only when the
// caller hands the words (`MIX_METAL_WAIT_STATS`).
static _Atomic u64 *gap_word;
static _Atomic u64 *gap_count_word;
// That gap split at the commit: how late a command buffer was committed past
// the previous one's GPU end (the GPU had drained: the work arrived late) and
// how many commits that is, then - for a commit made while the GPU was still
// busy - the time from the commit to the GPU starting it (the driver's
// turnaround) and how many commits that is.
static _Atomic u64 *late_word;
static _Atomic u64 *late_count_word;
static _Atomic u64 *busy_delay_word;
static _Atomic u64 *busy_delay_count_word;
// The end of the last command buffer the GPU finished, in its own clock
// (`GPUEndTime`).
static _Atomic u64 last_gpu_end;
// The command buffers' GPU intervals since the PE side last took them, as
// (start, end) pairs of nanoseconds in a ring of interval_slots pairs.
// `interval_head` counts what has been written and is published after its
// pair; the handlers write it under this lock, so a pair is whole when its
// count is seen.
static _Atomic u64 *interval_head;
static u64 *interval_ring;
static u64 interval_slots;
static pthread_mutex_t interval_lock = PTHREAD_MUTEX_INITIALIZER;

static void record_interval(double start, double end)
{
    if (!interval_head || !interval_ring || !interval_slots) return;
    pthread_mutex_lock(&interval_lock);
    u64 index = atomic_load_explicit(interval_head, memory_order_relaxed) + 1;
    u64 at = (index - 1) % interval_slots;
    interval_ring[2 * at] = (u64)(start * 1e9);
    interval_ring[2 * at + 1] = (u64)(end * 1e9);
    atomic_store_explicit(interval_head, index, memory_order_release);
    pthread_mutex_unlock(&interval_lock);
}

static u64 now_ns(void)
{
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return mach_absolute_time() * base.numer / base.denom;
}

// Opt-in GPU stream profiler (`MIX_METAL_STATS=1`): summarizes per-frame
// Metal encoder/draw/dispatch/barrier/residency counts every ~5 s on stderr.
static int metal_stats = -1;
struct stream_stats {
    u64 frames, cbs, words, tlab_bytes;
    u64 compute_enc, render_enc, blit_enc;
    u64 dispatches, draws, mesh_draws;
    u64 ind_c_batches, ind_c_calls, ind_c_direct, ind_r_batches, ind_r_calls;
    u64 barriers_c, barriers_r, ambient, sync_depth, clear_uav, res_commits;
    u64 inline_copy, inline_fill;
    u64 fence_kept, fence_skipped, fence_first;
    u64 t_lock_ns, t_scratch_ns, t_enc_ns, t_res_ns, t_com_ns;
    u64 last_report_ns;
};
static struct stream_stats gstats;

static int stats_enabled(void)
{
    if (metal_stats < 0) {
        const char *v = getenv("MIX_METAL_STATS");
        metal_stats = (v && v[0] && strcmp(v, "0") != 0) ? 1 : 0;
    }
    return metal_stats;
}

// Opt-in Instruments labels (`MIX_METAL_PROFILE_LABELS=1`): names every
// command buffer and encoder after the pipeline it runs, so a trace's GPU
// intervals attribute time per shader (`tools/macos/profile/`). The Rust side
// prints each pipeline's handle and shader hash under the same switch. Labels
// cost nothing when no recorder is attached; off by default.
static int profile_labels = -1;
static int labels_enabled(void)
{
    if (profile_labels < 0) {
        const char *v = getenv("MIX_METAL_PROFILE_LABELS");
        profile_labels = (v && v[0] && strcmp(v, "0") != 0) ? 1 : 0;
    }
    return profile_labels;
}

// The hazard localizer: a picture that flashes dark and bright at random is a
// read-before-write between two passes, so these switches ask for the barriers
// the port otherwise leaves out and see whether the flashes go.
//
//   MIX_BARRIER_EVERY_DISPATCH=1  every one of them at once, plus a barrier
//                                     before every dispatch and render pass and
//                                     serial dispatch instead of concurrent
//   MIX_BARRIER_NO_RO_SKIP=1      the read-only state transition the guest
//                                     asks for becomes a real barrier
//                                     (crates/mix_gpu/src/list/metal.rs)
//   MIX_BARRIER_NO_DIRTY_SKIP=1   no barrier is left out for having only
//                                     state commands since the one before it
//                                     (the compute_dirty/render_dirty gates
//                                     here, `Stream::barrier` on the Rust side)
//   MIX_BARRIER_NO_BATCH=1        the indirect clamp batch stops looking
//                                     past a dispatch for a barrier-free region
//
// All off by default: each costs encoder time, and the picture is unchanged
// unless one of the rules they override is hiding a hazard.
enum {
    BARRIER_FORCE_RO = 1,
    BARRIER_FORCE_DIRTY = 2,
    BARRIER_FORCE_BATCH = 4,
    BARRIER_EVERY = 8,
};
static int barrier_mode_get(void)
{
    static _Atomic int mode = -1;
    int m = atomic_load(&mode);
    if (m >= 0) return m;
    const char *v;
    m = 0;
    v = getenv("MIX_BARRIER_EVERY_DISPATCH");
    if (v && strcmp(v, "0") != 0) m |= BARRIER_FORCE_RO | BARRIER_FORCE_DIRTY | BARRIER_FORCE_BATCH | BARRIER_EVERY;
    v = getenv("MIX_BARRIER_NO_RO_SKIP");
    if (v && strcmp(v, "0") != 0) m |= BARRIER_FORCE_RO;
    v = getenv("MIX_BARRIER_NO_DIRTY_SKIP");
    if (v && strcmp(v, "0") != 0) m |= BARRIER_FORCE_DIRTY;
    v = getenv("MIX_BARRIER_NO_BATCH");
    if (v && strcmp(v, "0") != 0) m |= BARRIER_FORCE_BATCH;
    atomic_store(&mode, m);
    return m;
}

// `MIX_METAL_NARROW_CLAMP_BARRIER=1`: the barrier the indirect clamp batch
// puts before itself orders buffers only, not `MTLBarrierScopeTextures` as
// well. The batch reads the title's argument and count buffers and writes this
// submission's scratch; clamping a draw or dispatch's arguments never reads or
// rewrites a texture, so the wide scope made every clamp wait on texture caches
// it does not touch (macbox-gdk 8edfffc). The barrier after the batch is
// already buffers-only. Off by default.
static int narrow_clamp_barrier_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("MIX_METAL_NARROW_CLAMP_BARRIER");
        on = (v && v[0] && strcmp(v, "0") != 0) ? 1 : 0;
        if (on) fprintf(stderr, "mix_metal: narrow clamp pre-barrier on (buffers only)\n");
    }
    return on;
}

// `MIX_METAL_ENCODER_FENCES=deps` (`crates/mix_gpu/src/encfence.rs`): an
// encoder starts without `waitForFence:local_fence` where the port's walk of
// the stream proved it and the encoders since the last encoded wait share no
// resource. The port writes the decision into bit 32 of the header word of the
// command that opens the encoder (`ENC_FENCE_SKIP` below); every encoder still
// ends with `updateFence:local_fence`, and the fence is one object per command
// buffer, so a wait that is left out orders nothing and a later wait still
// covers everything before it. Off by default: where the walk cannot see what a
// command reaches (a program reading or writing through a bound descriptor
// heap, a title address in the operands or the argument bytes) it keeps the
// wait, and the run's `fen(k= s= f=)` and the port's own line say what it did.
// Read once, like the localizer.
static int fence_deps_get(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("MIX_METAL_ENCODER_FENCES");
        on = (v && (!strcmp(v, "deps") || !strcmp(v, "1"))) ? 1 : 0;
        if (on) {
            fprintf(stderr,
                    "mix_metal: MIX_METAL_ENCODER_FENCES=deps: an encoder starts without "
                    "waitForFence:local_fence where the port proved it shares no resource with the "
                    "encoders since the last encoded wait; stats/frame says fen(k= kept, s= left "
                    "out, f= a buffer's first)\n");
        }
    }
    return on;
}

// Opt-in GPU time per pipeline (`MIX_METAL_PASS_TIMING=1`, or
// `MIX_GPU_PASS_STATS=1` through `init_args::pass_stats`): Instruments
// cannot attach its Metal layer to this x86_64 Wine process, so the bridge
// samples stage-boundary timestamps at the start and end of every stream
// encoder. Each encoder's ticks are split between the programs it ran by
// their draws and dispatches, so the window's GPU time lands on pipeline
// handles instead of on whichever program happened to start the encoder. The
// top pipelines print beside `stats/frame` as `pass time` (the ids
// `MIX_METAL_PROFILE_LABELS=1` maps to shader hashes), or, when the
// caller pulls them (`pass_stats`), as named programs by the Rust side. Off
// by default.
#define PT_ENCODERS 512
// Program runs one command buffer's encoders list: (pipeline handle,
// invocations) pairs, a run of the same program being one pair.
#define PT_PAIRS 1024
#define PT_POOL 64
#define PT_TABLE 8192
static int pass_timing = -1;
// The caller pulls the samples itself (`MIX_GPU_PASS_STATS`).
static int ps_wanted = 0;
static id<MTLCounterSet> pt_set = nil;
static id<MTLCounterSampleBuffer> pt_pool[PT_POOL];
static int pt_pool_n = 0;
static os_unfair_lock pt_lock = OS_UNFAIR_LOCK_INIT;
static u64 pt_keys[PT_TABLE], pt_ticks[PT_TABLE], pt_calls[PT_TABLE];
static u64 pt_lost = 0;
// The ticks of the encoders that ran no draw or dispatch of a known program:
// blits, a pass's own clear.
static u64 pt_unattributed = 0;
static MTLTimestamp pt_cal_cpu = 0, pt_cal_gpu = 0;
static int pass_timing_enabled(void)
{
    if (pass_timing < 0) {
        const char *v = getenv("MIX_METAL_PASS_TIMING");
        int asked = ps_wanted || (v && v[0] && strcmp(v, "0") != 0);
        pass_timing = 0;
        if (asked && device
            && [device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            for (id<MTLCounterSet> set in device.counterSets)
                if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) pt_set = set;
            pass_timing = pt_set != nil;
            if (pass_timing) [device sampleTimestamps:&pt_cal_cpu gpuTimestamp:&pt_cal_gpu];
        }
        if (asked)
            fprintf(stderr, "mix_metal: pass timing %s\n",
                    pass_timing ? "on (stage-boundary timestamps per stream encoder)" : "unavailable on this device");
    }
    return pass_timing;
}
static id<MTLCounterSampleBuffer> pt_take(void)
{
    id<MTLCounterSampleBuffer> b = nil;
    os_unfair_lock_lock(&pt_lock);
    if (pt_pool_n) { b = pt_pool[--pt_pool_n]; pt_pool[pt_pool_n] = nil; }
    os_unfair_lock_unlock(&pt_lock);
    if (b) return b;
    MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet = pt_set;
    d.storageMode = MTLStorageModeShared;
    d.sampleCount = 2 * PT_ENCODERS;
    NSError *e = nil;
    return [device newCounterSampleBufferWithDescriptor:d error:&e];
}
static void pt_give(id<MTLCounterSampleBuffer> b)
{
    os_unfair_lock_lock(&pt_lock);
    if (pt_pool_n < PT_POOL) pt_pool[pt_pool_n++] = b;
    os_unfair_lock_unlock(&pt_lock);
}
// Adds `ticks` and `calls` invocations to a program's row (`pt_lock` held).
static void pt_add_locked(u64 key, u64 ticks, u64 calls)
{
    u64 h = (key * 0x9e3779b97f4a7c15ull) >> 51;
    for (u64 probe = 0; probe < PT_TABLE; probe++, h = (h + 1) & (PT_TABLE - 1)) {
        if (pt_keys[h] == key || !pt_calls[h]) {
            pt_keys[h] = key;
            pt_ticks[h] += ticks;
            pt_calls[h] += calls;
            return;
        }
    }
    // The window holds more programs than the table can name.
    pt_lost++;
}

// One command buffer's encoders ran: encoder i's programs are
// `keys[at[i] .. at[i] + n[i])` with their invocations in `calls` beside
// them. Each encoder's ticks are split between its programs by invocations
// (the last takes the remainder, so a split adds back up to the encoder's own
// time), and an encoder that ran no draw or dispatch of its own goes
// unattributed (a blit, a pass's clear).
static void pt_collect(id<MTLCounterSampleBuffer> b, const u64 *at, const u64 *n,
                       const u64 *keys, const u64 *calls, u64 encoders)
{
    if (!encoders) return;
    NSData *data = [b resolveCounterRange:NSMakeRange(0, 2 * encoders)];
    if (!data || data.length < 2 * encoders * sizeof(MTLCounterResultTimestamp)) {
        os_unfair_lock_lock(&pt_lock);
        pt_lost += encoders;
        os_unfair_lock_unlock(&pt_lock);
        return;
    }
    const MTLCounterResultTimestamp *t = data.bytes;
    os_unfair_lock_lock(&pt_lock);
    for (u64 i = 0; i < encoders; i++) {
        u64 s0 = t[2 * i].timestamp, s1 = t[2 * i + 1].timestamp;
        if (s0 == MTLCounterErrorValue || s1 == MTLCounterErrorValue || s1 <= s0) { pt_lost++; continue; }
        u64 ticks = s1 - s0, total = 0;
        for (u64 j = 0; j < n[i]; j++) total += calls[at[i] + j];
        if (!total) { pt_unattributed += ticks; continue; }
        u64 left = ticks;
        for (u64 j = 0; j < n[i]; j++) {
            u64 share = (j + 1 == n[i]) ? left : ticks * calls[at[i] + j] / total;
            left -= share;
            pt_add_locked(keys[at[i] + j], share, calls[at[i] + j]);
        }
    }
    os_unfair_lock_unlock(&pt_lock);
}
// The top pipelines by GPU time since the last report, per frame.
static void pt_report(double frames)
{
    // The caller names the programs itself (`pass_stats`).
    if (pass_timing <= 0 || frames <= 0 || ps_wanted) return;
    MTLTimestamp cpu = 0, gpu = 0;
    [device sampleTimestamps:&cpu gpuTimestamp:&gpu];
    double ns_per_tick = (gpu > pt_cal_gpu && cpu > pt_cal_cpu) ? (double)(cpu - pt_cal_cpu) / (double)(gpu - pt_cal_gpu) : 1.0;
    pt_cal_cpu = cpu;
    pt_cal_gpu = gpu;
    enum { TOP = 15 };
    u64 top[TOP] = {0};
    int topn = 0;
    double total = 0;
    os_unfair_lock_lock(&pt_lock);
    for (u64 i = 0; i < PT_TABLE; i++) {
        if (!pt_calls[i]) continue;
        total += pt_ticks[i];
        int at;
        if (topn < TOP) {
            at = topn++;
        } else if (pt_ticks[i] > pt_ticks[top[TOP - 1]]) {
            at = TOP - 1;
        } else {
            continue;
        }
        top[at] = i;
        while (at > 0 && pt_ticks[top[at - 1]] < pt_ticks[top[at]]) { u64 x = top[at]; top[at] = top[at - 1]; top[at - 1] = x; at--; }
    }
    fprintf(stderr, "mix_metal: pass time/frame total=%.2fms lost=%llu ns_per_tick=%.3f\n",
            total * ns_per_tick / 1e6 / frames, pt_lost, ns_per_tick);
    for (int i = 0; i < topn; i++) {
        u64 k = pt_keys[top[i]];
        fprintf(stderr, "mix_metal: pass time %c%llu ms=%.2f calls=%.1f\n",
                k == 1 ? 'b' : (k >> 63) ? 'r' : 'c', k & ~(1ull << 63),
                pt_ticks[top[i]] * ns_per_tick / 1e6 / frames, pt_calls[top[i]] / frames);
    }
    memset(pt_keys, 0, sizeof(pt_keys));
    memset(pt_ticks, 0, sizeof(pt_ticks));
    memset(pt_calls, 0, sizeof(pt_calls));
    pt_lost = 0;
    pt_unattributed = 0;
    os_unfair_lock_unlock(&pt_lock);
}

static _Atomic u64 fg_2nd_shown = 0;
// How late the generated frame's present started against the half interval it was
// scheduled for. `metal present intervals` counts real presents only, so without this
// nothing in a run measures the cadence of the generated frames -- which is exactly what
// the pacing floor exists to keep even.
static _Atomic u64 fg_late_n = 0, fg_late_us_sum = 0, fg_late_us_max = 0;
// The whole-frame confidence verdict's proof, per report: how many frames fell back to a repeat
// of the real frame instead of an invented one, and the mean share of blocks the flow could not
// match. Both are what a run needs to calibrate FG_BAD_SHARE_PCT against a real picture.
static _Atomic u64 fg_repeat_shown = 0;
static _Atomic u64 fg_conf_pct_sum = 0, fg_conf_n = 0;

static void stats_maybe_report_locked(void)
{
    if (!stats_enabled()) return;
    gstats.frames++;
    u64 now = now_ns();
    if (!gstats.last_report_ns) {
        gstats.last_report_ns = now;
        return;
    }
    u64 dt_ns = now - gstats.last_report_ns;
    if (dt_ns < 5000000000ull || !gstats.frames) return;
    double f = (double)gstats.frames;
    // Cleared here, so one report covers exactly the generated frames it counted.
    u64 late_n = atomic_exchange(&fg_late_n, 0);
    u64 late_sum = atomic_exchange(&fg_late_us_sum, 0);
    u64 late_max = atomic_exchange(&fg_late_us_max, 0);
    double late_mean = late_n ? (double)late_sum / (double)late_n / 1e3 : 0.0;
    double late_worst = (double)late_max / 1e3;
    u64 conf_n = atomic_exchange(&fg_conf_n, 0);
    u64 conf_sum = atomic_exchange(&fg_conf_pct_sum, 0);
    double conf_mean_pct = conf_n ? (double)conf_sum / (double)conf_n : 0.0;
    os_unfair_lock_lock(&residency_lock);
    u64 res_allocs = 0, res_bytes = 0;
    for (int s = 0; s < RES_SHARDS; s++) {
        if (res_shards[s]) {
            res_allocs += res_shards[s].allocationCount;
            res_bytes += res_shards[s].allocatedSize;
        }
    }
    os_unfair_lock_unlock(&residency_lock);
    fprintf(stderr,
            "mix_metal: stats/frame (n=%llu %.1fs): cbs=%.1f enc(c=%.1f r=%.1f b=%.1f) "
            "disp=%.1f draw=%.1f mesh=%.1f ind(c=%.1f/%.1f r=%.1f/%.1f) icu1=%.1f "
            "bar(c=%.1f r=%.1f) amb=%.1f sdepth=%.1f clruav=%.1f icopy=%.1f ifill=%.1f res_commit=%.2f "
            "fen(k=%.1f s=%.1f f=%.1f) "
            "t_ms(lock=%.1f scr=%.1f enc=%.1f res=%.1f com=%.1f) "
            "tlab=%.0fKiB res=%llu(%.2fGiB) dev=%.2fGiB arch=%llu/%llu+%llu fg2=%llu "
            "fglate=%.2f/%.2fms fgrep=%llu fgbad=%.0f%%\n",
            gstats.frames, dt_ns * 1e-9,
            gstats.cbs / f, gstats.compute_enc / f, gstats.render_enc / f, gstats.blit_enc / f,
            gstats.dispatches / f, gstats.draws / f, gstats.mesh_draws / f,
            gstats.ind_c_batches / f, gstats.ind_c_calls / f,
            gstats.ind_r_batches / f, gstats.ind_r_calls / f,
            gstats.ind_c_direct / f,
            gstats.barriers_c / f, gstats.barriers_r / f,
            gstats.ambient / f, gstats.sync_depth / f, gstats.clear_uav / f,
            gstats.inline_copy / f, gstats.inline_fill / f,
            gstats.res_commits / f,
            gstats.fence_kept / f, gstats.fence_skipped / f, gstats.fence_first / f,
            (gstats.t_lock_ns / 1e6) / f, (gstats.t_scratch_ns / 1e6) / f,
            (gstats.t_enc_ns / 1e6) / f, (gstats.t_res_ns / 1e6) / f, (gstats.t_com_ns / 1e6) / f,
            (gstats.tlab_bytes / f) / 1024.0,
            res_allocs, res_bytes / 1073741824.0,
            device ? device.currentAllocatedSize / 1073741824.0 : 0.0,
            atomic_load(&archive_hits), atomic_load(&archive_misses), atomic_load(&archive_grown),
            atomic_exchange(&fg_2nd_shown, 0),
            late_mean, late_worst,
            atomic_exchange(&fg_repeat_shown, 0), conf_mean_pct);
    pt_report(f);
    memset(&gstats, 0, sizeof(gstats));
    gstats.last_report_ns = now;
}

#define SAY(field, ...) snprintf(field, sizeof(field), __VA_ARGS__)
#define OBJ(handle) ((__bridge id)(void *)(uintptr_t)(handle))

static u64 hand_out(id object) { return (u64)(uintptr_t)(__bridge_retained void *)object; }

// App Nap: while this process's window is not frontmost - or while macOS
// decides it has been idle - it throttles the process's timers and its
// background threads, which stalls the frame the title is presenting from.
// `beginActivityWithOptions:` suppresses that for this process only, for as
// long as the returned activity object lives, and leaves the system's idle
// sleep and other apps alone (from macbox-gdk 3d4f061). Never
// `NSAppSleepDisabled`, which is process-global and persists.
//
// On by default once a presentation window attaches; `MIX_NO_APPNAP=0`
// turns it off, and `=1` also starts it at init, before any window.
static id<NSObject> app_nap_activity;

static void app_nap_suppress(int from_init)
{
    const char *e = getenv("MIX_NO_APPNAP");
    if (e && (strcmp(e, "0") == 0 || strcmp(e, "off") == 0)) return;
    if (from_init && (!e || !e[0])) return;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSActivityOptions opts = NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical;
        app_nap_activity = [[NSProcessInfo processInfo] beginActivityWithOptions:opts
                                                                         reason:@"Mix Metal rendering"];
        if (app_nap_activity) {
            fprintf(stderr, "mix_metal: App Nap suppressed for this process "
                    "(NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical)%s\n",
                    from_init ? ", from init" : "");
        } else {
            fprintf(stderr, "mix_metal: App Nap: the system gave no activity object\n");
        }
    });
}

// GPU memory and residency summary, reported on GPU errors and refused wraps.
static void say_memory(const char *when)
{
    os_unfair_lock_lock(&residency_lock);
    u64 resident = 0, count = 0;
    for (int s = 0; s < RES_SHARDS; s++) {
        if (res_shards[s]) {
            resident += res_shards[s].allocatedSize;
            count += res_shards[s].allocationCount;
        }
    }
    os_unfair_lock_unlock(&residency_lock);
    fprintf(stderr, "mix_metal: memory at %s: device %.1f GiB allocated of %.1f GiB working set; residency set %.1f GiB in %llu allocations\n",
            when, device.currentAllocatedSize / 1073741824.0, device.recommendedMaxWorkingSetSize / 1073741824.0,
            resident / 1073741824.0, count);
}

static NSValue *residency_key(id allocation)
{
    return [NSValue valueWithPointer:(__bridge void *)allocation];
}

/// Which kind an allocation is, for the frame line's breakdown of the set.
enum { RES_OTHER, RES_HEAP, RES_TEXTURE, RES_BUFFER };

static int residency_kind(id allocation)
{
    if ([allocation conformsToProtocol:@protocol(MTLHeap)]) return RES_HEAP;
    if ([allocation conformsToProtocol:@protocol(MTLTexture)]) return RES_TEXTURE;
    if ([allocation conformsToProtocol:@protocol(MTLBuffer)]) return RES_BUFFER;
    return RES_OTHER;
}

/// Counts `allocation` into the set's breakdown (`on` 1: added, 0: removed),
/// and keeps the heaps for the used-size report.
static void residency_count_kind(id<MTLAllocation> allocation, int on)
{
    u64 bytes = (u64)allocation.allocatedSize;
    switch (residency_kind(allocation)) {
    case RES_HEAP:
        if (!residency_heap_set) residency_heap_set = [NSMutableSet new];
        if (on) {
            [residency_heap_set addObject:allocation];
            residency_heap_bytes += bytes;
            residency_heaps++;
        } else {
            [residency_heap_set removeObject:allocation];
            residency_heap_bytes -= bytes < residency_heap_bytes ? bytes : residency_heap_bytes;
            if (residency_heaps) residency_heaps--;
        }
        break;
    case RES_TEXTURE:
        if (on) { residency_tex_bytes += bytes; residency_textures++; }
        else { residency_tex_bytes -= bytes < residency_tex_bytes ? bytes : residency_tex_bytes; if (residency_textures) residency_textures--; }
        break;
    case RES_BUFFER:
        if (on) { residency_buf_bytes += bytes; residency_buffers++; }
        else { residency_buf_bytes -= bytes < residency_buf_bytes ? bytes : residency_buf_bytes; if (residency_buffers) residency_buffers--; }
        break;
    default:
        break;
    }
}

/// The bytes of the heaps in the set that their textures and buffers use
/// (`usedSize`): a 256 MiB staging heap holding one 1 MiB upload is 1 MiB used.
static u64 residency_heap_used_bytes(void)
{
    u64 total = 0;
    for (id<MTLHeap> h in residency_heap_set) total += (u64)h.usedSize;
    return total;
}

/// Commits one shard; nothing pending in it is a no-op.
static void residency_commit_shard_locked(int s)
{
    if (!res_shards[s] || (!shard_added[s] && shard_removed[s] == 0)) return;
    [res_shards[s] commit];
    residency_removed -= shard_removed[s] < residency_removed ? shard_removed[s] : residency_removed;
    residency_ops -= shard_ops[s] < residency_ops ? shard_ops[s] : residency_ops;
    shard_added[s] = 0;
    shard_removed[s] = 0;
    shard_ops[s] = 0;
    [shard_pending_add[s] removeAllObjects];
    [shard_pending_remove[s] removeAllObjects];
    residency_commits++;
}

/// Commits only shards with pending additions (used right before CB submit).
static u64 residency_commit_adds_locked(void)
{
    u64 n = 0;
    for (int s = 0; s < RES_SHARDS; s++) {
        if (shard_added[s]) {
            residency_commit_shard_locked(s);
            n++;
        }
    }
    residency_added = 0;
    return n;
}

/// Commits every shard with pending adds or removals; nothing pending is a no-op.
static void residency_commit_locked(void)
{
    if (!residency_added && residency_removed == 0) return;
    for (int s = 0; s < RES_SHARDS; s++) {
        if (shard_added[s] || shard_removed[s]) {
            residency_commit_shard_locked(s);
        }
    }
    residency_added = 0;
    residency_removed = 0;
    residency_ops = 0;
}

static void residency_evicted_clear_locked(NSValue *k)
{
    if (!residency_evicted) return;
    NSNumber *sz = residency_evicted[k];
    if (sz) {
        u64 b = sz.unsignedLongLongValue;
        residency_evicted_bytes -= b < residency_evicted_bytes ? b : residency_evicted_bytes;
        [residency_evicted removeObjectForKey:k];
    }
}

static void residency_evicted_mark_locked(id<MTLAllocation> allocation)
{
    if (!residency_evicted) residency_evicted = [NSMutableDictionary new];
    NSValue *k = residency_key(allocation);
    if (residency_evicted[k]) return;
    u64 b = (u64)allocation.allocatedSize;
    residency_evicted[k] = @(b);
    residency_evicted_bytes += b;
}

/// Puts `allocation` in a shard unless it is already resident.
/// When `commit_now` is non-zero, commits that shard immediately (used by
/// `make_resident` so `gpuAddress` is live before `pages.rs` publishes it);
/// callers that loop over a batch pass `0` and call `residency_commit_locked`
/// once at the end.
static void residency_add_locked(id<MTLAllocation> allocation, int commit_now)
{
    if (!residency_members) {
        residency_members = [NSMutableDictionary new];
        for (int s = 0; s < RES_SHARDS; s++) {
            shard_pending_add[s] = [NSMutableSet new];
            shard_pending_remove[s] = [NSMutableSet new];
        }
    }
    NSValue *k = residency_key(allocation);
    residency_evicted_clear_locked(k);
    if (residency_members[k]) return;
    int s = 0;
    if (residency_kind(allocation) != RES_HEAP) {
        if (shard_count[active_buf_shard] >= 64) {
            int best = 1;
            u64 best_n = shard_count[1];
            for (int j = 2; j < RES_SHARDS; j++) {
                if (shard_count[j] < best_n) {
                    best = j;
                    best_n = shard_count[j];
                }
            }
            active_buf_shard = best;
        }
        s = active_buf_shard;
    }
    if ([shard_pending_remove[s] containsObject:k]) residency_commit_shard_locked(s);
    [res_shards[s] addAllocation:allocation];
    residency_members[k] = @(s);
    [shard_pending_add[s] addObject:k];
    shard_count[s]++;
    residency_count_kind(allocation, 1);
    shard_added[s] = 1;
    residency_added = 1;
    shard_ops[s]++;
    residency_ops++;
    if (commit_now) {
        // Commit every new allocation's shard immediately so its gpuAddress /
        // gpuResourceID is guaranteed GPU-resident before pages.rs or descriptor
        // sync writes it into the live GPU tables while earlier CBs are in flight.
        residency_commit_shard_locked(s);
    }
}

/// Takes `allocation` out of its owning shard if it is resident.
static void residency_remove_locked(id<MTLAllocation> allocation)
{
    if (!residency_members) return;
    NSValue *k = residency_key(allocation);
    NSNumber *sn = residency_members[k];
    if (!sn) {
        residency_kept_off++;
        return;
    }
    int s = sn.intValue;
    if ([shard_pending_add[s] containsObject:k]) residency_commit_shard_locked(s);
    [res_shards[s] removeAllocation:allocation];
    [residency_members removeObjectForKey:k];
    [shard_pending_remove[s] addObject:k];
    if (shard_count[s]) shard_count[s]--;
    residency_count_kind(allocation, 0);
    shard_removed[s]++;
    residency_removed++;
    shard_ops[s]++;
    residency_ops++;
    if (shard_ops[s] >= RESIDENCY_BATCH) residency_commit_shard_locked(s);
}

static u64 residency_count(void)
{
    return residency_members ? (u64)residency_members.count : 0;
}

static void make_resident(id<MTLAllocation> allocation)
{
    os_unfair_lock_lock(&residency_lock);
    residency_add_locked(allocation, 1);
    os_unfair_lock_unlock(&residency_lock);
}

// Opt-in MetalFX spatial upscaling. Keep one scaler and its two scratch
// textures for the active dimensions; the game's UI is still composited
// after the scaler, at the drawable resolution.
static int mfx_spatial_ok;
static int mfx_spatial_enabled;
static int mfx_trace;
static int mfx_initialized;
static _Atomic int mfx_traced_success;
static CGSize mfx_drawable_size;
static id<MTLFXSpatialScaler> mfx_spatial;
static u64 mfx_in_w, mfx_in_h, mfx_out_w, mfx_out_h, mfx_in_fmt, mfx_out_fmt;
static id<MTLTexture> mfx_input, mfx_output, mfx_sharp;
static u64 mfx_input_w, mfx_input_h, mfx_input_fmt, mfx_input_usage;
static u64 mfx_output_w, mfx_output_h, mfx_output_fmt, mfx_output_usage;

// Opt-in the other way round (`MIX_METALFX=temporal`): the title's own
// FidelityFX upscale answered with ONE MTLFXTemporalScaler, colour at the
// title's render size straight to the drawable's size, at the present, and its
// own upscale (which is the call we serve) and the spatial pass above do not
// run. The input is the set of textures a FidelityFX dispatch hands over:
// colour, depth, motion vectors, optionally exposure and a reactive mask.
static int mfx_temporal_ok;
static int mfx_temporal_enabled;
static id<MTLFXTemporalScaler> mfx_temporal;
static id<MTLTexture> mfx_temporal_out;
static u64 mfx_temporal_out_w, mfx_temporal_out_h, mfx_temporal_out_fmt, mfx_temporal_out_usage;
static u64 mfx_temporal_color_fmt, mfx_temporal_depth_fmt, mfx_temporal_motion_fmt;
static u64 mfx_temporal_reactive_fmt, mfx_temporal_auto_exposure;
static u64 mfx_temporal_in_w, mfx_temporal_in_h, mfx_temporal_out_scaled_w, mfx_temporal_out_scaled_h;
/// A scaler made this frame has no history: the first encode resets.
static int mfx_temporal_fresh;
/// Our output holds a frame's picture, so a later frame with nothing to
/// upscale can show it rather than an uninitialised texture.
static int mfx_temporal_have_picture;
static u64 mfx_temporal_last_line_ns;
static _Atomic u64 mfx_temporal_ran;
static _Atomic u64 mfx_temporal_failed;
static int mfx_temporal_waiting_ok;
struct temporal_args {
    u64 color, depth, motion, exposure, reactive;
    u64 width, height, jitter_x, jitter_y, motion_scale_x, motion_scale_y;
    u64 pre_exposure, reset, depth_reversed, frame, ok;
    char err[128];
};
static struct temporal_args mfx_temporal_waiting;

static u64 mfx_sharp_w, mfx_sharp_h, mfx_sharp_fmt, mfx_sharp_usage;
static float mfx_sharpen_strength;
static id<MTLComputePipelineState> mfx_sharpen_pso;
static int mfx_sharpen_attempted;
static void mfx_init(void);
static void mfx_temporal_warm(void);
static id<MTLTexture> mfx_temp_texture(MTLPixelFormat fmt, NSUInteger w, NSUInteger h,
        MTLTextureUsage usage);
static int mfx_temporal_frame(id<MTLCommandBuffer> *commands,
        id<MTLTexture> *present_src, id<MTLTexture> target, u64 frame);


// ---- the arm64 helper -------------------------------------------------------
//
// `MIX_METAL_TEMPORAL_UPSCALE=helper`: the scaler lives in a small arm64 process
// this one spawns. The in-process route cannot work here: MetalFX's temporal
// scaler compiles a model the Neural Engine refuses in an x86_64 process under
// Rosetta, and that refusal blocks for a fixed 4.0 s inside the scaler's first
// command buffer, which a watchdog then kills (`docs/macos.md`, `MIX_METALFX`).
// An arm64 process is not refused, so the scaler goes there and the frame
// crosses as IOSurfaces.
//
// The split is CPU-side, one frame at a time: the frame's own command buffer,
// with the copies into the shared surfaces appended, commits; its completion
// handler sends one request; the helper encodes and commits the scaler and
// replies when it completes; this process then encodes and commits the rest of
// the frame over the result. Measured outside the game at 1280x720 ->
// 1920x1080: 2.12 ms of GPU bubble a frame, of which the scaler is ~1.5 ms.
//
// Only plain colour surfaces can cross: a depth or stencil texture cannot be
// made from an IOSurface at all ("cannot create compressed, depth, or stencil
// textures"), so the title's depth is converted to R32Float by a kernel, and
// that conversion is part of what the split waits for.
static NSString *const MFX_DEPTH_SOURCE =
    @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void mfx_depth_r32(depth2d<float, access::read> src [[texture(0)]],\n"
    "                          texture2d<float, access::write> dst [[texture(1)]],\n"
    "                          uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x >= dst.get_width() || p.y >= dst.get_height()) return;\n"
    "    dst.write(float4(src.read(p), 0.0, 0.0, 1.0), p);\n"
    "}\n";

struct mfx_helper_msg {
    uint32_t kind, frame;
    float jitter_x, jitter_y, pre_exposure;
    // The title's own scale from a motion-vector texel to pixels of the colour
    // texture, as it hands it to FSR: `[1280, 720]` for a 1280x720 render.
    float motion_scale_x, motion_scale_y;
    // `reset` and `depth_reversed` are the scaler's own: the title's history
    // drop, and which way round its depth buffer runs.
    uint32_t reset, depth_reversed;
    uint32_t io_color, io_depth, io_motion, io_out, io_prev;
    uint32_t width, height, out_width, out_height;
    uint32_t sig_len, done_len;
    double sent_ms;
};
struct mfx_helper_reply {
    double encode_ms, gpu_ms, commit_ms, create_ms;
    uint32_t ok;
};
static int mfx_helper_enabled;   // asked for by the switch
static int mfx_helper_ready;     // spawned, connected, scaler made
static int mfx_helper_fd = -1;
static int mfx_helper_said;      // the one line a failure gets
static pid_t mfx_helper_pid;
static id<MTLTexture> mfx_helper_color, mfx_helper_depth, mfx_helper_motion, mfx_helper_out;
static IOSurfaceRef mfx_helper_io_color, mfx_helper_io_depth;
static IOSurfaceRef mfx_helper_io_motion, mfx_helper_io_out;
static u64 mfx_helper_w, mfx_helper_h, mfx_helper_ow, mfx_helper_oh, mfx_helper_cfmt;
static id<MTLComputePipelineState> mfx_helper_depth_pipe;
static dispatch_semaphore_t mfx_helper_done;
static _Atomic u64 mfx_helper_frames, mfx_helper_gpu_ns;

static int mfx_helper_rw(int fd, const void *buf, size_t n, int writing)
{
    size_t done = 0;
    while (done < n) {
        ssize_t got = writing ? write(fd, (const char *)buf + done, n - done)
                              : read(fd, (char *)buf + done, n - done);
        if (got <= 0) return 0;
        done += (size_t)got;
    }
    return 1;
}

// Beside the library: the build writes `mix_metal_helper` next to
// `mix_metal.so`, and `MIX_METALFX_HELPER` names another.
static void mfx_helper_path(char *out, size_t size)
{
    const char *named = getenv("MIX_METALFX_HELPER");
    if (named && named[0]) {
        snprintf(out, size, "%s", named);
        return;
    }
    Dl_info info;
    if (dladdr((const void *)&mfx_helper_path, &info) && info.dli_fname) {
        char dir[PATH_MAX];
        snprintf(dir, sizeof(dir), "%s", info.dli_fname);
        char *slash = strrchr(dir, '/');
        if (slash) *slash = '\0';
        snprintf(out, size, "%s/mix_metal_helper", dir);
        return;
    }
    snprintf(out, size, "mix_metal_helper");
}

// Says the one line a failure gets, and hands the frame back to the spatial
// pass, which is what the route would have used without this switch.
static void mfx_helper_give_up(const char *why)
{
    mfx_helper_enabled = 0;
    mfx_helper_ready = 0;
    if (mfx_helper_fd >= 0) {
        close(mfx_helper_fd);
        mfx_helper_fd = -1;
    }
    if (mfx_spatial_ok) mfx_spatial_enabled = 1;
    if (!mfx_helper_said++) {
        fprintf(stderr, "mix_metal: MetalFX temporal helper: %s; the spatial pass takes the "
                "frame from here and this says so once\n", why);
    }
}

static IOSurfaceRef mfx_helper_surface(NSUInteger w, NSUInteger h, uint32_t format,
        NSUInteger bytes_per_element)
{
    NSDictionary *spec = @{
        (id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h),
        (id)kIOSurfaceBytesPerElement: @(bytes_per_element),
        (id)kIOSurfaceBytesPerRow: @(w * bytes_per_element),
        (id)kIOSurfaceAllocSize: @(w * h * bytes_per_element),
        @"IOSurfacePixelFormat": @(format), @"IOSurfaceIsGlobal": @YES,
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)spec);
}

static id<MTLTexture> mfx_helper_texture(IOSurfaceRef surface, MTLPixelFormat format,
        NSUInteger w, NSUInteger h)
{
    if (!surface) return nil;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
        width:w height:h mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> texture = [device newTextureWithDescriptor:td iosurface:surface plane:0];
    if (texture) make_resident(texture);
    return texture;
}

// Spawns the helper, connects, and makes the scaler in it. False, having given
// up, on anything that goes wrong.
static int mfx_helper_start(void)
{
    char path[PATH_MAX];
    mfx_helper_path(path, sizeof(path));
    if (access(path, X_OK) != 0) {
        mfx_helper_give_up("no helper beside the library (mix_metal_helper), and MIX_METALFX_HELPER "
                           "names none");
        return 0;
    }
    const char *tmp = getenv("TMPDIR");
    char socket_path[PATH_MAX];
    snprintf(socket_path, sizeof(socket_path), "%s/mix-metal-helper-%d.sock",
             (tmp && tmp[0]) ? tmp : "/tmp", (int)getpid());
    unlink(socket_path);
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, 2, "/dev/null", O_WRONLY, 0);
    char *argv[] = { path, socket_path, NULL };
    extern char **environ;
    int spawned = posix_spawn(&mfx_helper_pid, path, NULL, &actions, argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    if (spawned != 0) {
        mfx_helper_give_up("the helper would not start");
        return 0;
    }
    int fd = -1;
    for (int tries = 0; tries < 100; tries++) {
        fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) break;
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", socket_path);
        if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) break;
        close(fd);
        fd = -1;
        struct timespec pause = { 0, 5 * 1000 * 1000 };
        nanosleep(&pause, NULL);
    }
    unlink(socket_path);
    if (fd < 0) {
        mfx_helper_give_up("the helper never took the socket");
        return 0;
    }
    mfx_helper_fd = fd;
    mfx_helper_done = dispatch_semaphore_create(0);
    if (!mfx_helper_depth_pipe) {
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:MFX_DEPTH_SOURCE options:nil error:&error];
        id<MTLFunction> function = library ? [library newFunctionWithName:@"mfx_depth_r32"] : nil;
        if (function)
            mfx_helper_depth_pipe = [device newComputePipelineStateWithFunction:function error:&error];
        if (!mfx_helper_depth_pipe) {
            mfx_helper_give_up("the depth conversion kernel would not build");
            return 0;
        }
    }
    return 1;
}

// The shared surfaces for this frame's sizes, and the scaler in the helper.
static int mfx_helper_surfaces(id<MTLTexture> color, NSUInteger ow, NSUInteger oh)
{
    NSUInteger w = color.width, h = color.height;
    if (mfx_helper_ready && mfx_helper_w == w && mfx_helper_h == h &&
        mfx_helper_cfmt == (u64)color.pixelFormat && mfx_helper_out)
        return 1;
    mfx_helper_io_color = mfx_helper_surface(w, h, 'RGBA', 8);
    mfx_helper_io_motion = mfx_helper_surface(w, h, 'RGf2', 4);
    mfx_helper_io_depth = mfx_helper_surface(w, h, 'L00f', 4);
    mfx_helper_color = mfx_helper_texture(mfx_helper_io_color, MTLPixelFormatRGBA16Float, w, h);
    mfx_helper_motion = mfx_helper_texture(mfx_helper_io_motion, MTLPixelFormatRG16Float, w, h);
    mfx_helper_depth = mfx_helper_texture(mfx_helper_io_depth, MTLPixelFormatR32Float, w, h);
    if (!ow || !oh) { ow = w; oh = h; }
    mfx_helper_io_out = mfx_helper_surface(ow, oh, 'BGRA', 4);
    mfx_helper_out = mfx_helper_texture(mfx_helper_io_out, MTLPixelFormatBGRA8Unorm, ow, oh);
    if (!mfx_helper_color || !mfx_helper_motion || !mfx_helper_depth || !mfx_helper_out) {
        mfx_helper_give_up("the shared surfaces would not be made");
        return 0;
    }
    struct mfx_helper_msg m;
    memset(&m, 0, sizeof(m));
    m.kind = 1;
    m.io_color = IOSurfaceGetID(mfx_helper_io_color);
    m.io_depth = IOSurfaceGetID(mfx_helper_io_depth);
    m.io_motion = IOSurfaceGetID(mfx_helper_io_motion);
    m.io_out = IOSurfaceGetID(mfx_helper_io_out);
    m.width = (uint32_t)w; m.height = (uint32_t)h;
    m.out_width = (uint32_t)ow; m.out_height = (uint32_t)oh;
    if (!mfx_helper_rw(mfx_helper_fd, &m, sizeof(m), 1)) {
        mfx_helper_give_up("the helper took no init message");
        return 0;
    }
    struct mfx_helper_reply reply;
    memset(&reply, 0, sizeof(reply));
    if (!mfx_helper_rw(mfx_helper_fd, &reply, sizeof(reply), 0) || !reply.ok) {
        mfx_helper_give_up("the helper could not make its scaler");
        return 0;
    }
    mfx_helper_w = w; mfx_helper_h = h; mfx_helper_ow = ow; mfx_helper_oh = oh;
    mfx_helper_cfmt = (u64)color.pixelFormat;
    mfx_helper_ready = 1;
    fprintf(stderr, "mix_metal: MetalFX temporal helper ready (%lux%lu -> %lux%lu, scaler in the "
            "helper in %.0f ms)\n", (unsigned long)w, (unsigned long)h,
            (unsigned long)ow, (unsigned long)oh, reply.create_ms);
    return 1;
}

// One frame: the copies into the shared surfaces go into the frame's own command
// buffer, whose completion sends the request; the reply comes back when the
// helper's scaler command buffer has finished, and the rest of the frame is
// encoded after it.
static int mfx_helper_frame(id<MTLCommandBuffer> *commands, id<MTLTexture> *present_src,
        id<MTLTexture> color, id<MTLTexture> depth, id<MTLTexture> motion,
        id<MTLTexture> target, float jitter_x, float jitter_y, float pre_exposure,
        float motion_scale_x, float motion_scale_y, int reset, int depth_reversed, u64 frame)
{
    if (!mfx_helper_ready && !mfx_helper_start()) return 0;
    if (!mfx_helper_surfaces(color, target.width, target.height)) return 0;
    if (color.pixelFormat != MTLPixelFormatRGBA16Float ||
        motion.pixelFormat != MTLPixelFormatRG16Float ||
        depth.pixelFormat != MTLPixelFormatDepth32Float_Stencil8) {
        mfx_helper_give_up("the title's colour, motion or depth format is not one this handoff "
                           "knows");
        return 0;
    }
    id<MTLCommandBuffer> commands_now = *commands;
    if (!commands_now) {
        mfx_helper_give_up("there was no command buffer to split");
        return 0;
    }
    id<MTLBlitCommandEncoder> blit = [commands_now blitCommandEncoder];
    [blit copyFromTexture:color sourceSlice:0 sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(color.width, color.height, 1)
                toTexture:mfx_helper_color destinationSlice:0 destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit copyFromTexture:motion sourceSlice:0 sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(motion.width, motion.height, 1)
                toTexture:mfx_helper_motion destinationSlice:0 destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    id<MTLComputeCommandEncoder> convert = [commands_now computeCommandEncoder];
    [convert setComputePipelineState:mfx_helper_depth_pipe];
    [convert setTexture:depth atIndex:0];
    [convert setTexture:mfx_helper_depth atIndex:1];
    NSUInteger tw = 16, th = 16;
    [convert dispatchThreads:MTLSizeMake(color.width, color.height, 1)
       threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
    [convert endEncoding];
    struct mfx_helper_msg m;
    memset(&m, 0, sizeof(m));
    m.kind = 2;
    m.frame = (uint32_t)frame;
    m.jitter_x = jitter_x; m.jitter_y = jitter_y;
    m.pre_exposure = pre_exposure;
    m.motion_scale_x = motion_scale_x; m.motion_scale_y = motion_scale_y;
    m.reset = reset ? 1 : 0;
    m.depth_reversed = depth_reversed ? 1 : 0;
    m.sent_ms = (double)now_ns() / 1e6;
    dispatch_semaphore_t done = mfx_helper_done;
    [commands_now addCompletedHandler:^(id<MTLCommandBuffer> finished) {
        if (finished.status != MTLCommandBufferStatusCompleted) {
            dispatch_semaphore_signal(done);
            return;
        }
        struct mfx_helper_reply reply;
        memset(&reply, 0, sizeof(reply));
        if (mfx_helper_rw(mfx_helper_fd, &m, sizeof(m), 1) &&
            mfx_helper_rw(mfx_helper_fd, &reply, sizeof(reply), 0) && reply.ok) {
            atomic_fetch_add(&mfx_helper_frames, 1);
            atomic_fetch_add(&mfx_helper_gpu_ns, (u64)(reply.gpu_ms * 1e6));
        }
        dispatch_semaphore_signal(done);
    }];
    [commands_now commit];
    if (dispatch_semaphore_wait(mfx_helper_done,
            dispatch_time(DISPATCH_TIME_NOW, 2000ll * 1000 * 1000)) != 0) {
        mfx_helper_give_up("the helper did not answer in 2 s");
        *commands = [queue commandBuffer];
        return 0;
    }
    if (!mfx_helper_ready) {
        *commands = [queue commandBuffer];
        return 0;
    }
    *commands = [queue commandBuffer];
    if (labels_enabled() && *commands) (*commands).label = @"present";
    *present_src = mfx_helper_out;
    return 1;
}

static void mfx_init(void)
{
    if ([MTLFXSpatialScalerDescriptor class])
        mfx_spatial_ok = [MTLFXSpatialScalerDescriptor supportsDevice:device] ? 1 : 0;
    if ([MTLFXTemporalScalerDescriptor class])
        mfx_temporal_ok = [MTLFXTemporalScalerDescriptor supportsDevice:device] ? 1 : 0;
    const char *mode = getenv("MIX_METALFX");
    mfx_spatial_enabled = mfx_spatial_ok && mode &&
        (strcasecmp(mode, "spatial") == 0 || strcmp(mode, "1") == 0);
    // `MIX_METAL_TEMPORAL_UPSCALE=1`: the temporal route under its own name, so
    // an arm that experiments with upscaling does not have to move
    // `MIX_METALFX`, which the launcher sets to `spatial` and which every
    // measured run has used. `MIX_METALFX=temporal` still selects it.
    const char *tu = getenv("MIX_METAL_TEMPORAL_UPSCALE");
    int tu_on = tu && (strcmp(tu, "1") == 0 || strcasecmp(tu, "on") == 0 ||
                       strcasecmp(tu, "temporal") == 0);
    // `helper`: the scaler in an arm64 process, which is the only way it runs
    // here at all (see the block above). Its own name, so `1` keeps meaning the
    // in-process route that refuses itself in a translated process.
    mfx_helper_enabled = tu && strcasecmp(tu, "helper") == 0;
    mfx_temporal_enabled = !mfx_helper_enabled && mfx_temporal_ok &&
        (tu_on || (mode && strcasecmp(mode, "temporal") == 0));
    const char *trace = getenv("MIX_METALFX_TRACE");
    mfx_trace = trace && strcmp(trace, "1") == 0;
    const char *sharpen = getenv("MIX_METALFX_SHARPEN");
    if (mfx_spatial_enabled && sharpen && sharpen[0]) {
        char *end = NULL;
        double v = strtod(sharpen, &end);
        while (end && (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r')) end++;
        if (end != sharpen && end && *end == '\0' && isfinite(v) && v >= 0.0 && v <= 0.5) {
            mfx_sharpen_strength = (float)v;
        } else {
            fprintf(stderr, "mix_metal: MIX_METALFX_SHARPEN expects a number in [0, 0.5]\n");
        }
    }
    const char *output = getenv("MIX_METALFX_OUTPUT");
    if ((mfx_spatial_enabled || mfx_temporal_enabled) && output && output[0]) {
        unsigned w, h;
        char trailing;
        if (sscanf(output, "%ux%u%c", &w, &h, &trailing) == 2 &&
            w > 0 && h > 0 && w <= 4096 && h <= 4096) {
            mfx_drawable_size = CGSizeMake(w, h);
        } else {
            fprintf(stderr, "mix_metal: MIX_METALFX_OUTPUT expects WxH (max 4096)\n");
        }
    }
    if (mfx_helper_enabled) {
        fprintf(stderr, "mix_metal: MetalFX temporal in an arm64 helper (output=%lux%lu)\n",
                (unsigned long)mfx_drawable_size.width,
                (unsigned long)mfx_drawable_size.height);
    } else if (mfx_temporal_enabled) {
        fprintf(stderr, "mix_metal: MetalFX temporal enabled (supported=%d, output=%lux%lu)\n",
                mfx_temporal_ok, (unsigned long)mfx_drawable_size.width,
                (unsigned long)mfx_drawable_size.height);
        mfx_temporal_warm();
    } else if (mode && mode[0]) {
        fprintf(stderr, "mix_metal: MetalFX spatial %s (supported=%d, output=%lux%lu, sharpen=%.2f)\n",
                mfx_spatial_enabled ? "enabled" : "unavailable or disabled",
                mfx_spatial_ok, (unsigned long)mfx_drawable_size.width,
                (unsigned long)mfx_drawable_size.height,
                mfx_sharpen_strength);
    }
}

// Whether this process runs x86_64 through Rosetta. The ANE refuses MetalFX's
// temporal model compile in a translated process (`doCompileModel:csIdentity:
// sandboxExtension:options:qos:withReply:: Bad argument`), and the scaler then
// waits a fixed 4.0 s inside its first command buffer for a reply that never
// comes. Measured on an M5 Pro: the same probe built arm64 creates the scaler
// in 191 ms and prints no such line; built `-arch x86_64` and run with no
// sandbox at all it prints the line and its first encode takes 4033 ms, with
// `GPUStartTime`/`GPUEndTime` 4011 ms apart against 21 ms of kernels. The wait
// is therefore on the GPU timeline, which is what a watchdog kills and what
// taints the context afterwards (n28-prison-metalfx). No descriptor setting
// avoids it: MetalFX ships a GPU and an ANE form of each network and has no
// property that picks one.
static int mfx_translated(void)
{
    int translated = 0;
    size_t size = sizeof(translated);
    if (sysctlbyname("sysctl.proc_translated", &translated, &size, NULL, 0) != 0)
        return 0;
    return translated;
}

// The scaler, made and RUN once at init, before a frame is drawn. Two reasons:
// MetalFX compiles its pipelines the first time a scaler is made (2.1 s on an
// M5 Pro, phase A's probe, 21-29 ms after that), so the first real frame costs
// milliseconds; and a scaler that cannot run in this process has to say so now
// rather than take the GPU down 75 s into a run. That is what happened: under
// Wine the scaler's model compile fails (`com.apple.appleneuralengine Code=26
// doCompileModel:...sandboxExtension...: Bad argument`) and its encodings end in
// GPU timeouts, which taint every later command buffer (n28-prison-metalfx,
// n28-walk-metalfx). The same scaler, these same formats and sizes, runs at
// 2.5 ms a frame in a plain process (probe in the notes), so the check below is
// the only way to know before the title gets there.
//
// A preflight that is too slow is a failure too: the first encode in the wedged
// runs took 4.1 s against 5 ms here, and a run cannot afford to find that out
// mid-frame.
#define MFX_PREFLIGHT_MS 1000.0
static void mfx_temporal_warm(void)
{
    u64 started = now_ns();
    MTLFXTemporalScalerDescriptor *desc = [MTLFXTemporalScalerDescriptor new];
    desc.colorTextureFormat = MTLPixelFormatRGBA16Float;
    desc.depthTextureFormat = MTLPixelFormatDepth32Float_Stencil8;
    // The title's motion texture: 0x41 in the runs (RG16_UNORM as mix_gpu names
    // it), which MetalFX accepts.
    desc.motionTextureFormat = (MTLPixelFormat)65;
    desc.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
    desc.inputWidth = 1280;
    desc.inputHeight = 720;
    desc.outputWidth = mfx_drawable_size.width > 0 ? (NSUInteger)mfx_drawable_size.width : 1920;
    desc.outputHeight = mfx_drawable_size.height > 0 ? (NSUInteger)mfx_drawable_size.height : 1080;
    desc.autoExposureEnabled = YES;
    // Compile now, at creation, so a scaler that cannot initialize refuses here
    // instead of returning a half-made one that hangs the queue later.
    desc.requiresSynchronousInitialization = YES;
    NSUInteger out_w = desc.outputWidth, out_h = desc.outputHeight;
    id<MTLFXTemporalScaler> scaler = [desc newTemporalScalerWithDevice:device];
    u64 made = now_ns();
    if (!scaler) {
        fprintf(stderr, "mix_metal: MetalFX temporal REFUSED: the scaler would not be created; "
                "the title's own picture is shown as before\n");
        mfx_temporal_enabled = 0;
        return;
    }
    MTLTextureUsage read = MTLTextureUsageShaderRead;
    id<MTLTexture> color = mfx_temp_texture(MTLPixelFormatRGBA16Float, 1280, 720,
        read | MTLTextureUsageRenderTarget);
    id<MTLTexture> depth = mfx_temp_texture(MTLPixelFormatDepth32Float_Stencil8, 1280, 720,
        read | MTLTextureUsageRenderTarget);
    id<MTLTexture> motion = mfx_temp_texture((MTLPixelFormat)65, 1280, 720,
        read | MTLTextureUsageRenderTarget);
    id<MTLTexture> out = mfx_temp_texture(MTLPixelFormatBGRA8Unorm, out_w, out_h,
        read | MTLTextureUsageRenderTarget | scaler.outputTextureUsage);
    int ran = 0;
    double ran_ms = 0.0;
    if (color && depth && motion && out) {
        scaler.colorTexture = color;
        scaler.depthTexture = depth;
        scaler.motionTexture = motion;
        scaler.outputTexture = out;
        scaler.preExposure = 1.0f;
        scaler.reset = YES;
        scaler.depthReversed = YES;
        scaler.motionVectorScaleX = 1280.0f;
        scaler.motionVectorScaleY = 720.0f;
        MTLCommandBufferDescriptor *cbd = [MTLCommandBufferDescriptor new];
        cbd.retainedReferences = NO;
        id<MTLCommandBuffer> cb = [queue commandBufferWithDescriptor:cbd];
        u64 encode_started = now_ns();
        [scaler encodeToCommandBuffer:cb];
        [cb commit];
        [cb waitUntilCompleted];
        ran_ms = (double)(now_ns() - encode_started) / 1e6;
        ran = (cb.status == MTLCommandBufferStatusCompleted);
        scaler.colorTexture = nil;
        scaler.depthTexture = nil;
        scaler.motionTexture = nil;
        scaler.outputTexture = nil;
        if (!ran)
            fprintf(stderr, "mix_metal: MetalFX temporal: the preflight encode failed (status %d, %s)\n",
                    (int)cb.status, cb.error.localizedDescription.UTF8String ?: "-");
    }
    if (!ran || ran_ms > MFX_PREFLIGHT_MS) {
        fprintf(stderr, "mix_metal: MetalFX temporal REFUSED: it made a scaler in %.0f ms but its "
                "first encode %s (%.0f ms); the title's own picture is shown as before, and "
                "MIX_METALFX=spatial is the path to run\n",
                (double)(made - started) / 1e6, ran ? "was too slow" : "did not complete", ran_ms);
        if (mfx_translated())
            fprintf(stderr, "mix_metal: MetalFX temporal: this process is x86_64 under Rosetta, "
                    "and the Neural Engine refuses MetalFX's model compile there; the scaler "
                    "waits 4.0 s on the GPU timeline for that reply, which no descriptor setting "
                    "avoids. Only an arm64 process can run it, so temporal stays off here\n");
        mfx_temporal_enabled = 0;
        return;
    }
    fprintf(stderr, "mix_metal: MetalFX temporal ready in %.0f ms (scaler %.0f ms, first encode "
            "%.1f ms)\n", (double)(now_ns() - started) / 1e6,
            (double)(made - started) / 1e6, ran_ms);
}

/// A texture for the preflight: private, untracked, gone when it leaves scope.
static id<MTLTexture> mfx_temp_texture(MTLPixelFormat fmt, NSUInteger w, NSUInteger h,
        MTLTextureUsage usage)
{
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
        width:w height:h mipmapped:NO];
    td.usage = usage;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> texture = [device newTextureWithDescriptor:td];
    if (texture) make_resident(texture);
    return texture;
}

// A float word from the PE side, where floats travel as their bits: the two
// halves must agree on these values and nothing else (`memcpy` rather than a
// pun, which is undefined behaviour with strict aliasing).
static float mfx_f32(u64 word)
{
    float value;
    uint32_t bits = (uint32_t)word;
    memcpy(&value, &bits, sizeof value);
    return value;
}

static int mfx_temporal_inputs_ok(id<MTLTexture> color, id<MTLTexture> depth,
        id<MTLTexture> motion)
{
    // MetalFX reads all three; a texture made without the usage it asks for is
    // an invalid read, not a slow one. Mix's own textures always have shader
    // read (`usage_for`), so this refuses a frame rather than read garbage.
    return ((color.usage & mfx_temporal.colorTextureUsage) == mfx_temporal.colorTextureUsage) &&
        ((depth.usage & mfx_temporal.depthTextureUsage) == mfx_temporal.depthTextureUsage) &&
        ((motion.usage & mfx_temporal.motionTextureUsage) == mfx_temporal.motionTextureUsage);
}

static id<MTLFXTemporalScaler> mfx_get_temporal_scaler(id<MTLTexture> color,
        id<MTLTexture> depth, id<MTLTexture> motion, id<MTLTexture> exposure,
        id<MTLTexture> reactive, NSUInteger out_w, NSUInteger out_h)
{
    if (!mfx_temporal_enabled || !color || !depth || !motion) return nil;
    NSUInteger in_w = color.width, in_h = color.height;
    if (!in_w || !in_h || !out_w || !out_h) return nil;
    u64 auto_exposure = exposure ? 0 : 1;
    u64 reactive_fmt = reactive ? (u64)reactive.pixelFormat : 0;
    if (mfx_temporal &&
        mfx_temporal_color_fmt == (u64)color.pixelFormat &&
        mfx_temporal_depth_fmt == (u64)depth.pixelFormat &&
        mfx_temporal_motion_fmt == (u64)motion.pixelFormat &&
        mfx_temporal_reactive_fmt == reactive_fmt &&
        mfx_temporal_auto_exposure == auto_exposure &&
        mfx_temporal_in_w == in_w && mfx_temporal_in_h == in_h &&
        mfx_temporal_out_scaled_w == out_w && mfx_temporal_out_scaled_h == out_h)
        return mfx_temporal;
    MTLFXTemporalScalerDescriptor *desc = [MTLFXTemporalScalerDescriptor new];
    desc.colorTextureFormat = color.pixelFormat;
    desc.depthTextureFormat = depth.pixelFormat;
    desc.motionTextureFormat = motion.pixelFormat;
    desc.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
    desc.inputWidth = in_w;
    desc.inputHeight = in_h;
    desc.outputWidth = out_w;
    desc.outputHeight = out_h;
    // The title's colour is HDR and it hands over no 1x1 exposure texture, so
    // the scaler reads the frame's own exposure; it also divides by the
    // pre-exposure the dispatch carries.
    desc.autoExposureEnabled = auto_exposure ? YES : NO;
    if (reactive) {
        desc.reactiveMaskTextureEnabled = YES;
        desc.reactiveMaskTextureFormat = reactive.pixelFormat;
    }
    // As in the preflight: initialized here, so a refusal is a nil scaler rather
    // than a half-made one that takes the GPU down later.
    desc.requiresSynchronousInitialization = YES;
    u64 started = now_ns();
    id<MTLFXTemporalScaler> scaler = [desc newTemporalScalerWithDevice:device];
    if (!scaler) {
        fprintf(stderr, "mix_metal: MTLFXTemporalScaler creation failed (%lux%lu -> %lux%lu, "
                "colour %lu depth %lu motion %lu)\n",
                (unsigned long)in_w, (unsigned long)in_h, (unsigned long)out_w,
                (unsigned long)out_h, (unsigned long)color.pixelFormat,
                (unsigned long)depth.pixelFormat, (unsigned long)motion.pixelFormat);
        return nil;
    }
    mfx_temporal = scaler;
    mfx_temporal_color_fmt = (u64)color.pixelFormat;
    mfx_temporal_depth_fmt = (u64)depth.pixelFormat;
    mfx_temporal_motion_fmt = (u64)motion.pixelFormat;
    mfx_temporal_reactive_fmt = reactive_fmt;
    mfx_temporal_auto_exposure = auto_exposure;
    mfx_temporal_in_w = in_w; mfx_temporal_in_h = in_h;
    mfx_temporal_out_scaled_w = out_w; mfx_temporal_out_scaled_h = out_h;
    mfx_temporal_fresh = 1;
    fprintf(stderr, "mix_metal: MetalFX temporal scaler %lux%lu -> %lux%lu in %.0f ms "
            "(colour %lu, depth %lu, motion %lu, %s exposure, %s reactive mask)\n",
            (unsigned long)in_w, (unsigned long)in_h, (unsigned long)out_w, (unsigned long)out_h,
            (double)(now_ns() - started) / 1e6, (unsigned long)color.pixelFormat,
            (unsigned long)depth.pixelFormat, (unsigned long)motion.pixelFormat,
            auto_exposure ? "auto" : "the title's", reactive ? "with" : "no");
    return scaler;
}

static id<MTLTexture> mfx_private_texture(__strong id<MTLTexture> *slot,
        u64 *sw, u64 *sh, u64 *sfmt, u64 *susage,
        u64 w, u64 h, MTLPixelFormat fmt, MTLTextureUsage usage)
{
    if (*slot && *sw == w && *sh == h && *sfmt == (u64)fmt && (*susage & usage) == usage)
        return *slot;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                  width:(NSUInteger)w
                                                                                 height:(NSUInteger)h
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = usage;
    td.hazardTrackingMode = MTLHazardTrackingModeTracked;
    id<MTLTexture> texture = [device newTextureWithDescriptor:td];
    if (!texture) return nil;
    make_resident(texture);
    *slot = texture;
    *sw = w; *sh = h; *sfmt = (u64)fmt; *susage = (u64)usage;
    return texture;
}

static id<MTLFXSpatialScaler> mfx_get_spatial_scaler(MTLPixelFormat in_fmt,
        MTLPixelFormat out_fmt, NSUInteger in_w, NSUInteger in_h,
        NSUInteger out_w, NSUInteger out_h)
{
    if (!mfx_spatial_enabled || !in_w || !in_h || !out_w || !out_h) return nil;
    if (mfx_spatial && mfx_in_w == in_w && mfx_in_h == in_h &&
        mfx_out_w == out_w && mfx_out_h == out_h &&
        mfx_in_fmt == (u64)in_fmt && mfx_out_fmt == (u64)out_fmt)
        return mfx_spatial;
    MTLFXSpatialScalerDescriptor *desc = [MTLFXSpatialScalerDescriptor new];
    desc.colorTextureFormat = in_fmt;
    desc.outputTextureFormat = out_fmt;
    desc.inputWidth = in_w;
    desc.inputHeight = in_h;
    desc.outputWidth = out_w;
    desc.outputHeight = out_h;
    desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
    id<MTLFXSpatialScaler> scaler = [desc newSpatialScalerWithDevice:device];
    if (!scaler) {
        fprintf(stderr, "mix_metal: MTLFXSpatialScaler creation failed (%lux%lu -> %lux%lu)\n",
                (unsigned long)in_w, (unsigned long)in_h,
                (unsigned long)out_w, (unsigned long)out_h);
        return nil;
    }
    mfx_spatial = scaler;
    mfx_in_w = in_w; mfx_in_h = in_h; mfx_out_w = out_w; mfx_out_h = out_h;
    mfx_in_fmt = (u64)in_fmt; mfx_out_fmt = (u64)out_fmt;
    return scaler;
}

static id<MTLComputePipelineState> mfx_init_sharpen_pipeline(void)
{
    if (mfx_sharpen_pso) return mfx_sharpen_pso;
    if (mfx_sharpen_attempted) return nil;
    mfx_sharpen_attempted = 1;
    static NSString *const MFX_SHARPEN_SOURCE = @
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void mfx_sharpen(\n"
        "    texture2d<float, access::read> src [[texture(0)]],\n"
        "    texture2d<float, access::write> dst [[texture(1)]],\n"
        "    constant float &strength [[buffer(0)]],\n"
        "    uint2 gid [[thread_position_in_grid]])\n"
        "{\n"
        "    uint w = dst.get_width();\n"
        "    uint h = dst.get_height();\n"
        "    if (gid.x >= w || gid.y >= h) return;\n"
        "    int2 p = int2(gid);\n"
        "    int2 maxp = int2(int(w) - 1, int(h) - 1);\n"
        "    float4 c = src.read(gid);\n"
        "    float3 n = src.read(uint2(clamp(p + int2( 0, -1), int2(0), maxp))).rgb;\n"
        "    float3 s = src.read(uint2(clamp(p + int2( 0,  1), int2(0), maxp))).rgb;\n"
        "    float3 l = src.read(uint2(clamp(p + int2(-1,  0), int2(0), maxp))).rgb;\n"
        "    float3 r = src.read(uint2(clamp(p + int2( 1,  0), int2(0), maxp))).rgb;\n"
        "    float3 mn = min(c.rgb, min(min(n, s), min(l, r)));\n"
        "    float3 mx = max(c.rgb, max(max(n, s), max(l, r)));\n"
        "    float3 avg = 0.25f * (n + s + l + r);\n"
        "    float3 sharp = clamp(c.rgb + (4.0f * strength) * (c.rgb - avg), mn, mx);\n"
        "    dst.write(float4(sharp, c.a), gid);\n"
        "}\n";
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:MFX_SHARPEN_SOURCE options:nil error:&err];
    if (!lib) {
        fprintf(stderr, "mix_metal: MetalFX sharpen shader compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "?");
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@"mfx_sharpen"];
    if (!fn) {
        fprintf(stderr, "mix_metal: MetalFX sharpen function lookup failed\n");
        return nil;
    }
    mfx_sharpen_pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!mfx_sharpen_pso) {
        fprintf(stderr, "mix_metal: MetalFX sharpen pipeline failed: %s\n",
                err ? err.localizedDescription.UTF8String : "?");
        return nil;
    }
    return mfx_sharpen_pso;
}

static void discord_rpc_start(void);
static void discord_rpc_stop(void);

// 0: the device, its queue, the completion event and the residency set,
// made once. `completion` and `errors` are PE words this library writes.
struct init_args { u64 abi, ok, completion, errors, gpu_ns,
    gap_ns, gaps, late_ns, late_count, busy_delay_ns, busy_delay_count,
    intervals, interval_count, interval_slots,
    max_buffer, working_set, unified, max_samplers, physical_memory, pass_stats;
    char name[64]; char err[128]; };
static NTSTATUS init(void *p)
{
    struct init_args *a = p;
    @autoreleasepool {
        if (a->abi != ABI) {
            SAY(a->err, "the library has ABI %d and the caller %llu: rebuild both", ABI, a->abi);
            a->abi = ABI;
            return 0;
        }
        if (!device) {
            device = MTLCreateSystemDefaultDevice();
            // mac: `MIX_METAL_NO_APP_NAP=1` (off by default): tell macOS the
            // game is user-initiated, latency-critical work for as long as the
            // library lives, so App Nap does not lower its priority while its
            // window is covered or on a display that is off. In a 2 h 40 min
            // play session App Nap took the frame rate from 15-18 fps to
            // 0.1-3 fps for the hour it held (runningboardd "Set AppNap state
            // ... cpu:Y"). It does the same as `defaults write -g
            // NSAppSleepDisabled -bool YES` for this process only, and does not
            // keep the Mac from sleeping.
            const char *nap = getenv("MIX_METAL_NO_APP_NAP");
            if (nap && strcmp(nap, "1") == 0) {
                static id<NSObject> no_app_nap;
                no_app_nap = [[NSProcessInfo processInfo]
                    beginActivityWithOptions:(NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical)
                                      reason:@"game rendering"];
                fprintf(stderr, "mix_metal: MIX_METAL_NO_APP_NAP=1: App Nap held off (%s)\n", no_app_nap ? "on" : "refused");
            }
            queue = [device newCommandQueueWithMaxCommandBufferCount:256];
            event = [device newSharedEvent];
            chain_event = [device newEvent];
            fence = [device newFence];
            for (int s = 0; s < RES_SHARDS; s++) {
                MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
                rd.label = [NSString stringWithFormat:@"mix-%d", s];
                rd.initialCapacity = (s == 0) ? 512 : 128;
                NSError *e = nil;
                res_shards[s] = [device newResidencySetWithDescriptor:rd error:&e];
                if (res_shards[s]) {
                    [res_shards[s] requestResidency];
                    [queue addResidencySet:res_shards[s]];
                }
            }
            init_cache();
            // `MIX_NO_APPNAP=1`: before any window, for a title that
            // spends its first seconds loading while macOS counts it idle.
            app_nap_suppress(1);
        }
        if (!mfx_initialized) { mfx_init(); mfx_initialized = 1; }
        int all_shards_ok = 1;
        for (int s = 0; s < RES_SHARDS; s++) if (!res_shards[s]) all_shards_ok = 0;
        if (!device || !queue || !event || !chain_event || !fence || !all_shards_ok) {
            SAY(a->err, "no Metal device, queue, event or residency set");
            return 0;
        }
        completion_word = (_Atomic u64 *)(uintptr_t)a->completion;
        error_word = (_Atomic u64 *)(uintptr_t)a->errors;
        gpu_word = (_Atomic u64 *)(uintptr_t)a->gpu_ns;
        // 0: the caller does not ask for the gaps between command buffers.
        gap_word = (_Atomic u64 *)(uintptr_t)a->gap_ns;
        gap_count_word = (_Atomic u64 *)(uintptr_t)a->gaps;
        // 0: the caller does not ask for the gap split at the commit.
        late_word = (_Atomic u64 *)(uintptr_t)a->late_ns;
        late_count_word = (_Atomic u64 *)(uintptr_t)a->late_count;
        busy_delay_word = (_Atomic u64 *)(uintptr_t)a->busy_delay_ns;
        busy_delay_count_word = (_Atomic u64 *)(uintptr_t)a->busy_delay_count;
        interval_head = (_Atomic u64 *)(uintptr_t)a->intervals;
        interval_ring = (u64 *)(uintptr_t)(a->interval_count);
        interval_slots = a->interval_slots;
        // Nonzero: the caller pulls the GPU time per program itself
        // (`MIX_GPU_PASS_STATS`), so the encoders are sampled and the
        // window is handed over by `pass_stats`.
        ps_wanted = a->pass_stats != 0;
        a->max_buffer = device.maxBufferLength;
        a->working_set = device.recommendedMaxWorkingSetSize;
        a->unified = device.hasUnifiedMemory;
        a->max_samplers = device.maxArgumentBufferSamplerCount;
        // The Mac's memory, which decides what a small Mac keeps resident
        // (the PE side cannot ask: it runs under Wine and Rosetta).
        a->physical_memory = [[NSProcessInfo processInfo] physicalMemory];
        strncpy(a->name, device.name.UTF8String, sizeof(a->name) - 1);
        a->ok = 1;
        discord_rpc_start();
    }
    return 0;
}

// `MIX_GPU_PASS_STATS=1` (the caller's `init_args::pass_stats`): the
// window's GPU time per pipeline handle, which the caller turns into program
// names (`crate::pass_stats`). Packs `(handle, ticks, calls)` triples into the
// caller's words, clears what it packed (a triple that did not fit waits for
// the next call), and returns the samples lost, the ticks of encoders that ran
// no known program, and the nanoseconds a counter tick is (the two clocks, as
// `pt_report` has them).
struct pass_stats_args { u64 buffer, capacity, count, lost, unattributed,
    ns_per_tick, ok; char err[128]; };
static NTSTATUS pass_stats(void *p)
{
    struct pass_stats_args *a = p;
    @autoreleasepool {
        if (!pass_timing_enabled()) {
            SAY(a->err, "no encoder samples: the device cannot sample at a stage boundary");
            return 0;
        }
        MTLTimestamp cpu = 0, gpu = 0;
        [device sampleTimestamps:&cpu gpuTimestamp:&gpu];
        double ns_per_tick = (gpu > pt_cal_gpu && cpu > pt_cal_cpu)
            ? (double)(cpu - pt_cal_cpu) / (double)(gpu - pt_cal_gpu) : 1.0;
        pt_cal_cpu = cpu;
        pt_cal_gpu = gpu;
        u64 *out = (u64 *)(uintptr_t)a->buffer, n = 0;
        os_unfair_lock_lock(&pt_lock);
        for (u64 i = 0; i < PT_TABLE && n < a->capacity; i++) {
            if (!pt_calls[i]) continue;
            out[3 * n] = pt_keys[i];
            out[3 * n + 1] = pt_ticks[i];
            out[3 * n + 2] = pt_calls[i];
            n++;
            pt_keys[i] = 0;
            pt_ticks[i] = 0;
            pt_calls[i] = 0;
        }
        a->count = n;
        a->lost = pt_lost;
        a->unattributed = pt_unattributed;
        pt_lost = 0;
        pt_unattributed = 0;
        os_unfair_lock_unlock(&pt_lock);
        memcpy(&a->ns_per_tick, &ns_per_tick, sizeof(double));
        a->ok = 1;
    }
    return 0;
}

// 1: nothing; the cost of a call.
static NTSTATUS nop(void *p)
{
    (void)p;
    return 0;
}

// winemac's table for D3DMetal (winemac.drv/d3dmetal.c): its first ten
// entries. client_cocoa_view is at offset 24 of the window data.
struct macdrv_functions {
    void (*init_display_devices)(int);
    void *(*get_win_data)(void *hwnd);
    void (*release_win_data)(void *data);
    void *(*get_cocoa_window)(void *hwnd, int require_on_screen);
    void *(*create_metal_device)(void);
    void (*release_metal_device)(void *device);
    void *(*view_create_metal_view)(void *view, void *device);
    void *(*view_get_metal_layer)(void *metal_view);
    void (*view_release_metal_view)(void *metal_view);
    void (*on_main_thread)(dispatch_block_t block);
};
static struct macdrv_functions *macdrv;
static CAMetalLayer *layer;
static void *metal_view;
static _Atomic float fullscreen_aspect;

// Headless (`MIX_HEADLESS=1`): present into a texture of our own instead
// of the layer's drawable, so a run renders with no window on the screen,
// never enters fullscreen and never waits on a display. The window's own
// backpressure (a layer keeps three drawables in flight) is kept with three
// command buffers in flight, so frame pacing does not change.
static _Atomic int headless_state = -1;
static CGSize headless_size;
static dispatch_semaphore_t in_flight;
#define IN_FLIGHT 3

static int headless(void)
{
    int state = atomic_load(&headless_state);
    if (state < 0) {
        const char *v = getenv("MIX_HEADLESS");
        state = (v && v[0] && strcmp(v, "0") != 0) ? 1 : 0;
        atomic_store(&headless_state, state);
    }
    return state;
}

// The headless present targets: BGRA8 at the size the drawable would have
// had, one per frame in flight and remade on a size change, the way a layer
// keeps three drawables. One texture shared by three frames would make Metal
// serialise them on its own hazard tracking, which a windowed run never pays.
// Private storage: only the GPU writes them, and a shot copies one out (see
// `save_shot`).
static id<MTLTexture> offscreen_target[IN_FLIGHT];
static CGSize offscreen_size[IN_FLIGHT];
static unsigned offscreen_next;

static id<MTLTexture> offscreen(CGSize size)
{
    NSUInteger width = (NSUInteger)size.width, height = (NSUInteger)size.height;
    if (width < 1 || height < 1) return nil;
    unsigned slot = offscreen_next++ % IN_FLIGHT;
    if (offscreen_target[slot] && !CGSizeEqualToSize(offscreen_size[slot], size)) {
        offscreen_target[slot] = nil;
    }
    if (!offscreen_target[slot]) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                         width:width
                                        height:height
                                     mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        d.storageMode = MTLStorageModePrivate;
        offscreen_target[slot] = [device newTextureWithDescriptor:d];
        offscreen_size[slot] = size;
    }
    return offscreen_target[slot];
}

// Screenshots (`MIX_SHOTS=<folder>`, with `MIX_SHOT_TIMES=60,120`
// and/or `MIX_SHOT_GAME=300,600`): the final presented image (after
// MetalFX, with the UI plane) written as a PNG, each time taken once, on the
// first present at or after it. Off unless a folder and a list are set.
//
// - `MIX_SHOT_TIMES` counts seconds after the first presented frame. The
//   clock is the first present, not the launch, so a run that loads for a
//   minute has its 60 s shot at the same point of the story whatever the
//   loading was. Two runs at different frame rates still drift apart with it,
//   since the route waits out a load while wall time does not.
// - `MIX_SHOT_GAME` counts *game* seconds: the title's own timestep,
//   `min(real frame time, clamp)` summed over the presents, the clamp being
//   `MIX_TIME_STEP_MAX`'s (1/15 s without it) as `mix_loader`'s
//   `time_step` snaps it. That is the clock an input script's `clock game`
//   counts in, so the same reading is the same point of the route whatever the
//   frame rate and whatever the loading took: the two runs of an A/B test reach
//   the same place. Their shots are `game-<game s>-frame-<n>.png`.
#define MAX_SHOTS 1024
static char shots_dir[PATH_MAX];
static double shots_at[MAX_SHOTS];
static int shot_count;
static int shots_ready = -1;
static int shot_next;
static u64 first_present_ns;
static double games_at[MAX_SHOTS];
static int game_count;
static int game_next;
// The game clock as it stands, and the last present it counted.
static double game_now;
static u64 game_last_ns;

// `mkdir -p`, for a folder outside Git that need not exist yet.
static void make_folders(const char *path)
{
    char copy[PATH_MAX];
    snprintf(copy, sizeof(copy), "%s", path);
    for (char *p = copy + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        mkdir(copy, 0755);
        *p = '/';
    }
    mkdir(copy, 0755);
}

/// The longest step the title's clamped timers take in a frame, in seconds:
/// `MIX_TIME_STEP_MAX` if it asks for one, else the title's own 1/15 s.
/// The constants are the ones `mix_loader`'s `time_step` can point the
/// title's two loads at, and its value is taken to the nearest of them.
static double game_clamp(void)
{
    static const double stock = 1.0 / 15.0;
    static const double longer[9] = {0.1, 0.125, 0.2, 0.25, 1.0 / 3.0, 0.5, 0.75, 1.0, 2.0};
    const char *v = getenv("MIX_TIME_STEP_MAX");
    if (!v) return stock;
    char *end = NULL;
    double asked = strtod(v, &end);
    if (end == v || !(asked > stock && asked <= 2.0)) return stock;
    int best = 0;
    for (int i = 1; i < 9; i++) {
        if (fabs(longer[i] - asked) < fabs(longer[best] - asked)) best = i;
    }
    return longer[best];
}

/// `list` (`60,120.5`) into `out`, in rising order so a shot can never hold up
/// a later one. Answers how many there are.
static int shots_parse(const char *list, double *out)
{
    int count = 0;
    if (!list) return 0;
    const char *p = list;
    while (*p && count < MAX_SHOTS) {
        char *end = NULL;
        double seconds = strtod(p, &end);
        if (end == p) break;
        if (seconds >= 0.0) out[count++] = seconds;
        p = (*end == ',') ? end + 1 : end;
    }
    for (int i = 1; i < count; i++) {
        double v = out[i];
        int j = i - 1;
        while (j >= 0 && out[j] > v) {
            out[j + 1] = out[j];
            j--;
        }
        out[j + 1] = v;
    }
    return count;
}

static void shots_init(void)
{
    const char *dir = getenv("MIX_SHOTS");
    if (!dir || !dir[0]) return;
    snprintf(shots_dir, sizeof(shots_dir), "%s", dir);
    shot_count = shots_parse(getenv("MIX_SHOT_TIMES"), shots_at);
    game_count = shots_parse(getenv("MIX_SHOT_GAME"), games_at);
    if (!shot_count && !game_count) return;
    make_folders(shots_dir);
    if (shot_count) {
        fprintf(stderr, "mix_metal: shots to %s: %d times from %.0f s since the first presented frame\n",
                shots_dir, shot_count, shots_at[0]);
    }
}

/// The switch lists read once, on the first present.
static void shots_once(void)
{
    if (shots_ready >= 0) return;
    shots_ready = 1;
    shots_init();
}

/// One present's worth of the game clock: the least of its real gap and the
/// title's longest step, as the title's clamped timers take it. `min(present -
/// last present, clamp)` per present is the same clock an input script's
/// `clock game` sums (`gameinput_script`), to within the frame it is read on.
static void game_advance(u64 now)
{
    shots_once();
    if (!game_count) return;
    static double clamp = -1.0;
    if (clamp < 0.0) {
        clamp = game_clamp();
        fprintf(stderr, "mix_metal: %d shots on the game clock, whose step is capped at %.3f s\n",
                game_count, clamp);
    }
    if (game_last_ns) {
        double gap = (double)(now - game_last_ns) * 1e-9;
        game_now += gap < clamp ? gap : clamp;
    }
    game_last_ns = now;
}

#define SHOT_NONE 0
#define SHOT_TIME 1
#define SHOT_GAME 2

/// The shot due at `now`: `SHOT_TIME` or `SHOT_GAME` with `cell` set to its
/// index in `shots_at` or in `games_at`, or `SHOT_NONE`.
static int shot_due(u64 now, int *cell)
{
    shots_once();
    if (!first_present_ns) return SHOT_NONE;
    if (shot_next < shot_count && (double)(now - first_present_ns) >= shots_at[shot_next] * 1e9) {
        *cell = shot_next++;
        return SHOT_TIME;
    }
    if (game_next < game_count && game_now >= games_at[game_next]) {
        *cell = game_next++;
        return SHOT_GAME;
    }
    return SHOT_NONE;
}

// Writes `height` rows of `pitch` bytes as a PNG: 8-bit BGRA rows to an
// RGBA bitmap, then AppKit's PNG encoder. `kind` is the clock the moment `at`
// is of ("shot" for a wall second, "game" for a game second) and the title's
// frame number goes after it.
static void save_shot(const char *kind, double at, u64 frame, NSUInteger width, NSUInteger height,
                      const void *bytes, size_t pitch)
{
    @autoreleasepool {
        NSBitmapImageRep *rep = [[NSBitmapImageRep alloc]
            initWithBitmapDataPlanes:NULL
                          pixelsWide:width
                          pixelsHigh:height
                       bitsPerSample:8
                     samplesPerPixel:4
                            hasAlpha:YES
                            isPlanar:NO
                      colorSpaceName:NSCalibratedRGBColorSpace
                         bytesPerRow:(NSInteger)width * 4
                        bitsPerPixel:32];
        char path[PATH_MAX];
        snprintf(path, sizeof(path), "%s/%s-%04d-frame-%06llu.png",
                 shots_dir, kind, (int)at, (unsigned long long)frame);
        if (!rep) {
            fprintf(stderr, "mix_metal: shot not saved: no bitmap for %s\n", path);
            return;
        }
        unsigned char *to = rep.bitmapData;
        for (NSUInteger y = 0; y < height; y++) {
            const unsigned char *from = (const unsigned char *)bytes + y * pitch;
            unsigned char *row = to + y * rep.bytesPerRow;
            for (NSUInteger x = 0; x < width; x++) {
                row[x * 4 + 0] = from[x * 4 + 2];
                row[x * 4 + 1] = from[x * 4 + 1];
                row[x * 4 + 2] = from[x * 4 + 0];
                row[x * 4 + 3] = 255;
            }
        }
        NSData *png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
        if (!png || ![png writeToFile:[NSString stringWithUTF8String:path] atomically:YES]) {
            fprintf(stderr, "mix_metal: shot not saved: %s\n", path);
            return;
        }
        int on_game = strcmp(kind, "game") == 0;
        fprintf(stderr, "mix_metal: shot saved %s (%lux%lu, %lu bytes) at frame %llu, %.1f s after the first presented frame%s%0.1f%s\n",
                path, (unsigned long)width, (unsigned long)height, (unsigned long)png.length,
                (unsigned long long)frame, (double)(now_ns() - first_present_ns) / 1e9,
                on_game ? ", " : "", at, on_game ? " game s" : "");
    }
}

// AppKit owns these dimensions. The present thread keeps the same drawable
// size for MetalFX and reads only the aspect of the fullscreen view.
static void update_fullscreen_aspect(void)
{
    NSView *view = (__bridge NSView *)metal_view;
    CGSize bounds = view.bounds.size;
    float aspect = 0.0f;
    if ((view.window.styleMask & NSWindowStyleMaskFullScreen) && bounds.width > 0 && bounds.height > 0) {
        aspect = (float)(bounds.width / bounds.height);
    }
    if (aspect != atomic_exchange(&fullscreen_aspect, aspect) && aspect > 0 && mfx_trace) {
        fprintf(stderr, "mix_metal: fullscreen aspect-fill on %.0fx%.0f view\n", bounds.width, bounds.height);
    }
}

// The layer's size in pixels from its bounds, on the main thread; set as
// its drawable size when it differs (the window was resized).
static void window_frame_path(char *buf, size_t n)
{
    const char *home = getenv("HOME");
    if (!home || !home[0]) { buf[0] = '\0'; return; }
    snprintf(buf, n, "%s/Library/Caches/mixVI/window-frame.txt", home);
}

static void save_window_frame(NSWindow *window)
{
    if (!window || (window.styleMask & NSWindowStyleMaskFullScreen)) return;
    NSRect f = window.frame;
    if (f.size.width < 320.0 || f.size.height < 200.0) return;
    char dir[PATH_MAX], path[PATH_MAX];
    const char *home = getenv("HOME");
    if (!home || !home[0]) return;
    snprintf(dir, sizeof(dir), "%s/Library/Caches/mixVI", home);
    mkdir(dir, 0755);
    window_frame_path(path, sizeof(path));
    FILE *fp = fopen(path, "w");
    if (fp) {
        fprintf(fp, "%.1f %.1f %.1f %.1f\n", f.origin.x, f.origin.y, f.size.width, f.size.height);
        fclose(fp);
    }
}

static void restore_window_frame(NSWindow *window)
{
    if (!window || (window.styleMask & NSWindowStyleMaskFullScreen)) return;
    char path[PATH_MAX];
    window_frame_path(path, sizeof(path));
    if (!path[0]) return;
    FILE *fp = fopen(path, "r");
    if (!fp) return;
    double x = 0, y = 0, w = 0, h = 0;
    int ok = (fscanf(fp, "%lf %lf %lf %lf", &x, &y, &w, &h) == 4);
    fclose(fp);
    if (!ok || w < 320.0 || h < 200.0 || w > 16384.0 || h > 16384.0) return;
    NSRect target = NSMakeRect(x, y, w, h);
    int on_screen = 0;
    for (NSScreen *scr in [NSScreen screens]) {
        if (!NSIsEmptyRect(NSIntersectionRect(target, scr.visibleFrame))) {
            on_screen = 1;
            break;
        }
    }
    if (on_screen) {
        [window setFrame:target display:YES];
    }
}

static CGSize fit_layer(void)
{
    __block CGSize size;
    macdrv->on_main_thread(^{
        CGSize points = layer.bounds.size;
        CGFloat scale = layer.contentsScale;
        CGSize pixels = mfx_drawable_size.width > 0 ? mfx_drawable_size
                         : CGSizeMake(points.width * scale, points.height * scale);
        if (pixels.width >= 1 && pixels.height >= 1 && !CGSizeEqualToSize(pixels, layer.drawableSize))
            layer.drawableSize = pixels;
        update_fullscreen_aspect();
        size = layer.drawableSize;
        headless_size = size;
    });
    return size;
}

static atomic_int fps_overlay_state = -1;
static atomic_int framegen_state = -1;

static int fps_overlay_enabled(void)
{
    int cur = atomic_load(&fps_overlay_state);
    if (cur < 0) {
        const char *e = getenv("MIX_METAL_FPS_OVERLAY");
        cur = (!e || strcmp(e, "0") != 0) ? 1 : 0;
        atomic_store(&fps_overlay_state, cur);
    }
    return cur;
}

static int framegen_enabled(void)
{
    int cur = atomic_load(&framegen_state);
    if (cur < 0) {
        const char *e = getenv("MIX_METAL_FRAMEGEN");
        cur = (e && strcmp(e, "1") == 0) ? 1 : 0;
        atomic_store(&framegen_state, cur);
    }
    return cur;
}

// Frame generation commits two drawables per real frame. The second one is taken on the
// pace queue, at a moment when the game is very likely already blocked in its own
// `nextDrawable`; with display sync on, both wait for the display link and the pair
// presents as a stall rather than as an extra frame. The ring cannot be widened --
// CAMetalLayer clamps maximumDrawableCount to [2, 3] and raises
// CAMetalLayerInvalidMaximumDrawableCount above that -- so the fix is display sync alone.
// MIX_METAL_FRAMEGEN_PRESENT=1 turns it off while generating. Off by default: it changes
// how frames reach the screen, so a game run has to show it helps first.
static int fg_present_tuned(void)
{
    const char *e = getenv("MIX_METAL_FRAMEGEN_PRESENT");
    return e && strcmp(e, "1") == 0;
}

@interface MixVIMenuTarget : NSObject
@property (nonatomic, weak) NSWindow *gameWindow;
@end

@implementation MixVIMenuTarget
- (void)toggleFullscreen:(id)sender {
    if (self.gameWindow) {
        [self.gameWindow toggleFullScreen:nil];
    }
}
- (void)toggleFpsOverlay:(NSMenuItem *)sender {
    int next = fps_overlay_enabled() ? 0 : 1;
    atomic_store(&fps_overlay_state, next);
    sender.state = next ? NSControlStateValueOn : NSControlStateValueOff;
}
- (void)toggleFrameGen:(NSMenuItem *)sender {
    int next = framegen_enabled() ? 0 : 1;
    atomic_store(&framegen_state, next);
    sender.state = next ? NSControlStateValueOn : NSControlStateValueOff;
}
- (void)openLogs:(id)sender {
    const char *dir = getenv("MIXVI_LOG_DIR");
    if (dir && dir[0]) {
        [[NSWorkspace sharedWorkspace] openURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:dir]]];
    }
}
- (void)quitGame:(id)sender {
    [NSApp terminate:nil];
}
@end

static MixVIMenuTarget *menu_target = nil;

static void configure_macos_app(NSWindow *window)
{
    [[NSProcessInfo processInfo] setProcessName:@"mixVI"];
    typedef CFTypeRef (*ls_get_asn_fn)(void);
    typedef OSStatus (*ls_set_info_fn)(int, CFTypeRef, CFStringRef, CFTypeRef, CFDictionaryRef *);
    ls_get_asn_fn ls_get_asn = (ls_get_asn_fn)dlsym(RTLD_DEFAULT, "_LSGetCurrentApplicationASN");
    ls_set_info_fn ls_set_info = (ls_set_info_fn)dlsym(RTLD_DEFAULT, "_LSSetApplicationInformationItem");
    CFStringRef *ls_disp_key = (CFStringRef *)dlsym(RTLD_DEFAULT, "_kLSDisplayNameKey");
    if (ls_get_asn && ls_set_info && ls_disp_key && *ls_disp_key) {
        CFTypeRef asn = ls_get_asn();
        if (asn) {
            ls_set_info(-2, asn, *ls_disp_key, CFSTR("mixVI"), NULL);
            ls_set_info(-2, asn, kCFBundleNameKey, CFSTR("mixVI"), NULL);
        }
    }

    const char *icon_path = getenv("MIX_APP_ICON");
    if (icon_path && icon_path[0]) {
        NSImage *app_icon = [[NSImage alloc] initWithContentsOfFile:[NSString stringWithUTF8String:icon_path]];
        if (app_icon) {
            [NSApp setApplicationIconImage:app_icon];
            [NSApp.dockTile display];
        }
    }

    if (window) {
        NSString *titleStr = window.title.length > 0 ? window.title : @"mixVI";
        window.titleVisibility = NSWindowTitleHidden;
        NSTitlebarAccessoryViewController *acc = [[NSTitlebarAccessoryViewController alloc] init];
        acc.layoutAttribute = NSLayoutAttributeLeading;
        NSTextField *titleField = [NSTextField labelWithString:titleStr];
        titleField.font = [NSFont titleBarFontOfSize:0];
        titleField.textColor = [NSColor labelColor];
        titleField.lineBreakMode = NSLineBreakByTruncatingTail;
        titleField.translatesAutoresizingMaskIntoConstraints = NO;
        NSView *container = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, 420, 22)];
        [container addSubview:titleField];
        [NSLayoutConstraint activateConstraints:@[
            [titleField.leadingAnchor constraintEqualToAnchor:container.leadingAnchor constant:6],
            [titleField.trailingAnchor constraintLessThanOrEqualToAnchor:container.trailingAnchor constant:-8],
            [titleField.centerYAnchor constraintEqualToAnchor:container.centerYAnchor],
        ]];
        acc.view = container;
        [window addTitlebarAccessoryViewController:acc];
    }
    menu_target = [[MixVIMenuTarget alloc] init];
    menu_target.gameWindow = window;

    NSMenu *mainMenu = [[NSMenu alloc] init];

    NSMenuItem *appItem = [[NSMenuItem alloc] init];
    appItem.title = @"mixVI";
    [mainMenu addItem:appItem];
    NSMenu *appMenu = [[NSMenu alloc] initWithTitle:@"mixVI"];
    [appMenu addItemWithTitle:@"About mixVI" action:@selector(orderFrontStandardAboutPanel:) keyEquivalent:@""];
    [appMenu addItem:[NSMenuItem separatorItem]];
    if (getenv("MIXVI_LOG_DIR")) {
        NSMenuItem *logsItem = [appMenu addItemWithTitle:@"Open Logs Folder" action:@selector(openLogs:) keyEquivalent:@"l"];
        logsItem.target = menu_target;
        [appMenu addItem:[NSMenuItem separatorItem]];
    }
    NSMenuItem *quitItem = [appMenu addItemWithTitle:@"Quit mixVI" action:@selector(quitGame:) keyEquivalent:@"q"];
    quitItem.target = menu_target;
    appItem.submenu = appMenu;

    NSMenuItem *controlsItem = [[NSMenuItem alloc] init];
    [mainMenu addItem:controlsItem];
    NSMenu *controlsMenu = [[NSMenu alloc] initWithTitle:@"Controls"];
    NSMenuItem *fpsItem = [controlsMenu addItemWithTitle:@"FPS Overlay" action:@selector(toggleFpsOverlay:) keyEquivalent:@""];
    fpsItem.target = menu_target;
    fpsItem.state = fps_overlay_enabled() ? NSControlStateValueOn : NSControlStateValueOff;
    NSMenuItem *fgItem = [controlsMenu addItemWithTitle:@"Frame Generation (2x)" action:@selector(toggleFrameGen:) keyEquivalent:@""];
    fgItem.target = menu_target;
    fgItem.state = framegen_enabled() ? NSControlStateValueOn : NSControlStateValueOff;
    [controlsMenu addItem:[NSMenuItem separatorItem]];
    NSMenuItem *fsItem = [controlsMenu addItemWithTitle:@"Toggle Fullscreen" action:@selector(toggleFullscreen:) keyEquivalent:@"f"];
    fsItem.keyEquivalentModifierMask = NSEventModifierFlagControl | NSEventModifierFlagCommand;
    fsItem.target = menu_target;
    controlsItem.submenu = controlsMenu;

    NSMenuItem *windowItem = [[NSMenuItem alloc] init];
    [mainMenu addItem:windowItem];
    NSMenu *windowMenu = [[NSMenu alloc] initWithTitle:@"Window"];
    [windowMenu addItemWithTitle:@"Minimize" action:@selector(performMiniaturize:) keyEquivalent:@"m"];
    [windowMenu addItemWithTitle:@"Bring All to Front" action:@selector(arrangeInFront:) keyEquivalent:@""];
    windowItem.submenu = windowMenu;
    [NSApp setWindowsMenu:windowMenu];

    [NSApp setMainMenu:mainMenu];
}

// 2: a Metal layer on window `hwnd`'s client area, through winemac.
struct layer_args { u64 hwnd, ok, width, height; char err[128]; };
static NTSTATUS make_layer(void *p)
{
    struct layer_args *a = p;
    @autoreleasepool {
        if (!device) {
            SAY(a->err, "no device yet");
            return 0;
        }
        if (!macdrv) macdrv = dlsym(RTLD_DEFAULT, "macdrv_functions");
        if (!macdrv) {
            SAY(a->err, "winemac's macdrv_functions not found");
            return 0;
        }
        if (!layer) {
            void *data = macdrv->get_win_data((void *)a->hwnd);
            if (!data) {
                SAY(a->err, "no winemac data for the window");
                return 0;
            }
            void *view = *(void **)((char *)data + 24);
            metal_view = view ? macdrv->view_create_metal_view(view, (__bridge void *)device) : NULL;
            layer = metal_view ? (__bridge CAMetalLayer *)macdrv->view_get_metal_layer(metal_view) : nil;
            macdrv->release_win_data(data);
            if (!layer) {
                SAY(a->err, view ? "no Metal layer on the window's view" : "the window has no view yet");
                return 0;
            }
            macdrv->on_main_thread(^{
                layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
                if (framegen_enabled() && fg_present_tuned()) {
                    // maximumDrawableCount is clamped to [2, 3] and setting 4 raises
                    // CAMetalLayerInvalidMaximumDrawableCount, so the ring cannot be
                    // widened; 3 is what the layer already uses.
                    if (layer.maximumDrawableCount < 3) layer.maximumDrawableCount = 3;
                    layer.displaySyncEnabled = NO;
                }
                // A window to present to: the frames are worth keeping the
                // process awake for.
                app_nap_suppress(0);
                NSView *view = (__bridge NSView *)metal_view;
                NSWindow *window = view.window;
                if (window) {
                    const char *env_commit = getenv("MIX_GIT_COMMIT");
                    const char *env_branch = getenv("MIX_GIT_BRANCH");
                    const char *commit = (env_commit && env_commit[0]) ? env_commit : MIXVI_BUILD_COMMIT;
                    const char *branch = (env_branch && env_branch[0]) ? env_branch : MIXVI_BUILD_BRANCH;
                    const char *env_con = getenv("MIX_CONSOLE");
                    const char *con = "Series S";
                    if (env_con && strcasecmp(env_con, "series-x") == 0) con = "Series X";
                    else if (env_con && strcasecmp(env_con, "series-s") == 0) con = "Series S";
                    else if (env_con && env_con[0]) con = env_con;
                    if (commit && commit[0] && branch && branch[0]) {
                        window.title = [NSString stringWithFormat:@"mixVI — %s (%s) · %s", commit, branch, con];
                    } else if (commit && commit[0]) {
                        window.title = [NSString stringWithFormat:@"mixVI — %s · %s", commit, con];
                    } else {
                        window.title = [NSString stringWithFormat:@"mixVI · %s", con];
                    }
                    NSNotificationCenter *center = [NSNotificationCenter defaultCenter];
                    for (NSString *event in @[NSWindowDidEnterFullScreenNotification, NSWindowDidExitFullScreenNotification]) {
                        [center addObserverForName:event object:window queue:nil usingBlock:^(NSNotification *note) {
                            update_fullscreen_aspect();
                        }];
                    }
                    if (!headless()) {
                        configure_macos_app(window);
                        restore_window_frame(window);
                        [[NSDistributedNotificationCenter defaultCenter]
                            postNotificationName:@"org.mixvi.game.windowReady"
                                          object:nil
                                        userInfo:nil
                              deliverImmediately:YES];
                        for (NSString *event in @[NSWindowDidMoveNotification, NSWindowDidResizeNotification, NSWindowWillCloseNotification]) {
                            [center addObserverForName:event object:window queue:nil usingBlock:^(NSNotification *note) {
                                save_window_frame(window);
                                if ([note.name isEqualToString:NSWindowWillCloseNotification]) {
                                    discord_rpc_stop();
                                }
                            }];
                        }
                    }
                }
            });
            const char *game_mode = getenv("MIX_GAME_MODE");
            if (headless()) {
                // Shown, composited, never on a display, never clicked, never
                // activated: the present goes into a texture of its own (see
                // `present`), so the window is only used for its size.
                //
                // Both simpler treatments ended the title. An ordered-out
                // window and a window at zero alpha are hidden to Win32 and
                // to AppKit's occlusion state, and the title ends its own
                // process (`ExitProcess(0)`, with no runtime log line) as it
                // leaves its splash for the world and makes a new swapchain:
                // two such runs stopped at frames 862 and 864 on this Mac,
                // while a windowed run of the same build went past it. Moved
                // off the displays instead, the window stays visible and
                // opaque, and nothing of it shows anywhere.
                macdrv->on_main_thread(^{
                    NSWindow *window = ((__bridge NSView *)metal_view).window;
                    window.ignoresMouseEvents = YES;
                    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
                    NSRect frame = window.frame;
                    frame.origin = NSMakePoint(-frame.size.width * 2.0, -frame.size.height * 2.0);
                    [window setFrameOrigin:frame.origin];
                });
            } else if (game_mode && strcmp(game_mode, "1") == 0) {
                const char *fs = getenv("MIX_FULLSCREEN");
                if (fs && strcmp(fs, "1") == 0) {
                    // AppKit enters a native fullscreen Space after Wine finishes
                    // attaching the view. macOS manages Game Mode for this Space.
                    NSView *view = (__bridge NSView *)metal_view;
                    dispatch_async(dispatch_get_main_queue(), ^{
                        NSWindow *window = view.window;
                        if (window && !(window.styleMask & NSWindowStyleMaskFullScreen)) {
                            [window toggleFullScreen:nil];
                        }
                    });
                }
            }
        }
        CGSize size = fit_layer();
        a->width = size.width;
        a->height = size.height;
        a->ok = 1;
    }
    return 0;
}

// The present pass: a full-screen triangle that samples the plane at the
// nearest texel centre for each drawable pixel (composite.rs's rule), plus
// an optional live FPS HUD pill (disable with MIX_METAL_FPS_OVERLAY=0).
static id<MTLRenderPipelineState> present_pipeline, overlay_pipeline, fps_hud_pipeline;

// Opt-in 2x optical-flow frame generation + adaptive 30 FPS pacing (`MIX_METAL_FRAMEGEN=1`).
// Interpolates only the world plane between consecutive completed frames, composites the
// UI/subtitles overlay and FPS HUD crisply on top of both frames, and paces the 2nd frame
// halfway between GPU completions on a dedicated `fg_present_queue` to avoid stalling
// `nextDrawable` or queuing behind the next frame's render work. Bypasses while the native
// frame interval is short enough that a generated frame is worthless (see FG_ON_DT).

static NSString *const FRAMEGEN_SOURCE =
    @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void fg_luma_down(texture2d<float, access::sample> src [[texture(0)]],\n"
    "                         texture2d<float, access::write> dst [[texture(1)]],\n"
    "                         uint2 p [[thread_position_in_grid]]) {\n"
    "    uint dw = dst.get_width(), dh = dst.get_height();\n"
    "    if (p.x >= dw || p.y >= dh) return;\n"
    "    constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
    "    float2 uv = (float2(p) + 0.5) / float2(dw, dh);\n"
    "    float3 c = src.sample(s, uv).rgb;\n"
    "    float y = dot(c, float3(0.299, 0.587, 0.114));\n"
    "    dst.write(float4(y, 0.0, 0.0, 1.0), p);\n"
    "}\n"
    "static float block_sad(texture2d<float, access::read> a, texture2d<float, access::read> b,\n"
    "                       int2 c0, int2 d, int2 lim) {\n"
    "    float sad = 0.0;\n"
    "    for (int oy = -2; oy <= 2; oy += 2) {\n"
    "        for (int ox = -2; ox <= 2; ox += 2) {\n"
    "            int2 p0 = clamp(c0 + int2(ox, oy), int2(0), lim);\n"
    "            int2 p1 = clamp(c0 + d + int2(ox, oy), int2(0), lim);\n"
    "            sad += abs(a.read(uint2(p0)).x - b.read(uint2(p1)).x);\n"
    "        }\n"
    "    }\n"
    "    return sad;\n"
    "}\n"
    "kernel void fg_flow_est(texture2d<float, access::read> prev_y [[texture(0)]],\n"
    "                        texture2d<float, access::read> curr_y [[texture(1)]],\n"
    "                        texture2d<half, access::write> flow_out [[texture(2)]],\n"
    "                        device atomic_uint *stats [[buffer(0)]],\n"
    "                        uint2 p [[thread_position_in_grid]]) {\n"
    "    uint fw = flow_out.get_width(), fh = flow_out.get_height();\n"
    "    if (p.x >= fw || p.y >= fh) return;\n"
    "    int2 lim = int2(prev_y.get_width() - 1, prev_y.get_height() - 1);\n"
    "    int2 c0 = int2(p) * 2 + int2(1, 1);\n"
    "    float best_sad = block_sad(prev_y, curr_y, c0, int2(0, 0), lim) * 0.96;\n"
    "    int2 best_d = int2(0, 0);\n"
    "    if (best_sad > 0.03) {\n"
    "        for (int dy = -10; dy <= 10; dy += 2) {\n"
    "            for (int dx = -10; dx <= 10; dx += 2) {\n"
    "                if (dx == 0 && dy == 0) continue;\n"
    "                float sad = block_sad(prev_y, curr_y, c0, int2(dx, dy), lim);\n"
    "                if (sad < best_sad) { best_sad = sad; best_d = int2(dx, dy); }\n"
    "            }\n"
    "        }\n"
    "        int2 cd = best_d;\n"
    "        for (int dy = -1; dy <= 1; dy++) {\n"
    "            for (int dx = -1; dx <= 1; dx++) {\n"
    "                if (dx == 0 && dy == 0) continue;\n"
    "                int2 cand = cd + int2(dx, dy);\n"
    "                float sad = block_sad(prev_y, curr_y, c0, cand, lim);\n"
    "                if (sad < best_sad) { best_sad = sad; best_d = cand; }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    // Whole-frame confidence inputs: how many blocks could not be matched at all, and how\n"
    "    // many found their best match on the edge of the search window, which means the true\n"
    "    // motion is larger than anything this search can express and the vector is arbitrary.\n"
    "    atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);\n"
    "    if (best_sad > 0.60) atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);\n"
    "    if (best_d.x <= -10 || best_d.x >= 10 || best_d.y <= -10 || best_d.y >= 10)\n"
    "        atomic_fetch_add_explicit(&stats[2], 1u, memory_order_relaxed);\n"
    "    float2 uv_flow = float2(best_d) / float2(prev_y.get_width(), prev_y.get_height());\n"
    "    flow_out.write(half4(half2(uv_flow), half(min(best_sad, 4.0)), half(1.0)), p);\n"
    "}\n"
    "kernel void fg_flow_smooth(texture2d<half, access::read> flow_in [[texture(0)]],\n"
    "                           texture2d<half, access::write> flow_out [[texture(1)]],\n"
    "                           uint2 p [[thread_position_in_grid]]) {\n"
    "    uint fw = flow_out.get_width(), fh = flow_out.get_height();\n"
    "    if (p.x >= fw || p.y >= fh) return;\n"
    "    int2 lim = int2(fw - 1, fh - 1);\n"
    "    half4 center = flow_in.read(p);\n"
    "    float2 sum = float2(0.0);\n"
    "    float wsum = 0.0;\n"
    "    for (int dy = -1; dy <= 1; dy++) {\n"
    "        for (int dx = -1; dx <= 1; dx++) {\n"
    "            int2 q = clamp(int2(p) + int2(dx, dy), int2(0), lim);\n"
    "            half4 v = flow_in.read(uint2(q));\n"
    "            float diff = length(float2(v.xy) - float2(center.xy));\n"
    "            float w = (1.0 / (1.0 + diff * 60.0)) * (1.0 / (1.0 + float(v.z) * 2.0));\n"
    "            if (dx == 0 && dy == 0) w *= 2.0;\n"
    "            sum += float2(v.xy) * w;\n"
    "            wsum += w;\n"
    "        }\n"
    "    }\n"
    "    float2 sm = wsum > 0.0 ? (sum / wsum) : float2(center.xy);\n"
    "    flow_out.write(half4(half2(sm), center.z, half(1.0)), p);\n"
    "}\n"
    "struct V { float4 position [[position]]; float2 uv; };\n"
    "vertex V fg_vertex(uint id [[vertex_id]]) {\n"
    "    float2 p = float2((id << 1) & 2, id & 2);\n"
    "    V o; o.position = float4(p * 2.0 - 1.0, 0.0, 1.0); o.uv = float2(p.x, 1.0 - p.y); return o;\n"
    "}\n"
    "fragment float4 fg_interp_fragment(V v [[stage_in]],\n"
    "                                   texture2d<float> prev_tex [[texture(0)]],\n"
    "                                   texture2d<float> curr_tex [[texture(1)]],\n"
    "                                   texture2d<half> flow_tex [[texture(2)]],\n"
    "                                   constant float2 &cover [[buffer(0)]],\n"
    "                                   constant float4 &tune [[buffer(1)]]) {\n"
    "    constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
    "    float2 uv = (v.uv - 0.5) * cover + 0.5;\n"
    "    half4 f = flow_tex.sample(s, uv);\n"
    "    float2 mv = float2(f.xy);\n"
    "    float2 uv0 = clamp(uv - 0.5 * mv, float2(0.0), float2(1.0));\n"
    "    float2 uv1 = clamp(uv + 0.5 * mv, float2(0.0), float2(1.0));\n"
    "    float3 c0 = prev_tex.sample(s, uv0).rgb;\n"
    "    float3 c1 = curr_tex.sample(s, uv1).rgb;\n"
    "    // Where the flow is not trusted, the frame to fall back to is the current one as it\n"
    "    // is: `c1` has already been displaced by half a vector the mask just called wrong,\n"
    "    // which shows as the frame sliding rather than as the object ghosting.\n"
    "    float3 trusted = (tune.x > 0.5) ? curr_tex.sample(s, uv).rgb : c1;\n"
    "    float err = length(c0 - c1);\n"
    "    float cut = smoothstep(tune.z, tune.w, err);\n"
    "    if (tune.x > 0.5) {\n"
    "        // Forward-backward consistency: uv1 holds the same content as uv, so the\n"
    "        // flow stored there must describe the same motion. Where it does not, uv1\n"
    "        // landed on a different surface (disocclusion), and mixing the two taps\n"
    "        // there is what smears a moving object onto the background behind it.\n"
    "        float q = 1.5 / max(float(flow_tex.get_width()), 1.0);\n"
    "        float2 mb = float2(flow_tex.sample(s, uv1).xy);\n"
    "        cut = max(cut, smoothstep(q, q * 3.0, length(mb - mv)));\n"
    "    }\n"
    "    float3 col = mix(0.5 * (c0 + c1), trusted, cut);\n"
    "    return float4(col, 1.0);\n"
    "}\n";

static id<MTLComputePipelineState> fg_luma_pipe;
static id<MTLComputePipelineState> fg_flow_pipe;
static id<MTLComputePipelineState> fg_smooth_pipe;
static id<MTLRenderPipelineState> fg_interp_pipe;
static id<MTLTexture> fg_hist[4];
static id<MTLTexture> fg_luma[4];
static id<MTLTexture> fg_flow_raw;
static id<MTLTexture> fg_flow_sm;
// One shared counter buffer per slot: [0] blocks measured, [1] blocks that could not be matched,
// [2] blocks whose best match sat on the edge of the search window. The flow kernel fills it and
// the completion handler reads it, so the buffer a frame writes is only read once its command
// buffer has finished, and the slot ring keeps a frame from writing another's.
#define FG_STATS_WORDS 4
static id<MTLBuffer> fg_stats[4];
static _Atomic int fg_repeat;      // the previous frame's verdict: present the real frame again
static id<MTLTexture> fg_ovl[4];
static u64 fg_w, fg_h, fg_fmt;
static u64 fg_ovl_w, fg_ovl_h, fg_ovl_fmt;
static u64 fg_seq;
static u64 fg_last_ns;
static double fg_ema_dt = 0.066;
// The adaptive gate is a latch, not a per-frame test. `fg_ema_dt` is a 0.8/0.2 EMA of the
// present interval, so at a native 26-27 FPS it walks across any single threshold on its
// own every few frames; generating on alternating frames shows up as 19 ms, 38 ms, 19 ms
// judder, which is the worst possible state to be in near 30 FPS. Latch on at 25 FPS
// (0.040 s) and off at 29.4 FPS (0.034 s) so the decision survives the EMA's own wobble.
#define FG_ON_DT 0.040
#define FG_OFF_DT 0.034
static int fg_generating;
// `tune` for fg_interp_fragment: {disocclusion mask on, unused, error cut low, error cut
// high}. The mask costs one extra flow tap and snaps an occluded pixel to the current
// frame instead of mixing two unrelated samples. It stays off unless
// MIX_METAL_FRAMEGEN_OCCL=1, because whether it is a net improvement in the picture is
// something a game run has to show, not something to enable on reasoning alone.
static float fg_tune[4] = { 0.0f, 0.0f, 0.22f, 0.55f };
static _Atomic u64 fg_gen = 0;
static dispatch_queue_t fg_pace_queue;
static id<MTLCommandQueue> fg_present_queue;

// Whole-frame confidence: can a frame be invented from this flow field at all? Both inputs are
// shares of the flow grid. A block that could not be matched (`sad_bad`) means the two frames
// disagree there; a block whose best match sat on the edge of the search window (`edge`) means
// the true motion is larger than the search can express, so its vector is arbitrary. Either one
// on its own is enough to stop inventing - the second is what a camera turn looks like, and a
// field of arbitrary-but-smooth vectors warps the whole picture into liquid instead of failing
// visibly, which is the melting this exists to prevent. A repeat is never worse than that.
#define FG_BAD_SHARE_PCT 35
#define FG_EDGE_SHARE_PCT 50
static int fg_frame_is_repeat(u64 sad_bad, u64 edge, u64 total)
{
    if (!total) return 1;                       // nothing measured: do not invent a frame
    if (sad_bad * 100 >= total * FG_BAD_SHARE_PCT) return 1;
    if (edge * 100 >= total * FG_EDGE_SHARE_PCT) return 1;
    return 0;
}

static int fg_init_pipelines(void)
{
    if (fg_interp_pipe) return 1;
    static int tried = 0;
    if (tried) return 0;
    tried = 1;
    NSError *e = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:FRAMEGEN_SOURCE options:nil error:&e];
    if (!lib) {
        fprintf(stderr, "mix_metal: framegen shader failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        return 0;
    }
    id<MTLFunction> f_luma = [lib newFunctionWithName:@"fg_luma_down"];
    id<MTLFunction> f_flow = [lib newFunctionWithName:@"fg_flow_est"];
    id<MTLFunction> f_sm = [lib newFunctionWithName:@"fg_flow_smooth"];
    id<MTLFunction> f_vs = [lib newFunctionWithName:@"fg_vertex"];
    id<MTLFunction> f_fs = [lib newFunctionWithName:@"fg_interp_fragment"];
    fg_luma_pipe = f_luma ? [device newComputePipelineStateWithFunction:f_luma error:&e] : nil;
    fg_flow_pipe = f_flow ? [device newComputePipelineStateWithFunction:f_flow error:&e] : nil;
    fg_smooth_pipe = f_sm ? [device newComputePipelineStateWithFunction:f_sm error:&e] : nil;
    if (f_vs && f_fs) {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = f_vs;
        d.fragmentFunction = f_fs;
        d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        fg_interp_pipe = [device newRenderPipelineStateWithDescriptor:d error:&e];
    }
    if (!fg_luma_pipe || !fg_flow_pipe || !fg_smooth_pipe || !fg_interp_pipe) {
        fprintf(stderr, "mix_metal: framegen pipeline build failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        fg_interp_pipe = nil;
        return 0;
    }
    const char *occl = getenv("MIX_METAL_FRAMEGEN_OCCL");
    fg_tune[0] = (occl && strcmp(occl, "1") == 0) ? 1.0f : 0.0f;
    fprintf(stderr, "mix_metal: MIX_METAL_FRAMEGEN=1 enabled (2x optical-flow interpolation + adaptive 30 FPS pacing, disocclusion mask %s)\n",
            fg_tune[0] > 0.5f ? "on" : "off");
    dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
    fg_pace_queue = dispatch_queue_create("mix.metal.framegen.pace", attr);
    fg_present_queue = [device newCommandQueue];
    return 1;
}

static int fg_ensure_textures(id<MTLTexture> src)
{
    u64 w = src.width, h = src.height, fmt = (u64)src.pixelFormat;
    if (!w || !h) return 0;
    if (fg_w == w && fg_h == h && fg_fmt == fmt && fg_hist[0] && fg_flow_sm) return 1;
    fg_w = w; fg_h = h; fg_fmt = fmt; fg_seq = 0;
    MTLTextureDescriptor *hd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)fmt width:w height:h mipmapped:NO];
    hd.storageMode = MTLStorageModePrivate;
    hd.usage = MTLTextureUsageShaderRead;
    u64 lw = (w + 3) / 4, lh = (h + 3) / 4;
    if (lw < 8) lw = 8;
    if (lh < 8) lh = 8;
    MTLTextureDescriptor *ld = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:lw height:lh mipmapped:NO];
    ld.storageMode = MTLStorageModePrivate;
    ld.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    u64 fw = (lw + 1) / 2, fh = (lh + 1) / 2;
    if (fw < 4) fw = 4;
    if (fh < 4) fh = 4;
    MTLTextureDescriptor *fd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:fw height:fh mipmapped:NO];
    fd.storageMode = MTLStorageModePrivate;
    fd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    for (int i = 0; i < 4; i++) {
        fg_hist[i] = [device newTextureWithDescriptor:hd];
        fg_luma[i] = [device newTextureWithDescriptor:ld];
    }
    fg_flow_raw = [device newTextureWithDescriptor:fd];
    fg_flow_sm = [device newTextureWithDescriptor:fd];
    for (int i = 0; i < 4; i++)
        fg_stats[i] = [device newBufferWithLength:FG_STATS_WORDS * sizeof(uint32_t)
                                         options:MTLResourceStorageModeShared];
    return fg_hist[0] && fg_hist[1] && fg_hist[2] && fg_hist[3] && fg_luma[0] && fg_flow_raw && fg_flow_sm;
}

static id<MTLTexture> fg_ensure_overlay(id<MTLTexture> ovl, int slot)
{
    if (!ovl) return nil;
    u64 w = ovl.width, h = ovl.height, fmt = (u64)ovl.pixelFormat;
    if (fg_ovl_w != w || fg_ovl_h != h || fg_ovl_fmt != fmt || !fg_ovl[0]) {
        fg_ovl_w = w; fg_ovl_h = h; fg_ovl_fmt = fmt;
        MTLTextureDescriptor *od = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)fmt width:w height:h mipmapped:NO];
        od.storageMode = MTLStorageModePrivate;
        od.usage = MTLTextureUsageShaderRead;
        for (int i = 0; i < 4; i++) fg_ovl[i] = [device newTextureWithDescriptor:od];
    }
    return fg_ovl[slot];
}
struct fps_hud_uniform {
    float rect[4];
    float inv_target[4];
    float fps_color[4];
    float fg_color[4];
    float vram_color[4];
    float err_color[4];
    uint32_t row_len[9];
    uint32_t meta[8]; // [0..1]=fps, [2..3]=fg, [4..5]=vram, [6..7]=err
    uint8_t chars[288]; // 9 rows x 32 chars
    uint8_t graph[48];  // 48 frame-time samples (0..255 -> 0..100ms)
    uint8_t _pad[12];
};
static NSString *const PRESENT_SOURCE = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct V { float4 position [[position]]; float2 uv; };\n"
    "vertex V present_vertex(uint id [[vertex_id]]) {\n"
    "    float2 uv = float2((id << 1) & 2, id & 2);\n"
    "    V v; v.position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); v.uv = uv; return v;\n"
    "}\n"
    "static inline uint2 present_texel(float2 uv, float2 cover, uint2 size) {\n"
    "    float2 cropped = uv * cover + 0.5 * (1.0 - cover);\n"
    "    return min(uint2(cropped * float2(size)), size - 1);\n"
    "}\n"
    "fragment float4 present_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]], constant float2 &cover [[buffer(0)]]) {\n"
    "    uint2 size = uint2(plane.get_width(), plane.get_height());\n"
    "    return float4(plane.read(present_texel(v.uv, cover, size)).rgb, 1);\n"
    "}\n"
    "fragment float4 overlay_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]], constant float2 &cover [[buffer(0)]]) {\n"
    "    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);\n"
    "    float2 cropped = v.uv * cover + 0.5 * (1.0 - cover);\n"
    "    return plane.sample(s, cropped);\n"
    "}\n"
    "struct FpsHud {\n"
    "    float4 rect;\n"
    "    float4 inv_target;\n"
    "    float4 fps_color;\n"
    "    float4 fg_color;\n"
    "    float4 vram_color;\n"
    "    float4 err_color;\n"
    "    uint row_len[9];\n"
    "    uint meta[8];\n"
    "    uchar chars[288];\n"
    "    uchar graph[48];\n"
    "    uchar _pad[12];\n"
    "};\n"
    "constant uchar kHudGlyphs[45][7] = {\n"
    "    {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},\n" // 0
    "    {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},\n" // 1
    "    {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F},\n" // 2
    "    {0x0E,0x11,0x01,0x06,0x01,0x11,0x0E},\n" // 3
    "    {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},\n" // 4
    "    {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},\n" // 5
    "    {0x0E,0x10,0x1E,0x11,0x11,0x11,0x0E},\n" // 6
    "    {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},\n" // 7
    "    {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},\n" // 8
    "    {0x0E,0x11,0x11,0x0F,0x01,0x01,0x0E},\n" // 9
    "    {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C},\n" // 10: .
    "    {0x00,0x00,0x00,0x00,0x00,0x00,0x00},\n" // 11: space
    "    {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11},\n" // 12: A
    "    {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E},\n" // 13: B
    "    {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E},\n" // 14: C
    "    {0x1E,0x11,0x11,0x11,0x11,0x11,0x1E},\n" // 15: D
    "    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F},\n" // 16: E
    "    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},\n" // 17: F
    "    {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F},\n" // 18: G
    "    {0x11,0x11,0x11,0x1F,0x11,0x11,0x11},\n" // 19: H
    "    {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E},\n" // 20: I
    "    {0x07,0x02,0x02,0x02,0x02,0x12,0x0C},\n" // 21: J
    "    {0x11,0x12,0x14,0x18,0x14,0x12,0x11},\n" // 22: K
    "    {0x10,0x10,0x10,0x10,0x10,0x10,0x1F},\n" // 23: L
    "    {0x11,0x1B,0x15,0x15,0x11,0x11,0x11},\n" // 24: M
    "    {0x11,0x19,0x15,0x13,0x11,0x11,0x11},\n" // 25: N
    "    {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E},\n" // 26: O
    "    {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},\n" // 27: P
    "    {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D},\n" // 28: Q
    "    {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},\n" // 29: R
    "    {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E},\n" // 30: S
    "    {0x1F,0x04,0x04,0x04,0x04,0x04,0x04},\n" // 31: T
    "    {0x11,0x11,0x11,0x11,0x11,0x11,0x0E},\n" // 32: U
    "    {0x11,0x11,0x11,0x11,0x11,0x0A,0x04},\n" // 33: V
    "    {0x11,0x11,0x11,0x15,0x15,0x1B,0x11},\n" // 34: W
    "    {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11},\n" // 35: X
    "    {0x11,0x11,0x0A,0x04,0x04,0x04,0x04},\n" // 36: Y
    "    {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F},\n" // 37: Z
    "    {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00},\n" // 38: :
    "    {0x01,0x02,0x02,0x04,0x08,0x08,0x10},\n" // 39: /
    "    {0x18,0x19,0x02,0x04,0x08,0x13,0x03},\n" // 40: %
    "    {0x00,0x00,0x00,0x1F,0x00,0x00,0x00},\n" // 41: -
    "    {0x00,0x00,0x1A,0x15,0x15,0x11,0x11},\n" // 42: m
    "    {0x00,0x00,0x0F,0x10,0x0E,0x01,0x1E},\n" // 43: s
    "    {0x00,0x00,0x11,0x0A,0x04,0x0A,0x11},\n" // 44: x
    "};\n"
    "static inline bool hud_hit(int2 gp, constant FpsHud &h, thread uint &row_out, thread uint &ci_out, thread uchar &g_out) {\n"
    "    if (gp.x < 0 || gp.y < 0) return false;\n"
    "    const int kRowY[9] = { 0, 10, 23, 33, 43, 53, 66, 76, 86 };\n"
    "    uint row = 99u, ry = 0u;\n"
    "    for (uint r = 0u; r < 9u; r++) {\n"
    "        if (gp.y >= kRowY[r] && gp.y < kRowY[r] + 7) { row = r; ry = uint(gp.y - kRowY[r]); break; }\n"
    "    }\n"
    "    if (row >= 9u) return false;\n"
    "    uint ci = uint(gp.x) / 6u;\n"
    "    uint gx = uint(gp.x) % 6u;\n"
    "    if (ci >= h.row_len[row] || gx >= 5u) return false;\n"
    "    uchar g = h.chars[row * 32u + ci];\n"
    "    if (g >= 45u) return false;\n"
    "    row_out = row; ci_out = ci; g_out = g;\n"
    "    return ((kHudGlyphs[g][ry] >> (4u - gx)) & 1u) != 0u;\n"
    "}\n"
    "vertex V fps_hud_vertex(uint id [[vertex_id]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    const float2 c[6] = { float2(0,0), float2(1,0), float2(0,1), float2(1,0), float2(1,1), float2(0,1) };\n"
    "    float2 k = c[id];\n"
    "    float2 px = h.rect.xy + k * h.rect.zw;\n"
    "    float2 ndc = float2(px.x * h.inv_target.x * 2.0 - 1.0, 1.0 - px.y * h.inv_target.y * 2.0);\n"
    "    V o; o.position = float4(ndc, 0.0, 1.0); o.uv = k * h.rect.zw; return o;\n"
    "}\n"
    "fragment float4 fps_hud_fragment(V v [[stage_in]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    float sc = h.inv_target.z;\n"
    "    float radius = 6.0 * sc;\n"
    "    float2 half_sz = h.rect.zw * 0.5;\n"
    "    float2 q = abs(v.uv - half_sz) - (half_sz - radius);\n"
    "    float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;\n"
    "    if (d > 0.5) discard_fragment();\n"
    "    float edge_a = clamp(0.5 - d, 0.0, 1.0);\n"
    "    float border = smoothstep(-1.4, -0.4, d);\n"
    "    float grad = clamp(v.uv.y / max(h.rect.w, 1.0), 0.0, 1.0);\n"
    "    float3 base_rgb = mix(float3(0.08, 0.09, 0.115), float3(0.04, 0.048, 0.065), grad);\n"
    "    float4 bg = mix(float4(base_rgb, 0.80), float4(1.0, 1.0, 1.0, 0.18), border);\n"
    "    float2 lp = (v.uv - float2(8.0 * sc, 6.0 * sc)) / sc;\n"
    "    float inner_w = 28.0 * 6.0;\n"
    "    // Subtle Apple Metal HUD hairline separators\n"
    "    if (lp.x >= 0.0 && lp.x <= inner_w && (abs(lp.y - 20.0) < 0.55 || abs(lp.y - 63.0) < 0.55)) {\n"
    "        bg = mix(bg, float4(1.0, 1.0, 1.0, 0.14), 0.75);\n"
    "    }\n"
    "    // Live status dot on Row 0 left\n"
    "    float dot_d = length(lp - float2(2.5, 3.5)) - 2.3;\n"
    "    if (dot_d < 0.5) {\n"
    "        float da = clamp(0.5 - dot_d, 0.0, 1.0);\n"
    "        bg = mix(bg, float4(h.fps_color.rgb, 0.98), da);\n"
    "    }\n"
    "    // Live 48-sample frame-time sparkline graph (y = 97..115)\n"
    "    if (lp.x >= 0.0 && lp.x < inner_w && lp.y >= 97.0 && lp.y <= 115.0) {\n"
    "        float gx = lp.x / inner_w;\n"
    "        float gy = (115.0 - lp.y) / 18.0; // 0 = bottom (0ms), 1 = top (100ms)\n"
    "        float4 gcol = float4(0.02, 0.025, 0.035, 0.65);\n"
    "        // 33.3ms (30 FPS) and 66.7ms (15 FPS) reference guide lines\n"
    "        if (abs(gy - 0.333) < 0.032) gcol = mix(gcol, float4(0.19, 0.82, 0.35, 0.40), 0.7);\n"
    "        if (abs(gy - 0.667) < 0.032) gcol = mix(gcol, float4(1.00, 0.84, 0.04, 0.32), 0.7);\n"
    "        uint bi = min(uint(gx * 48.0), 47u);\n"
    "        float val = float(h.graph[bi]) / 255.0;\n"
    "        float3 bar_rgb = (val <= 0.36) ? float3(0.19, 0.82, 0.35)\n"
    "                       : (val <= 0.56) ? float3(0.39, 0.82, 1.00)\n"
    "                       : (val <= 0.76) ? float3(1.00, 0.84, 0.04)\n"
    "                                       : float3(1.00, 0.27, 0.23);\n"
    "        if (gy <= val) {\n"
    "            float top_hi = smoothstep(val - 0.12, val, gy);\n"
    "            gcol = float4(mix(bar_rgb * 0.55, bar_rgb, top_hi), mix(0.60, 0.96, top_hi));\n"
    "        }\n"
    "        bg = mix(bg, gcol, gcol.a);\n"
    "    }\n"
    "    bg.a *= edge_a;\n"
    "    int2 gp = int2(floor(lp));\n"
    "    uint row = 0, ci = 0;\n"
    "    uchar g = 0;\n"
    "    if (hud_hit(gp, h, row, ci, g)) {\n"
    "        bool is_num = (g <= 10u || g == 39u || g == 40u || g == 41u || g == 42u || g == 43u);\n"
    "        float3 fg = is_num ? float3(0.95, 0.96, 0.98) : float3(0.58, 0.63, 0.70);\n"
    "        if (row == 0u) {\n"
    "            if (ci >= h.meta[0] && ci < h.meta[1]) fg = h.fps_color.rgb;\n"
    "        } else if (row == 1u) {\n"
    "            if (ci >= h.meta[2] && ci < h.meta[3]) fg = h.fg_color.rgb;\n"
    "        } else if (row == 6u) {\n"
    "            if (ci >= h.meta[4] && ci < h.meta[5]) fg = h.vram_color.rgb;\n"
    "        } else if (row == 8u) {\n"
    "            if (ci >= h.meta[6] && ci < h.meta[7]) fg = h.err_color.rgb;\n"
    "        }\n"
    "        return float4(fg, 0.98 * edge_a);\n"
    "    }\n"
    "    uint srow = 0, sci = 0;\n"
    "    uchar sg = 0;\n"
    "    if (hud_hit(gp - int2(1, 1), h, srow, sci, sg)) {\n"
    "        return float4(0.0, 0.0, 0.0, 0.72 * edge_a);\n"
    "    }\n"
    "    return bg;\n"
    "}\n";

// fps_overlay_enabled() defined above.

static uint8_t hud_char_code(char ch)
{
    if (ch >= '0' && ch <= '9') return (uint8_t)(ch - '0');
    if (ch >= 'A' && ch <= 'Z') return (uint8_t)(12 + (ch - 'A'));
    switch (ch) {
    case '.': return 10;
    case ' ': return 11;
    case ':': return 38;
    case '/': return 39;
    case '%': return 40;
    case '-': return 41;
    case 'm': return 42;
    case 's': return 43;
    case 'x': return 44;
    default:
        if (ch >= 'a' && ch <= 'z') return (uint8_t)(12 + (ch - 'a'));
        return 11;
    }
}

static os_unfair_lock hud_lock = OS_UNFAIR_LOCK_INIT;
static double hud_gpu_ms = 0.0, hud_enc_ms = 0.0, hud_sync_ms = 0.0;
static double hud_up_ms = 0.0, hud_pump_ms = 0.0, hud_reap_ms = 0.0, hud_pres_ms = 0.0;
static double hud_budget_gb = 0.0;
static double hud_live_disp_fps = -1.0, hud_live_real_fps = -1.0;
static int hud_live_fg = 0;

static void hud_update_timings(u64 gpu_us, u64 enc_us, u64 sync_us, u64 up_us, u64 pump_us, u64 reap_us, u64 pres_us, u64 budget_mb)
{
    os_unfair_lock_lock(&hud_lock);
    hud_gpu_ms    = (double)gpu_us  * 1e-3;
    hud_enc_ms    = (double)enc_us  * 1e-3;
    hud_sync_ms   = (double)sync_us * 1e-3;
    hud_up_ms     = (double)up_us   * 1e-3;
    hud_pump_ms   = (double)pump_us * 1e-3;
    hud_reap_ms   = (double)reap_us * 1e-3;
    hud_pres_ms   = (double)pres_us * 1e-3;
    hud_budget_gb = (double)budget_mb / 1024.0;
    os_unfair_lock_unlock(&hud_lock);
}

static void fill_fps_hud(struct fps_hud_uniform *hud, float target_w, float target_h, int is_fg_2nd, int did_fg)
{
    static u64 disp_ts[64], real_ts[64];
    static int d_head = 0, d_count = 0, r_head = 0, r_count = 0;
    static double disp_fps = -1.0, real_fps = -1.0, frame_ms = -1.0, disp_cb_pf = 0.0;
    static double disp_ram_gb = -1.0, disp_mtl_gb = -1.0, disp_mtl_max_gb = -1.0;
    static double disp_res_gb = 0.0, disp_buf_gb = 0.0;
    static u64 disp_res_allocs = 0, disp_evict_mb = 0, disp_gpu_errs = 0;
    static u64 last_update = 0, last_sys_update = 0, last_real_ns = 0;
    static u64 prev_serial = 0, real_since_cb = 0;
    static uint8_t graph_ring[48];
    static int graph_head = 0;

    os_unfair_lock_lock(&hud_lock);
    u64 now = now_ns();
    disp_ts[d_head] = now;
    d_head = (d_head + 1) & 63;
    if (d_count < 64) d_count++;

    if (!is_fg_2nd) {
        if (last_real_ns && now > last_real_ns) {
            double fms = (double)(now - last_real_ns) * 1e-6;
            if (fms > 0.5 && fms < 500.0) {
                int q = (int)(fms * 2.55); // 0..100ms -> 0..255
                if (q < 2) q = 2;
                if (q > 255) q = 255;
                graph_ring[graph_head] = (uint8_t)q;
                graph_head = (graph_head + 1) % 48;
            }
        }
        last_real_ns = now;
        real_ts[r_head] = now;
        r_head = (r_head + 1) & 63;
        if (r_count < 64) r_count++;
        real_since_cb++;
    }

    if (d_count >= 2 && (last_update == 0 || now - last_update >= 200000000ull)) {
        int dn = 1;
        u64 dold = now;
        for (int i = 1; i < d_count; i++) {
            u64 t = disp_ts[(d_head - 1 - i) & 63];
            if (now - t > 500000000ull && dn >= 2) break;
            dold = t;
            dn++;
        }
        if (dn >= 2 && now > dold) {
            disp_fps = (double)(dn - 1) / ((double)(now - dold) * 1e-9);
        }
        int rn = 1;
        u64 rold = now;
        for (int i = 1; i < r_count; i++) {
            u64 t = real_ts[(r_head - 1 - i) & 63];
            if (now - t > 500000000ull && rn >= 2) break;
            rold = t;
            rn++;
        }
        if (rn >= 2 && now > rold) {
            real_fps = (double)(rn - 1) / ((double)(now - rold) * 1e-9);
            frame_ms = (real_fps > 0.01) ? (1000.0 / real_fps) : 999.9;
        }
        hud_live_disp_fps = disp_fps;
        hud_live_real_fps = real_fps;
        hud_live_fg = (did_fg || is_fg_2nd) ? 1 : 0;
        u64 cur_ser = last_serial;
        if (real_since_cb > 0 && cur_ser >= prev_serial) {
            double cbf = (double)(cur_ser - prev_serial) / (double)real_since_cb;
            disp_cb_pf = (disp_cb_pf <= 0.01) ? cbf : (disp_cb_pf * 0.65 + cbf * 0.35);
        }
        prev_serial = cur_ser;
        real_since_cb = 0;
        last_update = now;
    }

    if (last_sys_update == 0 || now - last_sys_update >= 500000000ull) {
        last_sys_update = now;
        task_vm_info_data_t vm;
        mach_msg_type_number_t vcnt = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &vcnt) == KERN_SUCCESS) {
            u64 bytes = vm.phys_footprint ? (u64)vm.phys_footprint : (u64)vm.resident_size;
            disp_ram_gb = (double)bytes / 1073741824.0;
        }
        if (device) {
            disp_mtl_gb = (double)device.currentAllocatedSize / 1073741824.0;
            disp_mtl_max_gb = (double)device.recommendedMaxWorkingSetSize / 1073741824.0;
        }
        os_unfair_lock_lock(&residency_lock);
        u64 rb = 0, ra = 0;
        for (int s = 0; s < RES_SHARDS; s++) {
            if (res_shards[s]) {
                rb += res_shards[s].allocatedSize;
                ra += res_shards[s].allocationCount;
            }
        }
        disp_res_gb = (double)rb / 1073741824.0;
        disp_res_allocs = ra;
        disp_buf_gb = (double)residency_buf_bytes / 1073741824.0;
        disp_evict_mb = residency_evicted_bytes >> 20;
        os_unfair_lock_unlock(&residency_lock);
        disp_gpu_errs = error_word ? atomic_load(error_word) : 0;
    }

    double g_ms = hud_gpu_ms, e_ms = hud_enc_ms, s_ms = hud_sync_ms;
    double u_ms = hud_up_ms, pm_ms = hud_pump_ms, r_ms = hud_reap_ms, p_ms = hud_pres_ms;
    double b_gb = hud_budget_gb;
    double dfps = disp_fps, rfps = real_fps, fms = frame_ms, cb_pf = disp_cb_pf;
    double ram_g = disp_ram_gb, mtl_g = disp_mtl_gb, mtl_max = disp_mtl_max_gb;
    double res_g = disp_res_gb, buf_g = disp_buf_gb;
    u64 res_allocs = disp_res_allocs, evict_mb = disp_evict_mb, gpu_errs = disp_gpu_errs;
    uint8_t graph_snap[48];
    for (int i = 0; i < 48; i++) graph_snap[i] = graph_ring[(graph_head + i) % 48];
    os_unfair_lock_unlock(&hud_lock);

    int fg_on = framegen_enabled();
    const char *fg_label = !fg_on ? "OFF   " : ((did_fg || is_fg_2nd) ? "2x ON " : "BYPASS");
    double gap_ms = (fms > 0.0 && fms > g_ms) ? (fms - g_ms) : 0.0;
    int gpu_pct = (fms > 0.1) ? (int)(g_ms / fms * 100.0 + 0.5) : 0;
    if (gpu_pct < 0) gpu_pct = 0;
    if (gpu_pct > 100) gpu_pct = 100;
    double mtl_cap = (b_gb > 0.1) ? b_gb : mtl_max;

    char rows[9][33];
    if (dfps >= 0.0 && fg_on && (did_fg || is_fg_2nd) && rfps >= 0.0) {
        snprintf(rows[0], sizeof(rows[0]), "  %5.1f FPS %5.1f NAT %3d%%G", dfps > 999.9 ? 999.9 : dfps, rfps > 999.9 ? 999.9 : rfps, gpu_pct);
    } else if (dfps >= 0.0) {
        snprintf(rows[0], sizeof(rows[0]), "  %5.1f FPS       GPU %3d%%", dfps > 999.9 ? 999.9 : dfps, gpu_pct);
    } else {
        snprintf(rows[0], sizeof(rows[0]), "   --.- FPS       GPU  --%%");
    }

    if (fms >= 0.0) {
        snprintf(rows[1], sizeof(rows[1]), "FG:%s     FRAME %5.1fms", fg_label, fms > 999.9 ? 999.9 : fms);
    } else {
        snprintf(rows[1], sizeof(rows[1]), "FG:%s     FRAME  --.-ms", fg_label);
    }

    snprintf(rows[2], sizeof(rows[2]), "GPU  %5.1fms  GAP  %5.1fms", g_ms > 999.9 ? 999.9 : g_ms, gap_ms > 999.9 ? 999.9 : gap_ms);
    snprintf(rows[3], sizeof(rows[3]), "ENC  %5.1fms  SYNC %5.1fms", e_ms > 999.9 ? 999.9 : e_ms, s_ms > 999.9 ? 999.9 : s_ms);
    snprintf(rows[4], sizeof(rows[4]), "UP   %5.1fms  PUMP %5.1fms", u_ms > 999.9 ? 999.9 : u_ms, pm_ms > 999.9 ? 999.9 : pm_ms);
    snprintf(rows[5], sizeof(rows[5]), "REAP %5.1fms  PRES %5.1fms", r_ms > 999.9 ? 999.9 : r_ms, p_ms > 999.9 ? 999.9 : p_ms);

    if (ram_g >= 0.0 && mtl_g >= 0.0 && mtl_cap > 0.1) {
        snprintf(rows[6], sizeof(rows[6]), "RAM %4.1fG  MTL %4.1f/%4.1fG", ram_g > 99.9 ? 99.9 : ram_g, mtl_g > 99.9 ? 99.9 : mtl_g, mtl_cap > 99.9 ? 99.9 : mtl_cap);
    } else if (ram_g >= 0.0) {
        snprintf(rows[6], sizeof(rows[6]), "RAM %4.1fG  MTL --.-/--.-G", ram_g > 99.9 ? 99.9 : ram_g);
    } else {
        snprintf(rows[6], sizeof(rows[6]), "RAM --.-G  MTL --.-/--.-G");
    }

    snprintf(rows[7], sizeof(rows[7]), "RES %4.1fG  BUF %4.1fG %4llu",
             res_g > 99.9 ? 99.9 : res_g, buf_g > 99.9 ? 99.9 : buf_g,
             res_allocs > 9999 ? 9999ull : res_allocs);
    snprintf(rows[8], sizeof(rows[8]), "CB %4.1f/F  EV %4lluM ERR %2llu",
             cb_pf > 99.9 ? 99.9 : cb_pf,
             evict_mb > 9999 ? 9999ull : evict_mb,
             gpu_errs > 99 ? 99ull : gpu_errs);

    memset(hud, 0, sizeof(*hud));
    for (int r = 0; r < 9; r++) {
        uint32_t len = (uint32_t)strlen(rows[r]);
        if (len > 32) len = 32;
        hud->row_len[r] = len;
        for (uint32_t i = 0; i < len; i++) hud->chars[r * 32u + i] = hud_char_code(rows[r][i]);
    }
    memcpy(hud->graph, graph_snap, 48);

    // Highlight spans: FPS value on row 0, FG state on row 1, MTL memory on row 6, ERR on row 8
    hud->meta[0] = 2;  hud->meta[1] = 11; // " 25.2 FPS"
    hud->meta[2] = 3;  hud->meta[3] = 9;  // "2x ON " / "BYPASS" / "OFF   "
    hud->meta[4] = 15; hud->meta[5] = 26; // " 9.5/ 9.5G"
    hud->meta[6] = 20; hud->meta[7] = 28; // "ERR  0"

    float sc = (target_h >= 1400.0f) ? 2.5f : ((target_h >= 900.0f) ? 2.0f : 1.5f);
    float inner_w = 28.0f * 6.0f;
    float box_w = (inner_w + 16.0f) * sc;
    float box_h = (115.0f + 12.0f) * sc;
    float margin = 10.0f * sc;
    // Top-right corner (classic Apple Metal Performance HUD placement)
    hud->rect[0] = (target_w > box_w + margin * 2.0f) ? (target_w - box_w - margin) : margin;
    hud->rect[1] = margin;
    hud->rect[2] = box_w;
    hud->rect[3] = box_h;
    hud->inv_target[0] = target_w > 0.0f ? (1.0f / target_w) : 0.0f;
    hud->inv_target[1] = target_h > 0.0f ? (1.0f / target_h) : 0.0f;
    hud->inv_target[2] = sc;
    hud->inv_target[3] = 0.0f;

    // Apple system status colors
    if (dfps < 0.0 || dfps >= 28.0) {
        hud->fps_color[0] = 0.19f; hud->fps_color[1] = 0.82f; hud->fps_color[2] = 0.35f; hud->fps_color[3] = 1.0f; // Apple Green
    } else if (dfps >= 18.0) {
        hud->fps_color[0] = 1.00f; hud->fps_color[1] = 0.84f; hud->fps_color[2] = 0.04f; hud->fps_color[3] = 1.0f; // Apple Yellow
    } else {
        hud->fps_color[0] = 1.00f; hud->fps_color[1] = 0.27f; hud->fps_color[2] = 0.23f; hud->fps_color[3] = 1.0f; // Apple Red
    }

    if (!fg_on) {
        hud->fg_color[0] = 0.56f; hud->fg_color[1] = 0.60f; hud->fg_color[2] = 0.66f; hud->fg_color[3] = 1.0f;
    } else if (did_fg || is_fg_2nd) {
        hud->fg_color[0] = 0.20f; hud->fg_color[1] = 0.84f; hud->fg_color[2] = 1.00f; hud->fg_color[3] = 1.0f; // Apple Cyan
    } else {
        hud->fg_color[0] = 1.00f; hud->fg_color[1] = 0.84f; hud->fg_color[2] = 0.04f; hud->fg_color[3] = 1.0f; // Apple Amber
    }

    double vram_ratio = (mtl_cap > 0.1 && mtl_g >= 0.0) ? (mtl_g / mtl_cap) : 0.0;
    if (vram_ratio >= 0.96) {
        hud->vram_color[0] = 1.00f; hud->vram_color[1] = 0.27f; hud->vram_color[2] = 0.23f; hud->vram_color[3] = 1.0f;
    } else if (vram_ratio >= 0.88) {
        hud->vram_color[0] = 1.00f; hud->vram_color[1] = 0.84f; hud->vram_color[2] = 0.04f; hud->vram_color[3] = 1.0f;
    } else {
        hud->vram_color[0] = 0.39f; hud->vram_color[1] = 0.82f; hud->vram_color[2] = 1.00f; hud->vram_color[3] = 1.0f; // Apple Blue/Teal
    }

    if (gpu_errs > 0) {
        hud->err_color[0] = 1.00f; hud->err_color[1] = 0.27f; hud->err_color[2] = 0.23f; hud->err_color[3] = 1.0f; // Apple Red
    } else {
        hud->err_color[0] = 0.19f; hud->err_color[1] = 0.82f; hud->err_color[2] = 0.35f; hud->err_color[3] = 1.0f; // Apple Green
    }
}

// Discord Rich Presence over Discord's local IPC Unix socket (ported from BareMetalVI).
// Enabled by default; set MIX_DISCORD_RPC=0 to disable.
// Override application ID with MIX_DISCORD_CLIENT_ID if desired.
static const char *DISCORD_DEFAULT_CLIENT_ID = "1445160676522856458";
static _Atomic int discord_rpc_running = 0;
static _Atomic int discord_rpc_stop_flag = 0;
static pthread_t discord_rpc_tid;

static int discord_write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = send(fd, p, len, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static int discord_read_exact(int fd, void *buf, size_t len)
{
    uint8_t *p = (uint8_t *)buf;
    while (len > 0) {
        ssize_t n = recv(fd, p, len, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static int discord_write_frame(int fd, uint32_t opcode, const char *payload, size_t len)
{
    uint8_t hdr[8];
    hdr[0] = (uint8_t)(opcode & 0xffu);
    hdr[1] = (uint8_t)((opcode >> 8) & 0xffu);
    hdr[2] = (uint8_t)((opcode >> 16) & 0xffu);
    hdr[3] = (uint8_t)((opcode >> 24) & 0xffu);
    uint32_t l32 = (uint32_t)len;
    hdr[4] = (uint8_t)(l32 & 0xffu);
    hdr[5] = (uint8_t)((l32 >> 8) & 0xffu);
    hdr[6] = (uint8_t)((l32 >> 16) & 0xffu);
    hdr[7] = (uint8_t)((l32 >> 24) & 0xffu);
    if (discord_write_all(fd, hdr, sizeof(hdr)) < 0) return -1;
    if (len > 0 && discord_write_all(fd, payload, len) < 0) return -1;
    return 0;
}

static int discord_read_frame(int fd, uint32_t *op_out, char *buf, size_t cap, size_t *len_out)
{
    uint8_t hdr[8];
    if (discord_read_exact(fd, hdr, sizeof(hdr)) < 0) return -1;
    uint32_t op = (uint32_t)hdr[0] | ((uint32_t)hdr[1] << 8) | ((uint32_t)hdr[2] << 16) | ((uint32_t)hdr[3] << 24);
    uint32_t len = (uint32_t)hdr[4] | ((uint32_t)hdr[5] << 8) | ((uint32_t)hdr[6] << 16) | ((uint32_t)hdr[7] << 24);
    if (len > 1024u * 1024u) return -1;
    size_t keep = len < cap ? len : cap;
    if (keep > 0 && discord_read_exact(fd, buf, keep) < 0) return -1;
    size_t rem = len - keep;
    uint8_t drain[256];
    while (rem > 0) {
        size_t chunk = rem < sizeof(drain) ? rem : sizeof(drain);
        if (discord_read_exact(fd, drain, chunk) < 0) return -1;
        rem -= chunk;
    }
    if (op_out) *op_out = op;
    if (len_out) *len_out = keep;
    return 0;
}

static void discord_escape_json(const char *src, char *dst, size_t cap)
{
    size_t o = 0;
    for (const char *p = src; p && *p && o + 2 < cap; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '"' || c == '\\') { dst[o++] = '\\'; dst[o++] = (char)c; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c < 0x20) { dst[o++] = ' '; }
        else { dst[o++] = (char)c; }
    }
    if (cap > 0) dst[o] = '\0';
}

static int discord_connect_socket(const char *path)
{
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct timeval tv;
    tv.tv_sec = 2;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int nosig = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof(addr.sun_path)) { close(fd); return -1; }
    strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int discord_connect_and_handshake(const char *client_id)
{
    char darwin_tmp[PATH_MAX] = {0};
    confstr(_CS_DARWIN_USER_TEMP_DIR, darwin_tmp, sizeof(darwin_tmp));
    const char *dirs[5] = {
        getenv("XDG_RUNTIME_DIR"),
        getenv("TMPDIR"),
        darwin_tmp[0] ? darwin_tmp : NULL,
        "/tmp",
        NULL
    };
    char cid_esc[128], hello[256], resp[1024];
    discord_escape_json(client_id, cid_esc, sizeof(cid_esc));
    int hlen = snprintf(hello, sizeof(hello), "{\"v\":1,\"client_id\":\"%s\"}", cid_esc);
    if (hlen <= 0) return -1;

    for (int d = 0; d < 4; d++) {
        if (!dirs[d] || !dirs[d][0]) continue;
        size_t dlen = strlen(dirs[d]);
        const char *sep = (dlen > 0 && dirs[d][dlen - 1] == '/') ? "" : "/";
        for (int i = 0; i < 10; i++) {
            char path[PATH_MAX];
            snprintf(path, sizeof(path), "%s%sdiscord-ipc-%d", dirs[d], sep, i);
            int fd = discord_connect_socket(path);
            if (fd < 0) continue;
            uint32_t op = 0;
            size_t rlen = 0;
            if (discord_write_frame(fd, 0, hello, (size_t)hlen) == 0 &&
                discord_read_frame(fd, &op, resp, sizeof(resp), &rlen) == 0) {
                return fd;
            }
            close(fd);
        }
    }
    return -1;
}

static void *discord_rpc_loop(void *arg)
{
    (void)arg;
    const char *env_cid = getenv("MIX_DISCORD_CLIENT_ID");
    const char *client_id = (env_cid && env_cid[0]) ? env_cid : DISCORD_DEFAULT_CLIENT_ID;
    const char *env_con = getenv("MIX_CONSOLE");
    const char *console_name = "Xbox Series S";
    if (env_con && strcasecmp(env_con, "series-x") == 0) console_name = "Xbox Series X";
    else if (env_con && strcasecmp(env_con, "series-s") == 0) console_name = "Xbox Series S";
    else if (env_con && env_con[0]) console_name = env_con;

    long long start_epoch = (long long)time(NULL);
    unsigned int pid = (unsigned int)getpid();
    uint64_t nonce = 1;
    int fd = -1;

    while (!atomic_load(&discord_rpc_stop_flag)) {
        if (fd < 0) {
            fd = discord_connect_and_handshake(client_id);
            if (fd >= 0) {
                fprintf(stderr, "mix_metal: Discord RPC connected (client_id=%s)\n", client_id);
            }
        }
        if (fd >= 0) {
            char det_esc[128], st_esc[256], payload[768], resp[1024];
            discord_escape_json("mixVI", det_esc, sizeof(det_esc));
            discord_escape_json(console_name, st_esc, sizeof(st_esc));
            int plen = snprintf(payload, sizeof(payload),
                "{\"cmd\":\"SET_ACTIVITY\",\"args\":{\"pid\":%u,\"activity\":{\"details\":\"%s\",\"state\":\"%s\",\"timestamps\":{\"start\":%lld}}},\"nonce\":\"%llu\"}",
                pid, det_esc, st_esc, start_epoch, (unsigned long long)nonce++);
            uint32_t op = 0;
            size_t rlen = 0;
            int ok = (plen > 0 && discord_write_frame(fd, 1, payload, (size_t)plen) == 0 &&
                      discord_read_frame(fd, &op, resp, sizeof(resp), &rlen) == 0);
            if (ok && op == 3) {
                ok = (discord_write_frame(fd, 4, resp, rlen) == 0);
            } else if (ok && op == 2) {
                ok = 0;
            }
            if (!ok) {
                close(fd);
                fd = -1;
            }
        }
        for (int i = 0; i < 60 && !atomic_load(&discord_rpc_stop_flag); i++) {
            usleep(250000);
        }
    }

    if (fd >= 0) {
        char clear[256];
        int clen = snprintf(clear, sizeof(clear),
            "{\"cmd\":\"SET_ACTIVITY\",\"args\":{\"pid\":%u,\"activity\":null},\"nonce\":\"%llu\"}",
            pid, (unsigned long long)nonce++);
        if (clen > 0) discord_write_frame(fd, 1, clear, (size_t)clen);
        discord_write_frame(fd, 2, "{}", 2);
        close(fd);
    }
    return NULL;
}

static void discord_rpc_stop(void)
{
    if (!atomic_exchange(&discord_rpc_running, 0)) return;
    atomic_store(&discord_rpc_stop_flag, 1);
    pthread_join(discord_rpc_tid, NULL);
}

static void discord_rpc_start(void)
{
    const char *v = getenv("MIX_DISCORD_RPC");
    if (v && strcmp(v, "0") == 0) return;
    if (atomic_exchange(&discord_rpc_running, 1)) return;
    atomic_store(&discord_rpc_stop_flag, 0);
    if (pthread_create(&discord_rpc_tid, NULL, discord_rpc_loop, NULL) != 0) {
        atomic_store(&discord_rpc_running, 0);
        return;
    }
    atexit(discord_rpc_stop);
}

static id<MTLRenderPipelineState> make_present_pipeline(void)
{
    if (present_pipeline) return present_pipeline;
    NSError *e = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:PRESENT_SOURCE options:nil error:&e];
    if (!library) {
        fprintf(stderr, "mix_metal: present shader failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"present_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"present_fragment"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    present_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // The overlay plane over it: lerp by the overlay's alpha (composite.rs).
    d.fragmentFunction = [library newFunctionWithName:@"overlay_fragment"];
    d.colorAttachments[0].blendingEnabled = YES;
    d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
    d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    overlay_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // Live FPS HUD overlay (drawn on top of game & UI overlay).
    d.vertexFunction = [library newFunctionWithName:@"fps_hud_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"fps_hud_fragment"];
    fps_hud_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    return present_pipeline;
}

// 3: presents frame `frame`: texture `texture` scaled to the drawable, or a
// clear to a colour that moves with the frame number when it is 0. The
// present is committed behind everything submitted before it. `cpu_ns` is
// the time in this call, `waited_ns` the part of it spent waiting for a
// drawable. Every `refit` frames the drawable size follows the window.
// Headless (`MIX_HEADLESS=1`) draws into a texture of the layer's size
// instead of a drawable: nothing on the screen, and no display to wait for.
struct present_args {
    u64 frame, refit, texture, overlay, ok, width, height, cpu_ns, waited_ns;
    u64 hud_gpu_us, hud_enc_us, hud_sync_us, hud_up_us, hud_pump_us, hud_reap_us, hud_pres_us, hud_budget_mb;
};
static NTSTATUS present(void *p)
{
    static _Thread_local int present_qos_set = 0;
    if (!present_qos_set) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        present_qos_set = 1;
    }
    struct present_args *a = p;
    hud_update_timings(a->hud_gpu_us, a->hud_enc_us, a->hud_sync_us, a->hud_up_us, a->hud_pump_us, a->hud_reap_us, a->hud_pres_us, a->hud_budget_mb);
    @autoreleasepool {
        if (!layer) return 0;
        u64 start = now_ns();
        if (a->refit) fit_layer();
        u64 asked = now_ns();
        id<CAMetalDrawable> drawable = nil;
        id<MTLTexture> target = nil;
        if (headless()) {
            target = offscreen(headless_size);
            a->waited_ns = 0;
        } else {
            drawable = [layer nextDrawable];
            a->waited_ns = now_ns() - asked;
            if (drawable) target = drawable.texture;
        }
        if (!target) {
            a->cpu_ns = now_ns() - start;
            return 0;
        }
        // The shot clock starts at the first frame that will be presented,
        // windowed or headless.
        if (!first_present_ns) first_present_ns = now_ns();
        // A layer holds three drawables and blocks on the fourth: headless
        // holds three command buffers the same way, so the title is paced by
        // the GPU as before and by nothing else.
        if (headless()) {
            if (!in_flight) in_flight = dispatch_semaphore_create(IN_FLIGHT);
            dispatch_semaphore_wait(in_flight, DISPATCH_TIME_FOREVER);
        }
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderPipelineState> pipeline = a->texture ? make_present_pipeline() : nil;
        if (!pipeline && fps_overlay_enabled()) make_present_pipeline();
        if (pipeline) {
            pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        } else {
            double f = (double)(a->frame % 240) / 240.0;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0.1 + 0.5 * f, 0.25, 0.6 - 0.5 * f, 1.0);
        }
        // Encoded and committed under the submit lock: Metal orders a fence's
        // waits and updates as they are encoded, so a command buffer must
        // be committed in the order its fence waits were encoded, or one
        // waits for an update committed after it and the queue stalls.
        pthread_mutex_lock(&submit_lock);
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        // No command buffer means no completion handler: give the permit back.
        if (!commands && headless()) dispatch_semaphore_signal(in_flight);
        u64 pserial = 0;
        if (commands) {
            [commands enqueue];
            pserial = ++last_serial;
            if (pserial > 1) [commands encodeWaitForEvent:chain_event value:pserial - 1];
        }
        if (labels_enabled()) commands.label = @"present";
        id<MTLTexture> present_src = a->texture ? OBJ(a->texture) : nil;
        // The title's own upscale is the call we serve on this route, so the
        // plane it hands over is never filled: the picture is the temporal
        // scaler's own output, and the spatial pass below does not run over it.
        int did_temporal = 0;
        if ((mfx_temporal_enabled || mfx_helper_enabled) && pipeline && commands) {
            did_temporal = mfx_temporal_frame(&commands, &present_src, target, a->frame);
        }
        if (!did_temporal && mfx_spatial_enabled && pipeline && present_src &&
            target.width >= present_src.width && target.height >= present_src.height &&
            (target.width != present_src.width || target.height != present_src.height)) {
            NSUInteger iw = present_src.width, ih = present_src.height;
            id<MTLFXSpatialScaler> scaler = mfx_get_spatial_scaler(
                present_src.pixelFormat, MTLPixelFormatBGRA8Unorm,
                iw, ih, target.width, target.height);
            if (scaler) {
                MTLTextureUsage out_usage = MTLTextureUsageShaderRead |
                    MTLTextureUsageRenderTarget | scaler.outputTextureUsage;
                id<MTLTexture> out = mfx_private_texture(
                    &mfx_output, &mfx_output_w, &mfx_output_h,
                    &mfx_output_fmt, &mfx_output_usage,
                    target.width, target.height, MTLPixelFormatBGRA8Unorm, out_usage);
                id<MTLTexture> input = present_src;
                MTLTextureUsage in_usage = MTLTextureUsageShaderRead | scaler.colorTextureUsage;
                if (out && (input.usage & scaler.colorTextureUsage) != scaler.colorTextureUsage) {
                    input = mfx_private_texture(&mfx_input, &mfx_input_w, &mfx_input_h,
                        &mfx_input_fmt, &mfx_input_usage,
                        iw, ih, present_src.pixelFormat, in_usage);
                    if (input) {
                        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
                        [blit waitForFence:fence];
                        [blit copyFromTexture:present_src sourceSlice:0 sourceLevel:0
                                sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(iw, ih, 1)
                                   toTexture:input destinationSlice:0 destinationLevel:0
                           destinationOrigin:MTLOriginMake(0, 0, 0)];
                        [blit updateFence:fence];
                        [blit endEncoding];
                    }
                }
                if (out && input) {
                    os_unfair_lock_lock(&residency_lock);
                    if (residency_added) residency_commit_locked();
                    os_unfair_lock_unlock(&residency_lock);
                    scaler.colorTexture = input;
                    scaler.outputTexture = out;
                    scaler.inputContentWidth = iw;
                    scaler.inputContentHeight = ih;
                    scaler.fence = fence;
                    // Keep MetalFX on its own retained command buffer. D3DMetal
                    // submits the title through the same queue; separating the
                    // scaler from our multi-pass present buffer avoids mixing
                    // MetalFX's internal work with unretained title resources.
                    if (commands) {
                        [commands commit];
                    }
                    id<MTLCommandBuffer> mfx_commands = [queue commandBuffer];
                    if (labels_enabled()) mfx_commands.label = @"metalfx";
                    [scaler encodeToCommandBuffer:mfx_commands];
                    scaler.colorTexture = nil;
                    scaler.outputTexture = nil;
                    NSUInteger mfx_frame = a->frame;
                    NSUInteger mfx_out_w = target.width, mfx_out_h = target.height;
                    [mfx_commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
                        if (done.status == MTLCommandBufferStatusCompleted && mfx_trace &&
                            !atomic_exchange(&mfx_traced_success, 1)) {
                            fprintf(stderr, "mix_metal: MetalFX spatial completed frame %llu (%lux%lu -> %lux%lu)\n",
                                    (unsigned long long)mfx_frame, (unsigned long)iw,
                                    (unsigned long)ih, (unsigned long)mfx_out_w,
                                    (unsigned long)mfx_out_h);
                        } else if (done.status == MTLCommandBufferStatusError) {
                            static _Atomic u64 mfx_errors_said;
                            if (atomic_fetch_add(&mfx_errors_said, 1) < 4)
                                fprintf(stderr, "mix_metal: MetalFX spatial command buffer failed: code %ld, %s\n",
                                        (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                        }
                    }];
                    [mfx_commands commit];
                    commands = [queue commandBuffer];
                    present_src = out;
                    if (mfx_sharpen_strength > 0.0f && commands) {
                        id<MTLComputePipelineState> sharp_pso = mfx_init_sharpen_pipeline();
                        if (sharp_pso) {
                            id<MTLTexture> sharp = mfx_private_texture(
                                &mfx_sharp, &mfx_sharp_w, &mfx_sharp_h,
                                &mfx_sharp_fmt, &mfx_sharp_usage,
                                target.width, target.height, MTLPixelFormatBGRA8Unorm,
                                MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
                            if (sharp) {
                                os_unfair_lock_lock(&residency_lock);
                                if (residency_added) residency_commit_locked();
                                os_unfair_lock_unlock(&residency_lock);
                                id<MTLComputeCommandEncoder> enc = [commands computeCommandEncoder];
                                if (labels_enabled()) enc.label = @"metalfx_sharpen";
                                [enc waitForFence:fence];
                                [enc setComputePipelineState:sharp_pso];
                                [enc setTexture:out atIndex:0];
                                [enc setTexture:sharp atIndex:1];
                                [enc setBytes:&mfx_sharpen_strength
                                       length:sizeof(mfx_sharpen_strength)
                                      atIndex:0];
                                [enc dispatchThreadgroups:MTLSizeMake(
                                    (target.width + 15) / 16, (target.height + 15) / 16, 1)
                                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                                [enc updateFence:fence];
                                [enc endEncoding];
                                present_src = sharp;
                            }
                        }
                    }
                }
            }
        }
        float cover[2] = { 1.0f, 1.0f };
        if (pipeline && present_src) {
            float view_aspect = atomic_load(&fullscreen_aspect);
            if (view_aspect > 0.0f) {
                float source_aspect = (float)present_src.width / (float)present_src.height;
                cover[0] = fminf(1.0f, view_aspect / source_aspect);
                cover[1] = fminf(1.0f, source_aspect / view_aspect);
            }
        }
        int want_fg = 0;
        if (!headless() && drawable && pipeline && present_src && framegen_enabled() && fg_init_pipelines()) {
            u64 now = now_ns();
            if (fg_last_ns) {
                double dt = (double)(now - fg_last_ns) * 1e-9;
                if (dt > 0.005 && dt < 0.25) {
                    fg_ema_dt = fg_ema_dt * 0.8 + dt * 0.2;
                }
            }
            fg_last_ns = now;
            if (!fg_generating && fg_ema_dt >= FG_ON_DT) {
                fg_generating = 1;
                // Every slot's history predates the bypass, so the first generated frame
                // must only prime it: `fg_seq == 0` skips the flow estimate, which would
                // otherwise interpolate against a frame from before the gap.
                fg_seq = 0;
                fprintf(stderr, "mix_metal: framegen latch on (ema %.1f ms)\n", fg_ema_dt * 1e3);
            } else if (fg_generating && fg_ema_dt <= FG_OFF_DT) {
                fg_generating = 0;
                fprintf(stderr, "mix_metal: framegen latch off (ema %.1f ms)\n", fg_ema_dt * 1e3);
            }
            want_fg = fg_generating;
            // Whether the title presents its UI as a separate plane decides whether the UI
            // is composited crisply onto both generated frames or interpolated along with
            // the world, which is the difference between a crisp crosshair and a ghosted
            // one. Nothing can be decided about UI smearing without knowing which case a
            // run is in, so say it once each time it changes -- at the decision, not at the
            // generated frame, because a run that is bypassing is a case worth knowing too.
            static int fg_said_overlay = -1;
            int has_ovl = a->overlay != 0;
            if (fg_said_overlay != has_ovl) {
                fg_said_overlay = has_ovl;
                fprintf(stderr, "mix_metal: framegen overlay plane %s\n", has_ovl
                        ? "present (UI composited crisply onto both frames)"
                        : "absent (UI is part of the world plane and is interpolated)");
            }
        }
        int did_fg = 0;
        int did_flow = 0;
        id<MTLBuffer> flow_stats = nil;
        id<MTLTexture> fg_sched_hist = nil;
        id<MTLTexture> fg_sched_ovl = nil;
        if (want_fg && fg_ensure_textures(present_src)) {
            int cur_slot = (int)(fg_seq % 4);
            int prev_slot = (int)((fg_seq + 3) % 4);
            id<MTLTexture> cur_hist = fg_hist[cur_slot];
            id<MTLTexture> prev_hist = fg_hist[prev_slot];
            id<MTLTexture> cur_luma = fg_luma[cur_slot];
            id<MTLTexture> prev_luma = fg_luma[prev_slot];
            id<MTLTexture> src_ovl = a->overlay ? OBJ(a->overlay) : nil;
            id<MTLTexture> cur_ovl = fg_ensure_overlay(src_ovl, cur_slot);
            id<MTLBlitCommandEncoder> fg_blit = [commands blitCommandEncoder];
            [fg_blit waitForFence:fence];
            [fg_blit copyFromTexture:present_src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(present_src.width, present_src.height, 1)
                           toTexture:cur_hist destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
            if (src_ovl && cur_ovl) {
                [fg_blit copyFromTexture:src_ovl sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(src_ovl.width, src_ovl.height, 1)
                               toTexture:cur_ovl destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
            }
            [fg_blit updateFence:fence];
            [fg_blit endEncoding];
            id<MTLComputeCommandEncoder> cenc = [commands computeCommandEncoder];
            [cenc waitForFence:fence];
            [cenc setComputePipelineState:fg_luma_pipe];
            [cenc setTexture:cur_hist atIndex:0];
            [cenc setTexture:cur_luma atIndex:1];
            [cenc dispatchThreadgroups:MTLSizeMake((cur_luma.width + 7) / 8, (cur_luma.height + 7) / 8, 1)
                 threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            if (fg_seq > 0 && fg_pace_queue && fg_present_queue) {
                // The counters are cleared here and read by the completion handler; the slot is
                // reused four frames later, by which time this frame's command buffer is long
                // done, the same lease the history ring above relies on.
                id<MTLBuffer> stats = fg_stats[cur_slot];
                if (stats) {
                    memset(stats.contents, 0, FG_STATS_WORDS * sizeof(uint32_t));
                    [cenc setBuffer:stats offset:0 atIndex:0];
                    did_flow = 1;
                    flow_stats = stats;
                }
                [cenc setComputePipelineState:fg_flow_pipe];
                [cenc setTexture:prev_luma atIndex:0];
                [cenc setTexture:cur_luma atIndex:1];
                [cenc setTexture:fg_flow_raw atIndex:2];
                [cenc dispatchThreadgroups:MTLSizeMake((fg_flow_raw.width + 7) / 8, (fg_flow_raw.height + 7) / 8, 1)
                     threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [cenc setComputePipelineState:fg_smooth_pipe];
                [cenc setTexture:fg_flow_raw atIndex:0];
                [cenc setTexture:fg_flow_sm atIndex:1];
                [cenc dispatchThreadgroups:MTLSizeMake((fg_flow_sm.width + 7) / 8, (fg_flow_sm.height + 7) / 8, 1)
                     threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [cenc updateFence:fence];
                [cenc endEncoding];
                // `fg_repeat` is the verdict on the previous frame's flow field. When it says the
                // field cannot be trusted, this frame presents the real one again instead of
                // inventing one from it: no interp render, no second present, `did_fg` stays 0
                // and the plain present below draws the frame as it is.
                // `fg_repeat` is the verdict on the previous frame's flow field. When it says
                // the field cannot be trusted, this frame presents the real one again instead of
                // inventing one from it: no interp render, no second present. `did_fg` stays 0
                // and the plain present below draws the frame exactly as it is.
                if (!atomic_load(&fg_repeat)) {
                    id<MTLRenderCommandEncoder> enc1 = [commands renderCommandEncoderWithDescriptor:pass];
                    if (labels_enabled()) enc1.label = @"present_fg";
                    [enc1 waitForFence:fence beforeStages:MTLRenderStageFragment];
                    [enc1 setRenderPipelineState:fg_interp_pipe];
                    [enc1 setFragmentTexture:prev_hist atIndex:0];
                    [enc1 setFragmentTexture:cur_hist atIndex:1];
                    [enc1 setFragmentTexture:fg_flow_sm atIndex:2];
                    [enc1 setFragmentBytes:cover length:sizeof(cover) atIndex:0];
                    [enc1 setFragmentBytes:fg_tune length:sizeof(fg_tune) atIndex:1];
                    [enc1 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    if (cur_ovl && overlay_pipeline) {
                        [enc1 setRenderPipelineState:overlay_pipeline];
                        [enc1 setFragmentTexture:cur_ovl atIndex:0];
                        [enc1 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    }
                    if (fps_overlay_enabled() && fps_hud_pipeline) {
                        struct fps_hud_uniform hud;
                        fill_fps_hud(&hud, (float)target.width, (float)target.height, 0, 1);
                        [enc1 setRenderPipelineState:fps_hud_pipeline];
                        [enc1 setVertexBytes:&hud length:sizeof(hud) atIndex:0];
                        [enc1 setFragmentBytes:&hud length:sizeof(hud) atIndex:0];
                        [enc1 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                    }
                    [enc1 updateFence:fence afterStages:MTLRenderStageFragment];
                    [enc1 endEncoding];
                    fg_sched_hist = cur_hist;
                    fg_sched_ovl = cur_ovl;
                    did_fg = 1;
                }
            } else {
                [cenc updateFence:fence];
                [cenc endEncoding];
            }
            fg_seq++;
        }
        if (!did_fg) {
            id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
            if (labels_enabled()) encoder.label = @"present";
            // After every encoder submitted before it, and before the next frame
            // overwrites the presented texture (all untracked).
            [encoder waitForFence:fence beforeStages:MTLRenderStageFragment];
            if (pipeline) {
                [encoder setRenderPipelineState:pipeline];
                [encoder setFragmentTexture:present_src atIndex:0];
                [encoder setFragmentBytes:cover length:sizeof(cover) atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                if (a->overlay && overlay_pipeline) {
                    static int logged_ovl = 0;
                    if (!logged_ovl) {
                        id<MTLTexture> ov = OBJ(a->overlay);
                        fprintf(stderr, "mix_metal: overlay active (%lux%lu fmt=%lu)\n",
                                (unsigned long)ov.width, (unsigned long)ov.height, (unsigned long)ov.pixelFormat);
                        logged_ovl = 1;
                    }
                    [encoder setRenderPipelineState:overlay_pipeline];
                    [encoder setFragmentTexture:OBJ(a->overlay) atIndex:0];
                    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
            }
            if (fps_overlay_enabled() && fps_hud_pipeline) {
                struct fps_hud_uniform hud;
                fill_fps_hud(&hud, (float)target.width, (float)target.height, 0, 0);
                [encoder setRenderPipelineState:fps_hud_pipeline];
                [encoder setVertexBytes:&hud length:sizeof(hud) atIndex:0];
                [encoder setFragmentBytes:&hud length:sizeof(hud) atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
            }
            [encoder updateFence:fence afterStages:MTLRenderStageFragment];
            [encoder endEncoding];
        }
        // A shot of what this frame presents: the finished target (after
        // MetalFX and the UI plane) copied into a shared buffer, written as a
        // PNG when the GPU is done with it.
        id<MTLBuffer> shot_buffer = nil;
        size_t shot_pitch = 0;
        const char *shot_kind = NULL;
        double shot_at = 0.0;
        game_advance(now_ns());
        int shot_cell = 0;
        int shot = shot_due(now_ns(), &shot_cell);
        if (shot == SHOT_TIME) {
            shot_kind = "shot";
            shot_at = shots_at[shot_cell];
        } else if (shot == SHOT_GAME) {
            shot_kind = "game";
            shot_at = games_at[shot_cell];
        }
        if (shot != SHOT_NONE) {
            shot_pitch = ((size_t)target.width * 4 + 255) & ~(size_t)255;
            shot_buffer = [device newBufferWithLength:shot_pitch * target.height
                                              options:MTLResourceStorageModeShared];
            if (!shot_buffer) {
                fprintf(stderr, "mix_metal: shot not saved: no %lu MiB buffer for the %lux%lu frame\n",
                        (unsigned long)(shot_pitch * target.height / (1024 * 1024)),
                        (unsigned long)target.width, (unsigned long)target.height);
            } else {
                id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
                [blit copyFromTexture:target
                          sourceSlice:0
                          sourceLevel:0
                         sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(target.width, target.height, 1)
                             toBuffer:shot_buffer
                    destinationOffset:0
               destinationBytesPerRow:shot_pitch
             destinationBytesPerImage:shot_pitch * target.height];
                [blit endEncoding];
            }
        }
        // `a` is the caller's stack struct: copy what the handler needs.
        u64 shot_frame = a->frame;
        // The generated frame is the midpoint of the interval that ends at this present, so
        // the two frames it produces have to be half an interval apart. A floor of 24 ms
        // broke that everywhere the latch generates: at 25 FPS the pair came out 24 ms and
        // then 16 ms apart, which is the uneven cadence this is meant to remove. The floor
        // only has to keep the pair off a single refresh, so it is 8 ms (a 120 Hz refresh).
        // A ceiling of 45 ms broke it the other way on slow frames: a 187 ms frame showed the
        // pair 45 ms apart and then nothing for 142 ms, one frame held for three refreshes and
        // the other for nine. The hold is half the interval by construction, so let it be, up
        // to 120 ms, past which the interval is a stall and not a frame.
        double fg_half_dur = fg_ema_dt * 0.5;
        if (fg_half_dur < 0.008) fg_half_dur = 0.008;
        if (fg_half_dur > 0.120) fg_half_dur = 0.120;
        id<MTLRenderPipelineState> fg_pipe_ref = pipeline;
        float fg_cover0 = cover[0], fg_cover1 = cover[1];
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusError) {
                static _Atomic u64 psaid;
                if (atomic_fetch_add(&psaid, 1) < 4)
                    fprintf(stderr, "mix_metal: present command buffer failed: code %ld, %s\n",
                            (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
            } else if (shot_buffer && done.status == MTLCommandBufferStatusCompleted) {
                save_shot(shot_kind, shot_at, shot_frame, target.width, target.height,
                          shot_buffer.contents, shot_pitch);
            }
            if (headless()) dispatch_semaphore_signal(in_flight);
            if (did_flow && flow_stats && done.status == MTLCommandBufferStatusCompleted) {
                // Read after completion, so the numbers are this frame's own. The verdict is
                // applied to the *next* frame: the counters for the frame being encoded cannot be
                // read before the interp that needs them is encoded into the same command buffer.
                const uint32_t *c = (const uint32_t *)flow_stats.contents;
                int rep = (fg_tune[0] > 0.5f) ? fg_frame_is_repeat(c[1], c[2], c[0]) : 0;
                atomic_store(&fg_repeat, rep);
                if (rep) atomic_fetch_add(&fg_repeat_shown, 1);
                if (c[0]) {
                    atomic_fetch_add(&fg_conf_pct_sum, (u64)((u64)c[1] * 100ull / c[0]));
                    atomic_fetch_add(&fg_conf_n, 1);
                }
            }
            u64 done_gen = atomic_fetch_add(&fg_gen, 1) + 1;
            if (did_fg && fg_sched_hist && fg_pace_queue && fg_present_queue && done.status == MTLCommandBufferStatusCompleted) {
                u64 fg_due_ns = now_ns() + (u64)(fg_half_dur * 1e9);
                dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(fg_half_dur * 1e9)), fg_pace_queue, ^{
                    @autoreleasepool {
                        u64 late_us = now_ns() > fg_due_ns ? (now_ns() - fg_due_ns) / 1000ull : 0ull;
                        atomic_fetch_add(&fg_late_n, 1);
                        atomic_fetch_add(&fg_late_us_sum, late_us);
                        u64 was_max = atomic_load(&fg_late_us_max);
                        while (late_us > was_max &&
                               !atomic_compare_exchange_weak(&fg_late_us_max, &was_max, late_us)) {}
                        if (atomic_load(&fg_gen) != done_gen || !layer) return;
                        id<CAMetalDrawable> d2 = [layer nextDrawable];
                        if (!d2 || atomic_load(&fg_gen) != done_gen) return;
                        id<MTLCommandBuffer> cb2 = [fg_present_queue commandBuffer];
                        MTLRenderPassDescriptor *p2 = [MTLRenderPassDescriptor renderPassDescriptor];
                        p2.colorAttachments[0].texture = d2.texture;
                        p2.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                        p2.colorAttachments[0].storeAction = MTLStoreActionStore;
                        float c2[2] = { fg_cover0, fg_cover1 };
                        id<MTLRenderCommandEncoder> enc2 = [cb2 renderCommandEncoderWithDescriptor:p2];
                        [enc2 setRenderPipelineState:fg_pipe_ref];
                        [enc2 setFragmentTexture:fg_sched_hist atIndex:0];
                        [enc2 setFragmentBytes:c2 length:sizeof(c2) atIndex:0];
                        [enc2 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        if (fg_sched_ovl && overlay_pipeline) {
                            [enc2 setRenderPipelineState:overlay_pipeline];
                            [enc2 setFragmentTexture:fg_sched_ovl atIndex:0];
                            [enc2 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        }
                        if (fps_overlay_enabled() && fps_hud_pipeline) {
                            struct fps_hud_uniform hud;
                            fill_fps_hud(&hud, (float)d2.texture.width, (float)d2.texture.height, 1, 1);
                            [enc2 setRenderPipelineState:fps_hud_pipeline];
                            [enc2 setVertexBytes:&hud length:sizeof(hud) atIndex:0];
                            [enc2 setFragmentBytes:&hud length:sizeof(hud) atIndex:0];
                            [enc2 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                        }
                        [enc2 endEncoding];
                        atomic_fetch_add(&fg_2nd_shown, 1);
                        [cb2 presentDrawable:d2];
                        [cb2 commit];
                    }
                });
            }
        }];
        if (pserial) {
            [commands encodeSignalEvent:chain_event value:pserial];
            [commands encodeSignalEvent:event value:pserial];
        }
        if (drawable) [commands presentDrawable:drawable];
        [commands commit];
        os_unfair_lock_lock(&residency_lock);
        if (residency_added || (residency_removed && (residency_removed >= 64 || (a->frame & 15) == 0))) {
            residency_commit_locked();
            if (stats_enabled()) gstats.res_commits++;
        }
        os_unfair_lock_unlock(&residency_lock);
        stats_maybe_report_locked();
        pthread_mutex_unlock(&submit_lock);
        a->width = target.width;
        a->height = target.height;
        a->cpu_ns = now_ns() - start;
        a->ok = 1;
    }
    return 0;
}

// Wine implements MEM_WRITE_WATCH by keeping untouched pages at Mach
// VM_PROT_READ while VirtualQuery reports PAGE_READWRITE (and
// VirtualProtect(PAGE_READWRITE) leaves VPROT_WRITEWATCH pages VM_PROT_READ).
// On Apple Silicon, newBufferWithBytesNoCopy maps VM_PROT_READ pages read-only
// in the GPU MMU, so a GPU write there faults. Lift any writable-max read-only
// Mach subregions before wrapping so every page receives a read-write GPU
// mapping. Returns how many subregions it lifted.
static int lift_readonly(u64 va, u64 len)
{
    int lifted = 0;
    mach_vm_address_t cur = (mach_vm_address_t)va;
    mach_vm_address_t end = cur + (mach_vm_address_t)len;
    natural_t depth = 0;
    while (cur < end) {
        mach_vm_address_t reg_addr = cur;
        mach_vm_size_t reg_size = 0;
        vm_region_submap_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
        kern_return_t kr = mach_vm_region_recurse(mach_task_self(), &reg_addr, &reg_size, &depth,
                                                  (vm_region_recurse_info_t)&info, &count);
        if (kr != KERN_SUCCESS || reg_size == 0) break;
        if (info.is_submap) {
            depth++;
            continue;
        }
        if (reg_addr >= end) break;
        mach_vm_address_t seg_start = reg_addr > cur ? reg_addr : cur;
        mach_vm_address_t seg_end = reg_addr + reg_size;
        if (seg_end > end) seg_end = end;
        if (seg_end <= cur) break;
        if ((info.protection & VM_PROT_READ) && !(info.protection & VM_PROT_WRITE)
            && (info.max_protection & VM_PROT_WRITE)) {
            if (mach_vm_protect(mach_task_self(), seg_start, seg_end - seg_start, FALSE,
                                info.protection | VM_PROT_WRITE) == KERN_SUCCESS)
                lifted++;
        }
        cur = seg_end;
        depth = 0;
    }
    return lifted;
}

// Opt-in report of why Metal refused a wrap (`MIX_METAL_TRACE_REFUSED_WRAP=1`):
// a no-copy buffer needs both ends aligned to the 16 KiB page, and every page
// of the range writable, resident and backed by this task's own VM object. The
// alignment of both ends and each Mach subregion's protection, share mode and
// backing object name which of those a refused range lacks.
static int trace_refused_wraps_state = -1;
static int trace_refused_wraps(void)
{
    if (trace_refused_wraps_state < 0) {
        const char *v = getenv("MIX_METAL_TRACE_REFUSED_WRAP");
        trace_refused_wraps_state = (v && v[0] && strcmp(v, "0") != 0) ? 1 : 0;
    }
    return trace_refused_wraps_state;
}

static const char *share_mode_name(unsigned mode)
{
    switch (mode) {
    case SM_COW: return "cow";
    case SM_PRIVATE: return "private";
    case SM_EMPTY: return "empty";
    case SM_SHARED: return "shared";
    case SM_TRUESHARED: return "true-shared";
    case SM_PRIVATE_ALIASED: return "private-aliased";
    case SM_SHARED_ALIASED: return "shared-aliased";
    case SM_LARGE_PAGE: return "large-page";
    default: return "?";
    }
}

// The protection as three letters and, for zero, that it is a hole.
static void protection_str(vm_prot_t p, char out[4])
{
    out[0] = (p & VM_PROT_READ) ? 'r' : '-';
    out[1] = (p & VM_PROT_WRITE) ? 'w' : '-';
    out[2] = (p & VM_PROT_EXECUTE) ? 'x' : '-';
    out[3] = 0;
}

static void report_refused_wrap(u64 va, u64 len)
{
    const u64 page = (u64)vm_page_size;
    fprintf(stderr,
            "mix_metal: refused wrap va=0x%llx len=%llu (mib %llu): page %llu, start off %llu (16 KiB off %llu), length off %llu (16 KiB off %llu)\n",
            va, len, len >> 20, page, va % page, va % (16 << 10), len % page, len % (16 << 10));
    mach_vm_address_t cur = (mach_vm_address_t)va;
    mach_vm_address_t end = cur + (mach_vm_address_t)len;
    natural_t depth = 0;
    int n = 0;
    while (cur < end) {
        mach_vm_address_t addr = cur;
        mach_vm_size_t size = 0;
        vm_region_submap_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
        kern_return_t kr = mach_vm_region_recurse(mach_task_self(), &addr, &size, &depth,
                                                  (vm_region_recurse_info_t)&info, &count);
        if (kr != KERN_SUCCESS || size == 0) {
            fprintf(stderr, "mix_metal:   region %d: none at 0x%llx (kr %d): the range is not mapped\n",
                    n, (u64)cur, (int)kr);
            break;
        }
        if (info.is_submap) {
            depth++;
            continue;
        }
        depth = 0;
        char prot[4], maxprot[4];
        protection_str(info.protection, prot);
        protection_str(info.max_protection, maxprot);
        fprintf(stderr,
                "mix_metal:   region %d: 0x%llx +%llu, prot %s max %s, share %s, object 0x%llx, refs %u, resident %u/%llu%s%s\n",
                n, (u64)addr, (u64)size, prot, maxprot, share_mode_name(info.share_mode),
                (u64)info.object_id, (unsigned)info.ref_count, (unsigned)info.pages_resident,
                (u64)(size / (4 << 10)),
                addr < (mach_vm_address_t)va ? " [starts before the range]" : "",
                addr + size > end ? " [ends after the range]" : "");
        cur = addr + size;
        if (++n >= 64) {
            fprintf(stderr, "mix_metal:   stopped after 64 subregions\n");
            break;
        }
    }
    fprintf(stderr, "mix_metal:   %d subregions in the range\n", n);
}

// One frame's MetalFX temporal pass, in the present (`MIX_METALFX=temporal`).
// Everything the frame submitted is ordered before it: it is encoded into its
// own command buffer, enqueued behind the ones committed so far, so the colour,
// depth and motion vectors it reads are the ones the title finished writing.
// The present that follows shows its output 1:1 and draws the interface over it,
// exactly as it drew it over the spatial scaler's output. Returns 1 when it has
// a picture for the present (`*present_src`), 0 to leave the frame as it was.
static int mfx_temporal_frame(id<MTLCommandBuffer> *commands,
        id<MTLTexture> *present_src, id<MTLTexture> target, u64 frame)
{
    if (mfx_helper_enabled) {
        int ok = mfx_temporal_waiting_ok && mfx_temporal_waiting.frame == frame;
        mfx_temporal_waiting_ok = 0;
        id<MTLTexture> hcolor = ok && mfx_temporal_waiting.color ? OBJ(mfx_temporal_waiting.color) : nil;
        id<MTLTexture> hdepth = ok && mfx_temporal_waiting.depth ? OBJ(mfx_temporal_waiting.depth) : nil;
        id<MTLTexture> hmotion = ok && mfx_temporal_waiting.motion ? OBJ(mfx_temporal_waiting.motion) : nil;
        if (!hcolor || !hdepth || !hmotion) return 0;
        int reset = mfx_temporal_fresh || mfx_temporal_waiting.reset;
        mfx_temporal_fresh = 0;
        float jitter_x = mfx_f32(mfx_temporal_waiting.jitter_x);
        float jitter_y = mfx_f32(mfx_temporal_waiting.jitter_y);
        float scale_x = mfx_f32(mfx_temporal_waiting.motion_scale_x);
        float scale_y = mfx_f32(mfx_temporal_waiting.motion_scale_y);
        int ran = mfx_helper_frame(commands, present_src, hcolor, hdepth, hmotion, target,
                jitter_x, jitter_y, mfx_f32(mfx_temporal_waiting.pre_exposure),
                scale_x, scale_y, reset, mfx_temporal_waiting.depth_reversed ? 1 : 0, frame);
        if (!ran) return 0;
        mfx_temporal_have_picture = 1;
        // This arm's frame line, as the in-process one has (`MIX_METALFX_TRACE=1`):
        // every 5 s, the sizes, the jitter and scale the scaler was told, whether
        // the history was dropped, and how many frames the helper has answered.
        // Without it a run cannot tell one served frame from ten thousand.
        u64 now = now_ns();
        u64 last = mfx_temporal_last_line_ns;
        if (mfx_trace && (!last || now - last >= 5000000000ull)) {
            mfx_temporal_last_line_ns = now;
            fprintf(stderr, "mix_metal: MetalFX temporal helper frame %llu (%lux%lu -> %lux%lu, "
                    "jitter %.3f,%.3f, motion scale %.0f,%.0f, %s depth%s, %llu answered)\n",
                    (unsigned long long)frame, (unsigned long)hcolor.width,
                    (unsigned long)hcolor.height, (unsigned long)target.width,
                    (unsigned long)target.height, jitter_x, jitter_y, scale_x, scale_y,
                    mfx_temporal_waiting.depth_reversed ? "reversed" : "forward",
                    reset ? ", reset" : "", (unsigned long long)atomic_load(&mfx_helper_frames));
        }
        return 1;
    }
    int wanted = mfx_temporal_waiting_ok && mfx_temporal_waiting.frame == frame;
    mfx_temporal_waiting_ok = 0;
    if (!wanted && mfx_temporal_waiting.frame && mfx_temporal_waiting.frame != frame) {
        // A present that never showed (no drawable) left the request behind; it
        // is not this frame's, and reading it now would tear along the motion.
        static _Atomic u64 late = 0;
        if (atomic_fetch_add(&late, 1) < 4)
            fprintf(stderr, "mix_metal: MetalFX temporal: the upscaling for frame %llu was not "
                    "run (present %llu); this frame is not upscaled\n",
                    (unsigned long long)mfx_temporal_waiting.frame, (unsigned long long)frame);
        mfx_temporal_waiting.frame = 0;
    }
    // Nothing dispatched yet and nothing ever shown: the frame goes out as the
    // title handed it over rather than as an empty output of ours.
    if (!wanted && !mfx_temporal_have_picture) return 0;
    id<MTLTexture> color = wanted && mfx_temporal_waiting.color ? OBJ(mfx_temporal_waiting.color) : nil;
    id<MTLTexture> depth = wanted && mfx_temporal_waiting.depth ? OBJ(mfx_temporal_waiting.depth) : nil;
    id<MTLTexture> motion = wanted && mfx_temporal_waiting.motion ? OBJ(mfx_temporal_waiting.motion) : nil;
    id<MTLTexture> exposure = wanted && mfx_temporal_waiting.exposure ? OBJ(mfx_temporal_waiting.exposure) : nil;
    id<MTLTexture> reactive = wanted && mfx_temporal_waiting.reactive ? OBJ(mfx_temporal_waiting.reactive) : nil;
    // The scaler first: its output texture has to be made with the usage it
    // asks for (`outputTextureUsage` includes shader write), and only a scaler
    // knows what that is.
    id<MTLFXTemporalScaler> scaler = wanted ? mfx_get_temporal_scaler(
        color, depth, motion, exposure, reactive, target.width, target.height) : nil;
    if (scaler && !mfx_temporal_inputs_ok(color, depth, motion)) {
        static _Atomic u64 said = 0;
        if (atomic_fetch_add(&said, 1) < 4)
            fprintf(stderr, "mix_metal: MetalFX temporal: a texture the scaler reads was made "
                    "without its usage; the frame is not upscaled\n");
        scaler = nil;
    }
    // The output is ours, at the drawable's size, and it survives a frame that
    // had no upscaling: a run then shows the last picture instead of the
    // title's own output, which nothing fills on this route.
    MTLTextureUsage out_usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget |
        (scaler ? scaler.outputTextureUsage : 0);
    id<MTLTexture> out = mfx_private_texture(&mfx_temporal_out, &mfx_temporal_out_w,
        &mfx_temporal_out_h, &mfx_temporal_out_fmt, &mfx_temporal_out_usage,
        target.width, target.height, MTLPixelFormatBGRA8Unorm, out_usage);
    if (!out) return 0;
    if (!scaler && !mfx_temporal_have_picture) return 0;
    if (scaler) {
        // MetalFX's own allocations (its history) join the residency set before
        // it encodes, as the spatial scaler's do.
        os_unfair_lock_lock(&residency_lock);
        if (residency_added) residency_commit_locked();
        os_unfair_lock_unlock(&residency_lock);
        float jitter_x = mfx_f32(mfx_temporal_waiting.jitter_x);
        float jitter_y = mfx_f32(mfx_temporal_waiting.jitter_y);
        int fresh = mfx_temporal_fresh;
        int reset = fresh || mfx_temporal_waiting.reset;
        scaler.colorTexture = color;
        scaler.depthTexture = depth;
        scaler.motionTexture = motion;
        scaler.exposureTexture = exposure;
        scaler.reactiveMaskTexture = reactive;
        scaler.preExposure = mfx_f32(mfx_temporal_waiting.pre_exposure);
        scaler.jitterOffsetX = jitter_x;
        scaler.jitterOffsetY = jitter_y;
        scaler.motionVectorScaleX = mfx_f32(mfx_temporal_waiting.motion_scale_x);
        scaler.motionVectorScaleY = mfx_f32(mfx_temporal_waiting.motion_scale_y);
        scaler.reset = reset ? YES : NO;
        scaler.depthReversed = mfx_temporal_waiting.depth_reversed ? YES : NO;
        mfx_temporal_fresh = 0;
        scaler.outputTexture = out;
        scaler.fence = fence;
        // Its own command buffer, as the spatial pass has: MetalFX's internal
        // work does not share one with the title's unretained resources.
        [*commands commit];
        id<MTLCommandBuffer> mfx_commands = [queue commandBuffer];
        if (labels_enabled()) mfx_commands.label = @"metalfx-temporal";
        [scaler encodeToCommandBuffer:mfx_commands];
        scaler.colorTexture = nil;
        scaler.depthTexture = nil;
        scaler.motionTexture = nil;
        scaler.exposureTexture = nil;
        scaler.reactiveMaskTexture = nil;
        scaler.outputTexture = nil;
        u64 frame = atomic_fetch_add(&mfx_temporal_ran, 1) + 1;
        NSUInteger in_w = color.width, in_h = color.height;
        NSUInteger out_w = target.width, out_h = target.height;
        [mfx_commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusError) {
                // A GPU error here taints every later command buffer of the run
                // (n28-prison-metalfx: 175,232 failed submissions, the picture
                // frozen). Stop asking for temporal passes at the first one, so
                // what is left of the run costs nothing more than it has to.
                mfx_temporal_enabled = 0;
                if (atomic_fetch_add(&mfx_temporal_failed, 1) == 0)
                    fprintf(stderr, "mix_metal: MetalFX temporal STOPPED after a GPU error on its "
                            "own command buffer: code %ld, %s; the title's picture is shown as "
                            "before\n",
                            (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                return;
            }
            if (!mfx_trace) return;
            // Every 5 s, not every frame: the line says which sizes, which
            // jitter, and whether the history was dropped.
            u64 now = now_ns();
            u64 last = mfx_temporal_last_line_ns;
            if (last && now - last < 5000000000ull) return;
            mfx_temporal_last_line_ns = now;
            fprintf(stderr, "mix_metal: MetalFX temporal frame %llu (%lux%lu -> %lux%lu, "
                    "jitter %.3f,%.3f%s)\n",
                    (unsigned long long)frame, (unsigned long)in_w, (unsigned long)in_h,
                    (unsigned long)out_w, (unsigned long)out_h, jitter_x, jitter_y,
                    fresh ? ", new history" : (reset ? ", reset" : ""));
        }];
        [mfx_commands commit];
        *commands = [queue commandBuffer];
        if (labels_enabled() && *commands) (*commands).label = @"present";
        mfx_temporal_have_picture = 1;
    }
    *present_src = out;
    return 1;
}

// 23: notes one frame's upscaling for that frame's present, which runs it
// (`MIX_METALFX=temporal`, or the helper under `MIX_METAL_TEMPORAL_UPSCALE=helper`).
// The textures are the title's, at its own render size; floats arrive as their
// bits. Nothing is encoded here: the dispatch happens while the title is still
// recording, and the present is the first point where the frame's work is
// behind the pass that reads it.
static NTSTATUS metal_fx_temporal(void *p)
{
    struct temporal_args *a = p;
    @autoreleasepool {
        a->ok = 0;
        // The helper is a route of its own: `mfx_init` clears
        // `mfx_temporal_enabled` whenever the helper is selected, so testing
        // that flag alone refused every dispatch the helper existed to serve
        // (`n30-prison-helper`: the helper never received a frame, and the arm
        // measured the title's own FSR 4 instead).
        if (!mfx_temporal_enabled && !mfx_helper_enabled) {
            SAY(a->err, "MIX_METALFX is not temporal");
            mfx_temporal_waiting_ok = 0;
            return 0;
        }
        if (!a->color || !a->depth || !a->motion || !a->width || !a->height) {
            SAY(a->err, "the upscaling has no colour, depth or motion vectors");
            mfx_temporal_waiting_ok = 0;
            return 0;
        }
        mfx_temporal_waiting = *a;
        mfx_temporal_waiting_ok = 1;
        a->ok = 1;
    }
    return 0;
}

// 4: wraps PE memory [va, va + len) as a shared, untracked Metal buffer with
// no copy, and makes it resident. Both ends must be page-aligned.
struct wrap_args { u64 va, len, ok, handle, gpu; };
enum { WRAP_RETRIES = 2 };
static NTSTATUS wrap(void *p)
{
    struct wrap_args *a = p;
    @autoreleasepool {
        // Wine's write watch can set pages read-only again on another
        // thread between the lift and the wrap, and newBufferWithBytesNoCopy
        // then refuses the range; lift again and retry.
        lift_readonly(a->va, a->len);
        id<MTLBuffer> b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                deallocator:nil];
        for (int k = 1; !b && k <= WRAP_RETRIES; k++) {
            int lifted = lift_readonly(a->va, a->len);
            b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                         options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                     deallocator:nil];
            fprintf(stderr, "mix_metal: wrap retry %d of %d (%d read-only subregions lifted again): %s\n",
                    k, WRAP_RETRIES, lifted, b ? "made" : "still refused");
        }
        if (!b) {
            if (trace_refused_wraps()) report_refused_wrap(a->va, a->len);
            static _Atomic u64 refused;
            if (atomic_fetch_add(&refused, 1) < 4) {
                char why[96];
                snprintf(why, sizeof(why), "a refused wrap (va=0x%llx len=%llu)", a->va, a->len);
                say_memory(why);
            }
            return 0;
        }
        make_resident(b);
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->ok = 1;
    }
    return 0;
}

// 5: releases a handle (any object this library handed out); a buffer or
// texture also leaves the residency set.
static void prune_empty_tex_heaps(void);
struct release_args { u64 handle; };
static NTSTATUS release_handle(void *p)
{
    struct release_args *a = p;
    @autoreleasepool {
        id object = (__bridge_transfer id)(void *)(uintptr_t)a->handle;
        // Heap-backed resources stay resident via their owning MTLHeap, and
        // texture/buffer views stay resident via their parent; none of them
        // are added to or removed from the residency set individually.
        int from_heap = [object conformsToProtocol:@protocol(MTLResource)] && [(id<MTLResource>)object heap] != nil;
        int is_view = [object conformsToProtocol:@protocol(MTLTexture)]
            && ([(id<MTLTexture>)object parentTexture] != nil || [(id<MTLTexture>)object buffer] != nil);
        if (!from_heap && !is_view && [object conformsToProtocol:@protocol(MTLAllocation)]) {
            id<MTLAllocation> alloc = (id<MTLAllocation>)object;
            os_unfair_lock_lock(&residency_lock);
            residency_evicted_clear_locked(residency_key(alloc));
            residency_remove_locked(alloc);
            os_unfair_lock_unlock(&residency_lock);
        }
        object = nil;
        if (from_heap) {
            static _Atomic u64 heap_releases = 0;
            if ((atomic_fetch_add(&heap_releases, 1) & 63) == 63)
                prune_empty_tex_heaps();
        }
    }
    return 0;
}

// The converter's C API (Apple's Metal shader converter), loaded at run time
// from MIX_MSC_LIB. The shader's DXIL container carries its root
// signature, which the converter honours.
typedef struct IRCompiler IRCompiler;
typedef struct IRObject IRObject;
typedef struct IRError IRError;
typedef struct IRMetalLibBinary IRMetalLibBinary;
typedef struct IRShaderReflection IRShaderReflection;
static struct {
    IRCompiler *(*CompilerCreate)(void);
    void (*CompilerDestroy)(IRCompiler *);
    IRObject *(*ObjectCreateFromDXIL)(const uint8_t *, size_t, int);
    IRObject *(*CompileAndLink)(IRCompiler *, const char *, const IRObject *, IRError **);
    int (*ObjectStage)(const IRObject *);
    IRMetalLibBinary *(*LibCreate)(void);
    bool (*ObjectLib)(const IRObject *, int, IRMetalLibBinary *);
    size_t (*LibSize)(const IRMetalLibBinary *);
    size_t (*LibBytes)(const IRMetalLibBinary *, uint8_t *);
    void (*LibDestroy)(IRMetalLibBinary *);
    uint32_t (*ErrorCode)(const IRError *);
    void (*ErrorDestroy)(IRError *);
    IRShaderReflection *(*ReflCreate)(void);
    bool (*ObjectRefl)(const IRObject *, int, IRShaderReflection *);
    const char *(*ReflEntry)(const IRShaderReflection *);
    const char *(*ReflJSON)(const IRShaderReflection *);
    void (*ReflReleaseString)(const char *);
    void (*ReflDestroy)(IRShaderReflection *);
    void (*ObjectDestroy)(IRObject *);
    // Geometry emulation; may be missing (then kind 3 pipelines are refused).
    void (*EnableEmulation)(IRCompiler *, bool);
    void (*HasGeometryShader)(IRCompiler *, bool);
    void (*InputTopology)(IRCompiler *, int);
    // Dual-source blending (IRDualSourceBlendingConfiguration); may be missing.
    void (*DualSource)(IRCompiler *, int);
    // The settings D3DMetal makes (`configure`); each may be missing.
    void (*CompatibilityFlags)(IRCompiler *, uint64_t);
    void (*MinimumFamily)(IRCompiler *, int);
    void (*Yield)(IRCompiler *, bool, int, uint16_t, uint16_t);
    void (*GloballyCoherent)(IRCompiler *, bool);
    void (*FP64Emulation)(IRCompiler *, bool);
    void (*FloatToUnorm)(IRCompiler *, bool);
    void (*PayloadReadWA)(IRCompiler *, bool);
    void (*ShaderDetection)(IRCompiler *, bool);
} ir;
static pthread_mutex_t converter_lock = PTHREAD_MUTEX_INITIALIZER;

static int load_converter(char *err, size_t errlen)
{
    pthread_mutex_lock(&converter_lock);
    int ok = ir.CompilerCreate != NULL;
    if (!ok) {
        const char *path = getenv("MIX_MSC_LIB");
        void *h = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
        ok = h != NULL;
        if (!h) snprintf(err, errlen, "dlopen %s: %s", path ? path : "(MIX_MSC_LIB unset)", dlerror());
#define SYM(field, name) if (ok && !(*(void **)&ir.field = dlsym(h, name))) { snprintf(err, errlen, "missing %s", name); ok = 0; }
        SYM(CompilerDestroy, "IRCompilerDestroy")
        SYM(ObjectCreateFromDXIL, "IRObjectCreateFromDXIL") SYM(CompileAndLink, "IRCompilerAllocCompileAndLink")
        SYM(ObjectStage, "IRObjectGetMetalIRShaderStage") SYM(LibCreate, "IRMetalLibBinaryCreate")
        SYM(ObjectLib, "IRObjectGetMetalLibBinary") SYM(LibSize, "IRMetalLibGetBytecodeSize")
        SYM(LibBytes, "IRMetalLibGetBytecode") SYM(LibDestroy, "IRMetalLibBinaryDestroy")
        SYM(ErrorCode, "IRErrorGetCode") SYM(ErrorDestroy, "IRErrorDestroy")
        SYM(ReflCreate, "IRShaderReflectionCreate") SYM(ObjectRefl, "IRObjectGetReflection")
        SYM(ReflEntry, "IRShaderReflectionGetEntryPointFunctionName") SYM(ReflDestroy, "IRShaderReflectionDestroy")
        SYM(ReflJSON, "IRShaderReflectionCopyJSONString") SYM(ReflReleaseString, "IRShaderReflectionReleaseString")
        SYM(ObjectDestroy, "IRObjectDestroy")
        if (ok) {
            *(void **)&ir.EnableEmulation = dlsym(h, "IRCompilerEnableGeometryAndTessellationEmulation");
            *(void **)&ir.HasGeometryShader = dlsym(h, "IRCompilerSetHasGeometryShader");
            *(void **)&ir.InputTopology = dlsym(h, "IRCompilerSetInputTopology");
            *(void **)&ir.DualSource = dlsym(h, "IRCompilerSetDualSourceBlendingConfiguration");
            *(void **)&ir.CompatibilityFlags = dlsym(h, "IRCompilerSetCompatibilityFlags");
            *(void **)&ir.MinimumFamily = dlsym(h, "IRCompilerSetMinimumGPUFamily");
            // C++ entries of the converter D3DMetal ships, by their mangled names.
            *(void **)&ir.Yield = dlsym(h, "_Z21IRCompilerEnableYieldP10IRCompilerb17DXIL2AIRYieldModett");
            *(void **)&ir.GloballyCoherent = dlsym(h, "_Z33IRCompilerSupportGloballyCoherentP10IRCompilerb");
            *(void **)&ir.FP64Emulation = dlsym(h, "_Z29IRCompilerEnableFP64EmulationP10IRCompilerb");
            *(void **)&ir.FloatToUnorm = dlsym(h, "_Z27IRCompilerPatchFloatToUnormP10IRCompilerb");
            *(void **)&ir.PayloadReadWA = dlsym(h, "_Z32IRCompilerEnableGOSPayloadReadWAP10IRCompilerb");
            *(void **)&ir.ShaderDetection = dlsym(h, "_Z31IRCompilerEnableShaderDetectionP10IRCompilerb");
        }
        // Last: the other calls test this one to know the table is whole.
        SYM(CompilerCreate, "IRCompilerCreate")
#undef SYM
    }
    pthread_mutex_unlock(&converter_lock);
    return ok;
}

// Configure the shader converter with bounds checks, loop yield on Apple 9/10,
// globally coherent views, FP64 emulation, and family workarounds for the
// highest GPU family supported by the device (up to Apple 10).
static void configure(IRCompiler *compiler)
{
    int family = gpu_family;
    int yield = (family == 1009 || family == 1010);
    // Bounds check 1, positions inf to NaN 2, minimum LOD clamp 4, LOD bias 8
    // (below Apple 10), position invariance 16, sample NaN to zero 32 (below
    // Apple 10), D3DMetal's 0x80 and 0x100 (below Apple 10), and 0x600.
    uint64_t flags = 1 | 2 | 4 | 16 | 0x80 | 0x600;
    if (ir_trial_on("MIX_METAL_IR_NO_BOUNDS")) flags &= ~1ull;
    if (ir_trial_on("MIX_METAL_IR_NO_INVARIANCE")) flags &= ~16ull;
    if (ir_trial_on("MIX_METAL_IR_NO_YIELD")) yield = 0;
    if (ir.CompatibilityFlags) ir.CompatibilityFlags(compiler, flags);
    if (ir.MinimumFamily) ir.MinimumFamily(compiler, family);
    if (ir.Yield) ir.Yield(compiler, yield, yield ? 3 : 0, yield ? 128 : 0, yield ? 2048 : 0);
    if (ir.GloballyCoherent) ir.GloballyCoherent(compiler, !ir_trial_on("MIX_METAL_IR_NOT_COHERENT"));
    if (ir.FP64Emulation) ir.FP64Emulation(compiler, 1);
    if (ir.FloatToUnorm) ir.FloatToUnorm(compiler, 1);
    if (ir.PayloadReadWA) ir.PayloadReadWA(compiler, 1);
    if (ir.ShaderDetection) ir.ShaderDetection(compiler, family >= 1008);
}

// How convert() takes a program: by itself, or as one of the converter's
// geometry emulation: a vertex program feeding a geometry program (its
// object function) or the geometry program (a mesh function).
enum { PLAIN = 0, EMULATED_VERTEX = 1, EMULATED_GEOMETRY = 2 };

// The attribute index the converter gave vertex input `name` (its
// "vertex_inputs" entry's "index"), or -1 if the program reads no such input.
static long vertex_input_index(NSString *json, const char *name)
{
    const char *text = json.UTF8String;
    const char *start = text ? strstr(text, "\"vertex_inputs\":[") : NULL;
    if (!start) return -1;
    const char *end = strchr(start, ']');
    char key[64];
    snprintf(key, sizeof(key), "\"name\":\"%s\"", name);
    const char *at = strstr(start, key);
    if (!at || (end && at > end)) return -1;
    const char *object = at;
    while (object > start && *object != '{') object--;
    const char *index = strstr(object, "\"index\":");
    return index && index < at ? strtol(index + 8, NULL, 10) : -1;
}

// "name":number in a reflection's text, else `otherwise`.
static long number(NSString *json, const char *name, long otherwise)
{
    const char *text = json.UTF8String;
    char key[96];
    snprintf(key, sizeof(key), "\"%s\":", name);
    const char *at = text ? strstr(text, key) : NULL;
    long value;
    return at && sscanf(at + strlen(key), "%ld", &value) == 1 ? value : otherwise;
}

static NSString *ir_cache_key(u64 dxil, u64 len, int mode, int dual)
{
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    uint32_t hdr[3] = {(uint32_t)mode, (uint32_t)dual, (uint32_t)gpu_family};
    CC_SHA256_Update(&ctx, hdr, sizeof(hdr));
    CC_SHA256_Update(&ctx, (const void *)(uintptr_t)dxil, (CC_LONG)len);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    static const char d[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        hex[i * 2] = d[digest[i] >> 4];
        hex[i * 2 + 1] = d[digest[i] & 15];
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2] = 0;
    return [NSString stringWithUTF8String:hex];
}

static void on_big_stack(void (^body)(void));

/// Keeps a converted program (its library, entry and reflection) in memory, and
/// keeps at most `ir_cache_max` of them (`MIX_METAL_IR_CACHE_ENTRIES`; 0: no
/// cap): the oldest half goes when the cache is full, so a small Mac's pipeline
/// state stays bounded instead of the 512 entries it was emptied at wholesale.
static void ir_cache_put(NSString *key, NSArray *value)
{
    os_unfair_lock_lock(&ir_cache_lock);
    if (ir_cache_max && ir_order.count >= ir_cache_max) {
        NSUInteger drop = ir_cache_max / 2 ?: 1;
        for (NSUInteger i = 0; i < drop && ir_order.count; i++) {
            [ir_cache removeObjectForKey:ir_order[0]];
            [ir_order removeObjectAtIndex:0];
        }
    }
    ir_cache[key] = value;
    [ir_order addObject:key];
    os_unfair_lock_unlock(&ir_cache_lock);
}

// Converts one DXIL container (carrying its root signature) to a Metal
// function; with `json`, the converter's reflection as text. The emulated
// programs are specialized with the vertex program's output size,
// `*vertex_output` (the vertex program sets it). A pixel program for
// dual-source blending (`dual`) writes its second target as the first
// target's second source. Uses an in-memory and on-disk IR cache; only
// cache misses invoke `libmetalirconverter` (on a big stack).
static id<MTLFunction> convert_as(u64 dxil, u64 len, int mode, long *vertex_output, int dual, char *err, size_t errlen, NSString **json)
{
    static const uint32_t IR_MAGIC = 0x564D4952u; // "VMIR"
    NSString *key = ir_cache_key(dxil, len, mode, dual);
    id<MTLLibrary> library = nil;
    NSString *entry = nil, *reflected = nil;

    // 1. In-memory IR cache lookup.
    os_unfair_lock_lock(&ir_cache_lock);
    NSArray *cached = ir_cache[key];
    os_unfair_lock_unlock(&ir_cache_lock);
    if (cached) {
        library = cached[0];
        entry = cached[1];
        NSString *r = cached[2];
        reflected = r.length ? r : nil;
    }
    // 2. On-disk IR cache lookup.
    NSString *file_path = (!library && ir_cache_dir) ? [ir_cache_dir stringByAppendingPathComponent:[key stringByAppendingString:@".ir"]] : nil;
    if (!library && file_path) {
        NSData *blob = [NSData dataWithContentsOfFile:file_path];
        if (blob.length >= 16) {
            const uint8_t *p = (const uint8_t *)blob.bytes;
            uint32_t h[4];
            memcpy(h, p, 16);
            if (h[0] == IR_MAGIC && (size_t)16 + h[1] + h[2] + h[3] == blob.length && h[1] > 0 && h[3] > 0) {
                NSString *e_str = [[NSString alloc] initWithBytes:p + 16 length:h[1] encoding:NSUTF8StringEncoding];
                NSString *j_str = h[2] ? [[NSString alloc] initWithBytes:p + 16 + h[1] length:h[2] encoding:NSUTF8StringEncoding] : nil;
                dispatch_data_t data = dispatch_data_create(p + 16 + h[1] + h[2], h[3], NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                NSError *lib_err = nil;
                id<MTLLibrary> lib = [device newLibraryWithData:data error:&lib_err];
                if (lib && e_str) {
                    library = lib;
                    entry = e_str;
                    reflected = j_str;
                    ir_cache_put(key, @[library, entry, reflected ?: @""]);
                }
            }
        }
    }

    // 3. Cache miss: run Apple's DXIL-to-Metal-IR converter.
    if (!library) {
        if (!load_converter(err, errlen)) return nil;
        IRCompiler *compiler = ir.CompilerCreate();
        configure(compiler);
        if (dual) {
            if (!ir.DualSource) {
                snprintf(err, errlen, "this converter has no dual-source blending");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            // IRDualSourceBlendingConfigurationForceEnabled.
            ir.DualSource(compiler, 1);
        }
        if (mode != PLAIN) {
            if (!ir.EnableEmulation || !ir.HasGeometryShader || !ir.InputTopology) {
                snprintf(err, errlen, "this converter has no geometry emulation");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            ir.EnableEmulation(compiler, true);
            if (mode == EMULATED_VERTEX) {
                ir.HasGeometryShader(compiler, true);
                // Triangles: the only input the recorder feeds a geometry program.
                ir.InputTopology(compiler, 3);
            }
        }
        IRObject *in = ir.ObjectCreateFromDXIL((const uint8_t *)(uintptr_t)dxil, len, 0);
        __block IRError *e = NULL;
        __block IRObject *out = NULL;
        if (in) {
            on_big_stack(^{
                out = ir.CompileAndLink(compiler, NULL, in, &e);
            });
        }
        if (!out) {
            snprintf(err, errlen, "the converter refused it (error %u)", e ? ir.ErrorCode(e) : 0);
            if (e) ir.ErrorDestroy(e);
            if (in) ir.ObjectDestroy(in);
            ir.CompilerDestroy(compiler);
            return nil;
        }
        int stage = ir.ObjectStage(out);
        IRMetalLibBinary *lib = ir.LibCreate();
        NSMutableData *bytes = nil;
        if (ir.ObjectLib(out, stage, lib)) {
            bytes = [NSMutableData dataWithLength:ir.LibSize(lib)];
            ir.LibBytes(lib, bytes.mutableBytes);
        }
        entry = @"main";
        IRShaderReflection *r = ir.ReflCreate();
        if (ir.ObjectRefl(out, stage, r)) {
            if (ir.ReflEntry(r)) entry = [NSString stringWithUTF8String:ir.ReflEntry(r)];
            // Always capture reflection JSON so cache hits serve any caller needing it.
            const char *text = ir.ReflJSON(r);
            if (text) {
                reflected = [NSString stringWithUTF8String:text];
                ir.ReflReleaseString(text);
            }
        }
        ir.ReflDestroy(r);
        ir.LibDestroy(lib);
        ir.ObjectDestroy(out);
        ir.ObjectDestroy(in);
        ir.CompilerDestroy(compiler);
        if (!bytes) {
            snprintf(err, errlen, "no metallib for stage %d", stage);
            return nil;
        }
        NSError *lib_err = nil;
        dispatch_data_t data = dispatch_data_create(bytes.bytes, bytes.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        library = [device newLibraryWithData:data error:&lib_err];
        if (!library) {
            snprintf(err, errlen, "newLibraryWithData: %s", lib_err.localizedDescription.UTF8String ?: "?");
            return nil;
        }
        ir_cache_put(key, @[library, entry, reflected ?: @""]);
        if (file_path) {
            NSData *e_data = [entry dataUsingEncoding:NSUTF8StringEncoding];
            NSData *j_data = reflected ? [reflected dataUsingEncoding:NSUTF8StringEncoding] : [NSData data];
            uint32_t h[4] = {IR_MAGIC, (uint32_t)e_data.length, (uint32_t)j_data.length, (uint32_t)bytes.length};
            NSMutableData *out_blob = [NSMutableData dataWithCapacity:16 + e_data.length + j_data.length + bytes.length];
            [out_blob appendBytes:h length:16];
            [out_blob appendData:e_data];
            [out_blob appendData:j_data];
            [out_blob appendData:bytes];
            NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d.%llu", file_path, (int)getpid(), (u64)(uintptr_t)pthread_self()];
            if ([out_blob writeToFile:tmp atomically:NO]) {
                rename(tmp.UTF8String, file_path.UTF8String);
            } else {
                unlink(tmp.UTF8String);
            }
        }
    }

    if (json) *json = reflected;
    NSError *error = nil;
    if (mode == PLAIN) {
        id<MTLFunction> function = [library newFunctionWithName:entry];
        if (!function) snprintf(err, errlen, "no function: %s", error.localizedDescription.UTF8String ?: "");
        return function;
    }
    if (mode == EMULATED_VERTEX) {
        *vertex_output = number(reflected, "vertex_output_size_in_bytes", 0);
        entry = [entry stringByAppendingString:@".dxil_irconverter_object_shader"];
    }
    MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
    bool tessellation = false;
    int size = (int)*vertex_output;
    [constants setConstantValue:&tessellation type:MTLDataTypeBool withName:@"tessellationEnabled"];
    [constants setConstantValue:&size type:MTLDataTypeInt withName:@"vertex_shader_output_size_fc"];
    id<MTLFunction> function = [library newFunctionWithName:entry constantValues:constants error:&error];
    if (!function) snprintf(err, errlen, "no %s: %s", entry.UTF8String, error.localizedDescription.UTF8String ?: "");
    return function;
}

static id<MTLFunction> convert(u64 dxil, u64 len, char *err, size_t errlen, NSString **json)
{
    return convert_as(dxil, len, PLAIN, NULL, 0, err, errlen, json);
}

// "name":[x,y,z] in a reflection's text, into `out`.
static void three(NSString *json, const char *name, u64 *out)
{
    const char *text = json.UTF8String;
    char key[64];
    snprintf(key, sizeof(key), "\"%s\":[", name);
    const char *at = text ? strstr(text, key) : NULL;
    unsigned x = 0, y = 0, z = 0;
    if (at && sscanf(at + strlen(key), "%u,%u,%u", &x, &y, &z) == 3) {
        out[0] = x;
        out[1] = y;
        out[2] = z;
    }
}

// Runs `body` on a thread with a 16 MiB stack (the converter recurses
// deeply; the unix-call stack is 1 MiB).
static void *run_block(void *p)
{
    void (^body)(void) = (__bridge void (^)(void))p;
    body();
    return NULL;
}
static void on_big_stack(void (^body)(void))
{
    pthread_attr_t attr;
    pthread_t thread;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 16 << 20);
    if (pthread_create(&thread, &attr, run_block, (__bridge void *)body) == 0) pthread_join(thread, NULL);
    pthread_attr_destroy(&attr);
}

// 6: a compute pipeline from a DXIL container that carries its root
// signature; `threads` is its thread-group size.
struct pipeline_args { u64 kind, dxil, len, ok, handle, threads_x, threads_y, threads_z, convert_us, build_us; char err[256]; };
static int use_binary_archive(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("MTL_SHADER_VALIDATION");
    return on && archives_for_lookup().count > 0;
}

/// Makes a pipeline by looking in the binary archives, and, where the shards not
/// opened yet may hold it (`MIX_METAL_ARCHIVE_SHARDS`), opens one more shard
/// and looks again. `nil` when no archive holds it: the caller compiles and
/// records it.
static id with_archive(id (^make)(NSArray<id<MTLBinaryArchive>> *archives))
{
    if (!use_binary_archive()) return nil;
    id pipeline = make(archives_for_lookup());
    if (pipeline) return pipeline;
    while (grow_archives()) {
        pipeline = make(archives_for_lookup());
        if (pipeline) return pipeline;
    }
    return nil;
}

static NTSTATUS make_pipeline(void *p)
{
    struct pipeline_args *a = p;
    if (a->kind != 0) {
        SAY(a->err, "pipeline kind %llu: use the graphics entry", a->kind);
        return 0;
    }
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        id<MTLFunction> function = convert(a->dxil, a->len, a->err, sizeof(a->err), &json);
        a->convert_us = (now_ns() - t) / 1000;
        if (!function) return 0;
        three(json, "tg_size", &a->threads_x);
        t = now_ns();
        NSError *error = nil;
        id<MTLComputePipelineState> pipeline = nil;
        MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
        cd.computeFunction = function;
        u64 c_threads = a->threads_x * (a->threads_y ? a->threads_y : 1) * (a->threads_z ? a->threads_z : 1);
        if (c_threads > 0 && c_threads <= 1024) {
            cd.maxTotalThreadsPerThreadgroup = c_threads;
            if ((c_threads & 31) == 0) {
                cd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            }
        }
        // Heaps (0, 1) and TLAB root arguments (2) are read-only for the GPU
        // during shader execution; marking them immutable enables AGX constant
        // preloading and uniform register promotion.
        cd.buffers[0].mutability = MTLMutabilityImmutable;
        cd.buffers[1].mutability = MTLMutabilityImmutable;
        cd.buffers[2].mutability = MTLMutabilityImmutable;
        pipeline = with_archive(^id(NSArray<id<MTLBinaryArchive>> *archives) {
            cd.binaryArchives = archives;
            return [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
        });
        if (pipeline) {
            atomic_fetch_add(&archive_hits, 1);
        } else {
            if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
            cd.binaryArchives = nil;
            pipeline = [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:&error];
            if (pipeline) {
                enqueue_archive_add(^(id<MTLBinaryArchive> wa) {
                    [wa addComputePipelineFunctionsWithDescriptor:cd error:nil];
                });
            }
        }
        a->build_us = (now_ns() - t) / 1000;
        if (!pipeline) {
            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
            return 0;
        }
        a->handle = hand_out(pipeline);
        a->ok = 1;
    }
    return 0;
}

// 12: a render pipeline: kind 1, a vertex and a fragment program; kind 2, a
// mesh and a fragment program (no object stage); kind 3, a vertex, a
// geometry and a fragment program, through the converter's geometry
// emulation (the vertex program as an object function, the geometry
// program as a mesh function). `fragment` may be 0 (depth only). Formats are MTLPixelFormat values; each `blend` word packs
// one target's state: enabled (bit 0), source and destination factors and
// operation for colour (bits 1-5, 6-10, 11-13) and alpha (14-18, 19-23,
// 24-26), and the MTLColorWriteMask (27-30). `topology` is the input
// MTLPrimitiveTopologyClass of a vertex pipeline. `threads` returns a mesh
// program's thread-group size; for kind 3, the vertices an object thread
// group runs (whole triangles whose outputs fit the payload), the input
// triangles a mesh thread group takes and the geometry program's instances.
// A vertex input of an input layout: the converter's name for it (the
// semantic in lower case and its index), MTLVertexFormat, byte offset, the
// title's vertex buffer slot, per instance, instance step rate.
struct vertex_input { char name[40]; u64 format, offset, slot, instanced, step_rate; };
struct graphics_args {
    u64 kind, first, first_len, geometry, geometry_len, fragment, fragment_len;
    u64 colors[8], depth, stencil, samples, alpha_to_coverage, topology, blend[8];
    u64 inputs;
    struct vertex_input input[16];
    u64 ok, handle, threads[3], convert_us, build_us;
    char err[256];
};
static NTSTATUS make_graphics(void *p)
{
    struct graphics_args *a = p;
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        long vertex_output = 0;
        id<MTLFunction> first = a->kind == 3
            ? convert_as(a->first, a->first_len, EMULATED_VERTEX, &vertex_output, 0, a->err, sizeof(a->err), NULL)
            : convert(a->first, a->first_len, a->err, sizeof(a->err), &json);
        id<MTLFunction> geometry = first && a->kind == 3
            ? convert_as(a->geometry, a->geometry_len, EMULATED_GEOMETRY, &vertex_output, 0, a->err, sizeof(a->err), &json)
            : nil;
        // Dual-source blending: the first target's blending reads the
        // second source (MTLBlendFactorSource1Color to
        // OneMinusSource1Alpha, 15 to 18).
        static const int factors_at[] = {1, 6, 14, 19};
        int dual = 0;
        for (int i = 0; i < 4 && (a->blend[0] & 1); i++) {
            u64 factor = a->blend[0] >> factors_at[i] & 31;
            dual |= factor >= 15 && factor <= 18;
        }
        id<MTLFunction> fragment = first && (a->kind != 3 || geometry) && a->fragment
            ? convert_as(a->fragment, a->fragment_len, PLAIN, NULL, dual, a->err, sizeof(a->err), NULL) : nil;
        a->convert_us = (now_ns() - t) / 1000;
        if (!first || (a->kind == 3 && !geometry) || (a->fragment && !fragment)) return 0;
            t = now_ns();
            NSError *error = nil;
            id<MTLRenderPipelineState> pipeline = nil;
            void (^targets)(MTLRenderPipelineColorAttachmentDescriptorArray *) = ^(MTLRenderPipelineColorAttachmentDescriptorArray *colors) {
                for (int i = 0; i < 8; i++) {
                    if (!a->colors[i]) continue;
                    MTLRenderPipelineColorAttachmentDescriptor *c = colors[i];
                    u64 b = a->blend[i];
                    c.pixelFormat = (MTLPixelFormat)a->colors[i];
                    c.blendingEnabled = b & 1;
                    c.sourceRGBBlendFactor = (MTLBlendFactor)(b >> 1 & 31);
                    c.destinationRGBBlendFactor = (MTLBlendFactor)(b >> 6 & 31);
                    c.rgbBlendOperation = (MTLBlendOperation)(b >> 11 & 7);
                    c.sourceAlphaBlendFactor = (MTLBlendFactor)(b >> 14 & 31);
                    c.destinationAlphaBlendFactor = (MTLBlendFactor)(b >> 19 & 31);
                    c.alphaBlendOperation = (MTLBlendOperation)(b >> 24 & 7);
                    c.writeMask = (MTLColorWriteMask)(b >> 27 & 15);
                }
            };
            if (a->kind == 1) {
                MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                d.vertexFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                d.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)a->topology;
                d.vertexBuffers[0].mutability = MTLMutabilityImmutable;
                d.vertexBuffers[1].mutability = MTLMutabilityImmutable;
                d.vertexBuffers[2].mutability = MTLMutabilityImmutable;
                d.fragmentBuffers[0].mutability = MTLMutabilityImmutable;
                d.fragmentBuffers[1].mutability = MTLMutabilityImmutable;
                d.fragmentBuffers[2].mutability = MTLMutabilityImmutable;
                // An input layout: Metal's vertex fetch, the converter's
                // stage-in attributes from 11, the title's slot s at buffer
                // 6 + s, strides given with each draw's buffers.
                if (a->inputs) {
                    MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
                    for (u64 i = 0; i < a->inputs && i < 16; i++) {
                        const struct vertex_input *e = &a->input[i];
                        char name[41];
                        memcpy(name, e->name, 40);
                        name[40] = 0;
                        long index = vertex_input_index(json, name);
                        if (index < 0) continue;
                        MTLVertexAttributeDescriptor *at = v.attributes[11 + index];
                        at.format = (MTLVertexFormat)e->format;
                        at.offset = e->offset;
                        at.bufferIndex = 6 + e->slot;
                        MTLVertexBufferLayoutDescriptor *l = v.layouts[6 + e->slot];
                        l.stride = MTLBufferLayoutStrideDynamic;
                        if (!e->instanced) {
                            l.stepFunction = MTLVertexStepFunctionPerVertex;
                        } else if (e->step_rate) {
                            l.stepFunction = MTLVertexStepFunctionPerInstance;
                            l.stepRate = e->step_rate;
                        } else {
                            l.stepFunction = MTLVertexStepFunctionConstant;
                            l.stepRate = 0;
                        }
                    }
                    d.vertexDescriptor = v;
                }
                pipeline = with_archive(^id(NSArray<id<MTLBinaryArchive>> *archives) {
                    d.binaryArchives = archives;
                    return [device newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                });
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = [device newRenderPipelineStateWithDescriptor:d error:&error];
                    if (pipeline) {
                        enqueue_archive_add(^(id<MTLBinaryArchive> wa) {
                            [wa addRenderPipelineFunctionsWithDescriptor:d error:nil];
                        });
                    }
                }
            } else if (a->kind == 2) {
                three(json, "num_threads", a->threads);
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                d.meshFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                u64 threads = a->threads[0] * (a->threads[1] ? a->threads[1] : 1) * (a->threads[2] ? a->threads[2] : 1);
                if (threads) {
                    d.maxTotalThreadsPerMeshThreadgroup = threads;
                    if ((threads & 31) == 0) {
                        d.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = YES;
                    }
                }
                d.meshBuffers[0].mutability = MTLMutabilityImmutable;
                d.meshBuffers[1].mutability = MTLMutabilityImmutable;
                d.meshBuffers[2].mutability = MTLMutabilityImmutable;
                d.fragmentBuffers[0].mutability = MTLMutabilityImmutable;
                d.fragmentBuffers[1].mutability = MTLMutabilityImmutable;
                d.fragmentBuffers[2].mutability = MTLMutabilityImmutable;
                pipeline = with_archive(^id(NSArray<id<MTLBinaryArchive>> *archives) {
                    d.binaryArchives = archives;
                    return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                });
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
                    if (pipeline) {
                        enqueue_archive_add(^(id<MTLBinaryArchive> wa) {
                            [wa addMeshRenderPipelineFunctionsWithDescriptor:d error:nil];
                        });
                    }
                }
            } else if (a->kind == 3) {
                long payload = number(json, "max_payload_size_in_bytes", 0);
                long prims = number(json, "max_input_primitives_per_mesh_threadgroup", 0);
                if (vertex_output <= 0 || payload <= 0 || prims <= 0) {
                    SAY(a->err, "geometry emulation sizes: vertex output %ld, payload %ld, primitives %ld", vertex_output, payload, prims);
                    return 0;
                }
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                d.objectFunction = first;
                d.meshFunction = geometry;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                d.objectBuffers[0].mutability = MTLMutabilityImmutable;
                d.objectBuffers[1].mutability = MTLMutabilityImmutable;
                d.objectBuffers[2].mutability = MTLMutabilityImmutable;
                d.objectBuffers[5].mutability = MTLMutabilityImmutable;
                d.meshBuffers[0].mutability = MTLMutabilityImmutable;
                d.meshBuffers[1].mutability = MTLMutabilityImmutable;
                d.meshBuffers[2].mutability = MTLMutabilityImmutable;
                d.meshBuffers[5].mutability = MTLMutabilityImmutable;
                d.fragmentBuffers[0].mutability = MTLMutabilityImmutable;
                d.fragmentBuffers[1].mutability = MTLMutabilityImmutable;
                d.fragmentBuffers[2].mutability = MTLMutabilityImmutable;
                pipeline = with_archive(^id(NSArray<id<MTLBinaryArchive>> *archives) {
                    d.binaryArchives = archives;
                    return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                });
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
                    if (pipeline) {
                        enqueue_archive_add(^(id<MTLBinaryArchive> wa) {
                            [wa addMeshRenderPipelineFunctionsWithDescriptor:d error:nil];
                        });
                    }
                }
                // Whole triangles: as many as the payload holds and an
                // object thread group runs.
                long most = pipeline ? (long)pipeline.maxTotalThreadsPerObjectThreadgroup : 0;
                long vertices = payload / vertex_output / 3 * 3;
                if (vertices > most / 3 * 3) vertices = most / 3 * 3;
                if (pipeline && vertices < 3) {
                    SAY(a->err, "geometry emulation: a %ld-byte vertex leaves no triangle in %ld payload bytes", vertex_output, payload);
                    return 0;
                }
                a->threads[0] = (u64)vertices;
                a->threads[1] = (u64)prims;
                a->threads[2] = (u64)number(json, "instance_count", 1);
            } else {
                SAY(a->err, "graphics kind %llu unknown", a->kind);
                return 0;
            }
            a->build_us = (now_ns() - t) / 1000;
            if (!pipeline) {
                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                return 0;
            }
            a->handle = hand_out(pipeline);
            a->ok = 1;
        }
    return 0;
}

// 13: a depth-stencil state. Compares are MTLCompareFunction values, the
// stencil operations MTLStencilOperation values (front, then back face:
// fail, depth fail, pass, compare).
struct depth_args { u64 compare, write, stencil, front[4], back[4], read_mask, write_mask, ok, handle; };
static NTSTATUS make_depth(void *p)
{
    struct depth_args *a = p;
    @autoreleasepool {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = (MTLCompareFunction)a->compare;
        d.depthWriteEnabled = a->write != 0;
        if (a->stencil) {
            MTLStencilDescriptor *faces[2] = {[MTLStencilDescriptor new], [MTLStencilDescriptor new]};
            const u64 *ops[2] = {a->front, a->back};
            for (int f = 0; f < 2; f++) {
                faces[f].stencilFailureOperation = (MTLStencilOperation)ops[f][0];
                faces[f].depthFailureOperation = (MTLStencilOperation)ops[f][1];
                faces[f].depthStencilPassOperation = (MTLStencilOperation)ops[f][2];
                faces[f].stencilCompareFunction = (MTLCompareFunction)ops[f][3];
                faces[f].readMask = (uint32_t)a->read_mask;
                faces[f].writeMask = (uint32_t)a->write_mask;
            }
            d.frontFaceStencil = faces[0];
            d.backFaceStencil = faces[1];
        }
        id<MTLDepthStencilState> state = [device newDepthStencilStateWithDescriptor:d];
        if (!state) return 0;
        a->handle = hand_out(state);
        a->ok = 1;
    }
    return 0;
}

// The command stream: 64-bit words, each command a header word (kind in
// bits 0-15, its length in words, header included, in bits 16-31) and its
// operands. Kinds (crates/mix_gpu/src/metal/stream.rs keeps the same):
enum {
    K_DISPATCH = 1,  // pipeline, resource heap, sampler heap, tlab address, tlab bytes, groups x y z, threads x y z
    K_BARRIER = 2,   // earlier writes are visible; optional 1 ends the compute encoder
    K_COPY = 3,      // source buffer, source offset, destination buffer, destination offset, bytes
    K_FILL = 4,      // buffer, offset, bytes, byte value
    K_PASS = 5,      // a render pass: 8 colours (texture, level | slice << 16, load | store << 8,
                     // clear red | green << 32, clear blue | alpha << 32, as float bits), depth
                     // (texture, level | slice << 16, load | store << 8, clear depth bits), stencil
                     // (texture, level | slice << 16, load | store << 8, clear value), width,
                     // height, samples, layers. Load: 0 load, 1 clear, 2 don't care. Store: 0
                     // store, 1 don't care.
    K_END_PASS = 6,  // (nothing)
    K_RENDER_PIPELINE = 7, // pipeline, depth-stencil state (0: none)
    K_RASTER = 8,    // cull, winding, fill, depth bias, slope, clamp (float bits), depth clip mode
    K_VIEWPORTS = 9, // count, then x | y << 32, width | height << 32, near | far << 32 (float bits) each
    K_SCISSORS = 10, // count, then x | y << 32, width | height << 32 each
    K_BLEND_COLOR = 11, // red | green << 32, blue | alpha << 32 (float bits)
    K_STENCIL_REF = 12, // front, back
    K_ARGS = 13,     // stage (0 vertex, 1 fragment, 2 mesh, 3 object), tlab address, tlab bytes, resource heap, sampler heap
    K_DRAW = 14,     // primitive, vertex start, vertex count, instances, base instance
    K_DRAW_INDEXED = 15, // primitive, index count, index type (0 16-bit, 1 32-bit), index buffer,
                     // index offset, instances, base vertex, base instance
    K_DRAW_MESH = 16, // groups x y z, threads per mesh group x y z
    K_UPLOAD = 17,   // buffer, offset, row bytes, image bytes, texture, level, slice, x, y, z, width, height, depth
    K_DOWNLOAD = 18, // texture, level, slice, x, y, z, width, height, depth, buffer, offset, row bytes, image bytes
    K_DRAW_GEOMETRY = 19, // through a kind 3 pipeline: index type (0 none, 1 16-bit, 2 32-bit), index
                     // buffer GPU address, count, instances, first vertex or index, base vertex,
                     // base instance, vertices per object group, triangles per mesh group, instances
                     // of the geometry program
    K_COPY_TEXTURE = 20, // source texture, slice, level, x, y, z, width, height, depth, destination
                     // texture, slice, level, x, y, z
    K_VERTEX_BUFFERS = 22, // count, then per buffer: the title's slot, buffer, offset, stride
    K_INDIRECT = 21, // ExecuteIndirect of one argument: kind (0 draw, 1 indexed draw, 2 dispatch, 3 mesh
                     // dispatch), records buffer, offset, stride, most records, count buffer (0: none),
                     // offset, the most groups in x; then a draw's primitive, an indexed draw's primitive,
                     // index type (0 16-bit, 1 32-bit), index buffer and offset, a dispatch's pipeline,
                     // resource heap, sampler heap, tlab address, tlab bytes, threads x y z, a mesh
                     // dispatch's threads x y z (16 operands in all)
    K_SYNC_DEPTH = 23, // mode (0 u16->d, 1 d->u16, 2 u32->d, 3 d->u32, 4 u8->s, 5 s->u8), src tex, dst tex, w, h
    K_AMBIENT = 24, // pass (0 keep..6 hold), uav tex, srv tex, sky tex, gx, gy, gz, const_ptr, const_len
    K_CLEAR_UAV = 25, // mode (0 buf, 1..9 tex), handle, p2, p3, p4, v0|v1, v2|v3
    K_EXPAND_RECTS_INDIRECT = 26, // slot, src_buf, src_off, stride, max_rects, elems_len, elems...
    K_COPY_DEPTH_PLANE = 28, // same operands as K_COPY_TEXTURE
    K_PROBE_CLAMPED_MESH = 27, // output buffer, records to capture
};
// Header bit 32 on K_BARRIER (macbox-gdk 8dd23d1, their K_BARRIER_NO_IND): a
// texture-only barrier, which cannot make an indirect command's argument
// buffer visible, so the clamp look-ahead may batch across it while the
// barrier itself still executes at its exact stream position. Set by
// crates/mix_gpu/src/metal/stream.rs (`barrier_no_indirect`).
static const u64 K_BARRIER_NO_IND = 1ull << 32;

// The pipeline an encoder created at word `at` will first run. Read ahead
// because a label set after encoding starts is merged into the old one, not
// replaced, so an encoder is named once, when it is created.
static u64 first_pipeline(const u64 *w, u64 at, u64 words, int render)
{
    for (u64 i = at; i < words;) {
        u64 h = w[i], k = h & 0xffff, l = (h >> 16) & 0xffff;
        if (l == 0 || i + l > words) return 0;
        const u64 *o = w + i + 1;
        if (render) {
            if (k == K_RENDER_PIPELINE && l == 3) return o[0];
            if (k == K_END_PASS) return 0;
        } else if (k == K_DISPATCH && l == 12) {
            return o[0];
        } else if (k == K_INDIRECT && l == 17 && o[0] == 2) {
            return o[8];
        } else if (k == K_PASS || k == K_END_PASS) {
            return 0;
        }
        i += l;
    }
    return 0;
}

// Indirect records are clamped on the GPU before they run, as the D3D12
// path clamps them (src/indirect-clamp.hlsl, the same rules): vertex and
// index counts to 2^24, instances to 2^26 vertex instances, groups to
// `widest` a dimension (65,535 past that, as D3D12's limit has it) and 2^20
// a dispatch, mesh dispatches one-dimensional, and a budget of 2^27 vertex
// instances or threads per command buffer past which records run empty.
// Records past
// the count run empty too. The clamped records go to the command buffer's
// scratch, 20 bytes each (a budget word first); indirect draws are clamped
// before their render pass, so that nothing comes between its draws.
static const char *CLAMP_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "static uint clamped(device const uint *a, device uint *d, uint kind, uint widest, uint vertices) {\n"
    "    if (kind <= 1 || kind >= 4) {\n"
    "        uint indexed = (kind == 1 || kind == 5) ? 1u : 0u;\n"
    "        uint count = min(a[0], 1u << 24);\n"
    "        uint instances = min(a[1], (1u << 26) / max(count, 1u));\n"
    "        d[0] = count; d[1] = instances; d[2] = a[2]; d[3] = a[3]; d[4] = indexed ? a[4] : 0;\n"
    "        if (kind >= 4) {\n"
    "            uint gx = (count && instances && vertices) ? (count + vertices - 1u) / vertices : 0u;\n"
    "            d[5] = gx; d[6] = gx ? instances : 0u; d[7] = gx ? 1u : 0u;\n"
    "        }\n"
    "        return count * instances;\n"
    "    }\n"
    "    uint3 g = uint3(a[0], a[1], a[2]);\n"
    "    if (kind == 2) {\n"
    "        g = uint3(g.x <= widest ? g.x : 65535u, g.y <= widest ? g.y : 65535u, g.z <= widest ? g.z : 65535u);\n"
    "        if ((g.y != 0 && g.x > (1u << 20) / g.y) || (g.z != 0 && g.x * g.y > (1u << 20) / g.z)) g = uint3(0);\n"
    "    } else {\n"
    "        // Mesh dispatches: the console's are one-dimensional, so only x\n"
    "        // counts; a title's (x, 0, 0) record is x groups, not none.\n"
    "        g = uint3(min(g.x, 65535u), 1u, 1u);\n"
    "    }\n"
    "    d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = 0; d[4] = 0;\n"
    "    return g.x * g.y * g.z * (kind == 2 ? 64u : 128u);\n"
    "}\n"
    "struct ClampJob {\n"
    "    ulong in_gpu;\n"
    "    ulong count_gpu;\n"
    "    uint out_off, kind, stride, records, counted, widest, vertices, _pad;\n"
    "};\n"
    "kernel void clamp_batch(device const ClampJob *jobs [[buffer(0)]], device atomic_uint *budget [[buffer(1)]],\n"
    "                        device uchar *dest_base [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],\n"
    "                        uint lane [[thread_index_in_threadgroup]]) {\n"
    "    ClampJob r = jobs[tg];\n"
    "    device const uchar *args = (device const uchar *)r.in_gpu;\n"
    "    device const uint *count = (device const uint *)r.count_gpu;\n"
    "    device uint *dest = (device uint *)(dest_base + r.out_off);\n"
    "    threadgroup uint costs[64];\n"
    "    uint walked = r.counted ? min(r.records, count[0]) : r.records;\n"
    "    uint words = r.kind >= 4 ? 8u : 5u;\n"
    "    for (uint tile = 0; tile < (r.records + 63) / 64; tile++) {\n"
    "        uint record = tile * 64 + lane;\n"
    "        device uint *d = dest + record * words;\n"
    "        uint cost = 0;\n"
    "        if (record < walked) cost = clamped((device const uint *)(args + record * r.stride), d, r.kind, r.widest, r.vertices);\n"
    "        else if (record < r.records) {\n"
    "            for (uint j = 0; j < words; j++) d[j] = 0;\n"
    "        }\n"
    "        costs[lane] = cost;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lane == 0 && tile * 64 < walked) {\n"
    "            uint used = atomic_load_explicit(budget, memory_order_relaxed);\n"
    "            uint left = (1u << 27) - min(used, 1u << 27);\n"
    "            uint spent = 0;\n"
    "            for (uint i = 0; i < 64; i++) {\n"
    "                if (costs[i] > left) { costs[i] = 0xffffffffu; left = 0; } else { left -= costs[i]; spent += costs[i]; }\n"
    "            }\n"
    "            if (spent) atomic_fetch_add_explicit(budget, spent, memory_order_relaxed);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (costs[lane] == 0xffffffffu) {\n"
    "            d[0] = 0;\n"
    "            if (r.kind >= 4) { d[5] = 0; d[6] = 0; d[7] = 0; }\n"
    "        }\n"
    "    }\n"
    "}\n";

// Compute kernels that sync a depth/stencil texture with its compute-writable twin
// (matching crates/mix_gpu/src/twin.rs, including the 16-bit 0x37800080 scale).
// Apple Silicon forbids compute `access::write` on depth/stencil pixel formats, so
// twin -> depth/stencil copies go through a scratch buffer + MTLBlitCommandEncoder
// (with `u16_to_f32_buf` converting R16_UINT -> float32 for upgraded D16 -> Depth32Float).
static const char *SYNC_DEPTH_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void u16_to_f32_buf(texture2d<uint, access::read> s [[texture(0)]], device float *d [[buffer(0)]], constant uint &stride [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < s.get_width() && p.y < s.get_height()) d[p.y * stride + p.x] = float(s.read(p).x) * as_type<float>(0x37800080u);\n"
    "}\n"
    "kernel void depth_to_u16(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(uint(saturate(s.read(p).x) * 65535.0f + 0.5f), 0, 0, 0), p);\n"
    "}\n"
    "kernel void depth_to_u32(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(as_type<uint>(s.read(p).x), 0, 0, 0), p);\n"
    "}\n"
    "kernel void u8_copy(texture2d<uint, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(s.read(p).x, 0, 0, 0), p);\n"
    "}\n";

static id<MTLComputePipelineState> sync_depth_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[4];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:SYNC_DEPTH_SOURCE] options:nil error:&e];
        static NSString *names[4] = {@"u16_to_f32_buf", @"depth_to_u16", @"depth_to_u32", @"u8_copy"};
        for (int i = 0; i < 4; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "mix_metal: sync_depth[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 4 ? made[mode] : nil;
}

// Per-submission scratch rings: buffers a submission writes its indirect-
// command clamp jobs, TLAB arguments, expanded rectangle lists and depth-sync
// images into. They must outlive the GPU's run of that submission, so a slot
// is only reused once `serials[i] <= done_serial`. They are buffers of the
// device that are not in the residency set and that no budget of ours counted,
// which is why run jd-17 held 3,061 MiB outside the set: every one of the 96
// slots could grow to the largest submission ever seen and stay there.
//
// They are bounded now (`MIX_METAL_SCRATCH_MB`, 512 MiB together): a slot
// takes the size of the submission that needed it (rounded up to 64 KiB), the
// smallest idle slot that fits is reused, the largest idle slot is replaced
// rather than a ring of the largest size ever seen kept, and a slot no
// submission has used for `MIX_METAL_SCRATCH_IDLE` submissions (600) is
// let go. The frame line reports what they hold (`scratch_mib`).
#define SCRATCH_SLOTS 32   /* indirect-command scratch, TLAB arguments */
#define RECT_SLOTS 16      /* expanded rectangle lists */
#define DEPTH_SLOTS 16     /* depth-sync images */
static u64 scratch_serial[SCRATCH_SLOTS], tlab_serial[SCRATCH_SLOTS];
static __strong id<MTLBuffer> scratch_buf[SCRATCH_SLOTS], tlab_buf[SCRATCH_SLOTS];
static u64 rect_ring_serial[RECT_SLOTS], depth_ring_serial[DEPTH_SLOTS];
static __strong id<MTLBuffer> rect_ring_buf[RECT_SLOTS], depth_ring_buf[DEPTH_SLOTS];
static u64 scratch_live;   // bytes the rings hold, under `submit_lock`

static u64 scratch_env(const char *name, u64 fallback)
{
    const char *v = getenv(name);
    return v ? strtoull(v, NULL, 10) : fallback;
}

/// The bytes the scratch rings may hold together (`MIX_METAL_SCRATCH_MB`,
/// 64 MiB on <32 GB Macs else 512 MiB; `0` no budget).
static u64 scratch_budget_bytes(void)
{
    static u64 v;
    static int done;
    if (!done) { done = 1; v = scratch_env("MIX_METAL_SCRATCH_MB", small_mac() ? 128 : 512) << 20; }
    return v;
}

/// The submissions a scratch slot may go unused before it is let go
/// (`MIX_METAL_SCRATCH_IDLE`, 180 on <32 GB Macs else 600; `0` never).
static u64 scratch_idle_submissions(void)
{
    static u64 v;
    static int done;
    if (!done) { done = 1; v = scratch_env("MIX_METAL_SCRATCH_IDLE", small_mac() ? 180 : 600); }
    return v;
}

/// Lets go of a ring slot's buffer, giving its bytes back to the rings' budget.
static void scratch_slot_clear(__strong id<MTLBuffer> *ring, u64 *serials, int i)
{
    if (!ring[i]) return;
    u64 length = ring[i].length;
    ring[i] = nil;
    serials[i] = 0;
    scratch_live -= length < scratch_live ? length : scratch_live;
}

/// The bytes the per-submission scratch rings hold now.
static u64 scratch_ring_bytes(void)
{
    return scratch_live;
}

/// Lets go of scratch ring slots no submission has used for a while, then of
/// the largest idle slots while the rings hold more than their budget. Runs
/// under `submit_lock`, where the slots are written, with `done_serial` the
/// last submission the GPU has finished.
static void scratch_trim(u64 now, u64 done_serial)
{
    u64 idle = scratch_idle_submissions();
    if (idle) {
        for (int i = 0; i < SCRATCH_SLOTS; i++) {
            if (scratch_buf[i] && scratch_serial[i] && scratch_serial[i] <= done_serial && now - scratch_serial[i] >= idle)
                scratch_slot_clear(scratch_buf, scratch_serial, i);
            if (tlab_buf[i] && tlab_serial[i] && tlab_serial[i] <= done_serial && now - tlab_serial[i] >= idle)
                scratch_slot_clear(tlab_buf, tlab_serial, i);
        }
        for (int i = 0; i < RECT_SLOTS; i++) {
            if (rect_ring_buf[i] && rect_ring_serial[i] && rect_ring_serial[i] <= done_serial && now - rect_ring_serial[i] >= idle)
                scratch_slot_clear(rect_ring_buf, rect_ring_serial, i);
            if (depth_ring_buf[i] && depth_ring_serial[i] && depth_ring_serial[i] <= done_serial && now - depth_ring_serial[i] >= idle)
                scratch_slot_clear(depth_ring_buf, depth_ring_serial, i);
        }
    }
    u64 budget = scratch_budget_bytes();
    while (budget && scratch_live > budget) {
        // The largest idle slot goes first: it gives the most room back.
        __strong id<MTLBuffer> *rb = nil;
        u64 *rs = nil;
        int victim = -1;
        u64 biggest = 0;
        int n = SCRATCH_SLOTS;
        for (int k = 0; k < 2 * n; k++) {
            int i = k % n;
            __strong id<MTLBuffer> *ring = k < n ? scratch_buf : tlab_buf;
            u64 *serials = k < n ? scratch_serial : tlab_serial;
            if (!ring[i] || serials[i] > done_serial || ring[i].length <= biggest) continue;
            rb = ring;
            rs = serials;
            victim = i;
            biggest = ring[i].length;
        }
        n = RECT_SLOTS;
        for (int k = 0; k < 2 * n; k++) {
            int i = k % n;
            __strong id<MTLBuffer> *ring = k < n ? rect_ring_buf : depth_ring_buf;
            u64 *serials = k < n ? rect_ring_serial : depth_ring_serial;
            if (!ring[i] || serials[i] > done_serial || ring[i].length <= biggest) continue;
            rb = ring;
            rs = serials;
            victim = i;
            biggest = ring[i].length;
        }
        if (victim < 0) break;
        scratch_slot_clear(rb, rs, victim);
    }
}

/// A slot's buffer of at least `bytes` (`shared` 1: the CPU writes it, else a
/// private one the GPU writes), or a new one of the size the submission needs:
/// the smallest idle slot that fits, else the largest idle slot replaced, else
/// a free slot. Never overwrites a buffer the GPU may still be reading.
static id<MTLBuffer> acquire_scratch(
    __strong id<MTLBuffer> *ring, u64 *serials, int cap_slots,
    u64 bytes, u64 done_serial, int shared, int *out_slot)
{
    *out_slot = -1;
    int best = -1;
    for (int i = 0; i < cap_slots; i++) {
        if (!ring[i] || serials[i] > done_serial || ring[i].length < bytes) continue;
        if (best < 0 || ring[i].length < ring[best].length) best = i;
    }
    if (best >= 0) {
        serials[best] = 0;   // this submission's, until its serial is assigned
        *out_slot = best;
        return ring[best];
    }
    u64 want = (bytes + 65535ull) & ~65535ull;
    if (want < (1ull << 20)) want = 1ull << 20;
    // Over the rings' budget: the largest idle slot goes, so one burst does
    // not pin the largest size it needed for the run.
    u64 budget = scratch_budget_bytes();
    while (budget && scratch_live + want > budget) {
        int victim = -1;
        u64 biggest = 0;
        for (int i = 0; i < cap_slots; i++) {
            if (!ring[i] || serials[i] > done_serial || ring[i].length <= biggest) continue;
            victim = i;
            biggest = ring[i].length;
        }
        if (victim < 0) break;
        scratch_slot_clear(ring, serials, victim);
    }
    MTLResourceOptions options = (shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)
        | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> next = [device newBufferWithLength:want options:options];
    if (!next) return nil;
    int victim = -1;
    u64 biggest = 0;
    for (int i = 0; i < cap_slots; i++) {
        if (!ring[i] || serials[i] > done_serial || ring[i].length <= biggest) continue;
        victim = i;
        biggest = ring[i].length;
    }
    if (victim < 0) {
        for (int i = 0; i < cap_slots; i++) {
            if (!ring[i]) { victim = i; break; }
        }
    }
    if (victim >= 0) {
        scratch_slot_clear(ring, serials, victim);
        ring[victim] = next;
        serials[victim] = 0;
        scratch_live += want;
        *out_slot = victim;
    }
    // No slot free (the GPU is a ring's worth of submissions behind): the
    // buffer is not kept, and the submission's completion handler holds it
    // until the GPU has run it.
    return next;
}

// Serial-ring pool of private scratch MTLBuffers (never overwritten while in-flight on GPU).
static id<MTLBuffer> acquire_private_scratch(
    __strong id<MTLBuffer> *ring, u64 *serials, int cap_slots,
    u64 bytes, u64 done_serial, int *out_slot)
{
    return acquire_scratch(ring, serials, cap_slots, bytes, done_serial, 0, out_slot);
}

// Compute kernels for ClearUnorderedAccessViewUint / Float (buffers & 2D/2DArray/3D textures).
static const char *CLEAR_UAV_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct ClearUavArgs { uint4 v; uint x0; uint y0; uint w; uint h; uint slices; uint channels; uint z0; uint _pad; };\n"
    "kernel void clear_buf_u32(device uint *dst [[buffer(0)]], constant ClearUavArgs &a [[buffer(1)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < a.w) { uint ch = max(a.channels, 1u); dst[id] = a.v[id % ch]; }\n"
    "}\n"
    "kernel void clear_tex2d_f(texture2d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_u(texture2d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_i(texture2d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2da_f(texture2d_array<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_u(texture2d_array<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_i(texture2d_array<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex3d_f(texture3d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_u(texture3d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_i(texture3d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void scale_tex3d_f(texture3d<float, access::read_write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) { uint3 c = uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z); d.write(d.read(c) * as_type<float>(a.v.x), c); }\n"
    "}\n"
    // Inline buffer copy/fill, one `uint` a thread: `MIX_METAL_INLINE_COPY`.
    "kernel void inline_copy_u32(const device uint *src [[buffer(0)]], device uint *dst [[buffer(1)]], constant uint &n [[buffer(2)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < n) dst[id] = src[id];\n"
    "}\n"
    "kernel void inline_fill_u32(device uint *dst [[buffer(0)]], constant uint2 &a [[buffer(1)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < a.x) dst[id] = a.y;\n"
    "}\n";

struct clear_uav_args { uint32_t v[4]; uint32_t x0, y0, w, h, slices, channels, z0, _pad; };

enum { CLEAR_UAV_PIPES = 13, CLEAR_UAV_INLINE_COPY = 11, CLEAR_UAV_INLINE_FILL = 12 };

static id<MTLComputePipelineState> clear_uav_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[CLEAR_UAV_PIPES];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLEAR_UAV_SOURCE] options:nil error:&e];
        static NSString *names[CLEAR_UAV_PIPES] = {
            @"clear_buf_u32",
            @"clear_tex2d_f", @"clear_tex2d_u", @"clear_tex2d_i",
            @"clear_tex2da_f", @"clear_tex2da_u", @"clear_tex2da_i",
            @"clear_tex3d_f", @"clear_tex3d_u", @"clear_tex3d_i",
            @"scale_tex3d_f",
            @"inline_copy_u32", @"inline_fill_u32"
        };
        for (int i = 0; i < CLEAR_UAV_PIPES; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "mix_metal: clear_uav[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < CLEAR_UAV_PIPES ? made[mode] : nil;
}

// `MIX_METAL_INLINE_COPY=1`: a small 4-byte-aligned buffer copy or fill that
// overlaps nothing runs as one tiny kernel inside the compute encoder that is
// already open, instead of closing it, opening a blit encoder and opening
// another compute encoder. Each of those two switches drains the fence both
// ways, so a title that copies a constant buffer between two dispatches pays
// two encoder ends and two `waitForFence:`s for a 200-byte copy. Off by
// default; the blit path is unchanged when it is off.
#define INLINE_COPY_MAX (256ull << 10)
static int inline_copy_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("MIX_METAL_INLINE_COPY");
        on = (v && v[0] && strcmp(v, "0") != 0) ? 1 : 0;
        if (on) fprintf(stderr, "mix_metal: inline copy/fill on (<= %llu KiB, compute encoder)\n", INLINE_COPY_MAX >> 10);
    }
    return on;
}

// Compute kernels for GPU-side indirect RECTANGLE_LIST vertex expansion (3 corners -> 6 triangle vertices).
static const char *EXPAND_RECTS_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct RectExpandParams {\n"
    "    uint stride; uint max_rects; uint elems_len; uint indexed; uint src_verts;\n"
    "    uint elem_off[16]; uint elem_kind[16]; uint elem_n[16];\n"
    "};\n"
    "struct RectRewriteParams { uint max_rects; uint is_indexed; };\n"
    "static inline uint elem_bytes(uint k) { return k == 0 ? 4u : ((k == 1 || k == 2 || k == 4) ? 2u : 1u); }\n"
    "static inline float read_comp(const device uchar *p, uint k) {\n"
    "    if (k == 0) { uint u = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24); return as_type<float>(u); }\n"
    "    if (k == 1) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(as_type<half>(u)); }\n"
    "    if (k == 2) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(u) / 65535.0f; }\n"
    "    if (k == 3) { return float(p[0]) / 255.0f; }\n"
    "    if (k == 4) { short s = as_type<short>(ushort(uint(p[0]) | (uint(p[1]) << 8))); return max(float(s) / 32767.0f, -1.0f); }\n"
    "    char s = as_type<char>(p[0]); return max(float(s) / 127.0f, -1.0f);\n"
    "}\n"
    "static inline void write_comp(device uchar *p, uint k, float v) {\n"
    "    if (k == 0) { uint u = as_type<uint>(v); p[0]=u&255; p[1]=(u>>8)&255; p[2]=(u>>16)&255; p[3]=(u>>24)&255; }\n"
    "    else if (k == 1) { ushort u = as_type<ushort>(half(v)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 2) { ushort u = ushort(rint(clamp(v, 0.0f, 1.0f) * 65535.0f)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 3) { p[0] = uchar(rint(clamp(v, 0.0f, 1.0f) * 255.0f)); }\n"
    "    else if (k == 4) { ushort u = as_type<ushort>(short(rint(clamp(v, -1.0f, 1.0f) * 32767.0f))); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else { p[0] = as_type<uchar>(char(rint(clamp(v, -1.0f, 1.0f) * 127.0f))); }\n"
    "}\n"
    "static inline uint fetch_index(const device uchar *ib, uint idx, uint indexed, int base_v, uint max_v) {\n"
    "    uint raw = (indexed == 2u)\n"
    "        ? (uint(ib[idx*4u]) | (uint(ib[idx*4u+1u]) << 8) | (uint(ib[idx*4u+2u]) << 16) | (uint(ib[idx*4u+3u]) << 24))\n"
    "        : (uint(ib[idx*2u]) | (uint(ib[idx*2u+1u]) << 8));\n"
    "    int v = int(raw) + base_v;\n"
    "    return uint(clamp(v, 0, max(int(max_v) - 1, 0)));\n"
    "}\n"
    "kernel void expand_rects_indirect(\n"
    "    const device uint *args [[buffer(0)]],\n"
    "    const device uchar *src [[buffer(1)]],\n"
    "    device uchar *dst [[buffer(2)]],\n"
    "    constant RectExpandParams &p [[buffer(3)]],\n"
    "    const device uchar *ib [[buffer(4)]],\n"
    "    uint rid [[thread_position_in_grid]]\n"
    ") {\n"
    "    uint rects = min(args[0] / 3u, p.max_rects);\n"
    "    if (rid >= rects || p.stride == 0 || p.src_verts == 0) return;\n"
    "    uint start_i = args[2];\n"
    "    uint v0, v1, v2;\n"
    "    if (p.indexed == 0u) {\n"
    "        uint last = p.src_verts - 1u;\n"
    "        v0 = min(start_i + rid * 3u, last);\n"
    "        v1 = min(v0 + 1u, last);\n"
    "        v2 = min(v0 + 2u, last);\n"
    "    } else {\n"
    "        int bv = as_type<int>(args[3]);\n"
    "        v0 = fetch_index(ib, start_i + rid * 3u, p.indexed, bv, p.src_verts);\n"
    "        v1 = fetch_index(ib, start_i + rid * 3u + 1u, p.indexed, bv, p.src_verts);\n"
    "        v2 = fetch_index(ib, start_i + rid * 3u + 2u, p.indexed, bv, p.src_verts);\n"
    "    }\n"
    "    uint s0 = v0 * p.stride;\n"
    "    uint s1 = v1 * p.stride;\n"
    "    uint s2 = v2 * p.stride;\n"
    "    uint right = 1u;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        if (k <= 1u && n >= 2u && off + 2u * eb <= p.stride) {\n"
    "            float2 q0 = float2(read_comp(src + s0 + off, k), read_comp(src + s0 + off + eb, k));\n"
    "            float2 q1 = float2(read_comp(src + s1 + off, k), read_comp(src + s1 + off + eb, k));\n"
    "            float2 q2 = float2(read_comp(src + s2 + off, k), read_comp(src + s2 + off + eb, k));\n"
    "            float d0 = abs(dot(q1 - q0, q2 - q0));\n"
    "            float d1 = abs(dot(q0 - q1, q2 - q1));\n"
    "            float d2 = abs(dot(q0 - q2, q1 - q2));\n"
    "            right = (d0 <= d1 && d0 <= d2) ? 0u : ((d1 <= d2) ? 1u : 2u);\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "    uint a = (right + 2u) % 3u, b = (right + 1u) % 3u;\n"
    "    uint sv[3] = { s0, s1, s2 };\n"
    "    uint map[6] = { 0u, 1u, 2u, a, b, a };\n"
    "    uint db = rid * 6u * p.stride;\n"
    "    for (uint slot = 0; slot < 6u; slot++) {\n"
    "        uint sp = sv[map[slot]], dp = db + slot * p.stride;\n"
    "        for (uint i = 0; i < p.stride; i++) dst[dp + i] = src[sp + i];\n"
    "    }\n"
    "    uint d5 = db + 5u * p.stride;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        uint inside = (off < p.stride) ? ((p.stride - off) / eb) : 0u;\n"
    "        uint cnt = min(n, inside);\n"
    "        for (uint c = 0; c < cnt; c++) {\n"
    "            uint co = off + c * eb;\n"
    "            float va = read_comp(src + sv[a] + co, k);\n"
    "            float vb = read_comp(src + sv[b] + co, k);\n"
    "            float vr = read_comp(src + sv[right] + co, k);\n"
    "            write_comp(dst + d5 + co, k, va + vb - vr);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void rewrite_rect_indirect(device uint *args [[buffer(0)]], constant RectRewriteParams &rw [[buffer(1)]]) {\n"
    "    uint rects = min(args[0] / 3u, rw.max_rects);\n"
    "    args[0] = rects * 6u;\n"
    "    args[2] = 0u;\n"
    "    if (rw.is_indexed != 0u) args[3] = args[4];\n"
    "}\n";

struct rect_expand_params {
    uint32_t stride, max_rects, elems_len, indexed, src_verts;
    uint32_t elem_off[16], elem_kind[16], elem_n[16];
};
struct rect_rewrite_params { uint32_t max_rects, is_indexed; };

static id<MTLComputePipelineState> expand_rects_pipeline(int rewrite)
{
    static id<MTLComputePipelineState> made[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:EXPAND_RECTS_SOURCE] options:nil error:&e];
        static NSString *names[2] = {@"expand_rects_indirect", @"rewrite_rect_indirect"};
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "mix_metal: expand_rects[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return made[rewrite ? 1 : 0];
}

// Compute kernels for MIX_AMBIENT=estimate (exact MSL mirror of ambient_estimate_set.rs::SOURCE).
static const char *AMBIENT_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "constant uint CX = 64u, CY = 36u, CELLS = 2304u, PX = 160u, PY = 90u, FLOOR_AT = 2u * 2304u + 1u;\n"
    "constant float AMBIENT_RAD[12] = {\n"
    "    0.20412415f, 0.35355339f, 0.45643546f, 0.54006172f,\n"
    "    0.61237244f, 0.67700320f, 0.73598007f, 0.79056942f,\n"
    "    0.84162541f, 0.88975652f, 0.93541435f, 0.97894501f\n"
    "};\n"
    "struct AmbientSet {\n"
    "    float level; float strength; float radius; float near_z;\n"
    "    float tan_y; float follow; float most; uint width;\n"
    "    uint height; uint flat; float air; uint slices;\n"
    "    float jump; float fresh; float dt; float held;\n"
    "    float mean_part; float turn; float least_part; float most_part;\n"
    "    float sky_gain; float sky_least; float sky_power; float floor_r;\n"
    "    float floor_g; float floor_b; uint sky_width; uint sky_height;\n"
    "    float reflect_least;\n"
    "};\n"
    "static inline float luma(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }\n"
    "static inline bool fin3(float3 c) { return all((as_type<uint3>(c) & 0x7f800000u) != 0x7f800000u); }\n"
    "static inline float3 clean3(float3 c) { return fin3(c) ? c : float3(0.0f); }\n"
    "static inline float seen_z(texture2d<float, access::read> depth, int2 p, int2 max_p, float near_z) {\n"
    "    int2 c = clamp(p, int2(0, 0), max_p);\n"
    "    return min(near_z / max(depth.read(uint2(c)).x, 1e-7f), 1000.0f);\n"
    "}\n"
    "static inline float3 seen_fast(texture2d<float, access::read> depth, int2 p, int2 max_p,\n"
    "                               float2 half_size, float2 proj_scale, float near_z) {\n"
    "    float z = seen_z(depth, p, max_p, near_z);\n"
    "    return float3((float2(p) - half_size) * proj_scale * z, z);\n"
    "}\n"
    "static inline float3 seen(texture2d<float, access::read> depth, int2 p, float2 size, float near_z, float tan_y) {\n"
    "    int2 c = clamp(p, int2(0, 0), int2(size) - 1);\n"
    "    float d = depth.read(uint2(c)).x;\n"
    "    float z = min(near_z / max(d, 1e-7f), 1000.0f);\n"
    "    float2 ndc = (float2(p) + 0.5f) / size * 2.0f - 1.0f;\n"
    "    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);\n"
    "}\n"
    "static inline float3 unpack9995(uint v) {\n"
    "    return float3(v & 511u, (v >> 9u) & 511u, (v >> 18u) & 511u) * exp2(float(v >> 27u) - 24.0f);\n"
    "}\n"
    "static inline uint pack9995(float3 c) {\n"
    "    c = clamp(c, 0.0f, 65408.0f);\n"
    "    float top = max(c.x, max(c.y, c.z));\n"
    "    int e = clamp(int(floor(log2(max(top, 1e-9f)))) + 16, 0, 31);\n"
    "    float scale = exp2(float(24 - e));\n"
    "    if (top * scale >= 511.5f) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }\n"
    "    uint3 m = min(uint3(c * scale + 0.5f), uint3(511u));\n"
    "    return m.x | (m.y << 9u) | (m.z << 18u) | (uint(e) << 27u);\n"
    "}\n"
    "kernel void ambient_keep(device float4 *cells [[buffer(0)]], constant AmbientSet &s [[buffer(2)]],\n"
    "                         texture2d<float, access::read> radiance [[texture(1)]], uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= CX || at.y >= CY) return;\n"
    "    float3 sum = float3(0.0f);\n"
    "    for (uint y = 0; y < 5; y++)\n"
    "        for (uint x = 0; x < 5; x++) {\n"
    "            uint2 p = uint2((float2(at) + (float2(x, y) + 0.5f) / 5.0f) * float2(s.width, s.height) / float2(CX, CY));\n"
    "            p = min(p, uint2(s.width - 1, s.height - 1));\n"
    "            float3 c = radiance.read(p).xyz;\n"
    "            bool sane = fin3(c) && c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f && c.x < 65100.0f && c.y < 65100.0f && c.z < 65100.0f;\n"
    "            if (!sane) c = float3(0.0f);\n"
    "            sum += c / max(1.0f, luma(c) / 20.0f);\n"
    "        }\n"
    "    cells[at.y * CX + at.x] = float4(sum / 25.0f, 1.0f);\n"
    "}\n"
    "kernel void ambient_mean(device float4 *cells [[buffer(0)]], constant AmbientSet &s [[buffer(2)]],\n"
    "                         texture2d<float, access::read> sky [[texture(2)]], uint lid [[thread_index_in_threadgroup]]) {\n"
    "    threadgroup float3 partial[256];\n"
    "    float3 local = float3(0.0f);\n"
    "    for (uint i = lid; i < CELLS; i += 256u) local += cells[i].xyz;\n"
    "    partial[lid] = local;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint stride = 128u; stride > 0u; stride >>= 1u) {\n"
    "        if (lid < stride) partial[lid] += partial[lid + stride];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    threadgroup float3 sky_partial[64];\n"
    "    bool do_sky = (s.sky_gain > 0.0f && s.sky_width > 0 && s.sky_height > 0);\n"
    "    if (do_sky && lid < 64u) {\n"
    "        const uint N = 8u;\n"
    "        uint x = lid & 7u, y = lid >> 3u;\n"
    "        uint2 sp = uint2((x * 2u + 1u) * s.sky_width / (N * 2u), (y * 2u + 1u) * s.sky_height / (N * 2u));\n"
    "        sky_partial[lid] = clamp(clean3(sky.read(sp).xyz), 0.0f, 8.0f);\n"
    "    }\n"
    "    if (do_sky) {\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint stride = 32u; stride > 0u; stride >>= 1u) {\n"
    "            if (lid < stride) sky_partial[lid] += sky_partial[lid + stride];\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    if (lid != 0u) return;\n"
    "    float4 was = cells[CELLS];\n"
    "    if (!fin3(was.xyz) || !fin3(float3(was.w))) was = float4(0.0f);\n"
    "    float3 mean = clean3(partial[0] / float(CELLS));\n"
    "    float a = max(luma(mean), 1e-5f), b = max(luma(was.xyz), 1e-5f);\n"
    "    bool jumped = s.jump > 0.0f && max(a / b, b / a) > s.jump;\n"
    "    float age = 0.001f;\n"
    "    if (was.w > 0.0f && !jumped) { age = was.w + s.dt; mean = mix(was.xyz, mean, s.follow); }\n"
    "    cells[CELLS] = float4(mean, age);\n"
    "    float3 least_light = float3(s.floor_r, s.floor_g, s.floor_b);\n"
    "    if (do_sky) {\n"
    "        float3 dome = sky_partial[0] / 64.0f;\n"
    "        float m = luma(dome);\n"
    "        const float3 NIGHT = float3(0.6f, 0.75f, 1.0f);\n"
    "        float3 hue = mix(NIGHT, mix(float3(1.0f), dome / max(m, 1e-6f), 0.5f), saturate(m / 0.05f));\n"
    "        least_light = hue * (s.sky_gain * pow(max(m, 0.0f), s.sky_power) + s.sky_least);\n"
    "    }\n"
    "    cells[FLOOR_AT] = float4(clean3(least_light), 1.0f);\n"
    "}\n"
    "kernel void ambient_place(device float4 *cells [[buffer(0)]], constant AmbientSet &s [[buffer(2)]],\n"
    "                          texture2d<float, access::read> depth [[texture(1)]], uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= CX || at.y >= CY) return;\n"
    "    float2 size = float2(s.width, s.height);\n"
    "    float3 p = seen(depth, int2((float2(at) + 0.5f) * size / float2(CX, CY)), size, s.near_z, s.tan_y);\n"
    "    cells[CELLS + 1u + at.y * CX + at.x] = float4(p, p.z * p.z);\n"
    "}\n"
    "kernel void ambient_gather(device const float4 *cells [[buffer(0)]], device float4 *points [[buffer(1)]],\n"
    "                           constant AmbientSet &s [[buffer(2)]], texture2d<float, access::read> depth [[texture(1)]],\n"
    "                           uint2 at [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {\n"
    "    bool in_bounds = (at.x < PX && at.y < PY);\n"
    "    float3 p = float3(0.0f);\n"
    "    float r2 = 0.25f;\n"
    "    if (in_bounds) {\n"
    "        float2 size = float2(s.width, s.height);\n"
    "        p = seen(depth, int2((float2(at) + 0.5f) * size / float2(PX, PY)), size, s.near_z, s.tan_y);\n"
    "        r2 = 0.25f + 0.0025f * p.z * p.z;\n"
    "    }\n"
    "    float whole = 0.0f;\n"
    "    float3 toward = float3(0.0f), light = float3(0.0f), red = float3(0.0f), green = float3(0.0f), blue = float3(0.0f);\n"
    "    threadgroup float4 tpos[64];\n"
    "    threadgroup float4 tcol[64];\n"
    "    for (uint base = 0u; base < CELLS; base += 64u) {\n"
    "        tpos[lid]       = cells[CELLS + 1u + base + lid];\n"
    "        tcol[lid]       = cells[base + lid];\n"
    "        tpos[lid + 32u] = cells[CELLS + 1u + base + lid + 32u];\n"
    "        tcol[lid + 32u] = cells[base + lid + 32u];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (in_bounds) {\n"
    "            for (uint j = 0u; j < 64u; j++) {\n"
    "                float4 c = tpos[j];\n"
    "                float3 L = tcol[j].xyz;\n"
    "                float3 d = c.xyz - p;\n"
    "                float dd = dot(d, d);\n"
    "                float w = c.w / (dd + r2);\n"
    "                float3 dir = d * rsqrt(dd + 0.25f * r2);\n"
    "                whole += w; toward += w * dir; light += w * L;\n"
    "                red += w * L.x * dir; green += w * L.y * dir; blue += w * L.z * dir;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (!in_bounds) return;\n"
    "    whole = max(whole, 1e-6f); light /= whole; toward /= whole;\n"
    "    uint at0 = (at.y * PX + at.x) * 3u;\n"
    "    points[at0]      = float4(red / whole - light.x * toward, light.x);\n"
    "    points[at0 + 1u] = float4(green / whole - light.y * toward, light.y);\n"
    "    points[at0 + 2u] = float4(blue / whole - light.z * toward, light.z);\n"
    "}\n"
    "kernel void ambient_raise(device const float4 *cells [[buffer(0)]], device const float4 *points [[buffer(1)]],\n"
    "                          constant AmbientSet &s [[buffer(2)]], texture2d<uint, access::read_write> light [[texture(0)]],\n"
    "                          texture2d<float, access::read> depth [[texture(1)]], uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= s.width || at.y >= s.height) return;\n"
    "    float2 size = float2(s.width, s.height);\n"
    "    int2 max_p = int2(s.width - 1u, s.height - 1u);\n"
    "    int2 p = int2(at);\n"
    "    float4 around = cells[CELLS];\n"
    "    float3 found = around.xyz * s.level;\n"
    "    float open = 1.0f;\n"
    "    if (s.flat == 0u) {\n"
    "        float2 half_size = 0.5f * size - 0.5f;\n"
    "        float py_scale = 2.0f * s.tan_y / size.y;\n"
    "        float2 proj_scale = float2(py_scale, -py_scale);\n"
    "        float3 c = seen_fast(depth, p, max_p, half_size, proj_scale, s.near_z);\n"
    "        float3 l = seen_fast(depth, p + int2(-1, 0), max_p, half_size, proj_scale, s.near_z);\n"
    "        float3 r = seen_fast(depth, p + int2(1, 0), max_p, half_size, proj_scale, s.near_z);\n"
    "        float3 u = seen_fast(depth, p + int2(0, -1), max_p, half_size, proj_scale, s.near_z);\n"
    "        float3 d = seen_fast(depth, p + int2(0, 1), max_p, half_size, proj_scale, s.near_z);\n"
    "        float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;\n"
    "        float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;\n"
    "        float3 n = normalize(cross(dy, dx) + float3(0.0f, 0.0f, -1e-9f));\n"
    "        if (dot(n, c) > 0.0f) n = -n;\n"
    "        float inv_cz = 1.0f / c.z;\n"
    "        float px = min(s.radius * inv_cz / py_scale, 128.0f);\n"
    "        float noise = fract(52.9829189f * fract(dot(float2(p), float2(0.06711056f, 0.00583715f))));\n"
    "        if (s.strength > 0.0f && px >= 1.5f && c.z < 400.0f) {\n"
    "            const float rot_c = -0.73736888f, rot_s = 0.67549029f;\n"
    "            float ca;\n"
    "            float sa = sincos(noise * 6.2831853f, ca);\n"
    "            float inv_r2 = 1.0f / (s.radius * s.radius);\n"
    "            float bias = 0.004f * c.z + 0.005f;\n"
    "            float shut = 0.0f;\n"
    "            for (int i = 0; i < 8; i++) {\n"
    "                float2 o = float2(ca, sa) * (AMBIENT_RAD[i] * px);\n"
    "                float3 v = seen_fast(depth, p + int2(round(o)), max_p, half_size, proj_scale, s.near_z) - c;\n"
    "                float vv = dot(v, v);\n"
    "                float over = dot(v, n) - bias;\n"
    "                shut += max(over, 0.0f) * rsqrt(vv + 1e-6f) * saturate(1.0f - vv * inv_r2);\n"
    "                float nca = ca * rot_c - sa * rot_s;\n"
    "                sa = ca * rot_s + sa * rot_c;\n"
    "                ca = nca;\n"
    "            }\n"
    "            open = saturate(1.0f - s.strength * (2.0f / 8.0f) * shut);\n"
    "        }\n"
    "        float2 cell_scale = size / float2(PX, PY);\n"
    "        float2 g = (float2(p) + 0.5f) * (float2(PX, PY) / size) - 0.5f + (noise - 0.5f) * 0.5f;\n"
    "        int2 g0 = int2(floor(g));\n"
    "        float2 f = g - float2(g0);\n"
    "        float4 sr = float4(0.0f), sg = float4(0.0f), sb = float4(0.0f);\n"
    "        float sum = 0.0f;\n"
    "        for (int k = 0; k < 4; k++) {\n"
    "            int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX - 1, PY - 1));\n"
    "            float z = seen_z(depth, int2((float2(q) + 0.5f) * cell_scale), max_p, s.near_z);\n"
    "            float bx = (k & 1) != 0 ? f.x : 1.0f - f.x;\n"
    "            float by = (k >> 1) != 0 ? f.y : 1.0f - f.y;\n"
    "            float w = (bx * by + 1e-3f) / (0.02f + abs(z - c.z) * inv_cz);\n"
    "            uint at0 = uint(q.y * int(PX) + q.x) * 3u;\n"
    "            sr += w * points[at0]; sg += w * points[at0 + 1u]; sb += w * points[at0 + 2u]; sum += w;\n"
    "        }\n"
    "        float inv_sum = 1.0f / sum;\n"
    "        float3 all = float3(sr.w, sg.w, sb.w) * inv_sum;\n"
    "        float3 lit = all + s.turn * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) * inv_sum;\n"
    "        lit = clamp(lit, s.least_part * all, s.most_part * all);\n"
    "        found = mix(lit, around.xyz, s.mean_part) * s.level * open;\n"
    "    }\n"
    "    found = max(found, cells[FLOOR_AT].xyz * open);\n"
    "    float3 written = found;\n"
    "    if (s.most > 0.0f) {\n"
    "        float3 was = unpack9995(light.read(at).x);\n"
    "        float bound = s.most;\n"
    "        if (s.fresh > 0.0f) bound = mix(1.0f, s.most, saturate(around.w / s.fresh));\n"
    "        float top = max(luma(found) * bound, 1e-6f);\n"
    "        was *= min(1.0f, top / max(luma(was), 1e-6f));\n"
    "        written = max(was, found);\n"
    "    }\n"
    "    if (!fin3(written)) written = clean3(cells[FLOOR_AT].xyz);\n"
    "    light.write(uint4(pack9995(written), 0u, 0u, 0u), at);\n"
    "}\n"
    "kernel void ambient_air(device const float4 *cells [[buffer(0)]], device const float4 *points [[buffer(1)]],\n"
    "                        constant AmbientSet &s [[buffer(2)]], texture3d<float, access::read_write> scattered [[texture(0)]],\n"
    "                        uint3 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= s.width || at.y >= s.height || at.z >= s.slices) return;\n"
    "    uint2 q = min(uint2((float2(at.xy) + 0.5f) / float2(s.width, s.height) * float2(PX, PY)), uint2(PX - 1u, PY - 1u));\n"
    "    uint at0 = (q.y * PX + q.x) * 3u;\n"
    "    float3 seen_there = float3(points[at0].w, points[at0 + 1u].w, points[at0 + 2u].w);\n"
    "    float away = float(at.z) / float(s.slices);\n"
    "    float cap = s.air * max(mix(luma(cells[CELLS].xyz), luma(seen_there), away), luma(cells[FLOOR_AT].xyz));\n"
    "    float4 c = scattered.read(at);\n"
    "    float has = luma(c.xyz);\n"
    "    if (!fin3(c.xyz)) scattered.write(float4(0.0f, 0.0f, 0.0f, c.w), at);\n"
    "    else if (has > cap && fin3(float3(cap))) scattered.write(float4(c.xyz * (cap / has), c.w), at);\n"
    "}\n"
    "kernel void ambient_hold(device const float4 *cells [[buffer(0)]], device const float4 *points [[buffer(1)]],\n"
    "                         constant AmbientSet &s [[buffer(2)]], texture2d<uint, access::read_write> light [[texture(0)]],\n"
    "                         uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= s.width || at.y >= s.height) return;\n"
    "    uint2 q = min(uint2((float2(at) + 0.5f) / float2(s.width, s.height) * float2(PX, PY)), uint2(PX - 1u, PY - 1u));\n"
    "    uint at0 = (q.y * PX + q.x) * 3u;\n"
    "    float3 seen_there = float3(points[at0].w, points[at0 + 1u].w, points[at0 + 2u].w);\n"
    "    float cap = max(luma(mix(seen_there, cells[CELLS].xyz, s.mean_part)) * s.level, luma(cells[FLOOR_AT].xyz)) * s.held;\n"
    "    float3 there = unpack9995(light.read(at).x);\n"
    "    float has = luma(there);\n"
    "    if (!fin3(float3(cap))) return;\n"
    "    if (has > cap) {\n"
    "        light.write(uint4(pack9995(there * (cap / has)), 0u, 0u, 0u), at);\n"
    "    } else if (s.reflect_least > 0.0f) {\n"
    "        float3 around = mix(seen_there, cells[CELLS].xyz, s.mean_part) * s.level;\n"
    "        if (luma(around) < luma(cells[FLOOR_AT].xyz)) around = cells[FLOOR_AT].xyz;\n"
    "        float3 least = around * s.reflect_least;\n"
    "        if (has < luma(least)) light.write(uint4(pack9995(least), 0u, 0u, 0u), at);\n"
    "    }\n"
    "}\n";

static id<MTLComputePipelineState> ambient_pipeline(u64 pass)
{
    static id<MTLComputePipelineState> made[7];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        ambient_cells = [device newBufferWithLength:(2 * 2304 + 2) * 16 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        ambient_points = [device newBufferWithLength:160 * 90 * 48 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (ambient_cells) memset(ambient_cells.contents, 0, ambient_cells.length);
        if (ambient_points) memset(ambient_points.contents, 0, ambient_points.length);
        NSError *e = nil;
        // IEEE math: under fast math the compiler may assume no NaN/inf and
        // fold away the sanity tests, so one bad radiance texel poisoned the
        // running mean and every texel the raise writes (a black frame).
        MTLCompileOptions *ao = [MTLCompileOptions new];
        ao.fastMathEnabled = NO;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:AMBIENT_SOURCE] options:ao error:&e];
        if (!l) fprintf(stderr, "mix_metal: ambient library failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        static NSString *names[7] = {@"ambient_keep", @"ambient_mean", @"ambient_place", @"ambient_gather", @"ambient_raise", @"ambient_air", @"ambient_hold"};
        for (int i = 0; i < 7; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "mix_metal: ambient[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return pass < 7 ? made[pass] : nil;
}

static id<MTLComputePipelineState> clamp_batch_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLAMP_SOURCE] options:nil error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"clamp_batch"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "mix_metal: indirect clamp did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return made;
}

struct clamp_job {
    u64 in_gpu;
    u64 count_gpu;
    uint32_t out_off, kind, stride, records, counted, widest, vertices, _pad;
};
_Static_assert(sizeof(struct clamp_job) == 48, "clamp_job must match MSL ClampJob (48 bytes)");

// Dispatches `n_jobs` clamp_job entries written at `scratch + jobs_off`.
static void dispatch_clamp_batch(id<MTLComputeCommandEncoder> compute, id<MTLBuffer> scratch, u64 jobs_off, u64 n_jobs)
{
    id<MTLComputePipelineState> p = clamp_batch_pipeline();
    if (!p || !scratch || !n_jobs) return;
    [compute setComputePipelineState:p];
    [compute setBuffer:scratch offset:jobs_off atIndex:0];
    [compute setBuffer:scratch offset:0 atIndex:1];
    [compute setBuffer:scratch offset:0 atIndex:2];
    [compute dispatchThreadgroups:MTLSizeMake(n_jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// What the converter's emulated stages read at buffer 5 (object and mesh).
struct __attribute__((packed)) draw_info {
    uint16_t index_type;
    uint8_t topology, threads_per_patch;
    uint16_t primitives_per_mesh_group, object_group_vertices, mesh_group_primitives;
    uint16_t geometry_instances, patches_per_object_group, control_points;
    uint64_t index_buffer;
};
_Static_assert(sizeof(struct draw_info) == 24, "the converter's draw info is 24 bytes");

static float as_float(u64 bits)
{
    uint32_t b = (uint32_t)bits;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

// Whether an integer pixel format's channels are signed, and how wide each
// is; 0 for a format that isn't an integer colour format.
static int integer_channels(MTLPixelFormat f, int *is_signed, int bits[4])
{
    int b;
    switch (f) {
    case MTLPixelFormatR8Uint: case MTLPixelFormatRG8Uint: case MTLPixelFormatRGBA8Uint: b = 8; *is_signed = 0; break;
    case MTLPixelFormatR8Sint: case MTLPixelFormatRG8Sint: case MTLPixelFormatRGBA8Sint: b = 8; *is_signed = 1; break;
    case MTLPixelFormatR16Uint: case MTLPixelFormatRG16Uint: case MTLPixelFormatRGBA16Uint: b = 16; *is_signed = 0; break;
    case MTLPixelFormatR16Sint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRGBA16Sint: b = 16; *is_signed = 1; break;
    case MTLPixelFormatR32Uint: case MTLPixelFormatRG32Uint: case MTLPixelFormatRGBA32Uint: b = 32; *is_signed = 0; break;
    case MTLPixelFormatR32Sint: case MTLPixelFormatRG32Sint: case MTLPixelFormatRGBA32Sint: b = 32; *is_signed = 1; break;
    case MTLPixelFormatRGB10A2Uint:
        *is_signed = 0; bits[0] = bits[1] = bits[2] = 10; bits[3] = 2;
        return 1;
    default:
        return 0;
    }
    bits[0] = bits[1] = bits[2] = bits[3] = b;
    return 1;
}

// A float clear value for an integer channel, as the double Metal is given:
// the closest value in the channel's range, ties to even, NaN as 0 (D3D11.3
// functional spec 5.2.3.1, 3.2.2 and 5.2.3.3; `int_clear.rs` on the Rust
// side). Given the raw floats, the conversion seen here (x86_64 under
// Rosetta) truncates fractions and wraps or saturates out-of-range values by
// format: -1 cleared a UINT32 target to all ones, +inf a SINT32 target to its
// minimum. The rounding uses floor, so it doesn't depend on the thread's
// rounding mode.
static double integer_clear_value(float v, int is_signed, int bits)
{
    double hi = is_signed ? ldexp(1.0, bits - 1) - 1.0 : ldexp(1.0, bits) - 1.0;
    double lo = is_signed ? -ldexp(1.0, bits - 1) : 0.0;
    if (isnan(v)) return 0.0;
    if (isinf(v)) return v > 0 ? hi : lo;
    double f = floor((double)v), d = (double)v - f; // exact for any float
    double r = d > 0.5 ? f + 1.0 : d < 0.5 ? f : (fmod(f, 2.0) == 0.0 ? f : f + 1.0);
    return r < lo ? lo : r > hi ? hi : r;
}

// The stages a fence or barrier waits for or covers in a render pass.
static const MTLRenderStages ALL_RENDER = MTLRenderStageVertex | MTLRenderStageFragment | MTLRenderStageObject | MTLRenderStageMesh;

// Report the first few command buffers that caused GPU errors (not the victims
// of an earlier fault, code 1).
static void report_error(id<MTLCommandBuffer> done, u64 serial)
{
    static _Atomic u64 said, said_code1;
    NSError *e = done.error;
    if (e.code == 1) {
        if (atomic_fetch_add(&said_code1, 1) >= 4) return;
    } else if (atomic_fetch_add(&said, 1) >= 10) {
        return;
    }
    say_memory("a GPU error");
    fprintf(stderr, "mix_metal: command buffer %llu failed: code %ld, %s\n", serial, (long)e.code,
            e.localizedDescription.UTF8String ?: "?");
}

// 7: encodes one stream into one command buffer and commits it. `serial`
// gets the number the completion word reaches when the GPU has finished it.
// `bad` names the word where decoding stopped, when it did.
struct submit_args { u64 stream, words, ok, serial, bad, cb_handle; };
struct begin_submit_args { u64 ok, handle, serial; };

static NTSTATUS begin_submit(void *p)
{
    struct begin_submit_args *a = p;
    @autoreleasepool {
        if (!queue) return 0;
        pthread_mutex_lock(&submit_lock);
        u64 serial = ++last_serial;
        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
        if (!cb) {
            --last_serial;
            pthread_mutex_unlock(&submit_lock);
            return 0;
        }
        [cb enqueue];
        if (serial > 1) [cb encodeWaitForEvent:chain_event value:serial - 1];
        pthread_mutex_unlock(&submit_lock);
        a->handle = hand_out(cb);
        a->serial = serial;
        a->ok = 1;
    }
    return 0;
}

// `MIX_METAL_IMP_CACHE=1`: the four MTLComputeCommandEncoder methods a
// dispatch calls and the indirect draw methods of a render pass are looked up
// once per encoder class with `methodForSelector:` and then called through the
// IMP, so encoding a frame stops paying an `objc_msgSend` class lookup on each
// one. Off by default; an unresolved IMP means the message send, so the switch
// only changes the calls it resolved (macbox-gdk 78666b3 and abc9ac6).
static int imp_cache = -1;
static int imp_cache_on(void)
{
    if (imp_cache < 0) {
        const char *v = getenv("MIX_METAL_IMP_CACHE");
        imp_cache = (v && v[0] && strcmp(v, "0") != 0) ? 1 : 0;
        if (imp_cache) fprintf(stderr, "mix_metal: IMP cache on (compute dispatch and indirect draw)\n");
    }
    return imp_cache;
}

static void (*fn_c_pipe)(id, SEL, id<MTLComputePipelineState>);
static void (*fn_c_boff)(id, SEL, NSUInteger, NSUInteger);
static void (*fn_c_disp)(id, SEL, MTLSize, MTLSize);
static void (*fn_c_idisp)(id, SEL, id<MTLBuffer>, NSUInteger, MTLSize);

/// Resolves the compute encoder's IMPs for its class the first time one is
/// needed, and again only if a later encoder is of another class.
static void compute_imp_resolve(id<MTLComputeCommandEncoder> enc)
{
    static Class cached = Nil;
    if (!imp_cache_on()) return;
    if (fn_c_pipe && object_getClass((id)enc) == cached) return;
    cached = object_getClass((id)enc);
    fn_c_pipe = (void (*)(id, SEL, id<MTLComputePipelineState>))[(id)enc methodForSelector:@selector(setComputePipelineState:)];
    fn_c_boff = (void (*)(id, SEL, NSUInteger, NSUInteger))[(id)enc methodForSelector:@selector(setBufferOffset:atIndex:)];
    fn_c_disp = (void (*)(id, SEL, MTLSize, MTLSize))[(id)enc methodForSelector:@selector(dispatchThreadgroups:threadsPerThreadgroup:)];
    fn_c_idisp = (void (*)(id, SEL, id<MTLBuffer>, NSUInteger, MTLSize))[(id)enc
        methodForSelector:@selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:)];
}

static NTSTATUS submit(void *p)
{
    static _Thread_local int submit_qos_set = 0;
    if (!submit_qos_set) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        submit_qos_set = 1;
    }
    struct submit_args *a = p;
    @autoreleasepool {
        const u64 *w = (const u64 *)(uintptr_t)a->stream;
        // The label look-ahead's own copy: cases below shadow `w` with a local.
        const u64 *stream = w;
        u64 stream_words = a->words;
        int st_on = stats_enabled();
        u64 ts0 = st_on ? now_ns() : 0;
        // Pre-scan outside `submit_lock` to size pooled scratch/TLAB buffers.
        u64 indirect = 0, scratch_bytes = 16, tlab_bytes = 0;
        u64 rect_expands = 0, rect_scratch_bytes = 0, sync_depth_max_bytes = 0, sync_depth_run_bytes = 0;
        const u64 SYNC_DEPTH_BATCH_CAP = 16ull << 20;
        for (u64 i = 0; i < a->words;) {
            u64 h = w[i], k = h & 0xffff, l = (h >> 16) & 0xffff;
            if (l == 0) break;
            if (k != K_SYNC_DEPTH) sync_depth_run_bytes = 0;
            if (k == K_DISPATCH && l == 12) {
                tlab_bytes += (w[i + 5] + 15) & ~15ull;
            } else if (k == K_ARGS && l == 6) {
                tlab_bytes += (w[i + 3] + 15) & ~15ull;
            } else if (k == K_INDIRECT && l == 17) {
                indirect++;
                u64 rec_bytes = w[i + 1] >= 4 ? 32 : 20;
                scratch_bytes += ((w[i + 5] * rec_bytes + 15) & ~15ull) + sizeof(struct clamp_job);
                if (w[i + 1] == 2) tlab_bytes += (w[i + 13] + 15) & ~15ull;
            } else if (k == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                rect_expands++;
                u64 out_b = w[i + 5] * 6ull * (w[i + 4] & 0xffffffffu);
                rect_scratch_bytes += (out_b + 15) & ~15ull;
            } else if (k == K_COPY_DEPTH_PLANE && l == 16) {
                u64 row = (w[i + 7] * 4 + 255) & ~255ull;
                u64 bytes = row * w[i + 8] * w[i + 9];
                if (bytes > sync_depth_max_bytes) sync_depth_max_bytes = bytes;
                sync_depth_run_bytes = 0;
            } else if (k == K_SYNC_DEPTH && l == 6) {
                u64 smode = w[i + 1];
                if (smode == 0 || smode == 2 || smode == 4) {
                    u64 sw = w[i + 4], sh = w[i + 5];
                    u64 sbpp = (smode == 4) ? 1 : 4;
                    u64 sbpr = ((sw * sbpp) + 255ull) & ~255ull;
                    u64 sb = (sbpr * sh + 255ull) & ~255ull;
                    if (sb > sync_depth_max_bytes) sync_depth_max_bytes = sb;
                    if (sync_depth_run_bytes + sb <= SYNC_DEPTH_BATCH_CAP) {
                        sync_depth_run_bytes += sb;
                    } else {
                        sync_depth_run_bytes = sb;
                    }
                    if (sync_depth_run_bytes > sync_depth_max_bytes) sync_depth_max_bytes = sync_depth_run_bytes;
                } else {
                    sync_depth_run_bytes = 0;
                }
            }
            i += l;
        }
        // Reserve serial, enqueue in FIFO order, chain on `chain_event`, and claim
        // scratch/TLAB ring slots under `submit_lock`, then unlock for encoding.
        // If `a->cb_handle` is provided (from `begin_submit`), adopt the pre-enqueued CB.
        id<MTLCommandBuffer> commands = a->cb_handle
            ? CFBridgingRelease((void *)(uintptr_t)a->cb_handle)
            : nil;
        pthread_mutex_lock(&submit_lock);
        u64 ts1 = st_on ? now_ns() : 0;
        u64 serial = 0;
        if (commands) {
            serial = a->serial;
        } else {
            serial = ++last_serial;
            commands = [queue commandBufferWithUnretainedReferences];
            [commands enqueue];
            if (serial > 1) [commands encodeWaitForEvent:chain_event value:serial - 1];
        }
        if (labels_enabled()) commands.label = [NSString stringWithFormat:@"cb#%llu", serial];
        id<MTLBuffer> scratch = nil;
        int scratch_slot = -1, rect_slot = -1, depth_slot = -1;
        u64 *clamped_at = NULL, scratch_used = 16, indirect_seen = 0;
        u64 last_mesh_offset = 0, last_mesh_records = 0;
        u64 done_serial = (indirect || tlab_bytes || rect_scratch_bytes || sync_depth_max_bytes || (scratch_live && (serial & 15) == 0))
            ? event.signaledValue : 0;
        if (done_serial) scratch_trim(last_serial, done_serial);
        id<MTLBuffer> rect_scratch = rect_scratch_bytes > 0
            ? acquire_scratch(rect_ring_buf, rect_ring_serial, RECT_SLOTS, rect_scratch_bytes, done_serial, 0, &rect_slot)
            : nil;
        id<MTLBuffer> depth_scratch = sync_depth_max_bytes > 0
            ? acquire_scratch(depth_ring_buf, depth_ring_serial, DEPTH_SLOTS, sync_depth_max_bytes, done_serial, 0, &depth_slot)
            : nil;
        if (indirect) {
            scratch = acquire_scratch(scratch_buf, scratch_serial, SCRATCH_SLOTS, scratch_bytes, done_serial, 1, &scratch_slot);
            if (scratch) memset(scratch.contents, 0, 16);
        }
        id<MTLBuffer> tlab = nil;
        uint8_t *tlab_ptr = NULL;
        u64 tlab_cap = 0, tlab_used = 0;
        int tlab_slot = -1;
        if (tlab_bytes) {
            u64 want = (tlab_bytes + 262143) & ~262143ull;
            tlab = acquire_scratch(tlab_buf, tlab_serial, SCRATCH_SLOTS, want, done_serial, 1, &tlab_slot);
            if (tlab) {
                tlab_ptr = (uint8_t *)tlab.contents;
                tlab_cap = tlab.length;
            }
        }
        if (scratch_slot >= 0) scratch_serial[scratch_slot] = serial;
        if (tlab_slot >= 0) tlab_serial[tlab_slot] = serial;
        if (rect_slot >= 0) rect_ring_serial[rect_slot] = serial;
        if (depth_slot >= 0) depth_ring_serial[depth_slot] = serial;
        pthread_mutex_unlock(&submit_lock);
        u64 *rect_offs = rect_expands ? calloc(rect_expands, sizeof(u64)) : NULL;
        u64 rect_scratch_used = 0, rect_seen = 0, rect_prepped = 0;
        if (indirect) clamped_at = calloc(indirect, sizeof(u64));
        id<MTLFence> local_fence = [device newFence];
        int has_prior_enc = 0;
        id<MTLComputeCommandEncoder> compute = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        id<MTLRenderCommandEncoder> render = nil;
        MTLRenderPassDescriptor *reused_pass = nil;
        uint32_t prev_color_mask = 0;
        int prev_has_depth = 0, prev_has_stencil = 0, prev_has_array = 0;
        id<MTLCounterSampleBuffer> pt_buf = pass_timing_enabled() ? pt_take() : nil;
        // Per encoder: where its programs start in the pairs below and how
        // many they are; the pairs are (pipeline handle, invocations).
        u64 *pt_at = pt_buf ? calloc(PT_ENCODERS, sizeof(u64)) : NULL;
        u64 *pt_ns = pt_buf ? calloc(PT_ENCODERS, sizeof(u64)) : NULL;
        u64 *pt_pk = pt_buf ? calloc(PT_PAIRS, sizeof(u64)) : NULL;
        u64 *pt_pc = pt_buf ? calloc(PT_PAIRS, sizeof(u64)) : NULL;
        u64 pt_n = 0, pt_used = 0;
        if (pt_buf && !(pt_at && pt_ns && pt_pk && pt_pc)) {
            pt_give(pt_buf);
            pt_buf = nil;
            free(pt_at); free(pt_ns); free(pt_pk); free(pt_pc);
            pt_at = pt_ns = pt_pk = pt_pc = NULL;
        }
        u64 cur_cpipe = 0, cur_ch0 = 0, cur_ch1 = 0;
        int cur_ctlab = 0, cur_rtlab[4] = {0, 0, 0, 0};
        u64 cur_ctlab_off = 0, cur_ctlab_len = 0;
        u64 cur_rtlab_off[4] = {0}, cur_rtlab_len[4] = {0};
        u64 cur_rpipe = 0, cur_rdstate = ~0ull, cur_rh[4][2] = {{0}};
        u64 cur_vb[16][3] = {{0}};
        u64 cur_raster[7] = {0}, cur_blend[2] = {0}, cur_sref[2] = {0};
        int cur_has_raster = 0, cur_has_blend = 0, cur_has_sref = 0;
        // `compute_dirty` is a 2-bit mask: bit 1 = buffers dirty, bit 2 = textures dirty (3 = both).
        u64 cur_nviewports = 0, cur_nscissors = 0;
        u64 cur_vp_raw[16 * 3], cur_sc_raw[16 * 2];
        int compute_dirty = 0, render_dirty = 0, rect_expanded_next = 0;
        // Concurrent compute encoders allow independent dispatches between
        // explicit K_BARRIERs to overlap across Apple Silicon GPU cores
        // (`MIX_METAL_SERIAL_COMPUTE=1` opts back into serial dispatch).
        static int serial_compute = -1;
        if (serial_compute < 0) {
            const char *v = getenv("MIX_METAL_SERIAL_COMPUTE");
            serial_compute = (v && strcmp(v, "1") == 0);
        }
        // A clamp batch leaves the compute encoder it ran in open: one buffer
        // barrier orders the indirect command processor's fetch of the clamped args
        // (see the clamp batch below), so a frame opens about half the compute
        // encoders it did when the batch ended and restarted one
        // (`MIX_METAL_CLAMP_RESTART=1` opts back into that end and restart).
        // `MIX_METAL_CLAMP_NO_RESTART=1`, the switch this began as before the
        // default was measured and turned on, still asks for the same thing: it
        // keeps the encoder open, which is now what happens anyway.
        static int clamp_restart = -1;
        if (clamp_restart < 0) {
            const char *v = getenv("MIX_METAL_CLAMP_RESTART");
            const char *keep = getenv("MIX_METAL_CLAMP_NO_RESTART");
            clamp_restart = (v && strcmp(v, "1") == 0) &&
                            !(keep && strcmp(keep, "1") == 0);
        }
        // A single-record, uncounted indirect compute dispatch has nothing for
        // the clamp batch to bound, so it dispatches straight from the title's
        // buffer (macbox-gdk 8dd23d1's MACBOX_METAL_DIRECT_INDIRECT_COMPUTE).
        // The port reads the same switch: with it on, `Stream::indirect` records
        // the barrier the clamp path used to emit before reading the arguments.
        static int direct_ind_c = -1;
        if (direct_ind_c < 0) {
            const char *v = getenv("MIX_METAL_DIRECT_INDIRECT_COMPUTE");
            direct_ind_c = (v && strcmp(v, "0") == 0) ? 0 : 1;
        }
        static id<MTLDepthStencilState> default_depth = nil;
        static dispatch_once_t default_depth_once;
        dispatch_once(&default_depth_once, ^{
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = MTLCompareFunctionAlways;
            dd.depthWriteEnabled = NO;
            default_depth = [device newDepthStencilStateWithDescriptor:dd];
        });
        u64 st_cenc = 0, st_renc = 0, st_benc = 0;
        u64 st_disp = 0, st_draw = 0, st_mesh = 0;
        u64 st_icb = 0, st_icc = 0, st_icu1 = 0, st_irb = 0, st_irc = 0;
        u64 st_bc = 0, st_br = 0, st_amb = 0, st_sdepth = 0, st_cuav = 0, st_rcom = 0;
        u64 st_icopy = 0, st_ifill = 0;
        u64 pass_w = 0, pass_h = 0;
        // The hazard localizer: which barrier-skip rules this run overrides.
        const int bmode = barrier_mode_get();
        static _Atomic int barrier_said;
        if (bmode && !atomic_exchange(&barrier_said, 1)) {
            fprintf(stderr,
                    "mix_metal: barrier localizer: every_dispatch=%d no_ro_skip=%d no_dirty_skip=%d "
                    "no_batch=%d (every barrier the port leaves out is encoded)\n",
                    (bmode & BARRIER_EVERY) != 0, (bmode & BARRIER_FORCE_RO) != 0,
                    (bmode & BARRIER_FORCE_DIRTY) != 0, (bmode & BARRIER_FORCE_BATCH) != 0);
        }
#define RESET_COMPUTE_CACHE() do { cur_cpipe = 0; cur_ch0 = 0; cur_ch1 = 0; cur_ctlab = 0; cur_ctlab_len = 0; } while (0)
// The hot compute calls, through the IMP when `MIX_METAL_IMP_CACHE=1` has
// resolved it and as the message send when it has not.
#define C_PIPE(obj) do { if (fn_c_pipe) fn_c_pipe(compute, @selector(setComputePipelineState:), (obj)); \
            else [compute setComputePipelineState:(obj)]; } while (0)
#define C_BOFF2(off) do { if (fn_c_boff) fn_c_boff(compute, @selector(setBufferOffset:atIndex:), (NSUInteger)(off), 2); \
            else [compute setBufferOffset:(off) atIndex:2]; } while (0)
#define C_DISPATCH(g, t) do { if (fn_c_disp) fn_c_disp(compute, @selector(dispatchThreadgroups:threadsPerThreadgroup:), (g), (t)); \
            else [compute dispatchThreadgroups:(g) threadsPerThreadgroup:(t)]; } while (0)
#define C_IDISPATCH(buf, off, t) do { if (fn_c_idisp) fn_c_idisp(compute, \
            @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:), (buf), (NSUInteger)(off), (t)); \
            else [compute dispatchThreadgroupsWithIndirectBuffer:(buf) indirectBufferOffset:(off) threadsPerThreadgroup:(t)]; } while (0)
#define RESET_RENDER_CACHE() do { cur_rpipe = 0; cur_rdstate = ~0ull; memset(cur_rh, 0, sizeof(cur_rh)); memset(cur_rtlab, 0, sizeof(cur_rtlab)); memset(cur_rtlab_len, 0, sizeof(cur_rtlab_len)); memset(cur_vb, 0, sizeof(cur_vb)); cur_has_raster = 0; cur_has_blend = 0; cur_has_sref = 0; cur_nviewports = 0; cur_nscissors = 0; } while (0)
#define END_COMPUTE if (compute) { [compute updateFence:fence]; [compute updateFence:local_fence]; has_prior_enc = 1; [compute endEncoding]; compute = nil; compute_dirty = 0; RESET_COMPUTE_CACHE(); }
#define END_BLIT if (blit) { [blit updateFence:fence]; [blit updateFence:local_fence]; has_prior_enc = 1; [blit endEncoding]; blit = nil; }
#define END_RENDER if (render) { [render updateFence:fence afterStages:ALL_RENDER]; [render updateFence:local_fence afterStages:ALL_RENDER]; has_prior_enc = 1; [render endEncoding]; render = nil; render_dirty = 0; rect_expanded_next = 0; pass_w = 0; pass_h = 0; RESET_RENDER_CACHE(); }
// The wait an encoder starts with (`MIX_METAL_ENCODER_FENCES=deps`,
// `crate::encfence`): every encoder before it in this command buffer ended with
// `updateFence:local_fence`, so a wait here orders this one after all of them.
// `fence_skip` is the port's bit 35 on the command that opened it: what it and
// the encoders since the last encoded wait share is nothing, so it starts
// without. A buffer's first encoder never waits (`has_prior_enc`), which is
// what `f=` counts. Off, every encoder waits, as it always has.
#define ENC_OPEN(enc) do { \
            if (!has_prior_enc) { st_fence_first++; } \
            else if (fence_skip) { st_fence_skipped++; } \
            else { [enc waitForFence:local_fence]; st_fence_kept++; } \
        } while (0)
#define ENC_OPEN_STAGES(enc, stages) do { \
            if (!has_prior_enc) { st_fence_first++; } \
            else if (fence_skip) { st_fence_skipped++; } \
            else { [enc waitForFence:local_fence stages]; st_fence_kept++; } \
        } while (0)
// The localizer's barriers (`MIX_BARRIER_*`, `barrier_mode_get`): every
// scope the encoder can order. A compute encoder has no render targets to
// order, and a render pass's do not move without `MTLBarrierScopeRenderTargets`.
#define BARRIER_ALL_COMPUTE [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures]
#define BARRIER_ALL_RENDER [render memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures | MTLBarrierScopeRenderTargets afterStages:ALL_RENDER beforeStages:ALL_RENDER]
// Whether a barrier is owed before the work that follows: something ran since
// the last one, or `MIX_BARRIER_NO_DIRTY_SKIP` says to run anyway.
#define BARRIER_OWED(dirty) ((dirty) || (bmode & BARRIER_FORCE_DIRTY))
// The barrier a clamp batch puts before itself: buffers only (clearing only bit
// 1 so any pending texture write stays dirty for the next K_BARRIER) with
// `MIX_METAL_NARROW_CLAMP_BARRIER=1`, every domain otherwise.
#define CLAMP_PRE_BARRIER do { \
            if (narrow_clamp_barrier_on()) { \
                if (BARRIER_OWED(compute_dirty & 1)) { \
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers]; \
                    compute_dirty &= ~1; \
                } \
            } else if (BARRIER_OWED(compute_dirty)) { \
                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures]; \
                compute_dirty = 0; \
            } \
        } while (0)
// A sampled encoder opened, and a draw or dispatch it runs: the program that
// runs first in an encoder would otherwise take the whole encoder's GPU time
// (`pt_collect` splits it by these).
#define PT_START() do { if (pt_at && pt_n < PT_ENCODERS) { pt_at[pt_n] = pt_used; pt_ns[pt_n] = 0; pt_n++; } } while (0)
#define PT_NOTE(key, count) do { \
            if (pt_pk && (key) && (count) && pt_n) { \
                u64 e = pt_n - 1; \
                if (pt_ns[e] && pt_pk[pt_at[e] + pt_ns[e] - 1] == (u64)(key)) { \
                    pt_pc[pt_at[e] + pt_ns[e] - 1] += (count); \
                } else if (pt_used < PT_PAIRS) { \
                    pt_pk[pt_used] = (u64)(key); \
                    pt_pc[pt_used] = (count); \
                    pt_ns[e]++; \
                    pt_used++; \
                } \
            } \
        } while (0)
#define COMPUTE if (!compute) { END_BLIT END_RENDER \
            if (pt_buf && pt_n < PT_ENCODERS) { \
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor]; \
                cpd.dispatchType = (serial_compute || (bmode & BARRIER_EVERY)) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent; \
                cpd.sampleBufferAttachments[0].sampleBuffer = pt_buf; \
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * pt_n; \
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * pt_n + 1; \
                compute = [commands computeCommandEncoderWithDescriptor:cpd]; \
                PT_START(); \
            } else \
            compute = [commands computeCommandEncoderWithDispatchType:(serial_compute || (bmode & BARRIER_EVERY)) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent]; \
            if (labels_enabled()) compute.label = [NSString stringWithFormat:@"c%llu", first_pipeline(stream, at, stream_words, 0)]; \
            ENC_OPEN(compute); st_cenc++; compute_imp_resolve(compute); }
#define BLIT if (!blit) { END_COMPUTE END_RENDER \
            if (pt_buf && pt_n < PT_ENCODERS) { \
                MTLBlitPassDescriptor *bpd = [MTLBlitPassDescriptor blitPassDescriptor]; \
                bpd.sampleBufferAttachments[0].sampleBuffer = pt_buf; \
                bpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * pt_n; \
                bpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * pt_n + 1; \
                blit = [commands blitCommandEncoderWithDescriptor:bpd]; \
                PT_START(); \
            } else \
            blit = [commands blitCommandEncoder]; \
            if (labels_enabled()) blit.label = @"blit"; \
            ENC_OPEN(blit); st_benc++; }
        u64 ts2 = st_on ? now_ns() : 0;
        u64 at = 0;
        int ok = 1;
        // `MIX_METAL_ENCODER_FENCES=deps` (`crate::encfence`): whether this
        // buffer's encoder waits are decided by the port's walk, and what the
        // bridge did with them.
        const int fence_deps = fence_deps_get();
        u64 st_fence_kept = 0, st_fence_skipped = 0, st_fence_first = 0;
        while (at < a->words) {
            u64 header = w[at];
            u64 kind = header & 0xffff, len = (header >> 16) & 0xffff;
            if (len == 0 || at + len > a->words) { ok = 0; break; }
            const u64 *o = w + at + 1;
            // Bit 35 of the header: this command may open its encoder without
            // waiting (`crate::encfence::SKIP`, `MIX_METAL_ENCODER_FENCES`).
            // Bits 0-31 are the kind and the length, 32 is `K_BARRIER_NO_IND`,
            // and 33/34 are the port's unnamed-read/write marks.
            int fence_skip = fence_deps && ((header >> 35) & 1) != 0;
            switch (kind) {
            case K_INDIRECT: {
                if (len != 17) { ok = 0; break; }
                u64 k = indirect_seen++, records = o[4];
                last_mesh_offset = 0;
                if (!records) { rect_expanded_next = 0; break; }
                u64 off = ~0ull;
                if (o[0] == 2) {
                    COMPUTE
                    // One uncounted record: the clamp would copy it unchanged,
                    // so read the title's buffer where it lies. The barrier the
                    // batch emitted before reading those bytes is in the stream
                    // already (`Stream::indirect`).
                    if (direct_ind_c && o[5] == 0 && records == 1 && o[1]) {
                        if (cur_cpipe != o[8]) { C_PIPE(OBJ(o[8])); cur_cpipe = o[8]; }
                        if (o[9] && cur_ch0 != o[9]) { [compute setBuffer:OBJ(o[9]) offset:0 atIndex:0]; cur_ch0 = o[9]; }
                        if (o[10] && cur_ch1 != o[10]) { [compute setBuffer:OBJ(o[10]) offset:0 atIndex:1]; cur_ch1 = o[10]; }
                        if (tlab_ptr && o[12] && tlab_used + o[12] <= tlab_cap) {
                            u64 toff = tlab_used;
                            memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[11], o[12]);
                            tlab_used += (o[12] + 15) & ~15ull;
                            if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                            else C_BOFF2(toff);
                        } else {
                            [compute setBytes:(const void *)(uintptr_t)o[11] length:o[12] atIndex:2];
                            cur_ctlab = 0;
                        }
                        PT_NOTE(o[8], 1);
                        if (bmode & BARRIER_EVERY) { BARRIER_ALL_COMPUTE; }
                        C_IDISPATCH(OBJ(o[1]), o[2], MTLSizeMake(o[13], o[14], o[15]));
                        st_icu1++;
                        st_icc += 1;
                        compute_dirty = 3;
                        break;
                    }
                    if (clamped_at && clamped_at[k]) {
                        off = clamped_at[k];
                    } else if (scratch && clamped_at) {
                        // Batch all kind-2 K_INDIRECTs within the same barrier-free compute
                        // region (K_DISPATCH without an intervening K_BARRIER cannot write an
                        // INDIRECT_ARGUMENT buffer under D3D12 rules), cutting encoder splits.
                        u64 n_jobs = 0;
                        for (u64 si = at, sk = k; si < a->words;) {
                            u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                            if (sl == 0) break;
                            if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                if (!clamped_at[sk] && w[si + 5] && w[si + 2]) n_jobs++;
                                sk++;
                            } else if (skind == K_DISPATCH && sl == 12 && !(bmode & BARRIER_FORCE_BATCH)) {
                                // Barrier-free compute dispatch: safe to look past
                                // (`MIX_BARRIER_NO_BATCH` ends the region here,
                                // and the next indirect starts its own batch).
                            } else if (skind == K_BARRIER && (sh & K_BARRIER_NO_IND) != 0) {
                                // A texture-only barrier orders no buffer, so the
                                // arguments the batch reads cannot have changed
                                // across it.
                            } else {
                                break;
                            }
                            si += sl;
                        }
                        if (n_jobs > 0) {
                            u64 jobs_off = scratch_used;
                            scratch_used += n_jobs * sizeof(struct clamp_job);
                            struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                            u64 ji = 0;
                            for (u64 si = at, sk = k; si < a->words && ji < n_jobs;) {
                                u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                                if (sl == 0) break;
                                if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                    const u64 *co = w + si + 1;
                                    if (!clamped_at[sk] && co[4] && co[1]) {
                                        u64 out_off = scratch_used;
                                        scratch_used += (co[4] * 20 + 15) & ~15ull;
                                        __unsafe_unretained id<MTLBuffer> inb = OBJ(co[1]);
                                        __unsafe_unretained id<MTLBuffer> cntb = co[5] ? OBJ(co[5]) : nil;
                                        jobs[ji++] = (struct clamp_job){
                                            .in_gpu = inb.gpuAddress + co[2],
                                            .count_gpu = cntb ? (cntb.gpuAddress + co[6]) : 0,
                                            .out_off = (uint32_t)out_off,
                                            .kind = 2,
                                            .stride = (uint32_t)co[3],
                                            .records = (uint32_t)co[4],
                                            .counted = co[5] != 0,
                                            .widest = (uint32_t)co[7],
                                            .vertices = 0,
                                            ._pad = 0,
                                        };
                                        clamped_at[sk] = out_off;
                                    }
                                    sk++;
                                } else if (skind == K_DISPATCH && sl == 12 && !(bmode & BARRIER_FORCE_BATCH)) {
                                    // Barrier-free compute dispatch: keep scanning.
                                } else if (skind == K_BARRIER && (sh & K_BARRIER_NO_IND) != 0) {
                                    // Texture-only barrier: keep scanning.
                                } else {
                                    break;
                                }
                                si += sl;
                            }
                            CLAMP_PRE_BARRIER;
                            if (bmode & BARRIER_EVERY) { BARRIER_ALL_COMPUTE; }
                            dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                            st_icb++;
                            if (clamp_restart) {
                                // End and restart the compute encoder so the indirect
                                // command processor waits on the MTLFence before reading
                                // clamped args from `scratch`, instead of on a barrier.
                                // The restarted encoder reads what the clamp batch it
                                // just ran wrote, so its wait is kept whatever bit the
                                // stream's command carried (`crate::encfence`).
                                const int fence_skip_kept = fence_skip;
                                fence_skip = 0;
                                END_COMPUTE
                                COMPUTE
                                fence_skip = fence_skip_kept;
                            } else {
                                // A buffer barrier does order the indirect command
                                // processor's fetch of the clamped args, so the
                                // encoder can stay open (dispatching 0 threadgroups
                                // in 4054 of 4096 iterations without it). The batch
                                // bound its own pipeline and buffers, so drop the
                                // cache it invalidated.
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                RESET_COMPUTE_CACHE();
                            }
                        }
                        off = clamped_at[k] ? clamped_at[k] : ~0ull;
                    }
                    if (off == ~0ull) break;
                    if (cur_cpipe != o[8]) { C_PIPE(OBJ(o[8])); cur_cpipe = o[8]; }
                    if (o[9] && cur_ch0 != o[9]) { [compute setBuffer:OBJ(o[9]) offset:0 atIndex:0]; cur_ch0 = o[9]; }
                    if (o[10] && cur_ch1 != o[10]) { [compute setBuffer:OBJ(o[10]) offset:0 atIndex:1]; cur_ch1 = o[10]; }
                    if (tlab_ptr && o[12] && tlab_used + o[12] <= tlab_cap) {
                        u64 toff = tlab_used;
                        memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[11], o[12]);
                        tlab_used += (o[12] + 15) & ~15ull;
                        if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                        else C_BOFF2(toff);
                    } else {
                        [compute setBytes:(const void *)(uintptr_t)o[11] length:o[12] atIndex:2];
                        cur_ctlab = 0;
                    }
                    PT_NOTE(o[8], records);
                    if (bmode & BARRIER_EVERY) { BARRIER_ALL_COMPUTE; }
                    for (u64 r = 0; r < records; r++)
                        C_IDISPATCH(scratch, off + 20 * r, MTLSizeMake(o[13], o[14], o[15]));
                    st_icc += records;
                    compute_dirty = 3;
                    break;
                }
                if (!render) { ok = 0; break; }
                off = clamped_at ? clamped_at[k] : 0;
                if (!off || off == ~0ull) { rect_expanded_next = 0; break; }
                if (o[0] == 3) {
                    last_mesh_offset = off;
                    last_mesh_records = records;
                }
                render_dirty = 3;
                PT_NOTE(cur_rpipe, records);
                st_irc += records;
                if (o[0] == 4 || o[0] == 5) {
                    uint32_t vertices = (uint32_t)o[8], prims = (uint32_t)o[9];
                    if (!vertices || !prims) break;
                    struct draw_info info = {
                        .index_type = (uint16_t)(o[0] == 5 ? o[11] : 0), .topology = 3,
                        .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                        .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[10] ? o[10] : 1),
                        .index_buffer = o[0] == 5 ? o[12] : 0,
                    };
                    [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                    [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                    for (u64 r = 0; r < records; r++) {
                        u64 rec = off + 32 * r;
                        [render setObjectBuffer:scratch offset:rec atIndex:4];
                        [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:rec + 20
                                           threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
                                             threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                    }
                    break;
                }
                if (o[0] == 0 || (o[0] == 1 && rect_expanded_next)) {
                    // `MIX_METAL_IMP_CACHE=1`: one selector lookup for the
                    // whole run of records instead of a message send each, and
                    // the message send when the switch is off.
                    MTLPrimitiveType prim = (MTLPrimitiveType)o[8];
                    SEL sel = @selector(drawPrimitives:indirectBuffer:indirectBufferOffset:);
                    void (*fn)(id, SEL, MTLPrimitiveType, id<MTLBuffer>, NSUInteger) = imp_cache_on()
                        ? (void (*)(id, SEL, MTLPrimitiveType, id<MTLBuffer>, NSUInteger))[(id)render methodForSelector:sel]
                        : NULL;
                    for (u64 r = 0; r < records; r++) {
                        u64 rec = off + 20 * r;
                        if (fn) fn(render, sel, prim, scratch, (NSUInteger)rec);
                        else [render drawPrimitives:prim indirectBuffer:scratch indirectBufferOffset:rec];
                    }
                } else if (o[0] == 1) {
                    MTLPrimitiveType prim = (MTLPrimitiveType)o[8];
                    MTLIndexType itype = o[9] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
                    __unsafe_unretained id<MTLBuffer> ibuf = OBJ(o[10]);
                    NSUInteger ioff = (NSUInteger)o[11];
                    SEL sel = @selector(drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:);
                    void (*fn)(id, SEL, MTLPrimitiveType, MTLIndexType, id<MTLBuffer>, NSUInteger, id<MTLBuffer>, NSUInteger) = imp_cache_on()
                        ? (void (*)(id, SEL, MTLPrimitiveType, MTLIndexType, id<MTLBuffer>, NSUInteger, id<MTLBuffer>, NSUInteger))[(id)render methodForSelector:sel]
                        : NULL;
                    for (u64 r = 0; r < records; r++) {
                        u64 rec = off + 20 * r;
                        if (fn) fn(render, sel, prim, itype, ibuf, ioff, scratch, (NSUInteger)rec);
                        else [render drawIndexedPrimitives:prim indexType:itype indexBuffer:ibuf indexBufferOffset:ioff
                                            indirectBuffer:scratch indirectBufferOffset:rec];
                    }
                } else {
                    MTLSize obj_tg = MTLSizeMake(1, 1, 1);
                    MTLSize mesh_tg = MTLSizeMake(o[8], o[9], o[10]);
                    SEL sel = @selector(drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:);
                    void (*fn)(id, SEL, id<MTLBuffer>, NSUInteger, MTLSize, MTLSize) = imp_cache_on()
                        ? (void (*)(id, SEL, id<MTLBuffer>, NSUInteger, MTLSize, MTLSize))[(id)render methodForSelector:sel]
                        : NULL;
                    for (u64 r = 0; r < records; r++) {
                        u64 rec = off + 20 * r;
                        if (fn) fn(render, sel, scratch, (NSUInteger)rec, obj_tg, mesh_tg);
                        else [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:rec
                                               threadsPerObjectThreadgroup:obj_tg
                                                 threadsPerMeshThreadgroup:mesh_tg];
                    }
                }
                rect_expanded_next = 0;
                break;
            }
            case K_DISPATCH:
                if (len != 12) { ok = 0; break; }
                COMPUTE
                if (cur_cpipe != o[0]) { C_PIPE(OBJ(o[0])); cur_cpipe = o[0]; }
                if (o[1] && cur_ch0 != o[1]) { [compute setBuffer:OBJ(o[1]) offset:0 atIndex:0]; cur_ch0 = o[1]; }
                if (o[2] && cur_ch1 != o[2]) { [compute setBuffer:OBJ(o[2]) offset:0 atIndex:1]; cur_ch1 = o[2]; }
                if (tlab_ptr && o[4] && tlab_used + o[4] <= tlab_cap) {
                    const void *cbytes = (const void *)(uintptr_t)o[3];
                    if (!(cur_ctlab && cur_ctlab_len == o[4] && memcmp(tlab_ptr + cur_ctlab_off, cbytes, o[4]) == 0)) {
                        u64 toff = tlab_used;
                        memcpy(tlab_ptr + toff, cbytes, o[4]);
                        tlab_used += (o[4] + 15) & ~15ull;
                        if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                        else C_BOFF2(toff);
                        cur_ctlab_off = toff;
                        cur_ctlab_len = o[4];
                    }
                } else {
                    [compute setBytes:(const void *)(uintptr_t)o[3] length:o[4] atIndex:2];
                    cur_ctlab = 0;
                    cur_ctlab_len = 0;
                }
                PT_NOTE(o[0], 1);
                // `MIX_BARRIER_EVERY_DISPATCH`: order everything this
                // dispatch reads against everything the one before it wrote,
                // whatever the guest did or did not ask for.
                if (bmode & BARRIER_EVERY) { BARRIER_ALL_COMPUTE; }
                C_DISPATCH(MTLSizeMake(o[5], o[6], o[7]), MTLSizeMake(o[8], o[9], o[10]));
                st_disp++;
                compute_dirty = 3;
                break;
            case K_BARRIER: {
                if (len == 2 && o[0] == 1) {
                    END_COMPUTE
                    END_BLIT
                    break;
                }
                u64 sc = (len >= 2 && (o[0] & 0x10)) ? (o[0] & 3) : 3;
                if (!sc) sc = 3;
                // Inside a compute encoder or a render pass, a scoped memory barrier;
                // skip redundant barriers with no intervening work (new encoders
                // already synchronized via `waitForFence:`).
                // `MIX_BARRIER_NO_DIRTY_SKIP` encodes it anyway: a rule that
                // is wrong about what counts as work would otherwise lose the
                // guest's barrier silently.
                if (compute && BARRIER_OWED(compute_dirty)) {
                    int want = compute_dirty & (int)sc;
                    if (want) {
                        MTLBarrierScope bs = ((want & 1) ? MTLBarrierScopeBuffers : 0)
                                           | ((want & 2) ? MTLBarrierScopeTextures : 0);
                        [compute memoryBarrierWithScope:bs];
                        st_bc++;
                        compute_dirty &= ~want;
                    }
                }
                if (render && (BARRIER_OWED(render_dirty) || (bmode & BARRIER_EVERY))) {
                    BARRIER_ALL_RENDER;
                    st_br++;
                    render_dirty = 0;
                }
                END_BLIT
                break;
            }
            case K_PROBE_CLAMPED_MESH: {
                if (len != 3 || o[1] > 4) { ok = 0; break; }
                id<MTLBuffer> output = OBJ(o[0]);
                u64 bytes = 20 * o[1];
                if (!output.contents || output.length < 4 + bytes) { ok = 0; break; }
                // All-ones budget identifies a capture without clamped arguments.
                *(uint32_t *)output.contents = UINT32_MAX;
                if (scratch && last_mesh_offset && o[1] <= last_mesh_records) {
                    BLIT
                    [blit copyFromBuffer:scratch sourceOffset:0 toBuffer:output destinationOffset:0 size:4];
                    [blit copyFromBuffer:scratch sourceOffset:last_mesh_offset toBuffer:output destinationOffset:4 size:bytes];
                }
                break;
            }
            case K_COPY:
                if (len != 6) { ok = 0; break; }
                // `MIX_METAL_INLINE_COPY=1`: a small copy that stays inside
                // the buffer it reads runs in the open compute encoder.
                if (inline_copy_on() && compute && o[4] > 0 && o[4] <= INLINE_COPY_MAX
                    && ((o[1] | o[3] | o[4]) & 3) == 0
                    && (o[0] != o[2] || o[1] + o[4] <= o[3] || o[3] + o[4] <= o[1])) {
                    __unsafe_unretained id<MTLComputePipelineState> cp = clear_uav_pipeline(CLEAR_UAV_INLINE_COPY);
                    if (cp) {
                        // The copy reads what ran before it in this encoder.
                        if (BARRIER_OWED(compute_dirty & 1)) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            compute_dirty &= ~1;
                        }
                        uint32_t nw = (uint32_t)(o[4] >> 2);
                        C_PIPE(cp);
                        [compute setBuffer:OBJ(o[0]) offset:o[1] atIndex:0];
                        [compute setBuffer:OBJ(o[2]) offset:o[3] atIndex:1];
                        [compute setBytes:&nw length:sizeof(nw) atIndex:2];
                        C_DISPATCH(MTLSizeMake((nw + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
                        // And what runs after it reads what the copy wrote: a
                        // barrier the other way round as well (macbox-gdk
                        // 4025563's fix -- without it the next dispatch saw the
                        // buffer as it was before the copy).
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        RESET_COMPUTE_CACHE();
                        compute_dirty &= ~1;
                        st_icopy++;
                        break;
                    }
                }
                BLIT
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] toBuffer:OBJ(o[2]) destinationOffset:o[3] size:o[4]];
                break;
            case K_FILL:
                if (len != 5) { ok = 0; break; }
                // `MIX_METAL_INLINE_COPY=1`: a small fill, same as the copy.
                if (inline_copy_on() && compute && o[2] > 0 && o[2] <= INLINE_COPY_MAX
                    && ((o[1] | o[2]) & 3) == 0) {
                    __unsafe_unretained id<MTLComputePipelineState> fp = clear_uav_pipeline(CLEAR_UAV_INLINE_FILL);
                    if (fp) {
                        if (BARRIER_OWED(compute_dirty & 1)) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            compute_dirty &= ~1;
                        }
                        uint32_t b = (uint32_t)(o[3] & 0xffu);
                        uint32_t args[2] = { (uint32_t)(o[2] >> 2), b | (b << 8) | (b << 16) | (b << 24) };
                        C_PIPE(fp);
                        [compute setBuffer:OBJ(o[0]) offset:o[1] atIndex:0];
                        [compute setBytes:args length:sizeof(args) atIndex:1];
                        C_DISPATCH(MTLSizeMake((args[0] + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        RESET_COMPUTE_CACHE();
                        compute_dirty &= ~1;
                        st_ifill++;
                        break;
                    }
                }
                BLIT
                [blit fillBuffer:OBJ(o[0]) range:NSMakeRange(o[1], o[2]) value:(uint8_t)o[3]];
                break;
            case K_PASS: {
                if (len != 53) { ok = 0; break; }
                // `MIX_BARRIER_EVERY_DISPATCH`: a pass boundary is an order
                // between every pass before it and this one, nestled in the
                // fence the encoder ends with.
                if ((bmode & BARRIER_EVERY) && render) { BARRIER_ALL_RENDER; }
                END_BLIT
                END_RENDER
                // Clamp this pass's indirect draws — and any following consecutive render
                // passes separated only by render work or texture-only barriers — in one
                // batched compute dispatch so back-to-back render passes do not bounce
                // Compute -> Render -> Compute on every pass.
                if (clamped_at && scratch) {
                    u64 n_jobs = 0;
                    for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                        u64 h = w[i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                        if (l == 0) break;
                        if (sk == K_INDIRECT && l == 17) {
                            if (w[i + 1] == 2) break;
                            if (!clamped_at[k] && w[i + 5] && w[i + 2]) n_jobs++;
                            k++;
                        } else if (sk == K_BARRIER) {
                            // Bit 32 of the header is the port's texture-only
                            // barrier (`K_BARRIER_NO_IND`, stream.rs
                            // `BARRIER_NO_INDIRECT_BIT`): a barrier that names
                            // no buffer cannot be what made an indirect
                            // command's argument buffer visible, so the batch
                            // may cross it (macbox-gdk 8dd23d1, c9 6110489).
                            // Any other barrier stops the batch here. The scope
                            // itself, when the list records one, is an operand
                            // word; bit 32 is the only header bit a barrier
                            // carries (33-35 belong to `crate::encfence`, and a
                            // barrier never opens an encoder).
                            if ((h & K_BARRIER_NO_IND) == 0) break;
                        } else if (sk == K_DISPATCH || sk == K_COPY || sk == K_FILL || sk == K_UPLOAD
                                   || sk == K_DOWNLOAD || sk == K_COPY_TEXTURE || sk == K_SYNC_DEPTH
                                   || sk == K_AMBIENT || sk == K_CLEAR_UAV) {
                            break;
                        }
                        i += l;
                    }
                    if (n_jobs > 0) {
                        u64 jobs_off = scratch_used;
                        scratch_used += n_jobs * sizeof(struct clamp_job);
                        struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                        u64 ji = 0;
                        for (u64 i = at + len, k = indirect_seen; i < a->words && ji < n_jobs;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                            if (l == 0) break;
                            if (sk == K_INDIRECT && l == 17) {
                                const u64 *c = w + i + 1;
                                if (c[0] == 2) break;
                                if (!clamped_at[k] && c[4] && c[1]) {
                                    u64 rec_bytes = c[0] >= 4 ? 32 : 20;
                                    u64 out_off = scratch_used;
                                    scratch_used += (c[4] * rec_bytes + 15) & ~15ull;
                                    __unsafe_unretained id<MTLBuffer> inb = OBJ(c[1]);
                                    __unsafe_unretained id<MTLBuffer> cntb = c[5] ? OBJ(c[5]) : nil;
                                    jobs[ji++] = (struct clamp_job){
                                        .in_gpu = inb.gpuAddress + c[2],
                                        .count_gpu = cntb ? (cntb.gpuAddress + c[6]) : 0,
                                        .out_off = (uint32_t)out_off,
                                        .kind = (uint32_t)c[0],
                                        .stride = (uint32_t)c[3],
                                        .records = (uint32_t)c[4],
                                        .counted = c[5] != 0,
                                        .widest = (uint32_t)c[7],
                                        .vertices = (uint32_t)(c[0] >= 4 ? c[8] : 0),
                                        ._pad = 0,
                                    };
                                    clamped_at[k] = out_off;
                                }
                                k++;
                            } else if (sk == K_BARRIER) {
                                // See the first walk above: only a texture-only
                                // barrier may be crossed.
                                if ((h & K_BARRIER_NO_IND) == 0) break;
                            } else if (sk == K_DISPATCH || sk == K_COPY || sk == K_FILL || sk == K_UPLOAD
                                       || sk == K_DOWNLOAD || sk == K_COPY_TEXTURE || sk == K_SYNC_DEPTH
                                       || sk == K_AMBIENT || sk == K_CLEAR_UAV) {
                                break;
                            }
                            i += l;
                        }
                        COMPUTE
                        CLAMP_PRE_BARRIER;
                        if (bmode & BARRIER_EVERY) { BARRIER_ALL_COMPUTE; }
                        dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                        st_irb++;
                        RESET_COMPUTE_CACHE();
                    }
                    // GPU-side indirect RECTANGLE_LIST vertex expansion right after clamping.
                    if (rect_scratch && rect_offs) {
                        u64 n_rects_pass = 0;
                        for (u64 i = at + len; i < a->words;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff;
                            if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                            if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) n_rects_pass++;
                            i += l;
                        }
                        if (n_rects_pass > 0) {
                            id<MTLComputePipelineState> ep = expand_rects_pipeline(0);
                            id<MTLComputePipelineState> rp = expand_rects_pipeline(1);
                            COMPUTE
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                                u64 h = w[i], l = (h >> 16) & 0xffff;
                                if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                                if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                                    // Find the immediately following K_INDIRECT's clamped slot `k` and rewrite once.
                                    u64 group_start = i, group_end = i;
                                    u64 min_max_rects = ~0ull;
                                    uint32_t group_indexed = 0;
                                    while (group_end < a->words) {
                                        u64 gh = w[group_end], gl = (gh >> 16) & 0xffff;
                                        if (gl == 0 || (gh & 0xffff) != K_EXPAND_RECTS_INDIRECT || gl < 9) break;
                                        if (w[group_end + 5] < min_max_rects) min_max_rects = w[group_end + 5];
                                        if ((w[group_end + 1] >> 33) & 1u) group_indexed = 1;
                                        group_end += gl;
                                    }
                                    u64 args_off = (k < indirect) ? clamped_at[k] : 0;
                                    for (u64 gi = group_start; gi < group_end;) {
                                        u64 gl = (w[gi] >> 16) & 0xffff;
                                        const u64 *ro = w + gi + 1;
                                        u64 stride = ro[3] & 0xffffffffu, src_verts = ro[3] >> 32;
                                        u64 max_rects = ro[4], elen = ro[5];
                                        uint32_t is_idx = (uint32_t)((ro[0] >> 33) & 1u);
                                        uint32_t wide_idx = (uint32_t)((ro[0] >> 32) & 1u);
                                        if (elen > 16) elen = 16;
                                        u64 out_b = (max_rects * 6ull * stride + 15) & ~15ull;
                                        u64 out_off = rect_scratch_used;
                                        rect_scratch_used += out_b;
                                        if (rect_prepped < rect_expands) rect_offs[rect_prepped++] = out_off;
                                        if (ep && args_off && ro[1] && (!is_idx || ro[6]) && max_rects > 0 && stride > 0) {
                                            struct rect_expand_params prm = {0};
                                            prm.stride = (uint32_t)stride;
                                            prm.max_rects = (uint32_t)max_rects;
                                            prm.elems_len = (uint32_t)elen;
                                            prm.indexed = is_idx ? (wide_idx ? 2u : 1u) : 0u;
                                            prm.src_verts = (uint32_t)src_verts;
                                            for (u64 ei = 0; ei < elen; ei++) {
                                                u64 ew = ro[8 + ei];
                                                prm.elem_off[ei] = (uint32_t)(ew & 0xffffffffu);
                                                prm.elem_kind[ei] = (uint32_t)((ew >> 32) & 0xffu);
                                                prm.elem_n[ei] = (uint32_t)((ew >> 40) & 0xffu);
                                            }
                                            [compute setComputePipelineState:ep];
                                            [compute setBuffer:scratch offset:args_off atIndex:0];
                                            [compute setBuffer:OBJ(ro[1]) offset:ro[2] atIndex:1];
                                            [compute setBuffer:rect_scratch offset:out_off atIndex:2];
                                            [compute setBytes:&prm length:sizeof(prm) atIndex:3];
                                            [compute setBuffer:(is_idx ? OBJ(ro[6]) : scratch) offset:(is_idx ? ro[7] : 0) atIndex:4];
                                            [compute dispatchThreadgroups:MTLSizeMake((max_rects + 63) / 64, 1, 1)
                                                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                        }
                                        gi += gl;
                                    }
                                    if (rp && args_off && min_max_rects != ~0ull) {
                                        struct rect_rewrite_params rw = { (uint32_t)min_max_rects, group_indexed };
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                        [compute setComputePipelineState:rp];
                                        [compute setBuffer:scratch offset:args_off atIndex:0];
                                        [compute setBytes:&rw length:sizeof(rw) atIndex:1];
                                        [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    }
                                    RESET_COMPUTE_CACHE();
                                    i = group_end;
                                    continue;
                                }
                                if ((h & 0xffff) == K_INDIRECT && l == 17) k++;
                                i += l;
                            }
                        }
                    }
                }
                END_COMPUTE
                // Reuse one MTLRenderPassDescriptor across all render passes in this CB.
                if (!reused_pass) reused_pass = [MTLRenderPassDescriptor new];
                MTLRenderPassDescriptor *pass = reused_pass;
                static const MTLLoadAction loads[3] = {MTLLoadActionLoad, MTLLoadActionClear, MTLLoadActionDontCare};
                static const MTLStoreAction stores[2] = {MTLStoreActionStore, MTLStoreActionDontCare};
                uint32_t cur_color_mask = 0;
                for (int i = 0; i < 8; i++) {
                    const u64 *c = o + 5 * i;
                    if (!c[0]) {
                        if (prev_color_mask & (1u << i)) pass.colorAttachments[i].texture = nil;
                        continue;
                    }
                    cur_color_mask |= (1u << i);
                    __unsafe_unretained MTLRenderPassColorAttachmentDescriptor *d = pass.colorAttachments[i];
                    __unsafe_unretained id<MTLTexture> ct = OBJ(c[0]);
                    d.texture = ct;
                    d.level = c[1] & 0xffff;
                    // A 3D texture's slices are its depth planes.
                    if (ct.textureType == MTLTextureType3D) { d.depthPlane = c[1] >> 16 & 0xffff; d.slice = 0; }
                    else { d.slice = c[1] >> 16 & 0xffff; d.depthPlane = 0; }
                    d.loadAction = loads[(c[2] & 0xff) % 3];
                    d.storeAction = stores[(c[2] >> 8 & 0xff) % 2];
                    float cc[4] = {as_float(c[3]), as_float(c[3] >> 32), as_float(c[4]), as_float(c[4] >> 32)};
                    int is_signed = 0, bits[4];
                    if (integer_channels(ct.pixelFormat, &is_signed, bits)) {
                        d.clearColor = MTLClearColorMake(integer_clear_value(cc[0], is_signed, bits[0]),
                                                         integer_clear_value(cc[1], is_signed, bits[1]),
                                                         integer_clear_value(cc[2], is_signed, bits[2]),
                                                         integer_clear_value(cc[3], is_signed, bits[3]));
                    } else {
                        d.clearColor = MTLClearColorMake(cc[0], cc[1], cc[2], cc[3]);
                    }
                }
                prev_color_mask = cur_color_mask;
                const u64 *dp = o + 40, *st = o + 44;
                if (dp[0]) {
                    __unsafe_unretained MTLRenderPassDepthAttachmentDescriptor *da = pass.depthAttachment;
                    da.texture = OBJ(dp[0]);
                    da.level = dp[1] & 0xffff;
                    da.slice = dp[1] >> 16 & 0xffff;
                    da.loadAction = loads[(dp[2] & 0xff) % 3];
                    da.storeAction = stores[(dp[2] >> 8 & 0xff) % 2];
                    da.clearDepth = as_float(dp[3]);
                    prev_has_depth = 1;
                } else if (prev_has_depth) {
                    pass.depthAttachment.texture = nil;
                    prev_has_depth = 0;
                }
                if (st[0]) {
                    __unsafe_unretained MTLRenderPassStencilAttachmentDescriptor *sa = pass.stencilAttachment;
                    sa.texture = OBJ(st[0]);
                    sa.level = st[1] & 0xffff;
                    sa.slice = st[1] >> 16 & 0xffff;
                    sa.loadAction = loads[(st[2] & 0xff) % 3];
                    sa.storeAction = stores[(st[2] >> 8 & 0xff) % 2];
                    sa.clearStencil = (uint32_t)st[3];
                    prev_has_stencil = 1;
                } else if (prev_has_stencil) {
                    pass.stencilAttachment.texture = nil;
                    prev_has_stencil = 0;
                }
                // A pass with no attachment (rasterizing for its side effects)
                // needs its size and sample count given.
                pass.renderTargetWidth = o[48];
                pass.renderTargetHeight = o[49];
                pass.defaultRasterSampleCount = o[50] ? o[50] : 1;
                if (o[51] > 1) {
                    pass.renderTargetArrayLength = o[51];
                    prev_has_array = 1;
                } else if (prev_has_array) {
                    pass.renderTargetArrayLength = 0;
                    prev_has_array = 0;
                }
                if (pass_timing > 0) {
                    int timed = pt_buf && pt_n < PT_ENCODERS;
                    pass.sampleBufferAttachments[0].sampleBuffer = timed ? pt_buf : nil;
                    pass.sampleBufferAttachments[0].startOfVertexSampleIndex = timed ? 2 * pt_n : MTLCounterDontSample;
                    pass.sampleBufferAttachments[0].endOfVertexSampleIndex = MTLCounterDontSample;
                    pass.sampleBufferAttachments[0].startOfFragmentSampleIndex = MTLCounterDontSample;
                    pass.sampleBufferAttachments[0].endOfFragmentSampleIndex = timed ? 2 * pt_n + 1 : MTLCounterDontSample;
                    if (timed) PT_START();
                }
                render = [commands renderCommandEncoderWithDescriptor:pass];
                if (!render) { ok = 0; break; }
                if (labels_enabled()) render.label = [NSString stringWithFormat:@"r%llu", first_pipeline(stream, at + len, stream_words, 1)];
                st_renc++;
                RESET_RENDER_CACHE();
                ENC_OPEN_STAGES(render, beforeStages:ALL_RENDER);
                pass_w = o[48];
                pass_h = o[49];
                break;
            }
            case K_END_PASS:
                if ((bmode & BARRIER_EVERY) && render) { BARRIER_ALL_RENDER; }
                END_RENDER
                break;
            case K_RENDER_PIPELINE:
                if (len != 3 || !render) { ok = 0; break; }
                if (cur_rpipe != o[0]) { [render setRenderPipelineState:OBJ(o[0])]; cur_rpipe = o[0]; }
                if (cur_rdstate != o[1]) { [render setDepthStencilState:o[1] ? OBJ(o[1]) : default_depth]; cur_rdstate = o[1]; }
                break;
            case K_RASTER:
                if (len != 8 || !render) { ok = 0; break; }
                if (!cur_has_raster) {
                    memcpy(cur_raster, o, sizeof(cur_raster));
                    cur_has_raster = 1;
                    [render setCullMode:(MTLCullMode)o[0]];
                    [render setFrontFacingWinding:(MTLWinding)o[1]];
                    [render setTriangleFillMode:(MTLTriangleFillMode)o[2]];
                    [render setDepthBias:as_float(o[3]) slopeScale:as_float(o[4]) clamp:as_float(o[5])];
                    [render setDepthClipMode:(MTLDepthClipMode)o[6]];
                } else {
                    if (cur_raster[0] != o[0]) { cur_raster[0] = o[0]; [render setCullMode:(MTLCullMode)o[0]]; }
                    if (cur_raster[1] != o[1]) { cur_raster[1] = o[1]; [render setFrontFacingWinding:(MTLWinding)o[1]]; }
                    if (cur_raster[2] != o[2]) { cur_raster[2] = o[2]; [render setTriangleFillMode:(MTLTriangleFillMode)o[2]]; }
                    if (cur_raster[3] != o[3] || cur_raster[4] != o[4] || cur_raster[5] != o[5]) {
                        cur_raster[3] = o[3]; cur_raster[4] = o[4]; cur_raster[5] = o[5];
                        [render setDepthBias:as_float(o[3]) slopeScale:as_float(o[4]) clamp:as_float(o[5])];
                    }
                    if (cur_raster[6] != o[6]) { cur_raster[6] = o[6]; [render setDepthClipMode:(MTLDepthClipMode)o[6]]; }
                }
                break;
            case K_VIEWPORTS: {
                if (len < 2 || !render || len != 2 + 3 * o[0] || o[0] > 16) { ok = 0; break; }
                size_t raw_bytes = (size_t)(o[0] * 3) * sizeof(u64);
                if (cur_nviewports == o[0] && memcmp(cur_vp_raw, o + 1, raw_bytes) == 0) break;
                memcpy(cur_vp_raw, o + 1, raw_bytes);
                cur_nviewports = o[0];
                MTLViewport v[16];
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *x = o + 1 + 3 * i;
                    v[i] = (MTLViewport){as_float(x[0]), as_float(x[0] >> 32), as_float(x[1]), as_float(x[1] >> 32),
                                         as_float(x[2]), as_float(x[2] >> 32)};
                }
                [render setViewports:v count:o[0]];
                break;
            }
            case K_SCISSORS: {
                if (len < 2 || !render || len != 2 + 2 * o[0] || o[0] > 16) { ok = 0; break; }
                size_t raw_bytes = (size_t)(o[0] * 2) * sizeof(u64);
                if (cur_nscissors == o[0] && memcmp(cur_sc_raw, o + 1, raw_bytes) == 0) break;
                memcpy(cur_sc_raw, o + 1, raw_bytes);
                cur_nscissors = o[0];
                MTLScissorRect r[16];
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *x = o + 1 + 2 * i;
                    NSUInteger sx = (NSUInteger)(x[0] & 0xffffffff), sy = (NSUInteger)(x[0] >> 32);
                    NSUInteger sw = (NSUInteger)(x[1] & 0xffffffff), sh = (NSUInteger)(x[1] >> 32);
                    if (pass_w && sx > pass_w) sx = pass_w;
                    if (pass_h && sy > pass_h) sy = pass_h;
                    if (pass_w && sx + sw > pass_w) sw = pass_w - sx;
                    if (pass_h && sy + sh > pass_h) sh = pass_h - sy;
                    r[i] = (MTLScissorRect){sx, sy, sw, sh};
                }
                [render setScissorRects:r count:o[0]];
                break;
            }
            case K_BLEND_COLOR:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_blend || cur_blend[0] != o[0] || cur_blend[1] != o[1]) {
                    cur_blend[0] = o[0]; cur_blend[1] = o[1]; cur_has_blend = 1;
                    [render setBlendColorRed:as_float(o[0]) green:as_float(o[0] >> 32) blue:as_float(o[1]) alpha:as_float(o[1] >> 32)];
                }
                break;
            case K_STENCIL_REF:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_sref || cur_sref[0] != o[0] || cur_sref[1] != o[1]) {
                    cur_sref[0] = o[0]; cur_sref[1] = o[1]; cur_has_sref = 1;
                    [render setStencilFrontReferenceValue:(uint32_t)o[0] backReferenceValue:(uint32_t)o[1]];
                }
                break;
            case K_ARGS: {
                if (len != 6 || !render) { ok = 0; break; }
                u64 stg = o[0];
                if (stg > 3) { ok = 0; break; }
                const void *bytes = (const void *)(uintptr_t)o[1];
                int use_tlab = (tlab_ptr && o[2] && tlab_used + o[2] <= tlab_cap);
                int tlab_same = (use_tlab && cur_rtlab[stg] && cur_rtlab_len[stg] == o[2]
                                 && memcmp(tlab_ptr + cur_rtlab_off[stg], bytes, o[2]) == 0);
                u64 toff = 0;
                if (use_tlab && !tlab_same) {
                    toff = tlab_used;
                    memcpy(tlab_ptr + toff, bytes, o[2]);
                    tlab_used += (o[2] + 15) & ~15ull;
                }
                switch (stg) {
                case 0:
                    if (o[3] && cur_rh[0][0] != o[3]) { [render setVertexBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[0][0] = o[3]; }
                    if (o[4] && cur_rh[0][1] != o[4]) { [render setVertexBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[0][1] = o[4]; }
                    if (!tlab_same) {
                        if (use_tlab) {
                            if (!cur_rtlab[0]) { [render setVertexBuffer:tlab offset:toff atIndex:2]; cur_rtlab[0] = 1; }
                            else [render setVertexBufferOffset:toff atIndex:2];
                            cur_rtlab_off[0] = toff; cur_rtlab_len[0] = o[2];
                        } else { [render setVertexBytes:bytes length:o[2] atIndex:2]; cur_rtlab[0] = 0; cur_rtlab_len[0] = 0; }
                    }
                    break;
                case 1:
                    if (o[3] && cur_rh[1][0] != o[3]) { [render setFragmentBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[1][0] = o[3]; }
                    if (o[4] && cur_rh[1][1] != o[4]) { [render setFragmentBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[1][1] = o[4]; }
                    if (!tlab_same) {
                        if (use_tlab) {
                            if (!cur_rtlab[1]) { [render setFragmentBuffer:tlab offset:toff atIndex:2]; cur_rtlab[1] = 1; }
                            else [render setFragmentBufferOffset:toff atIndex:2];
                            cur_rtlab_off[1] = toff; cur_rtlab_len[1] = o[2];
                        } else { [render setFragmentBytes:bytes length:o[2] atIndex:2]; cur_rtlab[1] = 0; cur_rtlab_len[1] = 0; }
                    }
                    break;
                case 2:
                    if (o[3] && cur_rh[2][0] != o[3]) { [render setMeshBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[2][0] = o[3]; }
                    if (o[4] && cur_rh[2][1] != o[4]) { [render setMeshBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[2][1] = o[4]; }
                    if (!tlab_same) {
                        if (use_tlab) {
                            if (!cur_rtlab[2]) { [render setMeshBuffer:tlab offset:toff atIndex:2]; cur_rtlab[2] = 1; }
                            else [render setMeshBufferOffset:toff atIndex:2];
                            cur_rtlab_off[2] = toff; cur_rtlab_len[2] = o[2];
                        } else { [render setMeshBytes:bytes length:o[2] atIndex:2]; cur_rtlab[2] = 0; cur_rtlab_len[2] = 0; }
                    }
                    break;
                case 3:
                    if (o[3] && cur_rh[3][0] != o[3]) { [render setObjectBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[3][0] = o[3]; }
                    if (o[4] && cur_rh[3][1] != o[4]) { [render setObjectBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[3][1] = o[4]; }
                    if (!tlab_same) {
                        if (use_tlab) {
                            if (!cur_rtlab[3]) { [render setObjectBuffer:tlab offset:toff atIndex:2]; cur_rtlab[3] = 1; }
                            else [render setObjectBufferOffset:toff atIndex:2];
                            cur_rtlab_off[3] = toff; cur_rtlab_len[3] = o[2];
                        } else { [render setObjectBytes:bytes length:o[2] atIndex:2]; cur_rtlab[3] = 0; cur_rtlab_len[3] = 0; }
                    }
                    break;
                }
                break;
            }
            case K_DRAW:
                if (len != 6 || !render) { ok = 0; break; }
                render_dirty = 3;
                PT_NOTE(cur_rpipe, 1);
                st_draw++;
                [render drawPrimitives:(MTLPrimitiveType)o[0] vertexStart:o[1] vertexCount:o[2] instanceCount:o[3] baseInstance:o[4]];
                break;
            case K_DRAW_INDEXED:
                if (len != 9 || !render) { ok = 0; break; }
                render_dirty = 3;
                PT_NOTE(cur_rpipe, 1);
                st_draw++;
                [render drawIndexedPrimitives:(MTLPrimitiveType)o[0] indexCount:o[1]
                                    indexType:o[2] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                                  indexBuffer:OBJ(o[3]) indexBufferOffset:o[4]
                                instanceCount:o[5] baseVertex:(NSInteger)o[6] baseInstance:o[7]];
                break;
            case K_UPLOAD:
                if (len != 14) { ok = 0; break; }
                BLIT
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] sourceBytesPerRow:o[2] sourceBytesPerImage:o[3]
                          sourceSize:MTLSizeMake(o[10], o[11], o[12]) toTexture:OBJ(o[4]) destinationSlice:o[6]
                    destinationLevel:o[5] destinationOrigin:MTLOriginMake(o[7], o[8], o[9])];
                break;
            case K_COPY_DEPTH_PLANE: {
                if (len != 16) { ok = 0; break; }
                if (!depth_scratch) {
                    // A failed optional copy must not cancel other work in this submission.
                    static _Atomic u64 skipped;
                    u64 n = atomic_fetch_add(&skipped, 1) + 1;
                    if ((n & (n - 1)) == 0) fprintf(stderr, "mix_metal: depth-plane scratch unavailable (%llu)\n", n);
                    break;
                }
                id<MTLTexture> src = OBJ(o[0]), dst = OBJ(o[9]);
                NSUInteger row = (o[6] * 4 + 255) & ~255ull, image = row * o[7];
                if (image * o[8] > depth_scratch.length) { ok = 0; break; }
                MTLSize size = MTLSizeMake(o[6], o[7], o[8]);
                MTLBlitOption read = src.pixelFormat == MTLPixelFormatDepth32Float_Stencil8
                    ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone;
                MTLBlitOption write = dst.pixelFormat == MTLPixelFormatDepth32Float_Stencil8
                    ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone;
                // Fence both uses of the untracked scratch, including consecutive copies.
                // The second encoder reads what the first wrote into it, so
                // neither may start without the wait whatever the port's bit
                // says (`crate::encfence`: the copy is marked as reaching
                // what its operands do not name, and this is the same rule on
                // the one encoder the walk cannot see).
                const int fence_skip_kept = fence_skip;
                fence_skip = 0;
                END_BLIT
                BLIT
                [blit copyFromTexture:src sourceSlice:o[1] sourceLevel:o[2]
                    sourceOrigin:MTLOriginMake(o[3], o[4], o[5]) sourceSize:size
                    toBuffer:depth_scratch destinationOffset:0 destinationBytesPerRow:row
                    destinationBytesPerImage:image options:read];
                END_BLIT
                BLIT
                [blit copyFromBuffer:depth_scratch sourceOffset:0 sourceBytesPerRow:row
                    sourceBytesPerImage:image sourceSize:size toTexture:dst destinationSlice:o[10]
                    destinationLevel:o[11] destinationOrigin:MTLOriginMake(o[12], o[13], o[14]) options:write];
                END_BLIT
                fence_skip = fence_skip_kept;
                break;
            }
            case K_COPY_TEXTURE:
                if (len != 16) { ok = 0; break; }
                BLIT
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[1] sourceLevel:o[2] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toTexture:OBJ(o[9]) destinationSlice:o[10]
                     destinationLevel:o[11] destinationOrigin:MTLOriginMake(o[12], o[13], o[14])];
                break;
            case K_DOWNLOAD:
                if (len != 14) { ok = 0; break; }
                BLIT
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[2] sourceLevel:o[1] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toBuffer:OBJ(o[9]) destinationOffset:o[10]
               destinationBytesPerRow:o[11] destinationBytesPerImage:o[12]];
                break;
            case K_VERTEX_BUFFERS: {
                if (len < 2 || !render || len != 2 + 4 * o[0]) { ok = 0; break; }
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *b = o + 1 + 4 * i;
                    u64 slot = b[0];
                    if (slot < 16) {
                        if (cur_vb[slot][0] == b[1] && cur_vb[slot][1] == b[2] && cur_vb[slot][2] == b[3]) continue;
                        cur_vb[slot][0] = b[1]; cur_vb[slot][1] = b[2]; cur_vb[slot][2] = b[3];
                    }
                    [render setVertexBuffer:OBJ(b[1]) offset:b[2] attributeStride:b[3] atIndex:6 + slot];
                }
                break;
            }
            case K_DRAW_GEOMETRY: {
                if (len != 11 || !render) { ok = 0; break; }
                uint32_t count = (uint32_t)o[2], instances = (uint32_t)o[3];
                uint32_t vertices = (uint32_t)o[7], prims = (uint32_t)o[8];
                if (!count || !instances || !vertices || !prims) break;
                // {count, instances, first, base instance} drawn, {count,
                // instances, first index, base vertex, base instance} indexed.
                uint32_t args[5] = {count, instances, (uint32_t)o[4], (uint32_t)(o[0] ? o[5] : o[6]), (uint32_t)(o[0] ? o[6] : 0)};
                struct draw_info info = {
                    .index_type = (uint16_t)o[0], .topology = 3,
                    .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                    .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[9] ? o[9] : 1),
                    .index_buffer = o[1],
                };
                [render setObjectBytes:args length:sizeof(args) atIndex:4];
                [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                render_dirty = 3;
                PT_NOTE(cur_rpipe, 1);
                st_mesh++;
                [render drawMeshThreadgroups:MTLSizeMake((count + vertices - 1) / vertices, instances, 1)
                 threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                break;
            }
            case K_DRAW_MESH:
                if (len != 7 || !render) { ok = 0; break; }
                render_dirty = 3;
                PT_NOTE(cur_rpipe, 1);
                st_mesh++;
                [render drawMeshThreadgroups:MTLSizeMake(o[0], o[1], o[2])
                 threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(o[3], o[4], o[5])];
                break;
            case K_SYNC_DEPTH: {
                if (len != 6) { ok = 0; break; }
                u64 mode = o[0], w = o[3], h = o[4];
                if (!o[1] || !o[2] || !w || !h) break;
                st_sdepth++;
                if (mode == 1 || mode == 3 || mode == 5) {
                    // Depth/stencil -> color uint twin: compute read of depth/stencil is valid on Metal.
                    u64 pidx = mode == 1 ? 1 : (mode == 3 ? 2 : 3);
                    __unsafe_unretained id<MTLComputePipelineState> sp = sync_depth_pipeline(pidx);
                    if (!sp) break;
                    COMPUTE
                    if (BARRIER_OWED(compute_dirty)) {
                        // Compute may have written buffers as well as textures, so
                        // a texture-only barrier cannot clear the dirty flag.
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        compute_dirty = 0;
                    }
                    u64 sp_tag = (u64)(uintptr_t)sp | (1ull << 63);
                    if (cur_cpipe != sp_tag) {
                        [compute setComputePipelineState:sp];
                        cur_cpipe = sp_tag;
                    }
                    [compute setTexture:OBJ(o[1]) atIndex:0];
                    [compute setTexture:OBJ(o[2]) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((w + 7) / 8, (h + 7) / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    int next_needs_barrier = 1;
                    if (at + len < a->words) {
                        const u64 *nc = o - 1 + len;
                        u64 nh = nc[0];
                        u64 nk = nh & 0xffff;
                        if (nk == K_SYNC_DEPTH && ((nh >> 16) & 0xffff) == 6) {
                            u64 nm = nc[1];
                            if (nm == 1 || nm == 3 || nm == 5) next_needs_barrier = 0;
                        } else if (nk == K_BARRIER || nk == K_PASS || nk == K_COPY || nk == K_FILL || nk == K_COPY_TEXTURE || nk == K_UPLOAD || nk == K_DOWNLOAD) {
                            next_needs_barrier = 0;
                        }
                    } else {
                        next_needs_barrier = 0;
                    }
                    if (next_needs_barrier) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                        compute_dirty &= ~2;
                    } else {
                        compute_dirty |= 2;
                    }
                } else if (mode == 0 || mode == 2 || mode == 4) {
                    // Color uint twin -> depth/stencil: use blit via scratch buffer (Apple Silicon forbids
                    // compute shader writes directly to depth/stencil pixel formats).
                    __unsafe_unretained id<MTLTexture> sv = OBJ(o[1]);
                    __unsafe_unretained id<MTLTexture> dv = OBJ(o[2]);
                    __unsafe_unretained id<MTLTexture> st = sv.parentTexture ?: sv;
                    NSUInteger sl = sv.parentTexture ? sv.parentRelativeLevel : 0;
                    NSUInteger ss = sv.parentTexture ? sv.parentRelativeSlice : 0;
                    __unsafe_unretained id<MTLTexture> dt = dv.parentTexture ?: dv;
                    NSUInteger dl = dv.parentTexture ? dv.parentRelativeLevel : 0;
                    NSUInteger ds = dv.parentTexture ? dv.parentRelativeSlice : 0;
                    MTLPixelFormat dfmt = dt.pixelFormat;
                    MTLBlitOption bopt = MTLBlitOptionNone;
                    if (dfmt == MTLPixelFormatDepth32Float_Stencil8) {
                        bopt = (mode == 4) ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil;
                    }
                    if (mode == 0 && dfmt != MTLPixelFormatDepth16Unorm) {
                        // Upgraded D16 -> Depth32Float / Depth32Float_Stencil8: batch consecutive
                        // u16-expand slices/mips into one compute encoder + one blit encoder.
                        __unsafe_unretained id<MTLComputePipelineState> sp = sync_depth_pipeline(0);
                        u64 bpr = ((w * 4) + 255ull) & ~255ull;
                        u64 bytes = bpr * h;
                        id<MTLBuffer> ds_buf = (sp && depth_scratch && depth_scratch.length >= bytes) ? depth_scratch : nil;
                        if (!ds_buf) break;
                        struct {
                            __unsafe_unretained id<MTLTexture> sv, dt;
                            NSUInteger dl, ds;
                            u64 w, h, bpr, bytes, off;
                            MTLBlitOption bopt;
                        } ebatch[64];
                        int nb = 1;
                        ebatch[0] = (typeof(ebatch[0])){ sv, dt, dl, ds, w, h, bpr, bytes, 0, bopt };
                        u64 used_off = (bytes + 255ull) & ~255ull;
                        u64 next_at = at + len;
                        const u64 *sw_base = (const u64 *)(uintptr_t)a->stream;
                        while (nb < 64 && next_at < a->words) {
                            u64 nh = sw_base[next_at];
                            if ((nh & 0xffff) != K_SYNC_DEPTH || ((nh >> 16) & 0xffff) != 6) break;
                            const u64 *no = sw_base + next_at + 1;
                            if (no[0] != 0 || !no[1] || !no[2] || !no[3] || !no[4]) break;
                            __unsafe_unretained id<MTLTexture> dv2 = OBJ(no[2]);
                            __unsafe_unretained id<MTLTexture> dt2 = dv2.parentTexture ?: dv2;
                            MTLPixelFormat dfmt2 = dt2.pixelFormat;
                            if (dfmt2 == MTLPixelFormatDepth16Unorm) break;
                            u64 bpr2 = ((no[3] * 4) + 255ull) & ~255ull;
                            u64 bytes2 = bpr2 * no[4];
                            if (used_off + bytes2 > ds_buf.length) break;
                            MTLBlitOption bopt2 = (dfmt2 == MTLPixelFormatDepth32Float_Stencil8)
                                ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone;
                            ebatch[nb++] = (typeof(ebatch[0])){
                                OBJ(no[1]), dt2,
                                dv2.parentTexture ? dv2.parentRelativeLevel : 0,
                                dv2.parentTexture ? dv2.parentRelativeSlice : 0,
                                no[3], no[4], bpr2, bytes2, used_off, bopt2
                            };
                            used_off += (bytes2 + 255ull) & ~255ull;
                            st_sdepth++;
                            next_at += 6;
                        }
                        COMPUTE
                        if (BARRIER_OWED(compute_dirty)) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        [compute setComputePipelineState:sp];
                        RESET_COMPUTE_CACHE();
                        for (int j = 0; j < nb; j++) {
                            uint32_t stride = (uint32_t)(ebatch[j].bpr / 4);
                            [compute setTexture:ebatch[j].sv atIndex:0];
                            [compute setBuffer:ds_buf offset:ebatch[j].off atIndex:0];
                            [compute setBytes:&stride length:sizeof(stride) atIndex:1];
                            [compute dispatchThreadgroups:MTLSizeMake((ebatch[j].w + 7) / 8, (ebatch[j].h + 7) / 8, 1)
                                    threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        }
                        BLIT
                        for (int j = 0; j < nb; j++) {
                            [blit copyFromBuffer:ds_buf sourceOffset:ebatch[j].off
                               sourceBytesPerRow:ebatch[j].bpr sourceBytesPerImage:ebatch[j].bytes
                                      sourceSize:MTLSizeMake(ebatch[j].w, ebatch[j].h, 1)
                                       toTexture:ebatch[j].dt destinationSlice:ebatch[j].ds destinationLevel:ebatch[j].dl
                               destinationOrigin:MTLOriginMake(0, 0, 0) options:ebatch[j].bopt];
                        }
                        at = next_at - len;
                    } else {
                        u64 bpp = (mode == 0) ? 2 : (mode == 2 ? 4 : 1);
                        u64 bpr = ((w * bpp) + 255ull) & ~255ull;
                        u64 bytes = bpr * h;
                        id<MTLBuffer> ds_buf = (depth_scratch && depth_scratch.length >= bytes) ? depth_scratch : nil;
                        if (!ds_buf) break;
                        struct {
                            __unsafe_unretained id<MTLTexture> st, dt;
                            NSUInteger sl, ss, dl, ds;
                            u64 w, h, bpr, bytes, off;
                            MTLBlitOption bopt;
                        } dbatch[64];
                        int nb = 1;
                        dbatch[0] = (typeof(dbatch[0])){ st, dt, sl, ss, dl, ds, w, h, bpr, bytes, 0, bopt };
                        u64 used_off = (bytes + 255ull) & ~255ull;
                        u64 next_at = at + len;
                        const u64 *sw_base = (const u64 *)(uintptr_t)a->stream;
                        while (nb < 64 && next_at < a->words) {
                            u64 nh = sw_base[next_at];
                            if ((nh & 0xffff) != K_SYNC_DEPTH || ((nh >> 16) & 0xffff) != 6) break;
                            const u64 *no = sw_base + next_at + 1;
                            u64 nm = no[0];
                            if ((nm != 0 && nm != 2 && nm != 4) || !no[1] || !no[2] || !no[3] || !no[4]) break;
                            __unsafe_unretained id<MTLTexture> sv2 = OBJ(no[1]);
                            __unsafe_unretained id<MTLTexture> dv2 = OBJ(no[2]);
                            __unsafe_unretained id<MTLTexture> dt2 = dv2.parentTexture ?: dv2;
                            MTLPixelFormat dfmt2 = dt2.pixelFormat;
                            if (nm == 0 && dfmt2 != MTLPixelFormatDepth16Unorm) break;
                            u64 bpp2 = (nm == 0) ? 2 : (nm == 2 ? 4 : 1);
                            u64 bpr2 = ((no[3] * bpp2) + 255ull) & ~255ull;
                            u64 bytes2 = bpr2 * no[4];
                            if (used_off + bytes2 > ds_buf.length) break;
                            MTLBlitOption bopt2 = MTLBlitOptionNone;
                            if (dfmt2 == MTLPixelFormatDepth32Float_Stencil8) {
                                bopt2 = (nm == 4) ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil;
                            }
                            dbatch[nb++] = (typeof(dbatch[0])){
                                sv2.parentTexture ?: sv2, dt2,
                                sv2.parentTexture ? sv2.parentRelativeLevel : 0,
                                sv2.parentTexture ? sv2.parentRelativeSlice : 0,
                                dv2.parentTexture ? dv2.parentRelativeLevel : 0,
                                dv2.parentTexture ? dv2.parentRelativeSlice : 0,
                                no[3], no[4], bpr2, bytes2, used_off, bopt2
                            };
                            used_off += (bytes2 + 255ull) & ~255ull;
                            st_sdepth++;
                            next_at += 6;
                        }
                        BLIT
                        for (int j = 0; j < nb; j++) {
                            [blit copyFromTexture:dbatch[j].st sourceSlice:dbatch[j].ss sourceLevel:dbatch[j].sl
                                     sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(dbatch[j].w, dbatch[j].h, 1)
                                         toBuffer:ds_buf destinationOffset:dbatch[j].off
                             destinationBytesPerRow:dbatch[j].bpr destinationBytesPerImage:dbatch[j].bytes];
                        }
                        // Separate write and read on the untracked scratch buffer via a single fence.
                        END_BLIT
                        BLIT
                        for (int j = 0; j < nb; j++) {
                            [blit copyFromBuffer:ds_buf sourceOffset:dbatch[j].off
                               sourceBytesPerRow:dbatch[j].bpr sourceBytesPerImage:dbatch[j].bytes
                                      sourceSize:MTLSizeMake(dbatch[j].w, dbatch[j].h, 1)
                                       toTexture:dbatch[j].dt destinationSlice:dbatch[j].ds destinationLevel:dbatch[j].dl
                               destinationOrigin:MTLOriginMake(0, 0, 0) options:dbatch[j].bopt];
                        }
                        at = next_at - len;
                    }
                }
                break;
            }
            case K_AMBIENT: {
                if (len != 10) { ok = 0; break; }
                __unsafe_unretained id<MTLComputePipelineState> ap = ambient_pipeline(o[0]);
                if (!ap || !ambient_cells || !ambient_points || !o[4] || !o[5] || !o[6]) break;
                st_amb++;
                static const MTLSize tgs[7] = {
                    {8, 4, 1}, {256, 1, 1}, {8, 4, 1}, {8, 4, 1}, {8, 8, 1}, {8, 8, 2}, {8, 8, 1}
                };
                COMPUTE
                if (BARRIER_OWED(compute_dirty)) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [compute setComputePipelineState:ap];
                RESET_COMPUTE_CACHE();
                [compute setBuffer:ambient_cells offset:0 atIndex:0];
                [compute setBuffer:ambient_points offset:0 atIndex:1];
                [compute setBytes:(const void *)(uintptr_t)o[7] length:o[8] atIndex:2];
                if (o[1]) [compute setTexture:OBJ(o[1]) atIndex:0];
                if (o[2]) [compute setTexture:OBJ(o[2]) atIndex:1];
                if (o[3]) [compute setTexture:OBJ(o[3]) atIndex:2];
                [compute dispatchThreadgroups:MTLSizeMake(o[4], o[5], o[6])
                        threadsPerThreadgroup:tgs[o[0]]];
                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                compute_dirty = 0;
                break;
            }
            case K_CLEAR_UAV: {
                if (len != 8) { ok = 0; break; }
                u64 mode = o[0];
                __unsafe_unretained id<MTLComputePipelineState> cp = clear_uav_pipeline(mode);
                if (!cp || !o[1]) break;
                st_cuav++;
                struct clear_uav_args ca = {
                    .v = { (uint32_t)o[5], (uint32_t)(o[5] >> 32), (uint32_t)o[6], (uint32_t)(o[6] >> 32) },
                    .x0 = (uint32_t)o[2],
                    .y0 = (uint32_t)(o[2] >> 32),
                    .w = (uint32_t)o[3],
                    .h = (uint32_t)(o[3] >> 32),
                    .slices = (uint32_t)o[4],
                    .channels = (uint32_t)(o[3] >> 32),
                    .z0 = (uint32_t)(o[4] >> 32),
                    ._pad = 0,
                };
                if (mode == 0) {
                    if (!ca.w) break;
                    COMPUTE
                    if (BARRIER_OWED(compute_dirty)) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setBuffer:OBJ(o[1]) offset:o[2] atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((ca.w + 63) / 64, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    // The clear is complete for the encoders after it, buffers and
                    // textures alike, so no later command reads it before it runs.
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    compute_dirty = 0;
                } else if (mode <= 10) {
                    if (!ca.w || !ca.h) break;
                    u64 z = (mode >= 4) ? (ca.slices ? ca.slices : 1) : 1;
                    COMPUTE
                    if (BARRIER_OWED(compute_dirty)) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:OBJ(o[1]) atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:0];
                    if (mode <= 3) {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, 1)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    } else {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, z)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    }
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    compute_dirty = 0;
                }
                break;
            }
            case K_EXPAND_RECTS_INDIRECT: {
                if (len < 9 || !render) { ok = 0; break; }
                if (rect_scratch && rect_offs && rect_seen < rect_expands) {
                    u64 rslot = o[0] & 0xffffffffu;
                    if (rslot < 16) cur_vb[rslot][0] = 0;
                    [render setVertexBuffer:rect_scratch
                                     offset:rect_offs[rect_seen++]
                            attributeStride:(o[3] & 0xffffffffu)
                                    atIndex:6 + rslot];
                    rect_expanded_next = 1;
                }
                break;
            }
            default:
                ok = 0;
            }
            if (!ok) break;
            at += len;
        }
        END_COMPUTE
        END_BLIT
        END_RENDER
        free(clamped_at);
        free(rect_offs);
#undef RESET_COMPUTE_CACHE
#undef C_PIPE
#undef C_BOFF2
#undef C_DISPATCH
#undef C_IDISPATCH
#undef CLAMP_PRE_BARRIER
#undef RESET_RENDER_CACHE
#undef END_COMPUTE
#undef END_BLIT
#undef END_RENDER
#undef COMPUTE
#undef BLIT
#undef PT_START
#undef PT_NOTE
        if (!ok) {
            a->bad = at;
            [commands encodeSignalEvent:chain_event value:serial];
            [commands encodeSignalEvent:event value:serial];
            [commands commit];
            if (pt_buf) { pt_give(pt_buf); free(pt_at); free(pt_ns); free(pt_pk); free(pt_pc); }
            return 0;
        }
        if (pt_buf) {
            u64 pt_encoders_here = pt_n;
            [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
                if (done.status == MTLCommandBufferStatusCompleted)
                    pt_collect(pt_buf, pt_at, pt_ns, pt_pk, pt_pc, pt_encoders_here);
                pt_give(pt_buf);
                free(pt_at); free(pt_ns); free(pt_pk); free(pt_pc);
            }];
        }
        u64 ts3 = st_on ? now_ns() : 0;
        os_unfair_lock_lock(&residency_lock);
        if (residency_added) {
            st_rcom += residency_commit_adds_locked();
        }
        os_unfair_lock_unlock(&residency_lock);
        u64 ts4 = st_on ? now_ns() : 0;
        [commands encodeSignalEvent:chain_event value:serial];
        [commands encodeSignalEvent:event value:serial];
        // When this command buffer is handed to the GPU, in the same clock
        // `GPUStartTime`/`GPUEndTime` read (both are `mach_absolute_time`
        // based), written as the commit returns: what the completion handler
        // below compares a gap against (`MIX_METAL_WAIT_STATS`).
        __block u64 commit_ns = 0;
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            // Keep pooled scratch, TLAB, rect-expand, depth-sync buffers, and local_fence alive until the GPU finishes.
            (void)scratch;
            (void)tlab;
            (void)rect_scratch;
            (void)depth_scratch;
            (void)local_fence;
            if (done.status == MTLCommandBufferStatusError && error_word) {
                atomic_fetch_add(error_word, 1);
                report_error(done, serial);
            }
            if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                atomic_fetch_add(gpu_word, (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9));
                record_interval(done.GPUStartTime, done.GPUEndTime);
            }
            // The GPU sat idle from the end of the last command buffer this GPU
            // finished to the start of this one (`MIX_METAL_WAIT_STATS`).
            if ((gap_word || late_word) && done.status == MTLCommandBufferStatusCompleted
                && done.GPUEndTime > done.GPUStartTime) {
                u64 start = (u64)(done.GPUStartTime * 1e9), end = (u64)(done.GPUEndTime * 1e9);
                u64 ran = atomic_load(&last_gpu_end);
                // Over a second apart is a stalled run, not a gap in a frame.
                if (ran && start > ran && start - ran < 1000000000ull) {
                    if (gap_word) {
                        atomic_fetch_add(gap_word, start - ran);
                        atomic_fetch_add(gap_count_word, 1);
                    }
                    // The same gap, split where the commit happened: committed
                    // past the previous end means the GPU had already drained
                    // (the work arrived late); committed before it means the
                    // GPU was still busy, so what the buffer waited for is the
                    // driver starting it, `start - commit_ns`.
                    if (commit_ns && commit_ns > ran) {
                        if (late_word) {
                            atomic_fetch_add(late_word, commit_ns - ran);
                            atomic_fetch_add(late_count_word, 1);
                        }
                    } else if (commit_ns && busy_delay_word) {
                        atomic_fetch_add(busy_delay_word, start - commit_ns);
                        atomic_fetch_add(busy_delay_count_word, 1);
                    }
                }
                while (ran < end && !atomic_compare_exchange_weak(&last_gpu_end, &ran, end)) {}
            }
            if (!completion_word) return;
            u64 seen = atomic_load(completion_word);
            while (seen < serial && !atomic_compare_exchange_weak(completion_word, &seen, serial)) {}
        }];
        // Stamped before the commit, so the handler above never reads 0 and a
        // buffer that finishes at once still has a commit time.
        if (late_word || busy_delay_word) commit_ns = now_ns();
        [commands commit];
        u64 ts5 = st_on ? now_ns() : 0;
        if (st_on) {
            pthread_mutex_lock(&submit_lock);
            gstats.cbs++;
            gstats.words += a->words;
            gstats.tlab_bytes += tlab_used;
            gstats.compute_enc += st_cenc;
            gstats.render_enc += st_renc;
            gstats.blit_enc += st_benc;
            gstats.dispatches += st_disp;
            gstats.draws += st_draw;
            gstats.mesh_draws += st_mesh;
            gstats.ind_c_batches += st_icb;
            gstats.ind_c_calls += st_icc;
            gstats.ind_r_batches += st_irb;
            gstats.ind_r_calls += st_irc;
            gstats.barriers_c += st_bc;
            gstats.barriers_r += st_br;
            gstats.ambient += st_amb;
            gstats.sync_depth += st_sdepth;
            gstats.clear_uav += st_cuav;
            gstats.res_commits += st_rcom;
            gstats.ind_c_direct += st_icu1;
            gstats.inline_copy += st_icopy;
            gstats.inline_fill += st_ifill;
            gstats.fence_kept += st_fence_kept;
            gstats.fence_skipped += st_fence_skipped;
            gstats.fence_first += st_fence_first;
            gstats.t_lock_ns += ts1 - ts0;
            gstats.t_scratch_ns += ts2 - ts1;
            gstats.t_enc_ns += ts3 - ts2;
            gstats.t_res_ns += ts4 - ts3;
            gstats.t_com_ns += ts5 - ts4;
            pthread_mutex_unlock(&submit_lock);
        }
        a->serial = serial;
        a->ok = 1;
    }
    return 0;
}

// 8: waits until the GPU has finished serial `serial` or `timeout_ms` passed;
// `done` is the last serial finished.
struct wait_args { u64 serial, timeout_ms, done; };
static NTSTATUS wait_serial(void *p)
{
    struct wait_args *a = p;
    @autoreleasepool {
        [event waitUntilSignaledValue:a->serial timeoutMS:a->timeout_ms];
        a->done = event.signaledValue;
    }
    return 0;
}

// Private texture heap pools: separate long-lived render/depth/UAV targets,
// aliased transient targets (`makeAliasable`), and streamed CPU-fed textures so
// transient allocations never pin unrelated heaps and empty heaps reclaim
// immediately. On <32 GB Macs, 32 MiB heaps cut unused slack in half.
static NSMutableArray<id<MTLHeap>> *tex_heaps;
static NSMutableArray<id<MTLHeap>> *low_mip_heaps;
static NSMutableArray<id<MTLHeap>> *rt_heaps;
static NSMutableArray<id<MTLHeap>> *rt_heaps_small;
static NSMutableArray<id<MTLHeap>> *alias_rt_heaps;
static NSMutableArray<id<MTLHeap>> *buf_heaps;
static os_unfair_lock tex_heap_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock buf_heap_lock = OS_UNFAIR_LOCK_INIT;
static const NSUInteger TEX_HEAP_MAX_ALLOC = 64ull << 20;
static const u64 TEX_FLAG_EXCLUSIVE = 1ull;
static const u64 TEX_FLAG_RT_POOL = 2ull;
static const u64 TEX_FLAG_ALIAS_POOL = 4ull;
static const u64 TEX_FLAG_LOW_MIP_POOL = 8ull;

static NSUInteger tex_heap_bytes(void)
{
    return small_mac() ? (16ull << 20) : (64ull << 20);
}

// Small render targets have their own pool and their own heap size: a 2 MiB
// heap fits four 512 KiB targets and leaves no 30 MiB of slack behind them.
static const NSUInteger RT_SMALL_HEAP_BYTES = 2ull << 20;
static const NSUInteger RT_SMALL_MAX_ALLOC = 512ull << 10;

// `MIX_METAL_SMALL_RT_HEAPS=1`: render targets of at most 512 KiB are
// allocated from `rt_heaps_small` (2 MiB heaps) instead of sharing `rt_heaps`
// with the frame-sized ones, and `rt_heaps` uses 8 MiB heaps on a Mac under
// 32 GB instead of 32 MiB. A target that a pass frees and the next one takes
// again could not use the slack of a heap that a full-size target was holding,
// so the small ones piled up in fresh 32 MiB heaps while those sat half empty
// -- the fragmented growth this pool stops (macbox-gdk a22accf). Off by
// default.
static int small_rt_heaps_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("MIX_METAL_SMALL_RT_HEAPS");
        on = (v && v[0] && strcmp(v, "0") != 0) ? 1 : 0;
        if (on) fprintf(stderr, "mix_metal: small render-target heaps on (<= %llu KiB in %llu MiB heaps)\n",
                        (unsigned long long)(RT_SMALL_MAX_ALLOC >> 10), (unsigned long long)(RT_SMALL_HEAP_BYTES >> 20));
    }
    return on;
}

static NSUInteger rt_heap_bytes(void)
{
    if (small_mac() && small_rt_heaps_on()) return 8ull << 20;
    return small_mac() ? (32ull << 20) : (64ull << 20);
}

static NSUInteger alias_rt_heap_bytes(void)
{
    return 32ull << 20;
}

static NSUInteger buf_heap_bytes(void)
{
    return small_mac() ? (64ull << 20) : (256ull << 20);
}

static void prune_heap_pool_locked(NSMutableArray<id<MTLHeap>> *pool, NSUInteger keep)
{
    if (!pool || pool.count <= keep) return;
    for (NSInteger k = (NSInteger)pool.count - 1; k >= 0 && pool.count > keep; k--) {
        id<MTLHeap> eh = pool[(NSUInteger)k];
        if (eh.usedSize == 0) {
            os_unfair_lock_lock(&residency_lock);
            residency_remove_locked(eh);
            os_unfair_lock_unlock(&residency_lock);
            [pool removeObjectAtIndex:(NSUInteger)k];
        }
    }
}

/// Lets go of every empty heap in the pools and commits residency removals so
/// freed heaps drop out of `device.currentAllocatedSize` immediately.
static void prune_empty_tex_heaps(void)
{
    os_unfair_lock_lock(&tex_heap_lock);
    prune_heap_pool_locked(tex_heaps, 0);
    prune_heap_pool_locked(low_mip_heaps, 0);
    prune_heap_pool_locked(rt_heaps, 0);
    prune_heap_pool_locked(rt_heaps_small, 0);
    prune_heap_pool_locked(alias_rt_heaps, 0);
    os_unfair_lock_unlock(&tex_heap_lock);
    os_unfair_lock_lock(&buf_heap_lock);
    prune_heap_pool_locked(buf_heaps, 0);
    os_unfair_lock_unlock(&buf_heap_lock);
}

/// The bytes one heap pool holds and how much of them is used: the frame line
/// says which pool is the memory (staging, streamed copies, render targets).
static void heap_pool_bytes(NSMutableArray<id<MTLHeap>> *pool, u64 *bytes, u64 *used)
{
    u64 total = 0;
    u64 use = 0;
    for (id<MTLHeap> h in pool) {
        total += (u64)h.allocatedSize;
        use += (u64)h.usedSize;
    }
    *bytes = total;
    *used = use;
}

static id<MTLTexture> alloc_private_texture(MTLTextureDescriptor *d, u64 flags)
{
    MTLSizeAndAlign sa = [device heapTextureSizeAndAlignWithDescriptor:d];
    if (sa.size == 0 || sa.size > TEX_HEAP_MAX_ALLOC) return nil;
    int is_alias = (flags & TEX_FLAG_ALIAS_POOL) != 0;
    int is_rt = !is_alias && (((flags & TEX_FLAG_RT_POOL) != 0) || ((d.usage & MTLTextureUsageRenderTarget) != 0));
    int is_low_mip = !is_alias && !is_rt && (flags & TEX_FLAG_LOW_MIP_POOL) != 0;
    int is_rt_small = is_rt && small_rt_heaps_on() && sa.size <= RT_SMALL_MAX_ALLOC;
    os_unfair_lock_lock(&tex_heap_lock);
    if (!tex_heaps) tex_heaps = [NSMutableArray new];
    if (!rt_heaps) rt_heaps = [NSMutableArray new];
    if (!alias_rt_heaps) alias_rt_heaps = [NSMutableArray new];
    if (is_rt_small && !rt_heaps_small) rt_heaps_small = [NSMutableArray new];
    if (is_low_mip && !low_mip_heaps) low_mip_heaps = [NSMutableArray new];
    NSMutableArray<id<MTLHeap>> *pool = is_alias ? alias_rt_heaps
        : (is_rt_small ? rt_heaps_small : (is_rt ? rt_heaps : (is_low_mip ? low_mip_heaps : tex_heaps)));
    NSUInteger heap_bytes = is_alias ? alias_rt_heap_bytes()
        : (is_rt_small ? RT_SMALL_HEAP_BYTES : (is_rt ? rt_heap_bytes() : tex_heap_bytes()));
    id<MTLTexture> t = nil;
    NSUInteger count = pool.count;
    // First-fit from oldest heap so long-lived textures pack into early heaps
    // and newer heaps empty out cleanly after loading bursts.
    for (NSUInteger k = 0; k < count; k++) {
        id<MTLHeap> h = pool[k];
        if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
            t = [h newTextureWithDescriptor:d];
            if (t) break;
        }
    }
    if (!t) {
        prune_heap_pool_locked(pool, 0);
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypeAutomatic;
        hd.storageMode = MTLStorageModePrivate;
        hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.size = sa.size > heap_bytes ? sa.size : heap_bytes;
        id<MTLHeap> h = [device newHeapWithDescriptor:hd];
        if (h) {
            make_resident(h);
            [pool addObject:h];
            t = [h newTextureWithDescriptor:d];
        }
    }
    os_unfair_lock_unlock(&tex_heap_lock);
    return t;
}

// 9: a texture, made resident. `usage` and `storage` are MTLTextureUsage and
// MTLStorageMode values; `resource_id` is its gpuResourceID for heap entries,
// and `bytes` the allocation's size. `exclusive` is a pool flags bitmask:
// bit 0 = dedicated allocation outside pooled heaps, bit 1 = RT/target pool,
// bit 2 = aliasable transient RT pool, bit 3 = reduced-mip sampled-copy pool.
struct texture_args { u64 type, format, width, height, depth, layers, levels, samples, usage, storage, exclusive, ok, handle, resource_id, bytes; };

static NTSTATUS make_texture(void *p)
{
    struct texture_args *a = p;
    @autoreleasepool {
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = (MTLTextureType)a->type;
        d.pixelFormat = (MTLPixelFormat)a->format;
        d.width = a->width;
        d.height = a->height;
        d.depth = a->depth ? a->depth : 1;
        d.arrayLength = a->layers ? a->layers : 1;
        d.mipmapLevelCount = a->levels ? a->levels : 1;
        d.sampleCount = a->samples ? a->samples : 1;
        d.usage = (MTLTextureUsage)a->usage;
        d.storageMode = (MTLStorageMode)a->storage;
        d.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        id<MTLTexture> t = nil;
        int pooled = 0;
        if (!(a->exclusive & TEX_FLAG_EXCLUSIVE) && a->storage == MTLStorageModePrivate) {
            t = alloc_private_texture(d, a->exclusive);
            pooled = (t != nil);
        }
        if (!t) t = [device newTextureWithDescriptor:d];
        if (!t) return 0;
        if (!pooled) make_resident(t);
        a->bytes = t.allocatedSize;
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// 10: a sampler that heaps can hold. Filters, address modes and the compare
// function are MTLSampler* values; the LOD clamps and the bias are float bits.
struct sampler_args { u64 min, mag, mip, u, v, w, compare, anisotropy, lod_min, lod_max, border, lod_bias, normalized, ok, handle, resource_id; };
static NTSTATUS make_sampler(void *p)
{
    struct sampler_args *a = p;
    @autoreleasepool {
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        d.minFilter = (MTLSamplerMinMagFilter)a->min;
        d.magFilter = (MTLSamplerMinMagFilter)a->mag;
        d.mipFilter = (MTLSamplerMipFilter)a->mip;
        d.sAddressMode = (MTLSamplerAddressMode)a->u;
        d.tAddressMode = (MTLSamplerAddressMode)a->v;
        d.rAddressMode = (MTLSamplerAddressMode)a->w;
        d.compareFunction = (MTLCompareFunction)a->compare;
        d.maxAnisotropy = a->anisotropy ? a->anisotropy : 1;
        float lod_min, lod_max;
        uint32_t bits = (uint32_t)a->lod_min;
        memcpy(&lod_min, &bits, 4);
        bits = (uint32_t)a->lod_max;
        memcpy(&lod_max, &bits, 4);
        d.lodMinClamp = lod_min;
        d.lodMaxClamp = lod_max;
        // The title's own MipLODBias, which Metal carries from macOS 26
        // (S4.6, [-16, 15.999], default 0). Older systems drop it.
        if (@available(macOS 26.0, *)) {
            uint32_t bias_bits = (uint32_t)a->lod_bias;
            float lod_bias;
            memcpy(&lod_bias, &bias_bits, 4);
            d.lodBias = lod_bias;
        }
        d.borderColor = (MTLSamplerBorderColor)a->border;
        d.normalizedCoordinates = a->normalized != 0;
        d.supportArgumentBuffers = YES;
        id<MTLSamplerState> s = [device newSamplerStateWithDescriptor:d];
        if (!s) return 0;
        a->resource_id = s.gpuResourceID._impl;
        a->handle = hand_out(s);
        a->ok = 1;
    }
    return 0;
}

// 11: copies bytes between PE memory and a region of a shared texture on the
// CPU: `write` 1 uploads from `memory`, 0 reads into it. For tests and shots;
// the GPU must not be using the texture.
struct region_args { u64 texture, write, level, slice, x, y, z, width, height, depth, memory, row_bytes, image_bytes, ok; };
static NTSTATUS texture_region(void *p)
{
    struct region_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLRegion r = MTLRegionMake3D(a->x, a->y, a->z, a->width, a->height, a->depth ? a->depth : 1);
        if (a->write)
            [t replaceRegion:r mipmapLevel:a->level slice:a->slice withBytes:(const void *)(uintptr_t)a->memory
                 bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes];
        else
            [t getBytes:(void *)(uintptr_t)a->memory bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes
                fromRegion:r mipmapLevel:a->level slice:a->slice];
        a->ok = 1;
    }
    return 0;
}

// 14: a view of a texture in another format, type, range of levels and
// slices, or channel order (`swizzle`: MTLTextureSwizzle red, green, blue,
// alpha in bytes 0-3; 0 keeps the identity).
struct view_args { u64 texture, format, type, level, levels, slice, slices, swizzle, ok, handle, resource_id; };
static NTSTATUS make_view(void *p)
{
    struct view_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLTextureSwizzleChannels s = MTLTextureSwizzleChannelsDefault;
        if (a->swizzle)
            s = MTLTextureSwizzleChannelsMake(a->swizzle & 0xff, a->swizzle >> 8 & 0xff, a->swizzle >> 16 & 0xff, a->swizzle >> 24 & 0xff);
        id<MTLTexture> v = [t newTextureViewWithPixelFormat:(MTLPixelFormat)a->format textureType:(MTLTextureType)a->type
                                                     levels:NSMakeRange(a->level, a->levels)
                                                     slices:NSMakeRange(a->slice, a->slices)
                                                    swizzle:s];
        if (!v) return 0;
        a->resource_id = v.gpuResourceID._impl;
        a->handle = hand_out(v);
        a->ok = 1;
    }
    return 0;
}

// 15: a typed buffer view: a texture buffer of `width` texels of `format`
// over `buffer` from byte `offset` (16-byte aligned), read and written by
// shaders. The converter takes a typed view's heap entry as {address,
// the texture buffer's resource id, length}; it applies no element offset
// of its own, so the view starts where the title's does.
struct buffer_view_args { u64 buffer, offset, width, format, bytes_per_texel, ok, handle, resource_id; };
static NTSTATUS make_buffer_view(void *p)
{
    struct buffer_view_args *a = p;
    @autoreleasepool {
        id<MTLBuffer> b = OBJ(a->buffer);
        MTLTextureUsage usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        switch (a->format) {
        // Non-writable Metal pixel formats (A8, sRGB, packed 16-bit, RGB9E5):
        // requesting ShaderWrite makes newTextureWithDescriptor return nil.
        case 1: case 11: case 31: case 40: case 41: case 42: case 43: case 71: case 81: case 93:
            usage = MTLTextureUsageShaderRead;
            break;
        default:
            break;
        }
        MTLTextureDescriptor *d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:(MTLPixelFormat)a->format
                                                                                         width:a->width
                                                                               resourceOptions:b.resourceOptions
                                                                                         usage:usage];
        id<MTLTexture> t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        if (!t && (usage & MTLTextureUsageShaderWrite)) {
            d.usage = MTLTextureUsageShaderRead;
            t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        }
        if (!t) return 0;
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// Shared buffer heap pool for PhysicalHeap sections <= 32 MiB (64 KiB aligned),
// keeping the residency set small even when the title allocates many small
// physical-page sections.
static const NSUInteger BUF_HEAP_MAX_ALLOC = 32ull << 20;

// 16: allocates a shared, untracked Metal buffer of `len` bytes (zeroed) for
// backing a physical-page section, made resident (directly or via its heap).
// 16: a shared, untracked Metal buffer of `len` zeroed bytes. `exclusive`
// makes it a buffer of its own rather than a suballocation of a pooled heap:
// the GPU's residency set holds a heap as one allocation, so only a buffer of
// its own can leave the set without the others in its heap
// (`MIX_METAL_WRAP_BUDGET_MB`, the pieces of a physical section).
struct new_buffer_args { u64 len, exclusive, ok, handle, gpu, cpu; };
static NTSTATUS make_buffer(void *p)
{
    struct new_buffer_args *a = p;
    @autoreleasepool {
        if (a->len == 0) return 0;
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b = nil;
        int pooled = 0;
        // Suballocate 64 KiB-multiple sections up to 32 MiB from shared heaps
        // (32 MiB heaps on <32 GB Macs, 256 MiB on larger Macs); verify 16 KiB
        // page alignment required by mach_vm_remap.
        NSUInteger heap_bytes = buf_heap_bytes();
        if (!a->exclusive && a->len <= BUF_HEAP_MAX_ALLOC && (a->len & 0xffffull) == 0) {
            MTLSizeAndAlign sa = [device heapBufferSizeAndAlignWithLength:a->len options:opts];
            if (sa.size > 0 && sa.size <= heap_bytes) {
                os_unfair_lock_lock(&buf_heap_lock);
                if (!buf_heaps) buf_heaps = [NSMutableArray new];
                NSUInteger count = buf_heaps.count;
                for (NSUInteger k = 0; k < count; k++) {
                    id<MTLHeap> h = buf_heaps[k];
                    if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                            break;
                        }
                    }
                }
                if (!b) {
                    prune_heap_pool_locked(buf_heaps, 0);
                    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
                    hd.type = MTLHeapTypeAutomatic;
                    hd.storageMode = MTLStorageModeShared;
                    hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
                    hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    hd.size = heap_bytes;
                    id<MTLHeap> h = [device newHeapWithDescriptor:hd];
                    if (h) {
                        make_resident(h);
                        [buf_heaps addObject:h];
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                        }
                    }
                }
                os_unfair_lock_unlock(&buf_heap_lock);
            }
        }
        if (pooled) {
            // Reused heap regions are not guaranteed zeroed by Metal.
            memset(b.contents, 0, a->len);
        } else {
            b = [device newBufferWithLength:a->len options:opts];
            if (!b) return 0;
            make_resident(b);
        }
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->cpu = (u64)(uintptr_t)b.contents;
        a->ok = 1;
    }
    return 0;
}

// 17: keeps the allocations behind `count` handles (a PE-side array of u64)
// in the GPU residency set (`on` 1) or takes them out (0) until the next `on`,
// and reports the set's totals. `count` 0 only reports. Every resource here is
// untracked, so residency is what lets the GPU touch an allocation: a resource
// taken out stays alive and keeps its address, and the caller puts it back
// before a submission names it again.
struct resident_args { u64 handles, count, on, ok, refused, skipped, members, bytes, allocations, allocated, working_set,
                      heap_bytes, heap_used, heaps, tex_bytes, textures, buf_bytes, buffers, scratch_bytes,
                      staging_bytes, staging_used, copy_heap_bytes, copy_heap_used, rt_heap_bytes, rt_heap_used,
                      alias_rt_bytes, alias_rt_used, evicted_bytes; };
static NTSTATUS resident_call(void *p)
{
    struct resident_args *a = p;
    @autoreleasepool {
        const u64 *handles = (const u64 *)(uintptr_t)a->handles;
        u64 done = 0;
        u64 full = 0;
        // The scratch rings are written by submissions under the submit lock;
        // trim and read their sizes under it too, before the residency lock
        // (which a submission takes while it holds that one).
        pthread_mutex_lock(&submit_lock);
        scratch_trim(last_serial, event.signaledValue);
        u64 scratch_bytes = scratch_ring_bytes();
        pthread_mutex_unlock(&submit_lock);
        // The heap pools have their own locks, and pruning takes the
        // residency lock from inside them: both before the residency lock, in
        // the order the allocation paths take them.
        u64 staging_bytes = 0, staging_used = 0, copy_heap_bytes = 0, copy_heap_used = 0;
        u64 rt_heap_bytes_out = 0, rt_heap_used_out = 0, alias_rt_bytes = 0, alias_rt_used = 0;
        prune_empty_tex_heaps();
        os_unfair_lock_lock(&tex_heap_lock);
        heap_pool_bytes(tex_heaps, &copy_heap_bytes, &copy_heap_used);
        u64 low_mip_bytes = 0, low_mip_used = 0;
        heap_pool_bytes(low_mip_heaps, &low_mip_bytes, &low_mip_used);
        copy_heap_bytes += low_mip_bytes;
        copy_heap_used += low_mip_used;
        heap_pool_bytes(rt_heaps, &rt_heap_bytes_out, &rt_heap_used_out);
        u64 rt_small_bytes = 0, rt_small_used = 0;
        heap_pool_bytes(rt_heaps_small, &rt_small_bytes, &rt_small_used);
        rt_heap_bytes_out += rt_small_bytes;
        rt_heap_used_out += rt_small_used;
        heap_pool_bytes(alias_rt_heaps, &alias_rt_bytes, &alias_rt_used);
        os_unfair_lock_unlock(&tex_heap_lock);
        os_unfair_lock_lock(&buf_heap_lock);
        heap_pool_bytes(buf_heaps, &staging_bytes, &staging_used);
        os_unfair_lock_unlock(&buf_heap_lock);
        os_unfair_lock_lock(&residency_lock);
        for (u64 k = 0; a->count && k < a->count; k++) {
            u64 raw_h = handles[k];
            // Valid Metal handles are heap-allocated Obj-C objects (8-byte
            // aligned, never tagged pointers or low synthetic test integers).
            if (raw_h < 0x100000ull || (raw_h & 7ull) != 0) continue;
            id object = OBJ(raw_h);
            if (!object) continue;
            // A resource in a heap is resident through the heap, and a view
            // through its parent; the heap or parent is the allocation.
            id<MTLAllocation> owner = object;
            if ([object conformsToProtocol:@protocol(MTLResource)]) {
                id<MTLResource> r = (id<MTLResource>)object;
                if (r.heap) owner = r.heap;
            }
            if (![owner conformsToProtocol:@protocol(MTLAllocation)]) continue;
            if (a->on) {
                if (residency_count() >= RESIDENCY_MAX_ALLOCATIONS) {
                    // Refused: the set may not grow past the cap. The caller
                    // keeps what it can and logs.
                    full++;
                    continue;
                }
                residency_add_locked(owner, 0);
            } else {
                residency_remove_locked(owner);
                residency_evicted_mark_locked(owner);
            }
            done++;
        }
        // Always commit any pending adds/removals (including empty heaps
        // pruned above and recently released handles) before sampling sizes.
        residency_commit_locked();
        a->ok = done;
        a->refused = full;
        a->skipped = residency_kept_off;
        a->members = residency_count();
        u64 total_bytes = 0, total_allocs = 0;
        for (int s = 0; s < RES_SHARDS; s++) {
            if (res_shards[s]) {
                total_bytes += res_shards[s].allocatedSize;
                total_allocs += res_shards[s].allocationCount;
            }
        }
        a->bytes = total_bytes;
        a->allocations = total_allocs;
        // What the set is made of, and what the device holds outside it (the
        // difference between `allocated` and `bytes`): on an 18 GB Mac that was
        // 3,061 MiB in run jd-17, more than the texture copies themselves.
        a->heap_bytes = residency_heap_bytes;
        a->heap_used = residency_heap_used_bytes();
        a->heaps = residency_heaps;
        a->tex_bytes = residency_tex_bytes;
        a->textures = residency_textures;
        a->buf_bytes = residency_buf_bytes;
        a->buffers = residency_buffers;
        a->scratch_bytes = scratch_bytes;
        a->staging_bytes = staging_bytes;
        a->staging_used = staging_used;
        a->copy_heap_bytes = copy_heap_bytes;
        a->copy_heap_used = copy_heap_used;
        a->rt_heap_bytes = rt_heap_bytes_out;
        a->rt_heap_used = rt_heap_used_out;
        a->alias_rt_bytes = alias_rt_bytes;
        a->alias_rt_used = alias_rt_used;
        a->evicted_bytes = residency_evicted_bytes;
        os_unfair_lock_unlock(&residency_lock);
        a->allocated = device.currentAllocatedSize;
        a->working_set = device.recommendedMaxWorkingSetSize;
    }
    return 0;
}

// 18: marks a heap-backed texture/buffer aliasable (`makeAliasable`) so its
// heap bytes can be immediately reused by subsequent allocations on the same
// `MTLHeap` (synchronized by the queue's global `MTLFence`). The caller must
// never submit future GPU commands referencing `handle` after this call.
struct aliasable_args { u64 handle, ok; };
static NTSTATUS make_aliasable(void *p)
{
    struct aliasable_args *a = p;
    @autoreleasepool {
        id object = OBJ(a->handle);
        if (!object) return 0;
        if ([object conformsToProtocol:@protocol(MTLTexture)] && [(id<MTLTexture>)object parentTexture] != nil)
            return 0;
        if ([object conformsToProtocol:@protocol(MTLResource)]) {
            id<MTLResource> r = (id<MTLResource>)object;
            os_unfair_lock_lock(&tex_heap_lock);
            if (r.heap && !r.isAliasable) {
                [r makeAliasable];
                a->ok = 1;
            }
            os_unfair_lock_unlock(&tex_heap_lock);
        }
    }
    return 0;
}

// 19: a zero-copy 2D linear texture backed directly by a shared MTLBuffer
// over title memory (zero copy_heap, zero detile, zero upload).
struct linear_tex_args { u64 buffer, offset, width, height, row_bytes, format, usage, ok, handle, resource_id; };
static NTSTATUS make_linear_texture(void *p)
{
    struct linear_tex_args *a = p;
    @autoreleasepool {
        id<MTLBuffer> b = OBJ(a->buffer);
        if (!b || !a->width || !a->height || !a->row_bytes) return 0;
        MTLPixelFormat fmt = (MTLPixelFormat)a->format;
        NSUInteger align = [device minimumLinearTextureAlignmentForPixelFormat:fmt];
        if (!align || (a->offset % align) != 0 || (a->row_bytes % align) != 0) return 0;
        u64 need = a->row_bytes * a->height;
        if (a->offset > b.length || need > b.length - a->offset) return 0;
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                     width:a->width
                                                                                    height:a->height
                                                                                 mipmapped:NO];
        d.storageMode = b.storageMode;
        d.cpuCacheMode = b.cpuCacheMode;
        d.hazardTrackingMode = b.hazardTrackingMode;
        d.usage = (MTLTextureUsage)a->usage;
        id<MTLTexture> t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->row_bytes];
        if (!t) return 0;
        // Stays resident through its parent MTLBuffer (`release_handle` sees `t.buffer != nil`).
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

__attribute__((visibility("default"))) const void *__wine_unix_call_funcs[] = {
    init,
    nop,
    make_layer,
    present,
    wrap,
    release_handle,
    make_pipeline,
    submit,
    wait_serial,
    make_texture,
    make_sampler,
    texture_region,
    make_graphics,
    make_depth,
    make_view,
    make_buffer_view,
    make_buffer,
    resident_call,
    make_aliasable,
    make_linear_texture,
    flush_archives,
    pass_stats,
    begin_submit,
    metal_fx_temporal,
};
OBJC
codesign -s - -f "$so_tmp" 2>/dev/null


# The arm64 half of `MIX_METAL_TEMPORAL_UPSCALE=helper`: a small process that
# owns one MTLFXTemporalScaler, which no x86_64 process can make (the Neural
# Engine refuses the model compile under Rosetta). The bridge spawns it and
# drives it over a unix socket, one frame at a time.
helper="$out/x86_64-unix/mix_metal_helper"
helper_tmp="$helper.tmp.$$"
trap 'rm -f "$so_tmp" "$dll_tmp" "$helper_tmp"' EXIT
/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -g -fobjc-arc -Wall \
    -framework Metal -framework MetalFX -framework Foundation -framework IOSurface \
    -o "$helper_tmp" -x objective-c - <<'OBJCH'
// The scaler lives here because an arm64 process is not refused the Neural
// Engine's model compile. Everything else about the handoff is the bridge's:
// this reads one request struct, scales, and answers when the GPU is done.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <IOSurface/IOSurface.h>
#include <mach/mach_time.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <stdio.h>
#include <string.h>

struct msg {
    uint32_t kind, frame;
    float jitter_x, jitter_y, pre_exposure;
    float motion_scale_x, motion_scale_y;
    uint32_t reset, depth_reversed;
    uint32_t io_color, io_depth, io_motion, io_out, io_prev;
    uint32_t width, height, out_width, out_height;
    uint32_t sig_len, done_len;
    double sent_ms;
};
struct reply { double encode_ms, gpu_ms, commit_ms, create_ms; uint32_t ok; };

static int read_full(int fd, void *buf, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, (char *)buf + got, n - got);
        if (r <= 0) return 0;
        got += (size_t)r;
    }
    return 1;
}
static int write_full(int fd, const void *buf, size_t n) {
    size_t put = 0;
    while (put < n) {
        ssize_t w = write(fd, (const char *)buf + put, n - put);
        if (w <= 0) return 0;
        put += (size_t)w;
    }
    return 1;
}
static id<MTLTexture> from_io(id<MTLDevice> device, IOSurfaceRef surface, MTLPixelFormat format,
        NSUInteger w, NSUInteger h) {
    if (!surface) return nil;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
        width:w height:h mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    td.storageMode = MTLStorageModeShared;
    return [device newTextureWithDescriptor:td iosurface:surface plane:0];
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) return 2;
        int server = socket(AF_UNIX, SOCK_STREAM, 0);
        if (server < 0) return 2;
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", argv[1]);
        unlink(argv[1]);
        if (bind(server, (struct sockaddr *)&addr, sizeof(addr)) != 0) return 2;
        if (listen(server, 1) != 0) return 2;
        int fd = accept(server, NULL, NULL);
        if (fd < 0) return 2;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = device ? [device newCommandQueue] : nil;
        if (!queue) return 3;
        id<MTLTexture> color = nil, depth = nil, motion = nil, out = nil;
        id<MTLFXTemporalScaler> scaler = nil;
        // A scaler this process has just made has no history: its first encode
        // resets, whatever the title's own reset says on that frame.
        int fresh = 0;
        for (;;) {
            struct msg m;
            if (!read_full(fd, &m, sizeof(m))) break;
            if (m.kind == 3) break;
            if (m.kind == 1) {
                color = from_io(device, IOSurfaceLookup(m.io_color), MTLPixelFormatRGBA16Float,
                        m.width, m.height);
                depth = from_io(device, IOSurfaceLookup(m.io_depth), MTLPixelFormatR32Float,
                        m.width, m.height);
                motion = from_io(device, IOSurfaceLookup(m.io_motion), MTLPixelFormatRG16Float,
                        m.width, m.height);
                out = from_io(device, IOSurfaceLookup(m.io_out), MTLPixelFormatBGRA8Unorm,
                        m.out_width, m.out_height);
                struct reply r;
                memset(&r, 0, sizeof(r));
                if (color && depth && motion && out) {
                    uint64_t start = mach_absolute_time();
                    MTLFXTemporalScalerDescriptor *desc = [MTLFXTemporalScalerDescriptor new];
                    desc.colorTextureFormat = MTLPixelFormatRGBA16Float;
                    desc.depthTextureFormat = MTLPixelFormatR32Float;
                    desc.motionTextureFormat = MTLPixelFormatRG16Float;
                    desc.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
                    desc.inputWidth = m.width;
                    desc.inputHeight = m.height;
                    desc.outputWidth = m.out_width;
                    desc.outputHeight = m.out_height;
                    desc.autoExposureEnabled = YES;
                    desc.requiresSynchronousInitialization = YES;
                    scaler = [desc newTemporalScalerWithDevice:device];
                    mach_timebase_info_data_t tb;
                    mach_timebase_info(&tb);
                    r.create_ms = (double)(mach_absolute_time() - start) *
                        (double)tb.numer / (double)tb.denom / 1e6;
                }
                r.ok = scaler ? 1 : 0;
                if (!write_full(fd, &r, sizeof(r))) break;
                if (!scaler) break;
                fresh = 1;
                continue;
            }
            if (m.kind == 2 && scaler) {
                uint64_t start = mach_absolute_time();
                scaler.colorTexture = color;
                scaler.depthTexture = depth;
                scaler.motionTexture = motion;
                scaler.outputTexture = out;
                scaler.jitterOffsetX = m.jitter_x;
                scaler.jitterOffsetY = m.jitter_y;
                scaler.preExposure = m.pre_exposure;
                scaler.reset = (m.reset || fresh) ? YES : NO;
                fresh = 0;
                scaler.depthReversed = m.depth_reversed ? YES : NO;
                scaler.motionVectorScaleX = m.motion_scale_x;
                scaler.motionVectorScaleY = m.motion_scale_y;
                id<MTLCommandBuffer> commands = [queue commandBuffer];
                [scaler encodeToCommandBuffer:commands];
                [commands commit];
                [commands waitUntilCompleted];
                struct reply r;
                memset(&r, 0, sizeof(r));
                mach_timebase_info_data_t tb;
                mach_timebase_info(&tb);
                r.encode_ms = (double)(mach_absolute_time() - start) *
                    (double)tb.numer / (double)tb.denom / 1e6;
                r.gpu_ms = (commands.GPUStartTime > 0 && commands.GPUEndTime > 0)
                    ? (commands.GPUEndTime - commands.GPUStartTime) * 1000.0 : -1;
                r.ok = commands.status == MTLCommandBufferStatusCompleted ? 1 : 0;
                scaler.colorTexture = nil;
                scaler.depthTexture = nil;
                scaler.motionTexture = nil;
                scaler.outputTexture = nil;
                if (!write_full(fd, &r, sizeof(r))) break;
                if (!r.ok) break;
            }
        }
        close(fd);
        close(server);
    }
    return 0;
}
OBJCH
mv -f "$helper_tmp" "$helper"

"$cc" -O2 -shared -o "$dll_tmp" -x c - <<'C'
/* The PE side of the Metal bridge: nothing but a module for Wine to bind
   mix_metal.so to. Mix finds the library's calls through ntdll. */
#include <windows.h>
BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved)
{
    (void)instance; (void)reason; (void)reserved;
    return TRUE;
}
C
# Wine treats a PE file as builtin when "Wine builtin DLL" and a NUL are at
# offset 0x40 (server/mapping.c). That is in the DOS stub, before the PE
# header (its offset is the 32-bit word at 0x3c), which must start at 0x60
# or later for the 32 bytes to fit.
pe=$(od -An -t u4 -j 60 -N 4 "$dll_tmp" | tr -d ' ')
[ "$pe" -ge 96 ] || { echo "$dll: PE header at $pe, inside the builtin mark" >&2; exit 1; }
{ printf 'Wine builtin DLL'; head -c 16 /dev/zero; } | dd of="$dll_tmp" bs=1 seek=64 conv=notrunc 2>/dev/null
nm -gU "$so_tmp" | grep -q ___wine_unix_call_funcs || { echo "$so: no __wine_unix_call_funcs" >&2; exit 1; }
[ "$(fingerprint "$0" "$cc_file")" = "$sources" ] || {
    echo "Metal bridge sources changed during the build. Launch again to build the current version." >&2
    exit 1
}
built="$(fingerprint "$so_tmp" "$dll_tmp")"
printf '%s\n' "$sources" "$built" >"$receipt_tmp"
mv -f "$so_tmp" "$so"
mv -f "$dll_tmp" "$dll"
mv -f "$receipt_tmp" "$receipt"
