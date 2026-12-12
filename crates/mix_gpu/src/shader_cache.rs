//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by what the
//! translation depends on ([`build`]), so a changed translator never serves
//! an old translation, while rebuilding the rest of Mix keeps them.
//! Each translator's entries are in a folder of their own, named by the
//! start of that key: older translators' folders can be deleted whole.
//! Entries go through `mix_pipeline`'s content-addressed cache, which
//! writes them atomically; an entry that does not read back is translated
//! again. A container that does not translate is kept too, with the reason,
//! so it is not tried again on every run.
//!
//! `mix translate --cache` fills the same cache ahead of a run, through
//! [`host_shader`].
//!
//! The entry is our own encoding of [`HostShader`]; this file's text is part
//! of the key, so changing the encoding invalidates every entry.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use mix_pipeline::{Cache, Converter};
use mix_shader::emit::{HostShader, StaticSampler, UserData};
use mix_shader::{HwStage, RootType};

mod reuse;

/// A made shader and its pixel-shader twin, or why it was not made.
type Made = Result<(HostShader, Option<HostShader>), String>;

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in a folder of `dir` from now on: the folder
/// of this translator, `None` if it cannot be opened.
pub fn use_shader_cache(dir: PathBuf) -> Option<PathBuf> {
    let root = dir;
    let name = blake3::Hash::from(*build()).to_hex()[..16].to_owned();
    let dir = root.join(&name);
    match Cache::open(&dir) {
        Ok(cache) => {
            tracing::info!(dir = %dir.display(), "shader cache");
            // mac: earlier translators' folders, if their translations are
            // to be used until this one's are made.
            reuse::opened(&root, &dir, build());
            // mac (`from macbox-gdk b6bbb2f`): the folders no translation in
            // use comes from go, behind this one's open. A rebuilt translator
            // starts a folder of its own and translates every shader into it
            // again, so a few rebuilds hold gigabytes of entries nothing reads.
            // Off unless `MIX_SHADER_CACHE_PRUNE=1`: another build may still be
            // running from one of those folders, or `MIX_SHADER_CACHE_REUSE`
            // may read them in a later run.
            let mut keep = vec![name];
            keep.extend(reuse::looked_in());
            let _ = crate::switch::on("MIX_SHADER_CACHE_PRUNE").then(|| std::thread::Builder::new()
                .name("mix cache prune".into())
                .spawn(move || {
                    let gone = crate::cache_folder::prune_folders(&root, &keep);
                    if gone != 0 {
                        tracing::info!(gone, "shader cache: earlier translators' folders pruned");
                    }
                }));
            let _ = CACHE.set(cache);
            Some(dir)
        }
        Err(e) => {
            tracing::warn!(error = %e, "no shader cache");
            None
        }
    }
}

/// Shaders found in the cache and translated since the start.
pub fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What a translation depends on besides its container: the translator
/// (`mix_shader::SOURCE_HASH`: its sources, manifest, the lock file and
/// the compiler), the entry's encoding (this file's text) and the
/// translation settings (the loop limit, which a diagnostics build can
/// change at run time, and whether the host's waves are 32 lanes at most,
/// [`host_wave32`]).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = mix_shader::emit::loop_limit();
        if limit != mix_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "MIX_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let base = key(mix_shader::SOURCE_HASH, ENCODING, limit, host_wave32());
        // A table of code patches in use (`MIX_CODE_PATCHES`, mac) keys
        // every translation by its identity; none, nothing changes.
        match mix_shader::code_patches::load() {
            Ok(Some(table)) => {
                tracing::info!(
                    patches = table.patches.len(),
                    "MIX_CODE_PATCHES: stretches of programs' code swapped before translation"
                );
                let mut h = blake3::Hasher::new();
                h.update(&base);
                h.update(b"code patches");
                h.update(&table.identity);
                *h.finalize().as_bytes()
            }
            Ok(None) => base,
            Err(error) => {
                tracing::warn!(%error, "MIX_CODE_PATCHES: the table is not used");
                base
            }
        }
    })
}

/// Whether translations are for a host of 32-lane waves: the host GPU's
/// (made here if it is not yet: the cache belongs to the GPU it was filled
/// on, as the pipeline library does); none without one.
fn host_wave32() -> bool {
    crate::metal::on() || crate::host::host().is_some_and(crate::host::Host::wave32)
}

/// This file, whose `encode` and `decode` define the entries.
const ENCODING: &[u8] = include_bytes!("shader_cache.rs");

fn key(translator: &str, encoding: &[u8], limit: u32, wave32: bool) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(translator.as_bytes());
    h.update(blake3::hash(encoding).as_bytes());
    h.update(&limit.to_le_bytes());
    h.update(&[u8::from(wave32)]);
    *h.finalize().as_bytes()
}

/// Whether translations put 64-bit image atomics under locks: under Wine,
/// whose D3DMetal claims the atomics and leaves the texels untouched.
/// `MIX_ATOMIC_LOCKS=0` or `1` overrides.
fn atomic_locks() -> bool {
    static LOCKS: OnceLock<bool> = OnceLock::new();
    *LOCKS.get_or_init(|| match std::env::var("MIX_ATOMIC_LOCKS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// Whether the lanes of a wave first try their 64-bit atomics' locks in
/// rounds before the lanes still not done take turns (`emit`, "Atomic
/// locks"; #240): wherever [`atomic_locks`] are on. In the game the rounds
/// took a world frame from 7.9 to 2.5 s on an M2 Max, from 5.29 to 0.71 s
/// on an M4 Pro and from 2.9 to 0.88 s on an M4, and left no GPU resets.
/// `MIX_ATOMIC_LOCK_ROUNDS=0` goes back to the turns alone.
fn atomic_lock_rounds() -> bool {
    static ROUNDS: OnceLock<bool> = OnceLock::new();
    *ROUNDS.get_or_init(|| {
        let var = std::env::var("MIX_ATOMIC_LOCK_ROUNDS").ok();
        rounds_on(atomic_locks(), var.as_deref())
    })
}

/// Whether a glc-clear 64-bit `umax` first reduces each texel's lanes of
/// a wave to their maximum key, one representative locking (`emit`,
/// "Atomic locks"; #240): opt-in while it is measured,
/// `MIX_ATOMIC_UMAX=1`. Only with [`atomic_lock_rounds`].
fn atomic_umax() -> bool {
    static UMAX: OnceLock<bool> = OnceLock::new();
    *UMAX.get_or_init(|| {
        atomic_lock_rounds() && std::env::var("MIX_ATOMIC_UMAX").as_deref() == Ok("1")
    })
}

/// The rounds, given whether the locks are on and
/// `MIX_ATOMIC_LOCK_ROUNDS`: on with the locks unless it is `0`.
fn rounds_on(locks: bool, var: Option<&str>) -> bool {
    locks && var != Some("0")
}

/// Whether compute shaders' biased samples run as scaled gradient samples:
/// under Wine, whose D3DMetal ignores the bias there (#30).
/// `MIX_BIAS_AS_GRADIENTS=0` or `1` overrides.
fn bias_as_gradients() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("MIX_BIAS_AS_GRADIENTS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// Whether translations take wave64 programs to run in 32-lane host waves:
/// under Wine, whose D3DMetal reports 32 lanes and ignores `WaveSize(64)`.
/// `MIX_NARROW_WAVES=0` or `1` overrides.
fn narrow_waves() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("MIX_NARROW_WAVES").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// Whether translations for a host of 32-lane waves let a wave64 program
/// that reads across the two halves run with each half answering from its
/// own lanes, instead of refusing it
/// (`mix_shader::emit::Options::halves_local`): only with
/// `MIX_HALVES_LOCAL=1`. An approximation, so never on by itself.
pub fn halves_local() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MIX_HALVES_LOCAL");
        if on {
            tracing::info!(
                "MIX_HALVES_LOCAL=1: wave64 programs that read across 32-lane halves run with each half as its own wave"
            );
        }
        on
    })
}

/// Whether translations for a host of 32-lane waves let a group of one
/// console wave64 share LDS between its two halves with nothing ordering
/// them, instead of refusing it
/// (`mix_shader::emit::Options::halves_shared_lds`): only with
/// `MIX_HALVES_SHARED_LDS=1`. The halves race, so a test, not a fix.
pub fn halves_shared_lds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MIX_HALVES_SHARED_LDS");
        if on {
            tracing::info!(
                "MIX_HALVES_SHARED_LDS=1: one-wave64 groups share LDS between their two 32-lane halves without sync"
            );
        }
        on
    })
}

/// Whether one-wave groups that share LDS get the exact order of
/// `mix_shader::emit::Options::lds_order` where there is one
/// (`MIX_HALVES_LDS_ORDER=1`; the rule is in `mac_switches`).
pub fn halves_lds_order() -> bool {
    crate::mac_switches::lds_order()
}

/// Whether lane reads across 32-lane halves are handed over through
/// group-shared memory where every lane runs
/// (`mix_shader::emit::Options::halves_exchange`,
/// `MIX_HALVES_EXCHANGE=1`; the rule is in `mac_switches`).
pub fn halves_exchange() -> bool {
    crate::mac_switches::exchange()
}

/// Whether buffer loads through a descriptor around the code's constant
/// table read it (`mix_shader::emit::Options::code_table_loads`,
/// `MIX_CODE_TABLE_LOADS=1`; the rule is in `mac_switches`).
pub fn code_table_loads() -> bool {
    crate::mac_switches::code_table_loads()
}

/// Whether the dwords of one console load are read four a call
/// (`mix_shader::emit::Options::wide_loads`, `MIX_SHADER_OPT=64`;
/// the rule is in `mac_switches`).
pub fn wide_loads() -> bool {
    crate::mac_switches::wide_loads()
}

/// Whether, with that, every lane walks the skips around a hand-over
/// (`mix_shader::emit::Options::halves_walk`, `MIX_HALVES_WALK=1`;
/// the rule is in `mac_switches`).
pub fn halves_walk() -> bool {
    crate::mac_switches::walk()
}

/// From ScarlettMac 4921b7e6: whether a descriptor's dwords a program only
/// reads as numbers come from the descriptor's source instead of stopping
/// the program (`mix_shader::emit::Options::descriptor_as_data`; the
/// host then fills a buffer's record count into the view addresses,
/// `descriptor::host`): only with `MIX_DESCRIPTOR_AS_DATA=1`, off by
/// default.
pub fn descriptor_as_data() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MIX_DESCRIPTOR_AS_DATA");
        if on {
            tracing::info!(
                "MIX_DESCRIPTOR_AS_DATA=1: a program reading a descriptor's dwords as numbers \
                 is translated where the descriptor's source answers them"
            );
        }
        on
    })
}

/// Whether, with half-local reads, the Mac port's hand-over across the
/// halves comes before them (`mix_shader::emit::Options::halves_across`,
/// `MIX_HALVES_ACROSS=1`; the rule is in `mac_switches`).
pub fn halves_across() -> bool {
    crate::mac_switches::across()
}

/// Whether one-wave groups that share LDS across loop rounds get barriers
/// where every thread that has not ended meets
/// (`mix_shader::emit::Options::lds_rounds`,
/// `MIX_HALVES_LDS_ROUNDS=1`; the rule is in `mac_switches`).
pub fn halves_lds_rounds() -> bool {
    crate::mac_switches::lds_rounds()
}

/// Whether the halves' walk also opens regions holding whole-wave code, and
/// a first-lane read under a narrowed EXEC is handed over
/// (`mix_shader::emit::Options::halves_whole_wave`,
/// `MIX_HALVES_WHOLE_WAVE=1`; the rule is in `mac_switches`).
pub fn halves_whole_wave() -> bool {
    crate::mac_switches::whole_wave()
}

/// Whether lane-dependent inputs stay out of the values one per console
/// wave in halves (`mix_shader::emit::Options::halves_uniform_strict`,
/// `MIX_HALVES_UNIFORM_STRICT=1`; the rule is in `mac_switches`).
pub fn halves_uniform_strict() -> bool {
    crate::mac_switches::uniform_strict()
}

/// Whether UAV loads after another lane's store get group barriers in
/// wave64 compute programs (`mix_shader::emit::Options::halves_order`,
/// `MIX_HALVES_ORDER=1`; the rule is in `mac_switches`).
pub fn halves_order() -> bool {
    crate::mac_switches::halves_order()
}

/// Whether programs run in either of those ways here: asked for, on a host
/// of 32-lane waves (elsewhere the settings change no translation).
#[cfg(windows)]
pub(crate) fn halves_local_here() -> bool {
    (halves_local() || halves_shared_lds()) && host_wave32()
}

/// Whether this runs under Wine (on a Mac: D3DMetal's D3D12).
#[cfg(windows)]
pub(crate) fn under_wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: ntdll is always loaded; both names end with a NUL.
    unsafe {
        GetProcAddress(
            GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
            c"wine_get_version".as_ptr().cast(),
        )
    }
    .is_some()
}

#[cfg(not(windows))]
pub(crate) fn under_wine() -> bool {
    false
}

/// [`build`] for translations with host workarounds (atomic locks, their
/// rounds and umax reduction, bias as gradients, narrow waves, half-local
/// reads and shared LDS in halves, `local`): their own cache entries, one
/// per combination.
fn options_build(
    locks: bool,
    [rounds, umax]: [bool; 2],
    bias: bool,
    narrow: bool,
    local: [bool; 2],
) -> &'static [u8; 32] {
    static BUILDS: [OnceLock<[u8; 32]>; 128] = [const { OnceLock::new() }; 128];
    let n = usize::from(locks)
        | usize::from(bias) << 1
        | usize::from(narrow) << 2
        | usize::from(local[0]) << 3
        | usize::from(local[1]) << 4
        | usize::from(rounds) << 5
        | usize::from(umax) << 6;
    BUILDS[n].get_or_init(|| options_key(build(), locks, [rounds, umax], bias, narrow, local))
}

/// [`options_build`]'s key over the build `build`. A setting that is off
/// adds nothing, so the entries made without it stay the ones read.
fn options_key(
    build: &[u8; 32],
    locks: bool,
    [rounds, umax]: [bool; 2],
    bias: bool,
    narrow: bool,
    local: [bool; 2],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(build);
    if locks {
        h.update(b"atomic locks");
    }
    if rounds {
        h.update(b"atomic lock rounds");
    }
    if umax {
        h.update(b"atomic umax");
    }
    if bias {
        h.update(b"bias as gradients");
    }
    if narrow {
        h.update(b"narrow waves");
    }
    if local[0] {
        h.update(b"halves local");
    }
    if local[1] {
        h.update(b"halves shared lds");
    }
    *h.finalize().as_bytes()
}

/// What the translations made with `options` are keyed by: [`build`], or
/// with host workarounds [`options_build`], and over either the Mac line's
/// settings (`crate::mac_switches::key`). Also what the pre-build's list of
/// the host pipeline library holds for (`crate::pipeline::library`).
pub(crate) fn translation_build(options: mix_shader::emit::Options) -> &'static [u8; 32] {
    let locks = options.atomic_locks;
    let bias = options.bias_as_gradients;
    let narrow = options.narrow_waves;
    let rounds = locks && options.atomic_lock_rounds;
    let umax = rounds && options.atomic_umax;
    let local = [options.halves_local, options.halves_shared_lds];
    let build = if !locks && !bias && !narrow && local == [false; 2] {
        build()
    } else {
        options_build(locks, [rounds, umax], bias, narrow, local)
    };
    let key = settings_key(build, options);
    if key == *build {
        return build;
    }
    // A handful of combinations in a run: each key kept once, for good.
    static KEYS: Mutex<Vec<&'static [u8; 32]>> = Mutex::new(Vec::new());
    let mut keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(kept) = keys.iter().find(|k| ***k == key) {
        return kept;
    }
    let kept: &'static [u8; 32] = Box::leak(Box::new(key));
    keys.push(kept);
    kept
}

/// [`translation_build`]'s key over the translator build `base` instead of
/// this one ([`build`]): what a translator built from other sources keyed
/// the translations it made with `options` by, as long as it keyed the
/// settings as this one does (mac, `reuse`).
fn translation_key(base: &[u8; 32], options: mix_shader::emit::Options) -> [u8; 32] {
    let locks = options.atomic_locks;
    let bias = options.bias_as_gradients;
    let narrow = options.narrow_waves;
    let rounds = locks && options.atomic_lock_rounds;
    let umax = rounds && options.atomic_umax;
    let local = [options.halves_local, options.halves_shared_lds];
    let build = if !locks && !bias && !narrow && local == [false; 2] {
        *base
    } else {
        options_key(base, locks, [rounds, umax], bias, narrow, local)
    };
    settings_key(&build, options)
}

/// The settings of `options` that [`options_build`] does not cover, over
/// `build` ([`translation_build`]).
fn settings_key(build: &[u8; 32], options: mix_shader::emit::Options) -> [u8; 32] {
    // The Mac line's settings, over whichever of those it is.
    let key = crate::mac_switches::key(
        build,
        options.early_depth,
        [options.atomic_lock_helpers, options.atomic_lock_keys],
        options.lds_order,
        options.halves_exchange,
        options.uav_size_level0,
        options.halves_walk,
    );
    // And the Mac port's hand-over before half-local reads
    // (`MIX_HALVES_ACROSS=1`); off, it adds nothing.
    let key = if options.halves_across {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"halves across");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And scalar loads reusing a same-page lookup (`MIX_SMEM_PAGE_REUSE=1`);
    // off, nothing.
    let key = if options.smem_page_reuse {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"smem page reuse");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And denormals read as zeros (`MIX_SHADER_DAZ=1`); off, nothing.
    let key = if options.host_daz {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"host daz");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the NaN-safe minimum, maximum and clamp (`MIX_NAN_SAFE_MINMAX=1`);
    // off, nothing.
    let key = if options.nan_safe_minmax {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"nan safe minmax");
        *h.finalize().as_bytes()
    } else {
        key
    };
    let key = if options.packed_fp16_export_mask != 0 {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"packed fp16 color export mask");
        h.update(&[options.packed_fp16_export_mask]);
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the four-dword loads (`MIX_SHADER_OPT=64`); off, nothing.
    let key = if options.wide_loads {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"wide loads");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And f16 results through the host's conversion (`MIX_F16_HOST=1`);
    // off, nothing.
    let key = if options.f16_host {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"f16 host");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And quad permutations as one quad operation (`MIX_QUAD_SWAP=1`);
    // off, nothing.
    let key = if options.quad_swap {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"quad swap");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the exact first-lane read under a narrowed EXEC
    // (`MIX_FIRST_LANE_EXACT=0` keeps the host wave's); off, nothing.
    let key = if options.first_lane_exact {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"first lane exact");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the BVH tests that all miss (`MIX_BVH_MISS=1`); off, nothing.
    let key = if options.bvh_miss {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"bvh miss");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // A control-flow variant must not reuse the straight-line shader.
    let key = if options.bvh_branch_types {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"bvh branch types");
        *h.finalize().as_bytes()
    } else {
        key
    };
    let key = if options.bvh_order_box_slabs {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"bvh order box slabs");
        *h.finalize().as_bytes()
    } else {
        key
    };
    let key = if options.bvh_single_tail_load {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"bvh single tail load");
        *h.finalize().as_bytes()
    } else {
        key
    };
    let key = if options.pixel_class_ranges {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"MIX_PIXEL_CLASS_RANGES");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the LDS order across loop rounds (`MIX_HALVES_LDS_ROUNDS=1`);
    // off, it adds nothing.
    let key = if options.lds_rounds {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"halves lds rounds");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And descriptor dwords read as data (`MIX_DESCRIPTOR_AS_DATA=1`):
    // a program it translates is refused without it. Off, nothing.
    let key = if options.descriptor_as_data {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"descriptor as data");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the whole-wave walk and first-lane hand-over
    // (`MIX_HALVES_WHOLE_WAVE=1`); off, it adds nothing.
    let key = if options.halves_whole_wave {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"halves whole wave");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And that switch without its LDS part (`MIX_HALVES_WHOLE_WAVE_LDS`);
    // off, it adds nothing.
    let key = if options.halves_whole_wave_no_lds {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"halves whole wave no lds");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And buffer loads of the code's table (`MIX_CODE_TABLE_LOADS=1`);
    // off, nothing.
    let key = if options.code_table_loads {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"code table loads");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the console's quad sample mask (`MIX_SAMPLE_MASK=1`); off,
    // nothing.
    let key = if options.quad_sample_mask {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"quad sample mask");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And title-memory reads across a page (`MIX_CROSS_PAGE_READS=1`);
    // off, nothing.
    let key = if options.cross_page_reads {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"cross page reads");
        *h.finalize().as_bytes()
    } else {
        key
    };
    let key = if options.paired_waves {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"paired waves");
        *h.finalize().as_bytes()
    } else {
        key
    };
    let key = if options.metal_read_feedback {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"metal read-only page feedback");
        if options.metal_bvh_read_feedback_only {
            h.update(b"bvh nodes only");
        }
        *h.finalize().as_bytes()
    } else {
        key
    };
    let key = if options.wave32_mask_joins {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"wave32 scalar mask joins v2");
        *h.finalize().as_bytes()
    } else {
        key
    };
    let key = if options.wave32_lockstep {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"wave32 lockstep branches");
        *h.finalize().as_bytes()
    } else {
        key
    };
    let key = if options.shadow_sample_trace {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"shadow comparison sample trace");
        *h.finalize().as_bytes()
    } else {
        key
    };
    let phone_tag: &[u8] = match options.phone_emissive_probe {
        mix_shader::emit::PhoneEmissiveProbe::Off => b"",
        mix_shader::emit::PhoneEmissiveProbe::Sample => b"phone emissive sample and gain to MRT5",
        mix_shader::emit::PhoneEmissiveProbe::VertexTint => b"phone emissive vertex tint and gain to MRT5",
        mix_shader::emit::PhoneEmissiveProbe::Facing => b"phone emissive facing ratio and gain to MRT5",
        mix_shader::emit::PhoneEmissiveProbe::LateTerms => b"phone late emissive factors and luminance to MRT0 in a 32-pixel patch",
        mix_shader::emit::PhoneEmissiveProbe::LateInputs => b"phone per-instance row and exact intensity alongside red terms to MRT0",
        mix_shader::emit::PhoneEmissiveProbe::LateTermsWholeTarget => b"phone late emissive factors and luminance to MRT0",
    };
    let key = if !phone_tag.is_empty() {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(phone_tag);
        *h.finalize().as_bytes()
    } else {
        key
    };
    let pppc_tag: &[u8] = match options.pppc_trace {
        mix_shader::emit::PppcTrace::Off => b"",
        mix_shader::emit::PppcTrace::Resampling => b"pppc branch trace",
        mix_shader::emit::PppcTrace::Mask => b"pppc mask inputs trace",
    };
    let key = if !pppc_tag.is_empty() {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(pppc_tag);
        *h.finalize().as_bytes()
    } else {
        key
    };
    let key = if let Some(trace) = options.gather_store_trace {
        use mix_shader::emit::GatherStoreTrace::{
            First, Inject, InjectTiles, PrimaryAuxiliary, PrimaryTraversal, PrimaryWinding, ProbeGeometry, ProbeGridUpdate, ProbeMaterial, ProbeRequests,
            RayMiss, RayMissTaps, ReflectionBudget, Second, SpatialFilter, TaaHistory, TemporalHistory,
        };
        use mix_shader::emit::ProbeMaterialTrace::{Dirt, Standard, StandardHits, TwoLayer};
        let (variant, origin) = match trace {
            First(origin) => (0, origin),
            Second(origin) => (1, origin),
            Inject => (2, [0; 2]),
            InjectTiles(residue) => (3, [residue, 0]),
            RayMiss => (4, [0; 2]),
            RayMissTaps(residue) => (5, [residue, 0]),
            ProbeRequests => (6, [0; 2]),
            ProbeGridUpdate => (7, [0; 2]),
            ProbeGeometry => (8, [0; 2]),
            ProbeMaterial(Standard) => (9, [0; 2]),
            ProbeMaterial(Dirt) => (10, [0; 2]),
            ProbeMaterial(TwoLayer) => (11, [0; 2]),
            ProbeMaterial(StandardHits) => (12, [0; 2]),
            PrimaryTraversal(cell) => (13, [cell, 0]),
            PrimaryAuxiliary(cell) => (14, [cell, 0]),
            PrimaryWinding(cell) => (15, [cell, 0]),
            SpatialFilter(origin) => (16, origin),
            ReflectionBudget(origin) => (17, origin),
            TemporalHistory(origin) => (18, origin),
            TaaHistory(origin) => (19, origin),
        };
        let mut h = blake3::Hasher::new();
        h.update(&key);
        match trace {
            Inject => h.update(b"Radiance injection ray and normalization trace"),
            InjectTiles(_) => h.update(b"Radiance injection shared ray tiles v2"),
            RayMiss => h.update(b"Screen-probe ray-miss resolve input trace v2"),
            RayMissTaps(_) => h.update(b"Screen-probe ray-miss lookup sample and object ID trace v2"),
            ProbeRequests | ProbeGridUpdate => h.update(b"Screen-probe virtual allocation trace v2"),
            ProbeGeometry => h.update(b"Screen-probe geometry ID selection trace"),
            ProbeMaterial(StandardHits) => h.update(b"Screen-probe material hits and destination probe trace"),
            ProbeMaterial(_) => h.update(b"Screen-probe material resolver atomics trace v2"),
            PrimaryTraversal(_) => h.update(b"Primary probe neighborhood ray, triangle material selection and final packing trace"),
            PrimaryAuxiliary(_) => h.update(b"Primary probe auxiliary distance and sparse wide neighborhood trace"),
            PrimaryWinding(_) => h.update(b"Primary probe signed triangle intersection, raw vertices and grid inputs"),
            SpatialFilter(_) => h.update(b"Standard spatial filter gates, taps and output trace"),
            ReflectionBudget(_) => h.update(b"Reflection ray budget class, phase and output trace v2"),
            TemporalHistory(_) => h.update(b"Temporal resolve reprojection and history eligibility trace v2"),
            TaaHistory(_) => h.update(b"Main temporal AA history samples and blend trace v2"),
            First(_) | Second(_) => h.update(b"Final Gather probe and candidate selection trace"),
        };
        h.update(&[variant]);
        for v in origin {
            h.update(&v.to_le_bytes());
        }
        *h.finalize().as_bytes()
    } else {
        key
    };
    let key = if options.pppc_wave64 {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"pppc wave64 depth range");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // From larp: two console lanes to a host thread (per program).
    let key = if options.lane_pairs {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"larp lane pairs");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the whole group's wait at a named program's barriers
    // (`MIX_FACE_BARRIERS=1`, on for the face, skin and hair programs);
    // off, nothing.
    let key = if options.face_barriers {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"face barriers");
        *h.finalize().as_bytes()
    } else {
        key
    };
    let key = if options.no_scalar_origins {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no scalar origins");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the frame time read in place of a constant dword (the
    // auto-exposure's step, `MIX_EXPOSURE_REALTIME`); off, nothing.
    let key = if let Some(byte) = options.frame_seconds_at {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"frame seconds at");
        h.update(&byte.to_le_bytes());
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the form for dispatches counted in threads (the BVH builder's,
    // `MIX_BVH_BUILDER=1`); off, it adds nothing.
    let key = if options.thread_counts {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"thread counts");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And lane-dependent inputs kept out of the values one per console wave
    // (`MIX_HALVES_UNIFORM_STRICT=1`); off, nothing.
    let key = if options.halves_uniform_strict {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"halves uniform strict");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the UAV order across 32-lane halves (`MIX_HALVES_ORDER=1`);
    // off, nothing.
    let key = if options.halves_order {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"halves order");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the clean-up passes over each module (`MIX_SHADER_CLEAN=1`,
    // which of them); off, nothing.
    let key = if options.shader_clean != 0 {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"shader clean");
        h.update(&options.shader_clean.to_le_bytes());
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the first lane handed over at one barrier
    // (`MIX_HALVES_FAST_FIRST=1`); off, nothing.
    let key = if options.halves_fast_first {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"halves fast first");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the strand hair's pixel program without its own kills
    // (`MIX_HAIR_NO_CULL=1`, mac); off, nothing.
    let key = if options.strand_no_kill {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no strand kills");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the marks left out or left to the host (mac, prep115:
    // `MIX_READ_MARKS=0|host|verify`, `MIX_WRITE_MARKS=0`); both
    // in the shader, as before, nothing.
    let key = marks_key(key, options);
    // Metal omits view-mark writes (`view_marks: false`), which gets its own cache key.
    if !options.view_marks {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no view marks");
        *h.finalize().as_bytes()
    } else {
        key
    }
}

/// How the BVH builder's own forms are translated under
/// `MIX_BVH_BUILDER=1` (`crate::pipeline::builder`): as this run's
/// settings say, but with no half of a console wave answering on its own
/// (`MIX_HALVES_LOCAL` and `MIX_HALVES_SHARED_LDS` off), so that a
/// read across the halves is handed over exactly or the program is refused;
/// `thread_counts` for the form of dispatches counted in threads.
pub(crate) fn exact_options(thread_counts: bool) -> mix_shader::emit::Options {
    mix_shader::emit::Options {
        halves_local: false,
        halves_shared_lds: false,
        thread_counts,
        // mac (prep115): its dispatches bind their own user data, so their
        // read marks stay in the shader.
        host_read_marks: false,
        read_marks_verify: false,
        ..runtime_options()
    }
}

pub(crate) fn runtime_options() -> mix_shader::emit::Options {
    static WAVE32_MASK_JOINS: OnceLock<bool> = OnceLock::new();
    static PACKED_FP16_EXPORT_MASK: OnceLock<u8> = OnceLock::new();
    // Writes through views mark their pages: copy-backs compare only those
    // (`crate::shadow::copy_back_marks`).
    // Under Wine (D3DMetal), 64-bit image atomics run under locks: its own
    // leave the texels untouched (`emit`, "Atomic locks"). On a host of
    // 32-lane waves, wave64 programs run in halves (`build` keys on it).
    // Which lanes take those locks matters only where there are locks: off
    // elsewhere, so that the switch then makes no cache entries of its own.
    let lock_writers = if atomic_locks() {
        crate::mac_switches::lock_writers(under_wine())
    } else {
        [false; 2]
    };
    mix_shader::emit::Options {
        view_marks: !crate::metal::on(),
        atomic_locks: atomic_locks(),
        atomic_lock_rounds: atomic_lock_rounds(),
        atomic_umax: atomic_umax(),
        bias_as_gradients: bias_as_gradients(),
        host_wave32: host_wave32(),
        narrow_waves: narrow_waves(),
        halves_local: halves_local(),
        halves_shared_lds: halves_shared_lds(),
        early_depth: crate::mac_switches::early_depth(under_wine()),
        atomic_lock_helpers: lock_writers[0],
        atomic_lock_keys: lock_writers[1],
        lds_order: crate::mac_switches::lds_order(),
        halves_exchange: crate::mac_switches::exchange(),
        uav_size_level0: crate::mac_switches::uav_size_level0(),
        halves_walk: crate::mac_switches::walk(),
        halves_across: crate::mac_switches::across(),
        host_daz: crate::mac_switches::host_daz(),
        nan_safe_minmax: crate::metal::on() && crate::mac_switches::nan_safe_minmax(),
        packed_fp16_export_mask: if crate::metal::on() {
            *PACKED_FP16_EXPORT_MASK.get_or_init(|| {
                std::env::var("MIX_PACKED_FP16_EXPORT_MASK").ok().and_then(|mask| mask.parse().ok()).unwrap_or(0)
            })
        } else {
            0
        },
        wide_loads: crate::mac_switches::wide_loads(),
        f16_host: crate::mac_switches::f16_host(),
        quad_swap: crate::mac_switches::quad_swap(),
        bvh_miss: crate::mac_switches::bvh_miss(),
        bvh_branch_types: crate::switch::on("MIX_BVH_BRANCH_TYPES"),
        bvh_order_box_slabs: crate::switch::on("MIX_BVH_ORDER_BOX_SLABS"),
        bvh_single_tail_load: crate::switch::on("MIX_BVH_SINGLE_TAIL_LOAD"),
        pixel_class_ranges: crate::switch::on("MIX_PIXEL_CLASS_RANGES"),
        lds_rounds: crate::mac_switches::lds_rounds(),
        // A first-lane read under a narrowed EXEC answers that EXEC's first
        // lane (`MIX_FIRST_LANE_EXACT=0` keeps the host wave's).
        first_lane_exact: crate::mac_switches::first_lane_exact(),
        descriptor_as_data: descriptor_as_data(),
        halves_whole_wave: crate::mac_switches::whole_wave(),
        // Per program (`host_shader_with`, `MIX_HALVES_WHOLE_WAVE_LDS`).
        halves_whole_wave_no_lds: false,
        code_table_loads: crate::mac_switches::code_table_loads(),
        cross_page_reads: crate::mac_switches::cross_page_reads(),
        smem_page_reuse: crate::switch::on("MIX_SMEM_PAGE_REUSE"),
        metal_read_feedback: crate::metal::pages::read_feedback_on(),
        metal_bvh_read_feedback_only: crate::metal::pages::bvh_read_feedback_only(),
        wave32_mask_joins: crate::metal::on() && *WAVE32_MASK_JOINS.get_or_init(|| {
            crate::switch::on("MIX_METAL_WAVE32_MASK_JOINS")
        }),
        wave32_lockstep: false,
        shadow_sample_trace: false,
        pppc_trace: mix_shader::emit::PppcTrace::Off,
        gather_store_trace: None,
        phone_emissive_probe: mix_shader::emit::PhoneEmissiveProbe::Off,
        pppc_wave64: false,
        // Per program (`host_shader_with`, larp's lane pairs).
        lane_pairs: false,
        // Per program (`host_shader_with`, `MIX_FACE_BARRIERS`).
        face_barriers: false,
        no_scalar_origins: !crate::mac_switches::scalar_origins(),
        // Per program (`host_shader_with`, `MIX_EXPOSURE_REALTIME`).
        frame_seconds_at: None,
        // The console's quad sample mask on the draws under it
        // (`MIX_SAMPLE_MASK=1`).
        quad_sample_mask: crate::mac_switches::sample_mask(),
        // Per program (`host_shader_with`, `MIX_HAIR_NO_CULL`).
        strand_no_kill: false,
        // Only for the BVH builder's pipelines, which ask for it
        // (`crate::pipeline::builder`).
        thread_counts: false,
        halves_uniform_strict: crate::mac_switches::uniform_strict(),
        halves_order: crate::mac_switches::halves_order(),
        shader_clean: crate::mac_switches::shader_clean(),
        halves_fast_first: crate::mac_switches::fast_first(),
        // mac (prep115): `MIX_READ_MARKS`, `MIX_WRITE_MARKS`.
        no_read_marks: crate::marks::read_marks() == crate::marks::ReadMarks::Off,
        no_write_marks: !crate::marks::write_marks(),
        host_read_marks: crate::marks::host_on(),
        read_marks_verify: crate::marks::read_marks() == crate::marks::ReadMarks::Verify,
        // mac (`MIX_PAIRED_WAVES`): console wave64 compute programs, each
        // 64-lane wave in one 32-thread host SIMD group.
        paired_waves: crate::mac_switches::paired_waves(),
    }
}

/// The translation of a console shader container, from the cache when
/// there is one, and whether it came from there.
pub fn host_shader(container: &[u8]) -> (Result<HostShader, String>, bool) {
    host_shader_with(container, runtime_options())
}

/// Reports each program `MIX_FACE_BARRIERS` names once, so a run's log
/// says which programs took the whole group's wait (and, with the switch set
/// to `0` for the A/B, says nothing at all).
fn note_face_barriers(hash: &str) {
    static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.iter().any(|seen| seen == hash) {
        return;
    }
    said.push(hash.to_owned());
    tracing::info!(hash, "shader: the whole group waits at this program's barriers");
}

fn phone_emissive_probe() -> mix_shader::emit::PhoneEmissiveProbe {
    use mix_shader::emit::PhoneEmissiveProbe;
    static MODE: OnceLock<PhoneEmissiveProbe> = OnceLock::new();
    *MODE.get_or_init(|| {
        if !cfg!(feature = "diagnostics") || !crate::metal::on() {
            return PhoneEmissiveProbe::Off;
        }
        match std::env::var("MIX_METAL_PROBE_PHONE_EMISSIVE").as_deref() {
            Ok("sample") => PhoneEmissiveProbe::Sample,
            Ok("vertex-tint") => PhoneEmissiveProbe::VertexTint,
            Ok("facing") => PhoneEmissiveProbe::Facing,
            Ok("late-terms") => PhoneEmissiveProbe::LateTerms,
            Ok("late-inputs") => PhoneEmissiveProbe::LateInputs,
            Ok("late-terms-whole-target") => PhoneEmissiveProbe::LateTermsWholeTarget,
            _ => PhoneEmissiveProbe::Off,
        }
    })
}

pub(crate) fn phone_emissive_probe_for(hash: &str) -> mix_shader::emit::PhoneEmissiveProbe {
    use mix_shader::emit::PhoneEmissiveProbe;
    if hash != "909d7b7af414d9e0" {
        return PhoneEmissiveProbe::Off;
    }
    let probe = phone_emissive_probe();
    if probe != PhoneEmissiveProbe::Off {
        static NOTE: OnceLock<()> = OnceLock::new();
        NOTE.get_or_init(|| tracing::info!(hash, ?probe, "metal handset shader exports emissive diagnostics"));
    }
    probe
}

/// [`host_shader`] made from `options` instead of this run's (cached under
/// their own key): the BVH builder's own forms (`crate::pipeline::builder`).
pub(crate) fn host_shader_with(
    container: &[u8],
    options: mix_shader::emit::Options,
) -> (Result<HostShader, String>, bool) {
    static SHADOW_LOCKSTEP: OnceLock<bool> = OnceLock::new();
    static PPPC_WAVE64: OnceLock<bool> = OnceLock::new();
    let mut options = options;
    if phone_emissive_probe() != mix_shader::emit::PhoneEmissiveProbe::Off {
        let probe = phone_emissive_probe_for(&blake3::hash(container).to_hex()[..16]);
        if probe != mix_shader::emit::PhoneEmissiveProbe::Off {
            options.phone_emissive_probe = probe;
        }
    }
    if crate::metal::on()
        && *SHADOW_LOCKSTEP.get_or_init(|| crate::switch::on("MIX_METAL_SHADOW_LOCKSTEP"))
        && &blake3::hash(container).to_hex()[..16] == "5cf00dc39042edaf"
    {
        options.wave32_lockstep = true;
    }
    if crate::metal::on()
        && *PPPC_WAVE64.get_or_init(|| crate::switch::on("MIX_METAL_PPPC_WAVE64"))
        && &blake3::hash(container).to_hex()[..16] == crate::pipeline::metal::PPPC_CHECKERBOARD
    {
        options.pppc_wave64 = true;
    }
    // From larp (GIMZZY build): its six tiled cascade-shadow programs as
    // the console runs them, two console lanes to a host thread.
    options.lane_pairs = crate::mac_switches::lane_pairs_for(container);
    // mac (`MIX_FACE_BARRIERS`): the face, skin and hair programs make
    // the whole group wait at every barrier their split waves need, one that
    // a block some lanes skip cannot hold going where every thread reaches
    // it, after vilocity's and El1xr's `MIX_GROUP_SYNC_FULL`.
    options.face_barriers = crate::mac_switches::face_barriers_for(container);
    if options.face_barriers {
        note_face_barriers(&blake3::hash(container).to_hex()[..16]);
    }
    // One program at a time, if the switch lists hashes (mac).
    options.uav_size_level0 = crate::mac_switches::uav_size_level0_for(container);
    // The whole-wave switch's LDS part, if a list leaves this program out.
    options.halves_whole_wave_no_lds =
        options.halves_whole_wave && !crate::mac_switches::whole_wave_lds_for(container);
    // The auto-exposure's step from the host's clock (mac, only that program).
    let rule = crate::exposure_rate::rule();
    if rule != crate::exposure_rate::Rule::Off {
        options.frame_seconds_at =
            crate::exposure_rate::step_byte_for(rule, &blake3::hash(container).to_hex()[..16]);
    }
    let translate =
        |c: &[u8]| mix_shader::emit::translate_with(c, options).map_err(|e| e.to_string());
    let build = translation_build(options);
    match CACHE.get() {
        Some(cache) => {
            // mac: an earlier translator's translation, used now and made
            // again behind the run (`MIX_SHADER_CACHE_REUSE=1`).
            if let Some(shader) = reuse::earlier(cache, build, container, options) {
                HITS.fetch_add(1, Ordering::Relaxed);
                return (Ok(shader), true);
            }
            cached(cache, build, container, translate)
        }
        None => (translate(container), false),
    }
}

/// Linked translation of a mesh shader and optional paired pixel shader,
/// cached on disk by `(translation_build, mesh_hash, pixel_hash, merge_rows)`.
/// `load` runs only on cache misses so warm hits avoid cloning raw containers.
#[cfg(windows)]
pub(crate) fn host_linked(
    mesh_hash: &[u8; 32],
    pixel_hash: Option<&[u8; 32]>,
    options: mix_shader::emit::Options,
    merge_rows: u8,
    load: impl Fn() -> (Vec<u8>, Option<Vec<u8>>) + Send + Sync,
) -> (Result<(HostShader, Option<HostShader>), String>, bool) {
    let input = linked_key(translation_build(options), mesh_hash, pixel_hash, merge_rows);
    let translate = move || {
        let (mesh, pixel) = load();
        mix_shader::emit::translate_linked(&mesh, pixel.as_deref(), options, merge_rows)
            .map_err(|e| e.to_string())
    };
    match CACHE.get() {
        Some(cache) => cached_linked(cache, &input, translate),
        None => (translate(), false),
    }
}

#[cfg(any(windows, test))]
fn linked_key(
    build: &[u8; 32],
    mesh_hash: &[u8; 32],
    pixel_hash: Option<&[u8; 32]>,
    merge_rows: u8,
) -> Vec<u8> {
    let mut input = Vec::with_capacity(32 + 32 + 1 + 32 + 1);
    input.extend_from_slice(build);
    input.extend_from_slice(mesh_hash);
    input.push(u8::from(pixel_hash.is_some()));
    input.extend_from_slice(pixel_hash.unwrap_or(&[0; 32]));
    input.push(merge_rows);
    input
}

#[cfg(any(windows, test))]
struct TranslateLinked<F> {
    translate: F,
    ran: AtomicBool,
    made: Mutex<Option<Made>>,
}

#[cfg(any(windows, test))]
impl<F: Fn() -> Result<(HostShader, Option<HostShader>), String> + Send + Sync> Converter
    for TranslateLinked<F>
{
    fn id(&self) -> &'static str {
        "shader.linked"
    }
    fn version(&self) -> u32 {
        1
    }
    fn convert(&self, _input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let made = (self.translate)();
        let bytes = encode_linked(&made);
        *self.made.lock().unwrap_or_else(|e| e.into_inner()) = Some(made);
        Ok(bytes)
    }
}

#[cfg(any(windows, test))]
fn cached_linked(
    cache: &Cache,
    input: &[u8],
    translate: impl Fn() -> Result<(HostShader, Option<HostShader>), String> + Send + Sync,
) -> (Result<(HostShader, Option<HostShader>), String>, bool) {
    let converter = TranslateLinked {
        translate,
        ran: AtomicBool::new(false),
        made: Mutex::new(None),
    };
    let take_made = || converter.made.lock().unwrap_or_else(|e| e.into_inner()).take();
    for _ in 0..2 {
        let Ok(path) = cache.get_or_convert(&converter, input) else { break };
        if let Some(pair) = take_made() {
            MISSES.fetch_add(1, Ordering::Relaxed);
            return (pair, false);
        }
        if let Some(pair) = crate::read_file(&path).ok().and_then(|b| decode_linked(&b)) {
            let hit = !converter.ran.load(Ordering::Relaxed);
            (if hit { &HITS } else { &MISSES }).fetch_add(1, Ordering::Relaxed);
            return (pair, hit);
        }
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (take_made().unwrap_or_else(|| (converter.translate)()), false)
}

/// [`translation_build`]'s part for the marks (mac, prep115): each kind of
/// mark left out, and read marks left to the host (and checked), add their
/// own words; both kept in the shader, as before, nothing.
fn marks_key(key: [u8; 32], options: mix_shader::emit::Options) -> [u8; 32] {
    let host = options.host_read_marks;
    let verify = host && options.read_marks_verify;
    if !options.no_read_marks && !options.no_write_marks && !host {
        return key;
    }
    let mut h = blake3::Hasher::new();
    h.update(&key);
    if options.no_read_marks {
        h.update(b"no read marks");
    }
    if options.no_write_marks {
        h.update(b"no write marks");
    }
    if host {
        h.update(b"host read marks");
    }
    if verify {
        h.update(b"read marks verify");
    }
    *h.finalize().as_bytes()
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation (or refusal) out. `ran` tells a miss from a hit;
/// `made` keeps a miss's translation, so the entry just written is not read
/// back (the first read of a new file costs about as much as a small
/// translation where a virus scanner looks at it: 0.5-3 ms here).
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
    made: Mutex<Option<Result<HostShader, String>>>,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let made = (self.translate)(&input[32..]);
        let bytes = encode(&made);
        *self.made.lock().unwrap_or_else(|e| e.into_inner()) = Some(made);
        Ok(bytes)
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> (Result<HostShader, String>, bool) {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
        made: Mutex::new(None),
    };
    let made = || {
        converter
            .made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    };
    for _ in 0..2 {
        let path = match cache.get_or_convert(&converter, &input) {
            Ok(path) => path,
            Err(e) => {
                tracing::warn!(error = format!("{e:#}"), "shader cache entry not written");
                break;
            }
        };
        if let Some(shader) = made() {
            MISSES.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader translated and cached");
            return (shader, false);
        }
        if let Some(shader) = crate::read_file(&path).ok().and_then(|b| decode(&b)) {
            let hit = !converter.ran.load(Ordering::Relaxed);
            let (counter, what) = if hit {
                (&HITS, "from the cache")
            } else {
                (&MISSES, "translated and cached")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return (shader, hit);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    // A translation whose entry could not be written is not made again.
    (
        made().unwrap_or_else(|| (converter.translate)(container)),
        false,
    )
}

const MAGIC: &[u8; 4] = b"VSH2";
#[cfg(any(windows, test))]
const LINKED_MAGIC: &[u8; 4] = b"VSL1";
/// A container that does not translate: the reason follows.
const REFUSED: &[u8; 4] = b"VSHE";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists; a refusal is its
/// reason's text.
fn encode(translation: &Result<HostShader, String>) -> Vec<u8> {
    match translation {
        Ok(s) => encode_host(s),
        Err(reason) => [REFUSED.as_slice(), reason.as_bytes()].concat(),
    }
}

fn encode_host(s: &HostShader) -> Vec<u8> {
    // Every field by name: a field added to `HostShader` must be added here
    // (and to `decode`).
    let HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_srv_bytes,
        memory,
        memory_writes,
        view_addresses,
        heap,
        heap_writes,
        view_marks,
        host_reads,
    } = s;
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|x| x == stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, dxil.len() as u32);
    out.extend(dxil);
    word(&mut out, user_data.len() as u32);
    for u in user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, samplers.len() as u32);
    for sampler in samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, static_samplers.len() as u32);
    for t in static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [root_cbvs, root_srvs, root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, root_srv_bytes.len() as u32);
    for &(slot, end) in root_srv_bytes {
        word(&mut out, u32::from(slot));
        word(&mut out, end);
    }
    word(
        &mut out,
        u32::from(*memory)
            | u32::from(*memory_writes) << 1
            | u32::from(*view_addresses) << 2
            | u32::from(*heap) << 3
            | u32::from(*heap_writes) << 4
            | u32::from(*view_marks) << 5,
    );
    // mac (prep115): the read marks the host sets at a draw.
    word(&mut out, host_reads.len() as u32);
    for program in host_reads.iter() {
        word(&mut out, program.len() as u32);
        for &w in program {
            word(&mut out, w);
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<Result<HostShader, String>> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    if let Some(reason) = bytes.strip_prefix(REFUSED) {
        return Some(Err(String::from_utf8(reason.to_vec()).ok()?));
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_srv_bytes = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_srv_bytes.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let memory = r.word()?;
    let n = r.word()? as usize;
    let mut host_reads = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        let len = r.word()? as usize;
        host_reads.push((0..len.min(4096)).map(|_| r.word()).collect::<Option<Vec<u32>>>()?);
    }
    r.0.is_empty().then_some(Ok(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_srv_bytes,
        memory: memory & 1 != 0,
        memory_writes: memory & 2 != 0,
        view_addresses: memory & 4 != 0,
        heap: memory & 8 != 0,
        heap_writes: memory & 16 != 0,
        view_marks: memory & 32 != 0,
        host_reads: std::sync::Arc::new(host_reads),
    }))
}

#[cfg(any(windows, test))]
fn encode_linked(translation: &Result<(HostShader, Option<HostShader>), String>) -> Vec<u8> {
    let (ms, ps) = match translation {
        Ok(pair) => pair,
        Err(reason) => return [REFUSED.as_slice(), reason.as_bytes()].concat(),
    };
    let ms_bytes = encode_host(ms);
    let ps_bytes = ps.as_ref().map(encode_host);
    let mut out = Vec::with_capacity(
        4 + 4 + ms_bytes.len() + 1 + ps_bytes.as_ref().map_or(0, |b| 4 + b.len()),
    );
    out.extend_from_slice(LINKED_MAGIC);
    out.extend_from_slice(&(ms_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&ms_bytes);
    match ps_bytes {
        Some(b) => {
            out.push(1);
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(&b);
        }
        None => out.push(0),
    }
    out
}

#[cfg(any(windows, test))]
fn decode_linked(bytes: &[u8]) -> Option<Result<(HostShader, Option<HostShader>), String>> {
    if let Some(reason) = bytes.strip_prefix(REFUSED) {
        return Some(Err(String::from_utf8(reason.to_vec()).ok()?));
    }
    let rest = bytes.strip_prefix(LINKED_MAGIC)?;
    let (len, rest) = rest.split_at_checked(4)?;
    let ms_len = u32::from_le_bytes(len.try_into().ok()?) as usize;
    let (ms_raw, rest) = rest.split_at_checked(ms_len)?;
    let ms = decode(ms_raw)?.ok()?;
    let (&has_ps, rest) = rest.split_first()?;
    let (ps, rest) = match has_ps {
        0 => (None, rest),
        1 => {
            let (len, rest) = rest.split_at_checked(4)?;
            let ps_len = u32::from_le_bytes(len.try_into().ok()?) as usize;
            let (ps_raw, rest) = rest.split_at_checked(ps_len)?;
            (Some(decode(ps_raw)?.ok()?), rest)
        }
        _ => return None,
    };
    rest.is_empty().then_some(Ok((ms, ps)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rounds are on wherever the locks are, `MIX_ATOMIC_LOCK_ROUNDS=0`
    /// turns them off, and without the locks there are none (#240).
    #[test]
    fn lock_rounds_are_on_with_the_locks_unless_turned_off() {
        assert!(rounds_on(true, None), "on by default with the locks");
        assert!(rounds_on(true, Some("1")), "the old opt-in still works");
        assert!(!rounds_on(true, Some("0")), "0 goes back to the turns");
        assert!(!rounds_on(false, None), "no rounds without the locks");
        assert!(!rounds_on(false, Some("1")), "nor when asked for");
    }

    /// `MIX_FIRST_LANE_EXACT` changes the translation, so the cache keys
    /// on it; off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_the_exact_first_lane_read() {
        let off = mix_shader::emit::Options::default();
        let on = mix_shader::emit::Options { first_lane_exact: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(translation_build(off), translation_build(mix_shader::emit::Options { first_lane_exact: false, ..off }));
    }

    #[test]
    fn each_packed_fp16_color_export_mask_has_its_own_cache_key() {
        let opts = |packed_fp16_export_mask| mix_shader::emit::Options { packed_fp16_export_mask, ..Default::default() };
        assert_ne!(translation_build(opts(0)), translation_build(opts(1)));
        assert_ne!(translation_build(opts(1)), translation_build(opts(2)));
    }

    /// `MIX_NAN_SAFE_MINMAX` changes the code of every program with a
    /// minimum, maximum or clamp in it, so the cache keys on it: on, its own
    /// entries; off, the key without it.
    #[test]
    fn the_cache_keys_on_the_nan_safe_minimum_and_maximum() {
        let off = mix_shader::emit::Options::default();
        let on = mix_shader::emit::Options { nan_safe_minmax: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(
            translation_build(off),
            translation_build(mix_shader::emit::Options { nan_safe_minmax: false, ..off })
        );
    }

    /// `MIX_FACE_BARRIERS` changes the translation of the program it
    /// names, so the cache keys on it: the program's whole-group form gets an
    /// entry of its own, and a program it does not name keeps the entry it
    /// had (its own `Options` say off, so the key is unchanged).
    #[test]
    fn the_cache_keys_on_the_whole_groups_barriers() {
        let off = mix_shader::emit::Options::default();
        let on = mix_shader::emit::Options { face_barriers: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(
            translation_build(off),
            translation_build(mix_shader::emit::Options { face_barriers: false, ..off })
        );
        // The same settings key twice is the same entry, and an earlier
        // translator's form of it is found under the same one.
        let base = [7u8; 32];
        assert_eq!(translation_key(&base, on), translation_key(&base, on));
        assert_ne!(translation_key(&base, on), translation_key(&base, off));
    }

    /// `MIX_BVH_MISS` changes the translation, so the cache keys on it;
    /// off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_bvh_miss() {
        let off = mix_shader::emit::Options::default();
        let on = mix_shader::emit::Options { bvh_miss: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(translation_build(off), translation_build(mix_shader::emit::Options { bvh_miss: false, ..off }));
    }

    #[test]
    fn the_cache_separates_the_bvh_branch_variant() {
        let baseline = mix_shader::emit::Options::default();
        let branching = mix_shader::emit::Options { bvh_branch_types: true, ..baseline };
        assert_ne!(translation_build(baseline), translation_build(branching));
    }

    #[test]
    fn the_cache_separates_the_ordered_bvh_box_slabs() {
        let baseline = mix_shader::emit::Options::default();
        let ordered = mix_shader::emit::Options { bvh_order_box_slabs: true, ..baseline };
        assert_ne!(translation_build(baseline), translation_build(ordered));
    }

    #[test]
    fn the_cache_separates_pixel_class_ranges() {
        let base = mix_shader::emit::Options::default();
        let trial = mix_shader::emit::Options { pixel_class_ranges: true, ..base };
        assert_ne!(translation_build(base), translation_build(trial));
    }

    #[test]
    fn the_cache_separates_the_single_bvh_tail_load() {
        let baseline = mix_shader::emit::Options::default();
        let single = mix_shader::emit::Options { bvh_single_tail_load: true, ..baseline };
        assert_ne!(translation_build(baseline), translation_build(single));
    }

    /// `MIX_DESCRIPTOR_AS_DATA` changes the translation, so the cache
    /// keys on it; off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_descriptor_as_data() {
        let off = mix_shader::emit::Options::default();
        let on = mix_shader::emit::Options { descriptor_as_data: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        let bvh = mix_shader::emit::Options { bvh_miss: true, ..off };
        assert_ne!(translation_build(bvh), translation_build(mix_shader::emit::Options { descriptor_as_data: true, ..bvh }));
        assert_eq!(translation_build(off), translation_build(mix_shader::emit::Options { descriptor_as_data: false, ..off }));
    }

    /// `MIX_HALVES_WHOLE_WAVE` changes translations, so the cache keys on
    /// it; off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_halves_whole_wave() {
        let off = mix_shader::emit::Options::default();
        let on = mix_shader::emit::Options { halves_whole_wave: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(translation_build(off), translation_build(mix_shader::emit::Options { halves_whole_wave: false, ..off }));
    }

    /// `MIX_SHADER_CLEAN` changes translations, so the cache keys on it
    /// and on which passes; off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_shader_clean() {
        let off = mix_shader::emit::Options::default();
        let all = mix_shader::emit::Options { shader_clean: mix_shader::emit::clean::ALL, ..off };
        let dead = mix_shader::emit::Options { shader_clean: mix_shader::emit::clean::DEAD, ..off };
        assert_ne!(translation_build(off), translation_build(all));
        assert_ne!(translation_build(all), translation_build(dead));
        assert_eq!(translation_build(off), translation_build(mix_shader::emit::Options { shader_clean: 0, ..all }));
    }

    /// The whole-wave switch without its LDS part is another translation,
    /// so the cache keys on it; off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_halves_whole_wave_no_lds() {
        let on = mix_shader::emit::Options { halves_whole_wave: true, ..Default::default() };
        let no_lds = mix_shader::emit::Options { halves_whole_wave_no_lds: true, ..on };
        assert_ne!(translation_build(on), translation_build(no_lds));
        assert_eq!(translation_build(on), translation_build(mix_shader::emit::Options { halves_whole_wave_no_lds: false, ..on }));
    }

    /// The form for dispatches counted in threads (`Options::thread_counts`)
    /// is another translation, so the cache keys on it; off, nothing changes.
    #[test]
    fn the_cache_keys_on_thread_counts() {
        let off = mix_shader::emit::Options::default();
        let on = mix_shader::emit::Options { thread_counts: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(translation_build(off), translation_build(mix_shader::emit::Options { thread_counts: false, ..off }));
    }

    /// Buffer loads of the code's table (`Options::code_table_loads`) change
    /// the translation, so the cache keys on them; off, nothing changes.
    #[test]
    fn the_cache_keys_on_code_table_loads() {
        let off = mix_shader::emit::Options::default();
        let on = mix_shader::emit::Options { code_table_loads: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(translation_build(off), translation_build(mix_shader::emit::Options { code_table_loads: false, ..off }));
    }

    /// Title-memory reads across a page (`Options::cross_page_reads`) change
    /// the translation, so the cache keys on them; off, nothing changes.
    #[test]
    fn the_cache_keys_on_cross_page_reads() {
        let off = mix_shader::emit::Options::default();
        let on = mix_shader::emit::Options { cross_page_reads: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(translation_build(off), translation_build(mix_shader::emit::Options { cross_page_reads: false, ..off }));
    }

    /// The frame time in place of a constant dword
    /// (`Options::frame_seconds_at`) changes the translation, so the cache
    /// keys on it and on the byte; off, nothing changes.
    #[test]
    fn the_cache_keys_on_frame_seconds() {
        let off = mix_shader::emit::Options::default();
        let on = |at| mix_shader::emit::Options { frame_seconds_at: Some(at), ..off };
        assert_ne!(translation_build(off), translation_build(on(0x3a4)));
        assert_ne!(translation_build(on(0x3a4)), translation_build(on(0x3a8)));
        assert_eq!(translation_build(off), translation_build(mix_shader::emit::Options { frame_seconds_at: None, ..off }));
    }

    #[test]
    fn phone_emissive_probes_have_distinct_cache_keys() {
        use mix_shader::emit::PhoneEmissiveProbe;
        let ordinary = mix_shader::emit::Options::default();
        let probe = |phone_emissive_probe| mix_shader::emit::Options { phone_emissive_probe, ..ordinary };
        let keys = [
            PhoneEmissiveProbe::Off,
            PhoneEmissiveProbe::Sample,
            PhoneEmissiveProbe::VertexTint,
            PhoneEmissiveProbe::Facing,
            PhoneEmissiveProbe::LateTerms,
            PhoneEmissiveProbe::LateInputs,
            PhoneEmissiveProbe::LateTermsWholeTarget,
        ].map(|mode| translation_build(probe(mode)));
        assert_eq!(keys.into_iter().collect::<std::collections::BTreeSet<_>>().len(), keys.len());
    }

    #[test]
    fn gather_store_traces_have_a_key_per_variant_and_patch() {
        use mix_shader::emit::GatherStoreTrace::{
            First, Inject, InjectTiles, PrimaryAuxiliary, PrimaryTraversal, PrimaryWinding, ProbeGeometry, ProbeGridUpdate, ProbeMaterial, ProbeRequests,
            RayMiss, RayMissTaps, ReflectionBudget, Second, SpatialFilter, TaaHistory, TemporalHistory,
        };
        use mix_shader::emit::ProbeMaterialTrace::{Dirt, Standard, StandardHits, TwoLayer};

        let off = mix_shader::emit::Options::default();
        let trace = |gather_store_trace| mix_shader::emit::Options {
            gather_store_trace: Some(gather_store_trace), ..off
        };
        let first = translation_build(trace(First([352, 326])));
        assert_ne!(first, translation_build(off));
        assert_ne!(first, translation_build(trace(First([353, 326]))));
        assert_ne!(first, translation_build(trace(First([352, 327]))));
        assert_ne!(first, translation_build(trace(Second([352, 326]))));
        let tile = translation_build(trace(InjectTiles(0)));
        assert_ne!(tile, translation_build(trace(Inject)));
        assert_ne!(tile, translation_build(trace(InjectTiles(1))));
        assert_ne!(translation_build(trace(RayMiss)), tile);
        assert_ne!(translation_build(trace(RayMissTaps(0))), translation_build(trace(RayMiss)));
        assert_ne!(translation_build(trace(RayMissTaps(0))), translation_build(trace(RayMissTaps(1))));
        assert_ne!(translation_build(trace(ProbeRequests)), translation_build(trace(ProbeGridUpdate)));
        assert_ne!(translation_build(trace(ProbeGeometry)), translation_build(trace(ProbeGridUpdate)));
        let materials = [Standard, Dirt, TwoLayer].map(|m| translation_build(trace(ProbeMaterial(m))));
        assert_ne!(materials[0], translation_build(trace(ProbeGeometry)));
        assert_ne!(materials[0], materials[1]);
        assert_ne!(materials[0], materials[2]);
        assert_ne!(materials[1], materials[2]);
        assert_ne!(translation_build(trace(ProbeMaterial(StandardHits))), materials[0]);
        let traversal = translation_build(trace(PrimaryTraversal(16880)));
        assert_ne!(traversal, materials[0]);
        assert_ne!(traversal, translation_build(trace(PrimaryTraversal(16849))));
        assert_ne!(traversal, translation_build(trace(PrimaryAuxiliary(16880))));
        assert_ne!(translation_build(trace(PrimaryAuxiliary(16880))), translation_build(trace(PrimaryWinding(16880))));
        let spatial = translation_build(trace(SpatialFilter([352, 326])));
        assert_ne!(spatial, first);
        assert_ne!(spatial, translation_build(off));
        assert_ne!(spatial, translation_build(trace(SpatialFilter([353, 326]))));
        let budget = translation_build(trace(ReflectionBudget([352, 326])));
        assert_ne!(budget, spatial);
        assert_ne!(budget, translation_build(off));
        assert_ne!(budget, translation_build(trace(ReflectionBudget([352, 327]))));
        let temporal = translation_build(trace(TemporalHistory([352, 326])));
        assert_ne!(temporal, spatial);
        assert_ne!(temporal, budget);
        assert_ne!(temporal, translation_build(off));
        assert_ne!(temporal, translation_build(trace(TemporalHistory([352, 327]))));
        let taa = translation_build(trace(TaaHistory([352, 326])));
        assert_ne!(taa, temporal);
        assert_ne!(taa, translation_build(off));
        assert_ne!(taa, translation_build(trace(TaaHistory([352, 327]))));
    }

    /// Lane-dependent inputs kept out of the values one per console wave
    /// (`Options::halves_uniform_strict`) change translations, so the cache
    /// keys on it; off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_halves_uniform_strict() {
        let off = mix_shader::emit::Options::default();
        let on = mix_shader::emit::Options { halves_uniform_strict: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(translation_build(off), translation_build(mix_shader::emit::Options { halves_uniform_strict: false, ..off }));
    }

    /// f16 results through the host's conversion (`Options::f16_host`)
    /// change translations, so the cache keys on them; off, the key is the
    /// one without.
    #[test]
    fn the_cache_keys_on_f16_host() {
        let off = mix_shader::emit::Options::default();
        let on = mix_shader::emit::Options { f16_host: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        let wide = mix_shader::emit::Options { wide_loads: true, ..off };
        assert_ne!(translation_build(wide), translation_build(mix_shader::emit::Options { f16_host: true, ..wide }));
        assert_eq!(translation_build(off), translation_build(mix_shader::emit::Options { f16_host: false, ..off }));
    }

    /// Quad permutations as one quad operation (`Options::quad_swap`)
    /// change translations, so the cache keys on them, apart from the f16
    /// switch's; off, the key is the one without.
    #[test]
    fn the_cache_keys_on_quad_swap() {
        let off = mix_shader::emit::Options::default();
        let on = mix_shader::emit::Options { quad_swap: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        let f16 = mix_shader::emit::Options { f16_host: true, ..off };
        assert_ne!(translation_build(f16), translation_build(on));
        assert_ne!(translation_build(f16), translation_build(mix_shader::emit::Options { quad_swap: true, ..f16 }));
        assert_eq!(translation_build(off), translation_build(mix_shader::emit::Options { quad_swap: false, ..off }));
    }

    /// The UAV order across 32-lane halves (`Options::halves_order`)
    /// changes translations, so the cache keys on it; off, the key is the
    /// one without it.
    #[test]
    fn the_cache_keys_on_halves_order() {
        let off = mix_shader::emit::Options::default();
        let on = mix_shader::emit::Options { halves_order: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        let strict = mix_shader::emit::Options { halves_uniform_strict: true, ..off };
        assert_ne!(translation_build(strict), translation_build(mix_shader::emit::Options { halves_order: true, ..strict }));
        assert_eq!(translation_build(off), translation_build(mix_shader::emit::Options { halves_order: false, ..off }));
    }

    /// The first lane handed over at one barrier
    /// (`Options::halves_fast_first`) changes translations, so the cache
    /// keys on it; off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_halves_fast_first() {
        let off = mix_shader::emit::Options::default();
        let on = mix_shader::emit::Options { halves_fast_first: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        let ordered = mix_shader::emit::Options { halves_order: true, ..off };
        assert_ne!(translation_build(ordered), translation_build(mix_shader::emit::Options { halves_fast_first: true, ..ordered }));
        assert_eq!(translation_build(off), translation_build(mix_shader::emit::Options { halves_fast_first: false, ..off }));
    }

    /// Each kind of mark left out (mac, prep115: `MIX_READ_MARKS=0`,
    /// `MIX_WRITE_MARKS=0`), and read marks left to the host
    /// (`MIX_READ_MARKS=host`, `verify`), change translations, so the
    /// cache keys on each apart; both kept in the shader, the key is the
    /// one before the switches.
    #[test]
    fn the_cache_keys_on_the_marks_left_out() {
        let marks = mix_shader::emit::Options { view_marks: true, ..Default::default() };
        let no_read = mix_shader::emit::Options { no_read_marks: true, ..marks };
        let no_write = mix_shader::emit::Options { no_write_marks: true, ..marks };
        let neither = mix_shader::emit::Options { no_read_marks: true, ..no_write };
        let host = mix_shader::emit::Options { host_read_marks: true, ..marks };
        let verify = mix_shader::emit::Options { read_marks_verify: true, ..host };
        let keys = [marks, no_read, no_write, neither, host, verify].map(translation_build);
        for i in 0..keys.len() {
            for j in i + 1..keys.len() {
                assert_ne!(keys[i], keys[j], "{i} and {j}");
            }
        }
        assert_eq!(marks_key(*build(), marks), *build(), "both kept: the key before the switches");
        let lone_verify = mix_shader::emit::Options { read_marks_verify: true, ..marks };
        assert_eq!(translation_build(lone_verify), translation_build(marks), "verify alone is nothing");
    }

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![4],
            root_srv_bytes: vec![(1, 48), (5, 16384)],
            memory: true,
            memory_writes: true,
            view_addresses: true,
            heap: true,
            heap_writes: true,
            view_marks: true,
            // mac (prep115): slot 3 + user dword 2, and user dword 9 >> 5.
            host_reads: std::sync::Arc::new(vec![vec![0, 3, 1, 2, 2], vec![1, 9, 0, 5, 9]]),
        }
    }

    /// The entries' encoding as it is under [`MAGIC`]: entries an earlier
    /// translator build wrote are read by this build's `decode` when
    /// `MIX_SHADER_CACHE_REUSE` is on (mac, `reuse`), and only the magic
    /// tells them apart. A change that fails this changes the encoding: give
    /// it a new magic, then its new hashes here.
    #[test]
    fn the_encoding_under_its_magic_is_as_earlier_builds_wrote_it() {
        assert_eq!(MAGIC, b"VSH2");
        let hash = |made| blake3::hash(&encode(&made)).to_hex()[..16].to_owned();
        assert_eq!(hash(Ok(shader())), "811fe6a10967a941");
        assert_eq!(hash(Err("unsupported".to_owned())), "14423db16e88a0ac");
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), false)
        );
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), true)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(
            cached(&cache, &[8; 32], container, translate).0,
            Ok(shader())
        );
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), false)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), true)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Refusals are stored with their reason, and not tried again.
        let fails = AtomicU64::new(0);
        let fail = |_: &[u8]| {
            fails.fetch_add(1, Ordering::Relaxed);
            Err::<HostShader, _>("unsupported".to_owned())
        };
        let refused = (Err("unsupported".to_owned()), false);
        assert_eq!(cached(&cache, &build, b"other", fail), refused);
        assert_eq!(cached(&cache, &build, b"other", fail), (refused.0, true));
        assert_eq!(fails.load(Ordering::Relaxed), 1);
    }

    /// A translation whose entry cannot be written (the cache folder is
    /// a file now) is handed back as it was made, not made again.
    #[test]
    fn a_translation_is_made_once_when_its_entry_cannot_be_written() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("cache");
        let cache = Cache::open(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
        std::fs::write(&root, b"not a folder").unwrap();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(
            cached(&cache, &[7; 32], b"a container", translate),
            (Ok(shader()), false)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 1);
    }
        /// The key's parts: a change to any of them (the translator's sources,
    /// this file's encoding, the loop limit, the host's wave width) makes
    /// another key, so no entry written before it is read.
    #[test]
    fn the_key_covers_translator_encoding_and_settings() {
        let k = key("0123456789abcdef", b"encoding", 1 << 20, false);
        assert_ne!(k, key("0123456789abcdee", b"encoding", 1 << 20, false));
        assert_ne!(k, key("0123456789abcdef", b"encoding.", 1 << 20, false));
        assert_ne!(k, key("0123456789abcdef", b"encoding", 1 << 19, false));
        assert_ne!(k, key("0123456789abcdef", b"encoding", 1 << 20, true));
        assert_eq!(
            *build(),
            key(
                mix_shader::SOURCE_HASH,
                ENCODING,
                mix_shader::emit::loop_limit(),
                host_wave32()
            )
        );
        // Half-local reads (`MIX_HALVES_LOCAL=1`) and shared LDS in
        // halves (`MIX_HALVES_SHARED_LDS=1`) are entries of their own
        // in every combination; off, the key is what it was without them.
        for n in 0..8u8 {
            let (l, b, w) = (n & 1 != 0, n & 2 != 0, n & 4 != 0);
            let keys: std::collections::HashSet<[u8; 32]> =
                [[false, false], [true, false], [false, true], [true, true]]
                    .map(|local| options_key(&k, l, [false; 2], b, w, local))
                    .into();
            assert_eq!(keys.len(), 4);
        }
        let mut narrow = blake3::Hasher::new();
        narrow.update(&k);
        narrow.update(b"narrow waves");
        assert_eq!(
            options_key(&k, false, [false; 2], false, true, [false, false]),
            *narrow.finalize().as_bytes()
        );
        // The encoding part is this file as built.
        assert!(
            std::str::from_utf8(ENCODING)
                .unwrap()
                .contains("fn encode(translation: &Result<HostShader, String>)")
        );
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&Ok(shader()));
        assert_eq!(decode(&bytes), Some(Ok(shader())));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
        let refusal = Err("GFX10 code at 0x10: x is not supported".to_owned());
        assert_eq!(decode(&encode(&refusal)), Some(refusal));
        assert_eq!(decode(&[b"VSHE".as_slice(), &[0xff]].concat()), None);
    }

    #[test]
    fn linked_translations_round_trip_and_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let mut ms = shader();
        ms.stage = HwStage::Ms;
        let ps = shader();

        let bytes = encode_linked(&Ok((ms.clone(), Some(ps.clone()))));
        assert_eq!(decode_linked(&bytes), Some(Ok((ms.clone(), Some(ps.clone())))));
        assert_eq!(decode_linked(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode_linked(&encode_linked(&Ok((ms.clone(), None)))), Some(Ok((ms.clone(), None))));

        let runs = AtomicU64::new(0);
        let translate = || {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok((ms.clone(), Some(ps.clone())))
        };
        let key_a = linked_key(&[7; 32], &[1; 32], Some(&[2; 32]), 0);
        assert!(!cached_linked(&cache, &key_a, translate).1);
        assert!(cached_linked(&cache, &key_a, translate).1);
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        assert_ne!(key_a, linked_key(&[7; 32], &[1; 32], Some(&[2; 32]), 1));
        assert_ne!(key_a, linked_key(&[7; 32], &[1; 32], None, 0));
    }
}
