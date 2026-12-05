//! mac: the translations an earlier translator build made, used until this
//! build has made its own (`VICTORY_SHADER_CACHE_REUSE=1`, off by default).
//!
//! The cache keys every translation on what the translator is built from
//! (`super::build`: `victory-shader`'s sources, the lock file, the compiler,
//! and `shader_cache.rs`), so a rebuild that touches any of those starts a
//! new, empty folder, whether or not a single translation comes out
//! different. 34 of the 200 commits before this one did. After such a
//! rebuild (482268a to d82906a, whose translator only gained a setting that
//! was off) a run on an M5 with 24 GB translated all 3,512 shaders of the
//! opening again: 558 s of translating on the two pipeline workers a Mac
//! under 32 GB has, 1,848 pipelines not ready at their draw against 8 to 60,
//! under 2 fps for 35 s and 8 to 10 fps (for 12 to 14) for minutes. Every
//! one of those translations came out as before: the bridge's cache of
//! converted programs, which is keyed by the translated bytes, gained no
//! entry in that run.
//!
//! With the switch, a shader this build has no translation of is looked up
//! in the folders of earlier builds, under the key they gave it
//! (`super::translation_key` over their build, which each folder keeps in
//! [`MARK`]): found, that translation is the run's, and the shader is queued
//! for the checkers here, which translate it with this build behind the run
//! (below normal priority), store that as this build's entry and say so if it
//! differs. So a translation of an earlier build serves one run at most, and
//! a build whose translator did change something shows it from the second
//! run, with a warning in the first.
//!
//! A refusal is never taken over (this build may translate the shader), nor
//! is anything from a folder made under another loop limit or wave size, and
//! mesh shaders translated together with their pixel shader (`host_linked`)
//! are made anew as before.
//!
//! shortcut: an earlier build's folder is trusted to key the settings as this
//! one does (a setting that is off adds nothing); one that did not is a miss.
//! Its entries are decoded by this build's `decode`, which tells encodings
//! apart by their magic alone.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{HostShader, Options};

/// The file in a translator's folder that says what its entries were made
/// under: `key` (`super::build`, whose start names the folder), `limit` and
/// `wave32` (the settings in that key), `made` (when, in seconds: the latest
/// folders are the ones looked in).
const MARK: &str = "translator-key";

/// Earlier folders looked in, the latest first.
const FOLDERS: usize = 2;

/// Containers waiting for a checker, in bytes, past which a shader is
/// translated at once instead (the opening's 3,512 are 43 MiB).
const QUEUED_MAX: usize = 256 << 20;

/// Whether earlier builds' translations are used (`VICTORY_SHADER_CACHE_REUSE`).
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SHADER_CACHE_REUSE"))
}

/// Threads that translate the reused shaders again behind the run
/// (`VICTORY_SHADER_CACHE_REUSE_CHECKS`, 1 unless set, 4 at most). 0: none,
/// and an earlier build's translations stay the ones used, unchecked, for as
/// long as the switch is on.
fn checkers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_SHADER_CACHE_REUSE_CHECKS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(1, |n| n.min(4))
    })
}

/// What a folder's entries were made under ([`MARK`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Mark {
    key: [u8; 32],
    limit: u32,
    wave32: bool,
    made: u64,
}

impl Mark {
    fn text(&self) -> String {
        format!(
            "key {}\nlimit {}\nwave32 {}\nmade {}\n",
            blake3::Hash::from(self.key).to_hex(),
            self.limit,
            u8::from(self.wave32),
            self.made
        )
    }

    /// The mark `text` is, if it is one of the folder named `folder` (the
    /// first 16 digits of its key).
    fn read(text: &str, folder: &str) -> Option<Mark> {
        let value = |name: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(name)?.strip_prefix(' '))
                .map(str::trim)
        };
        let key = value("key")?;
        if key.len() != 64 || key.get(..16) != Some(folder) {
            return None;
        }
        Some(Mark {
            key: *blake3::Hash::from_hex(key).ok()?.as_bytes(),
            limit: value("limit")?.parse().ok()?,
            wave32: match value("wave32")? {
                "0" => false,
                "1" => true,
                _ => return None,
            },
            made: value("made")?.parse().ok()?,
        })
    }
}

/// An earlier translator build's folder.
struct Folder {
    name: String,
    cache: Cache,
    key: [u8; 32],
}

/// The folders looked in, set once the cache is open (none without the
/// switch).
static EARLIER: OnceLock<Vec<Folder>> = OnceLock::new();

/// The cache is open in `dir`, the folder of the translator build `build`
/// under `root`: with the switch, leaves this build's [`MARK`] there for the
/// builds after it and finds the earlier ones'.
pub(super) fn opened(root: &Path, dir: &Path, build: &[u8; 32]) {
    if !on() {
        return;
    }
    let own = Mark {
        key: *build,
        limit: victory_shader::emit::loop_limit(),
        wave32: super::host_wave32(),
        made: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
    };
    let mark = dir.join(MARK);
    if crate::read_file(&mark).is_err()
        && let Err(e) = std::fs::write(&mark, own.text())
    {
        tracing::warn!(error = %e, "shader cache folder not marked for later builds");
    }
    let folders = folders(root, dir, &own);
    tracing::info!(
        folders = ?folders.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(),
        checkers = checkers(),
        "VICTORY_SHADER_CACHE_REUSE: earlier translator builds' translations are used until this build's are made"
    );
    let _ = EARLIER.set(folders);
}

/// The marked folders of other translator builds under `root`, made under
/// `own`'s settings: the latest [`FOLDERS`], latest first.
fn folders(root: &Path, own_dir: &Path, own: &Mark) -> Vec<Folder> {
    let mut found: Vec<(u64, Folder)> = Vec::new();
    for entry in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let path = entry.path();
        if path == own_dir {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let Ok(text) = crate::read_file(&path.join(MARK)) else {
            continue;
        };
        let Some(mark) = Mark::read(&String::from_utf8_lossy(&text), &name) else {
            tracing::warn!(folder = %name, "shader cache folder with an unreadable mark: not used");
            continue;
        };
        if mark.key == own.key || mark.limit != own.limit || mark.wave32 != own.wave32 {
            continue;
        }
        let Ok(cache) = Cache::open(&path) else {
            continue;
        };
        let key = mark.key;
        found.push((mark.made, Folder { name, cache, key }));
    }
    found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
    found.truncate(FOLDERS);
    found.into_iter().map(|(_, f)| f).collect()
}

/// A cache entry as `super::Translate` names it: found with nothing to
/// convert, or stored with the bytes a checker made.
struct Entry(Option<Vec<u8>>);

impl Converter for Entry {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        1
    }
    fn convert(&self, _input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.0
            .clone()
            .ok_or_else(|| anyhow::anyhow!("an entry is only looked for"))
    }
}

/// A reused translation to make again: the cache input of this build (its
/// key, then the container), how, and the hash of the entry used meanwhile.
struct Check {
    input: Vec<u8>,
    options: Options,
    reused: blake3::Hash,
}

/// The checkers' queue, and the bytes of the containers in it.
struct Checks {
    queue: Mutex<(VecDeque<Check>, usize)>,
    work: Condvar,
    started: AtomicBool,
}

static CHECKS: Checks = Checks {
    queue: Mutex::new((VecDeque::new(), 0)),
    work: Condvar::new(),
    started: AtomicBool::new(false),
};

/// Translations taken from an earlier build, and those made again since:
/// the same, and different.
static REUSED: AtomicU64 = AtomicU64::new(0);
static SAME: AtomicU64 = AtomicU64::new(0);
static DIFFERENT: AtomicU64 = AtomicU64::new(0);

impl Checks {
    /// Queues `check`; false if the queue is full, and the shader is to be
    /// translated now instead.
    fn push(&self, check: Check) -> bool {
        let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if queue.1 + check.input.len() > QUEUED_MAX {
            return false;
        }
        queue.1 += check.input.len();
        queue.0.push_back(check);
        self.work.notify_one();
        true
    }

    /// The next check, if one is queued, and how many are left after it.
    #[cfg(test)]
    fn pop(&self) -> Option<(Check, usize)> {
        let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        let check = queue.0.pop_front()?;
        queue.1 -= check.input.len();
        Some((check, queue.0.len()))
    }

    /// The next check, waited for.
    fn wait(&self) -> (Check, usize) {
        let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(check) = queue.0.pop_front() {
                queue.1 -= check.input.len();
                return (check, queue.0.len());
            }
            queue = self.work.wait(queue).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// The translation an earlier translator build made of `container` with
/// `options`, if this build (whose key for them is `build`) has none in
/// `cache` and the switch is on: queued to be made again by this build.
pub(super) fn earlier(
    cache: &'static Cache,
    build: &[u8; 32],
    container: &[u8],
    options: Options,
) -> Option<HostShader> {
    let folders = EARLIER.get().filter(|f| !f.is_empty())?;
    let (shader, folder) = earlier_in(folders, cache, build, container, options, |check| {
        if checkers() == 0 {
            return true;
        }
        let queued = CHECKS.push(check);
        if queued && !CHECKS.started.swap(true, Ordering::Relaxed) {
            start(cache);
        }
        queued
    })?;
    if REUSED.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::info!(
            folder,
            "a translation of an earlier translator build is used (VICTORY_SHADER_CACHE_REUSE); \
             each is made again behind the run"
        );
    }
    Some(shader)
}

/// [`earlier`] over `folders`, with the folder's name: `check` queues the
/// shader to be made again (false: it cannot be, and nothing is reused).
fn earlier_in<'a>(
    folders: &'a [Folder],
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    options: Options,
    check: impl FnOnce(Check) -> bool,
) -> Option<(HostShader, &'a str)> {
    let input = [&build[..], container].concat();
    if cache.find(&Entry(None), &input).is_some() {
        return None;
    }
    let mut theirs = input.clone();
    for folder in folders {
        theirs[..32].copy_from_slice(&super::translation_key(&folder.key, options));
        let Some(bytes) = (folder.cache.find(&Entry(None), &theirs))
            .and_then(|path| crate::read_file(&path).ok())
        else {
            continue;
        };
        // A refusal is not taken over: this translator may translate it.
        let Some(Ok(shader)) = super::decode(&bytes) else {
            continue;
        };
        let reused = blake3::hash(&bytes);
        return check(Check {
            input,
            options,
            reused,
        })
        .then_some((shader, folder.name.as_str()));
    }
    None
}

/// Starts the checkers.
fn start(cache: &'static Cache) {
    for i in 0..checkers() {
        let spawned = std::thread::Builder::new()
            .name(format!("victory-shader-check-{i}"))
            .spawn(move || {
                // Behind the title's threads and the pipeline workers.
                #[cfg(windows)]
                // SAFETY: a plain call on our own thread.
                unsafe {
                    use windows::Win32::System::Threading::*;
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
                }
                loop {
                    let (check, left) = CHECKS.wait();
                    run(cache, check, |container, options| {
                        victory_shader::emit::translate_with(container, options)
                            .map_err(|e| e.to_string())
                    });
                    if left == 0 {
                        tracing::info!(
                            reused = REUSED.load(Ordering::Relaxed),
                            same = SAME.load(Ordering::Relaxed),
                            different = DIFFERENT.load(Ordering::Relaxed),
                            "reused translations made again by this translator build"
                        );
                    }
                }
            });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no shader checker: reused translations stay unchecked");
        }
    }
}

/// Makes `check`'s translation with this build and stores it in `cache`;
/// whether it is the one reused (`None`: the translator panicked).
fn run(
    cache: &Cache,
    check: Check,
    translate: impl Fn(&[u8], Options) -> Result<HostShader, String>,
) -> Option<bool> {
    let container = &check.input[32..];
    let hash = || blake3::hash(container).to_hex()[..16].to_owned();
    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        translate(container, check.options)
    }));
    let Ok(made) = made else {
        tracing::warn!(
            hash = hash(),
            "a reused translation could not be made again: the translator panicked"
        );
        return None;
    };
    let bytes = super::encode(&made);
    let same = blake3::hash(&bytes) == check.reused;
    if same {
        SAME.fetch_add(1, Ordering::Relaxed);
    } else {
        DIFFERENT.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(
            hash = hash(),
            refused = made.is_err(),
            "this translator build translates a shader differently from the earlier build whose \
             translation this run uses (VICTORY_SHADER_CACHE_REUSE): the next run uses this build's"
        );
    }
    if let Err(e) = cache.get_or_convert(&Entry(Some(bytes)), &check.input) {
        tracing::debug!(
            error = format!("{e:#}"),
            "checked shader cache entry not written"
        );
    }
    Some(same)
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_shader::{HwStage, RootType};

    fn shader(dxil: &[u8]) -> HostShader {
        HostShader {
            stage: HwStage::Cs,
            dxil: dxil.to_vec(),
            user_data: vec![victory_shader::emit::UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: vec![2],
            root_srvs: Vec::new(),
            root_uavs: vec![4],
            root_srv_bytes: Vec::new(),
            memory: true,
            memory_writes: false,
            view_addresses: false,
            heap: true,
            heap_writes: false,
            view_marks: false,
            host_reads: std::sync::Arc::new(Vec::new()),
        }
    }

    fn folder(root: &Path, key: [u8; 32]) -> Folder {
        let name = blake3::Hash::from(key).to_hex()[..16].to_owned();
        Folder {
            cache: Cache::open(root.join(&name)).unwrap(),
            name,
            key,
        }
    }

    /// A folder's mark reads back, and only as that folder's.
    #[test]
    fn a_mark_reads_back_for_its_own_folder() {
        let mark = Mark {
            key: [0xab; 32],
            limit: 4096,
            wave32: true,
            made: 1_780_000_000,
        };
        let text = mark.text();
        assert_eq!(Mark::read(&text, "abababababababab"), Some(mark));
        assert_eq!(
            Mark::read(&text, "0000000000000000"),
            None,
            "another folder's"
        );
        assert_eq!(
            Mark::read("key abab\nlimit 1\nwave32 1\nmade 0\n", "abab"),
            None
        );
        assert_eq!(
            Mark::read(&text.replace("wave32 1", "wave32 yes"), "abababababababab"),
            None
        );
        assert_eq!(
            Mark::read(&text.replace("limit 4096\n", ""), "abababababababab"),
            None
        );
        // Written by hand for a folder made before the switch: order and
        // line ends do not matter.
        let by_hand = format!(
            "made 0\r\nwave32 1\r\nlimit 4096\r\nkey {}\r\n",
            "ab".repeat(32)
        );
        assert_eq!(
            Mark::read(&by_hand, "abababababababab"),
            Some(Mark { made: 0, ..mark })
        );
    }

    /// Only marked folders of other builds under the same settings are
    /// looked in, the latest first, and no more than [`FOLDERS`].
    #[test]
    fn the_latest_marked_folders_of_the_same_settings_are_found() {
        let dir = tempfile::tempdir().unwrap();
        let own = Mark {
            key: [1; 32],
            limit: 4096,
            wave32: true,
            made: 50,
        };
        let make = |mark: Option<Mark>, key: [u8; 32]| {
            let f = folder(dir.path(), key);
            if let Some(mark) = mark {
                std::fs::write(dir.path().join(&f.name).join(MARK), mark.text()).unwrap();
            }
            f.name
        };
        let own_name = make(Some(own), own.key);
        let old = make(
            Some(Mark {
                key: [2; 32],
                made: 10,
                ..own
            }),
            [2; 32],
        );
        let newer = make(
            Some(Mark {
                key: [3; 32],
                made: 30,
                ..own
            }),
            [3; 32],
        );
        let newest = make(
            Some(Mark {
                key: [4; 32],
                made: 40,
                ..own
            }),
            [4; 32],
        );
        make(None, [5; 32]);
        make(
            Some(Mark {
                key: [6; 32],
                made: 45,
                wave32: false,
                ..own
            }),
            [6; 32],
        );
        make(
            Some(Mark {
                key: [7; 32],
                made: 46,
                limit: 16,
                ..own
            }),
            [7; 32],
        );
        // A mark copied from another folder names that one, not this.
        let f = folder(dir.path(), [8; 32]);
        std::fs::write(
            dir.path().join(&f.name).join(MARK),
            Mark {
                key: [4; 32],
                made: 47,
                ..own
            }
            .text(),
        )
        .unwrap();

        let found = folders(dir.path(), &dir.path().join(&own_name), &own);
        let names: Vec<&str> = found.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, [newest.as_str(), newer.as_str()]);
        assert_eq!(found[0].key, [4; 32]);
        assert!(
            !names.contains(&old.as_str()),
            "the oldest is past the {FOLDERS} looked in"
        );
    }

    /// A shader this build has no translation of comes from the earlier
    /// build's folder, under that build's key for the same settings; made
    /// again, it is this build's entry and nothing is reused any more.
    #[test]
    fn an_earlier_builds_translation_serves_until_this_builds_is_made() {
        let dir = tempfile::tempdir().unwrap();
        let (earlier_base, base) = ([1u8; 32], [2u8; 32]);
        let options = Options {
            halves_local: true,
            wide_loads: true,
            ..Options::default()
        };
        let other = Options {
            quad_swap: true,
            ..options
        };
        let container = b"a console container".as_slice();
        let folders = [
            folder(dir.path(), [9; 32]),
            folder(dir.path(), earlier_base),
        ];
        let cache = Cache::open(dir.path().join("this")).unwrap();
        let build = super::super::translation_key(&base, options);
        assert_ne!(build, super::super::translation_key(&earlier_base, options));

        // What the earlier build made, as it stored it.
        let stored = |_: &[u8]| Ok(shader(b"as translated"));
        let key = super::super::translation_key(&earlier_base, options);
        assert_eq!(
            super::super::cached(&folders[1].cache, &key, container, stored).0,
            Ok(shader(b"as translated"))
        );

        // Other settings, another container: nothing of the earlier build's.
        let none = |_: Check| -> bool { panic!("nothing to check") };
        let other_build = super::super::translation_key(&base, other);
        assert!(earlier_in(&folders, &cache, &other_build, container, other, none).is_none());
        assert!(
            earlier_in(
                &folders,
                &cache,
                &build,
                b"another container",
                options,
                none
            )
            .is_none()
        );

        // A full queue: translated now, as without the switch.
        assert!(earlier_in(&folders, &cache, &build, container, options, |_| false).is_none());

        // Reused, and queued with what makes it again.
        let mut queued = None;
        let (reused, name) = earlier_in(&folders, &cache, &build, container, options, |c| {
            queued = Some(c);
            true
        })
        .unwrap();
        assert_eq!(
            (reused, name),
            (shader(b"as translated"), folders[1].name.as_str())
        );
        let check = queued.unwrap();
        assert_eq!(
            (&check.input[..32], &check.input[32..]),
            (&build[..], container)
        );
        assert_eq!(check.options, options);

        // This build translates it the same: its own entry from now on.
        let again = |c: &[u8], o: Options| {
            assert_eq!((c, o), (container, options));
            Ok(shader(b"as translated"))
        };
        assert_eq!(run(&cache, check, again), Some(true));
        assert!(earlier_in(&folders, &cache, &build, container, options, none).is_none());
        let never = |_: &[u8]| -> Result<HostShader, String> { panic!("it is in the cache") };
        assert_eq!(
            super::super::cached(&cache, &build, container, never),
            (Ok(shader(b"as translated")), true)
        );
    }

    /// A translation this build makes differently is told, and this build's
    /// is the one stored; a refusal of the earlier build is never reused.
    #[test]
    fn a_different_translation_is_replaced_and_a_refusal_is_not_reused() {
        let dir = tempfile::tempdir().unwrap();
        let (earlier_base, base) = ([1u8; 32], [2u8; 32]);
        let options = Options::default();
        let folders = [folder(dir.path(), earlier_base)];
        let cache = Cache::open(dir.path().join("this")).unwrap();
        let build = super::super::translation_key(&base, options);
        let key = super::super::translation_key(&earlier_base, options);

        let stored = |_: &[u8]| Ok(shader(b"before the fix"));
        let _ = super::super::cached(&folders[0].cache, &key, b"changed", stored);
        let refused = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        let _ = super::super::cached(&folders[0].cache, &key, b"refused", refused);

        let none = |_: Check| -> bool { panic!("nothing to check") };
        assert!(earlier_in(&folders, &cache, &build, b"refused", options, none).is_none());

        let mut queued = None;
        let reused = earlier_in(&folders, &cache, &build, b"changed", options, |c| {
            queued = Some(c);
            true
        });
        assert_eq!(reused.map(|r| r.0), Some(shader(b"before the fix")));
        let fixed = |_: &[u8], _: Options| Ok(shader(b"after the fix"));
        assert_eq!(run(&cache, queued.unwrap(), fixed), Some(false));
        let never = |_: &[u8]| -> Result<HostShader, String> { panic!("it is in the cache") };
        assert_eq!(
            super::super::cached(&cache, &build, b"changed", never),
            (Ok(shader(b"after the fix")), true)
        );
    }

    /// The queue holds what it is given, in order, and no more than
    /// [`QUEUED_MAX`] bytes of containers.
    #[test]
    fn the_queue_is_bounded_by_its_containers() {
        let checks = Checks {
            queue: Mutex::new((VecDeque::new(), 0)),
            work: Condvar::new(),
            started: AtomicBool::new(false),
        };
        let check = |len: usize, first: u8| Check {
            input: vec![first; len],
            options: Options::default(),
            reused: blake3::hash(b""),
        };
        assert!(checks.push(check(QUEUED_MAX - 64, 1)));
        assert!(checks.push(check(64, 2)));
        assert!(!checks.push(check(1, 3)), "full");
        let (first, left) = checks.pop().unwrap();
        assert_eq!((first.input[0], left), (1, 1));
        assert!(checks.push(check(1, 4)), "room again");
        assert_eq!(checks.wait().0.input[0], 2);
        assert_eq!(
            checks.pop().map(|(c, left)| (c.input[0], left)),
            Some((4, 0))
        );
        assert!(checks.pop().is_none());
    }
}
