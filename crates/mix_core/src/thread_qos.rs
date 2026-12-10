//! mac: the quality-of-service class a thread is asked for
//! (`MIX_THREAD_QOS`).
//!
//! The console's cores are all alike, so the placement the title gives its
//! threads says nothing about which of a host's cores are the faster ones.
//! Apple silicon has no hard affinity; what the scheduler looks at is a
//! thread's QoS class. At `QOS_CLASS_UTILITY` a thread is moved to the
//! efficiency cores as soon as the performance cores are busy, and at
//! `QOS_CLASS_USER_INTERACTIVE` it stays on them. Under Wine a Windows thread
//! is a pthread, and every one of them starts at the default class unless
//! somebody asks for another.
//!
//! The class can only be asked for from inside the thread, and only before
//! Wine has set a Mach latency or throughput policy on it: after the title's
//! first `SetThreadPriority` there, `pthread_set_qos_class_self_np` fails with
//! EPERM for good (measured on macOS 26). So each thread asks for its class as
//! its first act: the title's main thread in `mix_loader`'s `spawn_main`,
//! every thread the title creates through the HLE's `CreateThread`, and
//! Mix's own workers as each starts.
//!
//! The title's console masks stay untranslated, so with the switch on they are
//! ignored, as larp ignores them: this host has no `sched_setaffinity`, and
//! Wine's `set_thread_affinity` only stores the mask.
//!
//! Nothing here happens without `MIX_THREAD_QOS=1`. The call is a macOS
//! one, which mix.exe cannot make, so it goes through a small native
//! library of its own (`tools/macos/thread-qos.sh`); without that library
//! built and on `WINEDLLPATH` the switch reports itself and does nothing.

use std::sync::OnceLock;

/// `QOS_CLASS_USER_INTERACTIVE` (`pthread/qos.h`): stays on the performance
/// cores.
pub const USER_INTERACTIVE: u64 = 0x21;

/// `QOS_CLASS_UTILITY`: moved to the efficiency cores when the performance
/// cores are busy.
pub const UTILITY: u64 = 0x11;

/// The class a thread is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Interactive,
    Utility,
}

impl Class {
    /// The class as `pthread_set_qos_class_self_np` takes it.
    pub const fn code(self) -> u64 {
        match self {
            Class::Interactive => USER_INTERACTIVE,
            Class::Utility => UTILITY,
        }
    }

    /// The class's name in a log.
    pub const fn name(self) -> &'static str {
        match self {
            Class::Interactive => "USER_INTERACTIVE",
            Class::Utility => "UTILITY",
        }
    }
}

/// What a thread does, which decides its class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// The title's own threads: its main thread and the ones it creates.
    Title,
    /// Mix's frame and submission threads.
    Frame,
    /// Shader and pipeline compiling.
    Shader,
    /// Anything else of ours that is better off out of the title's way.
    Background,
}

/// Bit flag passed to `mix_thread.so` to request Mach precedence boost (+15)
/// for latency-critical Frame/submit/heap threads above spinning title threads.
pub const FRAME_BOOST_FLAG: u64 = 0x100;

impl Role {
    /// The class this kind of thread is asked for. A frame is late when it is
    /// late, so the threads that make one are interactive; a compile or a
    /// write can wait, and giving it the efficiency cores leaves the
    /// performance cores to the title.
    pub const fn class(self) -> Class {
        match self {
            Role::Title | Role::Frame => Class::Interactive,
            Role::Shader | Role::Background => Class::Utility,
        }
    }

    /// Encoded class word sent to `mix_thread.so`: low byte is the pthread QoS
    /// class, bit `0x100` boosts Mach precedence (+15) for `Role::Frame` only.
    pub const fn request_word(self) -> u64 {
        self.class().code() | if matches!(self, Role::Frame) { FRAME_BOOST_FLAG } else { 0 }
    }
}

/// Whether a switch's value turns it on: it is set, and is not `0`. The same
/// rule as mix_gpu's `MIX_*` switches, so `=0` means off.
fn value_is_on(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|value| value != "0")
}

/// Whether `MIX_THREAD_QOS` is on. Off by default.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| value_is_on(std::env::var_os("MIX_THREAD_QOS").as_deref()))
}

/// Asks for `role`'s class for the calling thread, when the switch is on.
///
/// Call it as the thread's first act: a class asked for after Wine has set a
/// thread's priority is not given.
pub fn mark(role: Role) {
    if !enabled() {
        return;
    }
    #[cfg(windows)]
    native::set_self_with_boost(role.class(), role == Role::Frame);
    #[cfg(not(windows))]
    let _ = role;
}

/// Asks for `class` for the calling thread, when the switch is on.
pub fn mark_class(class: Class) {
    if !enabled() {
        return;
    }
    #[cfg(windows)]
    native::set_self_with_boost(class, false);
    #[cfg(not(windows))]
    let _ = class;
}

#[cfg(windows)]
mod native {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};

    use super::Class;

    /// The library's version of the entries and the argument struct, raised
    /// with any change (tools/macos/thread-qos.sh has the same).
    const ABI: u64 = 2;

    /// The library's entries, by their index in `__wine_unix_call_funcs`.
    #[derive(Clone, Copy)]
    #[repr(u32)]
    enum Call {
        Abi = 0,
        Qos = 1,
    }

    /// What [`Call::Qos`] reads and writes: the class asked for, then
    /// `pthread_set_qos_class_self_np`'s return value.
    #[repr(C)]
    struct QosArgs {
        class: u64,
    }

    /// `NtQueryVirtualMemory`'s class for a module's unix library (Wine's
    /// `MemoryWineUnixFuncs`), as `mix_metal.so` is found.
    const WINE_UNIX_FUNCS: i32 = 1000;

    type UnixCall = unsafe extern "system" fn(u64, u32, *mut c_void) -> i32;
    type QueryMemory =
        unsafe extern "system" fn(*mut c_void, *const c_void, i32, *mut c_void, usize, *mut usize) -> i32;

    /// The loaded library, or why it could not be loaded.
    struct Library {
        handle: u64,
        unix_call: UnixCall,
    }

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(Some(0)).collect()
    }

    impl Library {
        /// Loads the stub and checks the library's ABI. `Err` says what to do
        /// about it.
        fn load() -> Result<Library, String> {
            let path =
                std::env::var("MIX_THREAD_QOS_DLL").unwrap_or_else(|_| "mix_thread.dll".into());
            // SAFETY: plain loader calls with NUL-ended names; the function
            // pointers have the types of Wine's exports.
            unsafe {
                let module = LoadLibraryW(wide(&path).as_ptr());
                if module.is_null() {
                    return Err(format!(
                        "{path} did not load (build it with tools/macos/thread-qos.sh, set \
                         MIX_THREAD_QOS_DLL to the stub's path, and put its folder's parent on \
                         WINEDLLPATH)"
                    ));
                }
                let ntdll = GetModuleHandleW(wide("ntdll.dll").as_ptr());
                let query = GetProcAddress(ntdll, c"NtQueryVirtualMemory".as_ptr().cast());
                let call = GetProcAddress(ntdll, c"__wine_unix_call".as_ptr().cast());
                let (Some(query), Some(call)) = (query, call) else {
                    return Err(format!("{path} needs Wine's unix calls (not under Wine?)"));
                };
                let query: QueryMemory = std::mem::transmute(query);
                let unix_call: UnixCall = std::mem::transmute(call);
                let mut handle = 0u64;
                // The current process: the pseudo-handle -1.
                let status = query(
                    -1isize as *mut c_void,
                    module.cast_const(),
                    WINE_UNIX_FUNCS,
                    (&raw mut handle).cast(),
                    size_of::<u64>(),
                    std::ptr::null_mut(),
                );
                if status != 0 || handle == 0 {
                    return Err(format!(
                        "{path} loaded without its unix library (status {status:#x}): is it the \
                         stamped stub, and is mix_thread.so in x86_64-unix beside its folder on \
                         WINEDLLPATH?"
                    ));
                }
                let library = Library { handle, unix_call };
                let mut abi = ABI + 1;
                // SAFETY: the entry reads one 64-bit word.
                library.call(Call::Abi, &mut abi);
                if abi != ABI {
                    return Err(format!(
                        "{path} is version {abi}, this build wants {ABI}: rebuild it with \
                         tools/macos/thread-qos.sh"
                    ));
                }
                Ok(library)
            }
        }

        /// Runs entry `call` with `args`.
        ///
        /// # Safety
        /// `T` is the struct entry `call` reads and writes.
        unsafe fn call<T>(&self, call: Call, args: &mut T) -> i32 {
            // SAFETY: the caller passes the entry's struct.
            unsafe { (self.unix_call)(self.handle, call as u32, (args as *mut T).cast()) }
        }
    }

    fn library() -> Option<&'static Library> {
        static LIBRARY: OnceLock<Result<Library, String>> = OnceLock::new();
        match LIBRARY.get_or_init(Library::load) {
            Ok(library) => Some(library),
            Err(why) => {
                static SAID: OnceLock<()> = OnceLock::new();
                SAID.get_or_init(|| {
                    tracing::warn!("thread qos: {why}; threads keep the class they had")
                });
                None
            }
        }
    }

    /// Asks the calling thread's host for `class`, optionally boosting Mach
    /// precedence (bit `0x100`) for latency-critical Frame/submit/heap threads
    /// without letting spinning title threads preempt them.
    pub(super) fn set_self_with_boost(class: Class, boost: bool) {
        let Some(library) = library() else { return };
        let mut args = QosArgs {
            class: class.code() | if boost { super::FRAME_BOOST_FLAG } else { 0 },
        };
        // SAFETY: the entry reads and writes this struct.
        let status = unsafe { library.call(Call::Qos, &mut args) };
        let result = args.class as i32;
        if status != 0 || result != 0 {
            static SAID: OnceLock<()> = OnceLock::new();
            SAID.get_or_init(|| {
                tracing::info!(
                    "thread qos: {} was refused (status {status:#x}, pthread returned {result}): \
                     Wine set this thread's priority before the class could be asked for",
                    class.name()
                )
            });
            return;
        }
        static FIRST: OnceLock<()> = OnceLock::new();
        FIRST.get_or_init(|| {
            tracing::info!("thread qos: threads are asked for USER_INTERACTIVE or UTILITY")
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{Class, Role, value_is_on};
    use std::ffi::OsStr;

    #[test]
    fn unset_is_off() {
        assert!(!value_is_on(None));
    }

    #[test]
    fn zero_is_off() {
        assert!(!value_is_on(Some(OsStr::new("0"))));
    }

    #[test]
    fn one_is_on() {
        assert!(value_is_on(Some(OsStr::new("1"))));
    }

    #[test]
    fn the_title_and_its_frames_are_interactive() {
        assert_eq!(Role::Title.class(), Class::Interactive);
        assert_eq!(Role::Frame.class(), Class::Interactive);
    }

    #[test]
    fn compiles_and_writes_are_utility() {
        assert_eq!(Role::Shader.class(), Class::Utility);
        assert_eq!(Role::Background.class(), Class::Utility);
    }

    #[test]
    fn the_codes_are_the_pthread_classes() {
        // QOS_CLASS_USER_INTERACTIVE and QOS_CLASS_UTILITY, pthread/qos.h.
        assert_eq!(Class::Interactive.code(), 0x21);
        assert_eq!(Class::Utility.code(), 0x11);
        assert_ne!(Class::Interactive.code(), Class::Utility.code());
    }

    #[test]
    fn frame_role_carries_precedence_boost_over_title() {
        assert_eq!(Role::Frame.request_word(), 0x121);
        assert_eq!(Role::Title.request_word(), 0x21);
        assert_eq!(Role::Shader.request_word(), 0x11);
        assert_eq!(Role::Background.request_word(), 0x11);
    }
}
