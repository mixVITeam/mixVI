#!/bin/sh
# Builds the thread quality-of-service library for MIX_THREAD_QOS:
#   tools/macos/thread-qos.sh OUTPUT_DIR WINDOWS_CC
# It writes OUTPUT_DIR/x86_64-unix/mix_thread.so, an x86_64 macOS library
# whose one call asks the calling thread for a QoS class, and
# OUTPUT_DIR/x86_64-windows/mix_thread.dll, a PE stub marked as a Wine
# builtin DLL. Wine loads the stub with the library as its unix side when
# OUTPUT_DIR is on WINEDLLPATH. mix.exe finds the stub through
# MIX_THREAD_QOS_DLL or by name beside itself.
#
# It is a library of its own rather than an entry in mix_metal.so so that
# the switch works with any backend and so that a Metal bridge built earlier
# keeps working: nothing here changes that bridge's ABI.
#
# WINDOWS_CC is the llvm-mingw clang for x86_64-w64-mingw32. The sources are
# kept here because the repository's asset policy allows shell scripts but not
# C files. The library is x86_64 because mix.exe runs under Rosetta: one
# process, one architecture.
set -e
out="$1"
cc="$2"
[ -n "$out" ] && [ -n "$cc" ] || { echo "usage: $0 OUTPUT_DIR WINDOWS_CC" >&2; exit 2; }
mkdir -p "$out/x86_64-unix" "$out/x86_64-windows"
so="$out/x86_64-unix/mix_thread.so"
dll="$out/x86_64-windows/mix_thread.dll"
so_tmp="$so.tmp.$$"
dll_tmpdir=$(mktemp -d); dll_tmp="$dll_tmpdir/mix_thread.dll"
trap 'rm -f "$so_tmp"; rm -rf "$dll_tmpdir"' EXIT

/usr/bin/clang -arch x86_64 -mmacosx-version-min=15.0 -O2 -g -fvisibility=hidden \
    -Wall -Wextra -dynamiclib -install_name @rpath/mix_thread.so -o "$so_tmp" \
    -x c - <<'C'
// The unix side of MIX_THREAD_QOS. Wine calls these entries from
// mix.exe through ntdll's __wine_unix_call with one argument pointer, on
// the calling thread's unix stack. Each entry runs on the calling thread, so
// the QoS class it asks for is that thread's.
//
// The class can only be asked for while the thread has no Mach latency or
// throughput policy: Wine's apply_thread_priority sets one from the title's
// first SetThreadPriority onwards, after which this returns EPERM for good.
// The caller asks as its thread's first act for that reason.
#include <mach/mach.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <stdint.h>

#ifndef NTSTATUS
typedef int32_t NTSTATUS;
#endif

// Raised with any change; crates/mix_core/src/thread_qos.rs has the same.
#define ABI 2

struct abi_args { uint64_t abi; };
struct qos_args { uint64_t class; };

static NTSTATUS abi_call(void *p)
{
    struct abi_args *a = p;
    a->abi = ABI;
    return 0;
}

static int set_precedence(integer_t importance)
{
    thread_t thread = mach_thread_self();
    thread_precedence_policy_data_t policy = { .importance = importance };
    kern_return_t result = thread_policy_set(thread, THREAD_PRECEDENCE_POLICY,
                                          (thread_policy_t)&policy, THREAD_PRECEDENCE_POLICY_COUNT);
    mach_port_deallocate(mach_task_self(), thread);
    return result == KERN_SUCCESS;
}

static NTSTATUS qos_call(void *p)
{
    struct qos_args *a = p;
    uint64_t raw = a->class;
    qos_class_t cls = (qos_class_t)(raw & 0xffu);
    int boost = (raw & 0x100u) != 0;
    int rc = pthread_set_qos_class_self_np(cls, 0);
    if (rc != 0) {
        // Wine sets pthread_setschedparam on its threads, causing
        // pthread_set_qos_class_self_np to return EPERM. Use
        // pthread_override_qos_class_start_np to keep Frame/Title threads on
        // P-cores, and boost Mach precedence (+15) only for latency-critical
        // Frame/submit/encode/heap threads so spinning title threads cannot
        // starve them.
        if (cls == QOS_CLASS_USER_INTERACTIVE) {
            static _Thread_local pthread_override_t qos_ov = NULL;
            qos_class_t target = boost ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_USER_INITIATED;
            if (!qos_ov) {
                qos_ov = pthread_override_qos_class_start_np(pthread_self(), target, 0);
            }
            if (boost) {
                int pr = set_precedence(15);
                if (qos_ov || pr) rc = 0;
            } else if (qos_ov) {
                rc = 0;
            }
        } else if (cls == QOS_CLASS_UTILITY || cls == QOS_CLASS_BACKGROUND) {
            if (set_precedence(cls == QOS_CLASS_BACKGROUND ? -20 : -10)) {
                rc = 0;
            }
        }
    } else if (cls == QOS_CLASS_USER_INTERACTIVE && boost) {
        (void)set_precedence(15);
    }
    a->class = (uint64_t)(int64_t)rc;
    return 0;
}

__attribute__((visibility("default"))) const void *__wine_unix_call_funcs[] = {
    abi_call,
    qos_call,
};
C
codesign -s - -f "$so_tmp" 2>/dev/null || true

"$cc" -O2 -shared -o "$dll_tmp" -x c - <<'C'
/* The PE side of the thread QoS library: nothing but a module for Wine to
   bind mix_thread.so to. Mix finds the library's calls through
   ntdll. */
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
mv -f "$so_tmp" "$so"
mv -f "$dll_tmp" "$dll"
