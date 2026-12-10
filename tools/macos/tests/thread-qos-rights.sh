#!/bin/sh
# Check the Rosetta thread QoS shim without launching Wine or the title.
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
bridge="${1:-$root/target/metal/x86_64-unix/mix_thread.so}"
fixture=$(mktemp -d "${TMPDIR:-/tmp}/mix-thread-qos.XXXXXX")
trap 'rm -rf "$fixture"' EXIT
cat >"$fixture/probe.c" <<'C'
#include <dlfcn.h>
#include <inttypes.h>
#include <mach/mach.h>
#include <mach/thread_policy.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef int32_t (*entry)(void *);
static mach_port_urefs_t refs(mach_port_t port) {
    mach_port_urefs_t result = 0;
    if (mach_port_get_refs(mach_task_self(), port, MACH_PORT_RIGHT_SEND, &result) != KERN_SUCCESS)
        exit(5);
    return result;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "%s\n", dlerror()); return 3; }
    const entry *f = dlsym(lib, "__wine_unix_call_funcs");
    uint64_t abi = 0;
    if (!f || f[0](&abi) || abi != 2) return 4;
    mach_port_t port = mach_thread_self();
    uint64_t warmup = 0x121;
    if (f[1](&warmup) || warmup) return 6;
    mach_port_urefs_t samples[3] = {refs(port)};
    for (unsigned batch = 1; batch < 3; ++batch) {
        for (unsigned i = 0; i < 32; ++i) {
            uint64_t args = 0x121;
            if (f[1](&args) || args) {
                fprintf(stderr, "frame QoS refused: %" PRIu64 "\n", args);
                return 6;
            }
        }
        samples[batch] = refs(port);
    }
    thread_precedence_policy_data_t precedence = {0};
    mach_msg_type_number_t count = THREAD_PRECEDENCE_POLICY_COUNT;
    boolean_t defaults = FALSE;
    kern_return_t status = thread_policy_get(port, THREAD_PRECEDENCE_POLICY,
                                             (thread_policy_t)&precedence, &count, &defaults);
    printf("ABI %" PRIu64 ", send refs %u -> %u -> %u, precedence %d, status %d\n",
           abi, samples[0], samples[1], samples[2], precedence.importance, status);
    mach_port_deallocate(mach_task_self(), port);
    dlclose(lib);
    return samples[1] != samples[2];
}
C
/usr/bin/clang -arch x86_64 -Wall -Wextra -Werror "$fixture/probe.c" -o "$fixture/probe"
"$fixture/probe" "$bridge"
