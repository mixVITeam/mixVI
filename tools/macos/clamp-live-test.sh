#!/bin/sh
# Compare lane zero's actual embedded Metal loop against the original 64 costs.
set -eu
bridge="$(dirname "$0")/metal-bridge.sh"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
{
    cat <<'C'
#include <stdint.h>
#include <string.h>
#include <stdio.h>
typedef uint32_t uint;
static uint min(uint a, uint b) { return a < b ? a : b; }
#define MIX_CLAMP_LIVE 1
static uint scan(uint costs[64], uint walked, uint tile, uint left) {
    uint spent = 0;
C
    sed -n '/^    "#ifdef MIX_CLAMP_LIVE/,/atomic_fetch_add_explicit(budget/{
        /atomic_fetch_add_explicit(budget/d
        s/^    "//
        s/\\n"$//
        p
    }' "$bridge"
    cat <<'C'
    return spent;
}

int main(void) {
    const uint budgets[] = {0, 1, 17, 65536, 1u << 27};
    const uint tiles[] = {0, 1, 37, 65535};
    uint seed = 13;
    for (uint t = 0; t < sizeof tiles / sizeof *tiles; ++t) {
        for (uint n = 1; n <= 64; ++n) {
            for (uint b = 0; b < sizeof budgets / sizeof *budgets; ++b) {
                uint costs[64] = {0}, expected[64];
                for (uint i = 0; i < n; ++i) {
                    seed = seed * 1664525u + 1013904223u;
                    costs[i] = i % 3 ? seed >> 18 : 0;
                }
                memcpy(expected, costs, sizeof costs);
                uint left = budgets[b], spent = 0;
                for (uint i = 0; i < 64; ++i) {
                    if (expected[i] > left) {
                        expected[i] = UINT32_MAX;
                        left = 0;
                    } else {
                        left -= expected[i];
                        spent += expected[i];
                    }
                }
                uint got = scan(costs, tiles[t] * 64 + n, tiles[t], budgets[b]);
                if (got != spent || memcmp(expected, costs, sizeof costs)) {
                    fprintf(stderr, "mismatch tile=%u live=%u budget=%u\n", tiles[t], n, budgets[b]);
                    return 1;
                }
            }
        }
    }
    puts("All live tile lengths preserve cost flags and budget charges.");
}
C
} > "$tmp/check.c"
cc -std=c11 -Wall -Wextra -Werror "$tmp/check.c" -o "$tmp/check"
"$tmp/check"
