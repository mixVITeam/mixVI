#!/bin/sh
# Check that prewarm reads the shader cache path the game reports, however the
# game joined it: it holds VICTORY_SHADER_CACHE_DIR and appends "\" and the key,
# so a POSIX cache path comes back as /a/b\c and must still be found.
set -eu
root="$(cd "$(dirname "$0")/../../.." && pwd)"
# prewarm-metal.sh starts working as soon as it is read, so take the function alone.
eval "$(sed -n '/^posix_path() {$/,/^}$/p' "$root/tools/macos/prewarm-metal.sh")"

check() {
    expected=$1
    reported=$2
    actual="$(posix_path "$reported")"
    if [ "$actual" != "$expected" ]; then
        printf 'posix_path %s: expected <%s>, got <%s>\n' "$reported" "$expected" "$actual" >&2
        exit 1
    fi
}

check '/a/b/c' '/a/b\c'
check '/a/b' 'Z:\a\b'
printf 'prewarm path checks passed\n'
