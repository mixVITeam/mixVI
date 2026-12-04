#!/bin/sh
# Check which Wine launches receive the HUD setting without starting the game.
set -eu
root="$(cd "$(dirname "$0")/../../.." && pwd)"
fixture="$(mktemp -d "${TMPDIR:-/tmp}/victory-metal-hud.XXXXXX")"
trap 'rm -rf "$fixture"' EXIT

mkdir -p "$fixture/tools/macos" "$fixture/bin" "$fixture/wine/bin" \
    "$fixture/wine/lib/external/D3DMetal.framework"
cp "$root/tools/macos/play-main-mac.sh" "$fixture/tools/macos/"
# Keep the fixture's Cargo first even when Homebrew Rust is installed.
sed 's|/opt/homebrew/opt/rustup/bin:||' "$root/tools/macos/victory.sh" > "$fixture/tools/macos/victory.sh"
chmod +x "$fixture/tools/macos/victory.sh"
cat > "$fixture/bin/cargo" <<'EOF'
#!/bin/sh
case "$1" in
    build) exit 0 ;;
    metadata) printf '{"target_directory":"%s/target"}\n' "$PWD" ;;
    *) exit 1 ;;
esac
EOF
cat > "$fixture/wine/bin/wine" <<'EOF'
#!/bin/sh
printf '%s %s\n' "$2" "${MTL_HUD_ENABLED-unset}"
EOF
cat > "$fixture/tools/macos/prewarm-metal.sh" <<'EOF'
printf 'prewarm %s\n' "${MTL_HUD_ENABLED-unset}"
EOF
chmod +x "$fixture/bin/cargo" "$fixture/wine/bin/wine"
touch "$fixture/converter" "$fixture/shader-pack"
unset MTL_HUD_ENABLED VICTORY_METAL_HUD
export PATH="$fixture/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export WINE="$fixture/wine/bin/wine" VICTORY_METAL_DLL=fixture
export VICTORY_MSC_LIB="$fixture/converter" VICTORY_MIXVI_PROFILE=1
export VICTORY_GPU=metal VICTORY_PREWARM=1 VICTORY_METAL_WINDOW_TITLE=0
export VICTORY_HELPER_DXC=fixture

check() {
    expected="$1"; shift
    actual="$(sh "$fixture/tools/macos/play-main-mac.sh" "$@")"
    if [ "$actual" != "$expected" ]; then
        printf 'expected <%s>, got <%s>\n' "$expected" "$actual" >&2
        exit 1
    fi
}

check 'prewarm unset
run unset' fixture.exe
VICTORY_METAL_HUD=1 check 'prewarm unset
run 1' fixture.exe
VICTORY_METAL_HUD=0 check 'prewarm unset
run unset' fixture.exe
VICTORY_METAL_HUD=1 check 'translate unset' --prebuild "$fixture/shader-pack"
printf 'metal HUD: 4 checks passed\n'
