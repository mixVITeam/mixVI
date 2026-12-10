# MetalFX temporal in an arm64 helper process

Status: **measured outside the game, worth wiring, not wired.** The number this was waiting on is
below, and so is the one blocker that decides the shape of the wiring.

Context: the in-process route is dead because a Rosetta process cannot compile MetalFX's ANE model
([report](../../../MIXVI-runs/upscale/report.md); `MIX_METALFX` row in `docs/macos.md`). An arm64
process is not refused, so the scaler can live in a small helper the bridge launches.

## Measured (M5 Pro, macOS 27.3, 100 frames, real textures, 1280x720 -> 1920x1080)

Helper `-arch arm64`, client `-arch x86_64` (so the client is the process the bridge would be in),
frames crossing as IOSurface-backed `MTLTexture`s, requests over an `AF_UNIX` socket:

| | mean | worst |
| --- | ---: | ---: |
| CPU handoff, client commit -> helper commit | 0.528 ms | 1.074 ms |
| ...of which the helper's own encode | 0.464 ms | |
| **...so the two socket hops and wakeups** | **0.064 ms** | |
| serialized (handoff + encode + GPU + completion) | 2.975 ms | 5.223 ms |
| **scaler GPU time, in the arm64 process** | **1.479 ms** | |

- The scaler is made in **68 ms** and the Neural Engine refusal never appears (`proc_translated=0`);
  the x86_64 client reports `proc_translated=1`. The round 1 conclusion holds in situ.
- 1.479 ms matches Mandy-MacOS's in-process 0.92-1.14 ms p50, so a helper loses nothing on the GPU.
- First frame 39.25 ms (MetalFX's pipeline compile), steady afterwards.
- A 34 ms frame therefore pays ~0.2% CPU and ~4.3% GPU. **Worth wiring.**

## What crosses, and how

- **Frames**: `IOSurfaceCreate` in the x86_64 process (with `@"IOSurfaceIsGlobal": @YES`),
  `IOSurfaceLookup` + `newTextureWithDescriptor:iosurface:plane:` in the helper. Verified for colour
  `RGBA16Float`, depth `R32Float`, motion `RG16Float` and output `BGRA8`. MetalFX accepts `R32Float`
  for `depthTextureFormat`, so the title's `D32S8` needs no conversion — but see the caveat below.
- **Control**: jitter, reset and pre-exposure are a fixed-size struct on the socket. 64 bytes each
  way; that is what the 0.064 ms above is.
- **Ordering**: `MTLSharedEvent` is the intended mechanism, and it does **not** cross a Unix socket.
  `[MTLSharedEvent newSharedEventHandle]` raises
  `"This object may only be encoded by an NSXPCCoder."` (`NSCocoaErrorDomain` 4866, from
  `-[MTLSharedEventHandle encodeWithCoder:]`) under both `requiringSecureCoding:NO` and `:YES`.
  It needs a real XPC channel.

## The two ways to finish it

1. **XPC channel.** `NSXPCListener` in the helper (a launchd agent plist, or an endpoint handed over
   in an XPC message), then `MTLSharedEventHandle` goes through `NSXPCCoder` as designed, and the
   helper's command buffer does `encodeWaitForEvent:` on the client's signal while the client's
   present waits on the helper's. Ordering is GPU-side, the CPU never waits on the GPU.
2. **No event at all: one frame late.** Present frame *N*'s upscaled output while the helper scales
   *N+1*, double-buffered on the IOSurfaces. No cross-process GPU wait is needed, so no XPC is
   needed; the cost is one frame of added display latency and the ~64 us CPU handoff. This is the
   smaller change and the only one that can be done without a launchd registration.

## Wiring, when it happens

Behind `MIX_METAL_TEMPORAL_UPSCALE=helper` (the name is reserved; `1` remains the in-process route
that refuses itself and reports Rosetta). The seam is already in place from `metalfx-b`: the
FidelityFX HLE answers the title's `ffxDispatch` and hands over colour, depth, motion, jitter, motion
scale, pre-exposure and reset (`crates/mix_gpu/src/metal/bridge.rs`, `Call::MetalFxTemporal`), so the
bridge's `mfx_temporal_frame` only has to hand those four textures to a helper instead of to a
scaler it made itself.

Caveats a first run has to settle:

- The title's depth arrives as `Depth32Float_Stencil8`, which is not an IOSurface format. The
  measurement used `R32Float` throughout, so a real integration needs either a depth copy to
  `R32Float` in the bridge before hand-off, or to find that MetalFX accepts a stencil-free depth
  plane read from the same IOSurface.
- The helper must be spawned before the first frame and its death must not take the title with it;
  the bridge's existing "stop temporal on the first GPU error" containment is the shape to copy.
- Nothing here has run against the title.
