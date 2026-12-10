# What's new in mixVI

These notes describe measured changes to mixVI. See the [reproduction guide](docs/reproduce-mixvi.md) for the current setup and how to repeat a measurement.

This repository has source code only. It contains nothing from the game. Bring your own copy of the game and build the code yourself.

## Clean setup and documentation (10 December 2026)

`setup.sh` builds the native Metal and thread QoS bridges, then checks Mix under the rebuilt CrossOver Wine. The [reproduction guide](docs/reproduce-mixvi.md) covers bridge-dependent fixtures, cold prewarm and the standard launch profile. See [Credits](CREDITS.md) for upstream ports.

The launcher validates the shader cache and Metal archive before opening the title. It now searches the title executable for embedded shaders alongside the shader archive and resolves 27,177 pipeline records. The Windows tests under Wine also passed for disk-backed shader caching and the native Metal retry of a late texture. [Rebuild results](docs/reproduce-mixvi.md#clean-rebuild-of-10-december-2026)

The follow-up prebuild recovered five shadow rasterizer states and five depth-stencil states, resolving 969 more records on the base M4. The original composite and standard prepared cache also restored the character's hair and shoulder in the visible prison replay. [Pipeline coverage](docs/reproduce-mixvi.md#shadow-rasterizer-coverage) · [Prison replay](docs/reproduce-mixvi.md#prison-character-check-after-shader-preparation)

The texture streamer now frees staging bytes for uploads it skips permanently and keeps the data for any work deferred to the next frame. The five-second report separates CPU staging for loaded and streamed handles. The nine native Metal streaming tests passed under Wine. [Texture staging verification](docs/reproduce-mixvi.md#check-texture-staging-memory)

Offline Metal preparation waits when the archive write queue fills. Two visible runs reused preparation receipts after each cache resolved 28,161 queued records and reported zero skipped archive additions. The mip extent trial reduced texture replacements and CPU staging, while the prison replay had longer gaps and slightly lower FPS. [Visible comparison](docs/reproduce-mixvi.md#streamed-mip-extent-comparison)

The next visible replay rebuilt the five updated lighting shaders and reached the bank teller. Readbacks showed dark faces in the dayroom lighting output and high HDR values at the bank before the final composite. [Lighting replay](docs/reproduce-mixvi.md#lighting-replay-after-the-five-shader-updates)

## The exception load (7 December 2026)

A profile counted 14.0 M exceptions in 20 threads over 220 s, about 64,000 a second, and could not say what they were. `MIX_EXCEPTION_COUNT=<seconds>` now counts them by code, faulting address and thread, and the answer is one instruction: `clzero`, which the title's six cache-line clear loops run and Rosetta does not have, so each pass is an illegal-instruction exception emulated in the handler. 8.6 M in 300 s in one run, 99% of every exception the process took, in whatever threads were clearing memory. Those loops were already translated to ordinary stores at load, behind a switch; that translation is now on by default (`MIX_NATIVE_CLEAR_LOOPS=0` turns it off), and the same 300 s run takes 0.64 M exceptions instead of 8.6 M: 16.9 to 27.2 fps median, 13.0 to 22.3 low5, with the GPU time unchanged at about 31 ms a frame. [Every Mac problem and fix](docs/macos.md#switches-and-what-they-do)

What was left of them was two more instructions Rosetta does not have. SSE4a's `insertq`, which the title runs at 19 sites in its worker threads, is translated to SSE2 at load and is now on by default (`MIX_NATIVE_SSE4A=0`): the same 300 s run goes from 2,615 exceptions a second to 596, from 0.64 M to 0.14 M, and `insertq` takes none. Those last 596 are `monitorx`/`mwaitx`, the arm and the wait of the two loops that wait on a shared word: their three bytes become a no-op and a `pause` in place, each in the same three bytes, and the last exception the title takes goes with them (`MIX_NATIVE_WAITS=0` leaves them to the handler). [Every Mac problem and fix](docs/macos.md#switches-and-what-they-do)

## mixVI on M4 (6 December 2026)

mixVI now runs on larp's code for texture streaming and streamed memory, with larp's shader fixes. These pieces are on by default: the streamed-texture system, the stream pager, the per-program code patches, lane pairs for the six tiled cascade-shadow programs, the rain height-range fix and the DirectStorage store. The whole build, its shaders and its Metal pipelines were made again from scratch. [Reproduction and measurements](docs/reproduce-mixvi.md#larps-lane-pairs-for-tiled-shadows)

On the opening route, peak Metal allocation fell from 12,002 to 6,595 MiB and swap stayed flat at 544 MiB. The app used 10.1 to 11.3 GB where it had used 14.3 GB, and the longest frame gap fell from 900 to 548 ms. Characters' hair showed in every capture, including the car-stealing scene where it used to vanish. Two fixes to the ported texture system brought it back: a handle's texture stays in place until a newer one replaces it, and a slot whose texture is not there yet is made again when it arrives.

One more fix is behind a switch and off until it is measured: `MIX_LARP_MIPS_IN_PLACE=1` keeps a streamed texture's Metal texture across changes and fills the levels in place as they arrive, where every change used to make a new texture and copy the levels it kept. Allocating it at the whole mip chain cost 8,733 MiB of handle texture against 1,591 and ended the run; `MIX_LARP_MIPS_CHAIN_CAP=0` allocates the levels a change brings and keeps the rest of the fix, and the counters now count `remakes` and `hand_outs` beside `textures_made`.

Still open: the phone scene was not on either test route, so the phone screen is not confirmed. larp's pager can still hang: a bank-route run stopped at about +175 s and the game's watchdog ended it. larp's 13 lighting programs stay off by default, because an earlier build with them lit dark rooms but lost hair and the phone screen. [Lights and shadows](docs/reproduce-mixvi.md#larps-lights-and-shadows)

## Thread quality of service, off by default

mixVI now sets no thread placement, priority or class at all; on Apple silicon there is no hard affinity to set one with, and the title's console masks change nothing. `MIX_THREAD_QOS=1` asks macOS for a class instead: the title's threads and the threads that make a frame `USER_INTERACTIVE`, so they stay on the performance cores, and shader and pipeline compiling and the background writers `UTILITY`, so they give those cores back while they work. Measured under contention on an M5 Pro, `UTILITY` threads ran 2.5 to 4.7 times slower than `USER_INTERACTIVE` ones: the class does move a thread to the efficiency cores. What it does for a frame is not yet measured in a game run. [Thread quality of service](docs/macos.md#thread-quality-of-service-mix_thread_qos-off)
