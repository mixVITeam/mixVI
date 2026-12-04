# MIXVI

**MIXVI builds on ViMac's direct Metal GPU backend. The game executable runs as Windows x86-64 code under CrossOver Wine and Rosetta 2.**

```sh
rad clone rad:z2eMdsThVmw85DvnRgcYn5fjEAfhR      # ViMac on Radicle
```

ViMac is a fork of [0xjohnnydev/VIctory-macOS-halfwave50](https://github.com/0xjohnnydev/VIctory-macOS-halfwave50), itself a fork of [Halfwave](https://github.com/halfwave50/VIctory-macOS-halfwave50). That fork's native Metal backend reaches 26–30 fps on a 64 GB Mac, but on an 18 GB Mac it ran out of GPU memory within minutes and could kernel-panic macOS. ViMac makes it fit and run at playable frame rates on 18 GB unified memory.

The M4 profile now publishes the game's near and far acceleration-structure addresses to the Metal ray shaders. In ordinary playback the diner shot that previously showed silhouettes now shows the waitress, Lucia’s face and hoodie, other customers and the room. The user confirmed that this shot's darkness is gone. The prison close-up still shows gaps in the hair, and the user reported intermittent missing shoulders after the prologue. See the [diner verification](CONTINUE-WITH-AI.md#diner-ray-address-fix). The diner phone has shown its screen on repeated runs and has also turned black between shots. The prison interior can appear late even with a warm shader cache. In an ordinary replay, the wall was missing at 165 seconds and visible by 175 seconds. The [prison capture notes](CONTINUE-WITH-AI.md#prison-hair-shoulders-and-late-interior) track this separately.

The current M4 target is **at least 20 FPS in gameplay**, with lower memory pressure and no change to graphics quality. The bounded tests have not met that target. Visual tuning will resume after memory and frame pacing are stable.

The opt-in `VICTORY_METAL_LOW_MIP_POOL=1` trial reduced peak Metal allocation by 443 MiB in one diner-to-prison replay pair on M4. A longer replay still hit Metal out of memory at the bank, and the diner frame-rate gain varied between runs. [Measurements](CONTINUE-WITH-AI.md#reduced-mip-texture-heap-comparison)

Releasing cold shader-root buffer views lowered peak Metal allocation by 400 MiB and shortened the longest logged gameplay gap from 1,904 to 967 ms in the first replay pair. The later prison interval still ran at about 6 FPS. The memory-pressure switch is opt-in. [Root view comparison](CONTINUE-WITH-AI.md#retiring-cold-root-buffer-views)

The 16 GB M4 still runs out of Metal memory in the bank flashback. With the same Series S scene settings and a warm cache, controlled runs dropped below 1 FPS and one reached a 7.3-second frame time before the watchdog stopped it. A native frame capture showed missing ceiling depth and base color before the lighting and upscaling passes. [Flashback measurements and local capture index](CONTINUE-WITH-AI.md#manual-play-stalled-at-the-flashback-aim-prompt)

The current user-preferred opening is `shoulder-transition-q`. At the same line of diner dialogue, the earlier capture shows a featureless waitress and Lucia in prison clothing. The preferred run shows the waitress’s face and curls, Lucia in her grey hoodie, and a lit phone in the preceding shot. The prison wall and bunk were visible at the prologue title. After the camera turned, both orange sleeves, the back of the shirt and the furnished cell remained visible. [Preferred opening replay and local restore instructions](CONTINUE-WITH-AI.md#user-preferred-diner-and-prison-opening)

A replay of that exact saved build reproduced the diner regression. The waitress lacked facial features and Lucia wore prison clothing at +93 seconds. Metal reported insufficient memory later in the prologue. The change that advanced restaurant streaming requests was removed after the user saw worse playback. [Comparison and GPU error timing](CONTINUE-WITH-AI.md#restaurant-regression-on-the-saved-build)

Two subsequent bounded runs shortened the residency window for unused GPU buffers to 32 frames. Both passed the point of the previous Metal memory failure. The first showed gaps in Lucia’s shoulders. In the second, with shared physical sections reused for compatible root views, both shoulders were intact at the same prison window and the foreground garment wrote color in both GPU captures. The phone and early prison wall still varied. [Capture times, measurements and test settings](CONTINUE-WITH-AI.md#prologue-residency-and-physical-section-reuse)

A second 214-second replay with shared physical sections showed both shoulders intact at the prison window. The early cell wall was still missing and the diner phone was dark. The phone’s red header and text were already visible in the native lighting image of an earlier good run. The same stage showed a blank screen in the repeat, before MetalFX. Two later close-ups showed the text again and identified the emissive material that draws the handset. A repeat with the six-slot preparation enabled still showed a blank phone before MetalFX. A readback taken during two blank frames showed the app’s red header and text in the Metal source texture immediately before the handset draw. The draw’s emissive output was about 680 times dimmer in the sampled blank frame than in a readable frame. The switch remains opt-in. [Native lighting comparison](CONTINUE-WITH-AI.md#diner-phone-material)

In the earlier 3 December reference replay, the waitress had facial features, the phone displayed its icons, and the wall and bunk were visible in the first captured prison frame. The launcher preserves this profile with ordinary KINGSTON reads. Across the prison interval the median was 5.58 FPS. A repeat showed the waitress’s face again. The phone was dark in one capture and the cell wall and bunk appeared within six seconds of the first prison capture. [Run details and comparison](CONTINUE-WITH-AI.md#prison-hair-shoulders-and-late-interior)

MIXVI also has an opt-in fix for a depth copy the game requests at 1066×600. On the M4, GPU readbacks verified the copied depth and the preserved stencil. Two opening replays recorded the transfers with zero GPU errors. The phone screen and the time at which the prison wall appeared still varied, so the fix stays opt-in. [MacBox PR 42 comparison and test instructions](CONTINUE-WITH-AI.md#macbox-pr-42-on-the-m4)

Four more M4 replays showed the prison wall and bunk at the prologue. In one replay Lucia wore the prison uniform in the diner. In another, the uniform appeared at the prison title and her torso disappeared afterward while the room stayed visible. Shortening the game’s timer step gave no consistent improvement. [Prison model and clothing comparisons](CONTINUE-WITH-AI.md#prison-models-and-the-opening-clock)

An opt-in Metal cache fix protects compiled pipelines when the original 32 archive files fill. In a bounded M4 replay the game wrote a new archive, Metal reopened it after exit, and all 32 original files kept their SHA-256 hashes. The prison wall still appeared late. [Pipeline cache verification and test instructions](CONTINUE-WITH-AI.md#protecting-the-warmed-metal-pipeline-archive)

A bounded timing replay reached the prison title with the cell wall and bunk visible. An earlier replay showed the yard through the missing wall at the same title. The cleaner timing run still had individual frame gaps up to 1.30 seconds and the phone went dark. An indexed texture cleanup experiment left the launcher defaults in place after a slower diner replay. A separate native release trial also produced more long frame gaps and logged one recovered GPU hang. The main branch retains the original release path. [Scene timing and cleanup measurements](CONTINUE-WITH-AI.md#scene-transitions-and-individual-frame-timing)

A diner comparison traced a lighting dropout to the primary ray pass. Both acceleration structures had valid, mapped roots and every eligible triangle result reached the binning pass. Adding explicit root registration left the affected grid cell at 26 geometry hits against a cutoff of 128. The replay still showed uneven diner lighting. [Primary probe comparison](CONTINUE-WITH-AI.md#primary-probe-ray-coverage)

The follow-up captured 57 in-range intersections on diner rays that ended as misses. All 57 passed the shader's face and distance tests. Six read a reserved material entry and 51 continued with populated material records. [Triangle filtering measurements](CONTINUE-WITH-AI.md#primary-traversal-and-triangle-filtering)

A later replay followed 74 rays whose material hit was displaced by a closer back-facing intersection. Each final ray retained the closer distance and carried no usable triangle ID. [Distance and material measurements](CONTINUE-WITH-AI.md#primary-material-choice-and-the-final-triangle-id)

An independent CPU calculation matched all 3,185 sampled Metal triangle tests and confirmed the facing of all 129 closer intersections that displaced lighting hits in a later diner replay. A follow-up verified 736 sampled ray origins against the game's grid parameters and observed a separate intermittent missing Metal page during traversal. [Winding, placement and page verification](CONTINUE-WITH-AI.md#primary-probe-grid-placement)

The diner trace found failed triangle reads on pages that still had live unified-memory buffers. One page aged out twice, 36 frames apart. A diagnostics-only option can keep a confirmed single-page mapping alive for 96 frames. [Page ownership and retention results](CONTINUE-WITH-AI.md#primary-bvh-leaf-page-publication)

Two diner replays found similar depth and base color alongside a threefold difference in tiled lighting. The sampled ray-budget decisions matched the phase read from the GPU, and the output flags reached the spatial filter byte for byte. Some pixels lost light during the later temporal resolve even with valid ray-budget decisions. [Indirect-light capture results](CONTINUE-WITH-AI.md#indirect-light-across-alternating-output-textures)

## Progress and screenshots

The latest DirectStorage trace found that slow prison asset reads spent a median 560 ms waiting for a worker and 0.2 ms reading. Giving cached requests priority reduced the longest observed prison frame gap from 1.11 s to 0.78 s, while the cell took 18 s longer to finish loading. Playback uses the original scheduler. [Storage replay and measurements](CONTINUE-WITH-AI.md#cached-read-scheduling-trial)

The M4 profile reaches the diner and prison scenes through native Metal under Rosetta 2. The diner cast and props have rendered in recorded replays. Facial detail, the phone, prison geometry, and frame pacing have varied across runs. The opening remains under verification. [Handoff and measurements](CONTINUE-WITH-AI.md) · [Screenshot index](docs/screenshots.md)

In captured frames with missing shoulders, the upper-back draw received 299 zeroed positions. An opt-in Metal encoder boundary after the skinning batch kept all 299 positions valid in both captured draws during a 190-second replay. The uniform also stayed visible up to the prison guard in a 208-second replay without GPU readbacks. The switch is off by default while frame pacing and more scenes are verified. [Prison garment captures](CONTINUE-WITH-AI.md#prison-hair-shoulders-and-late-interior)

The diner phone can bind a black texture. A separate failure leaves the live app populated and produces near-black emissive output before lighting. The readable close-up selected a high-gain entry of the same blue tint. That entry was absent from the full palette in the reduced-ray replay, which darkened the shot. The preferred `levels` screenshot uses the original ray settings. [Bright and dim palette measurements](CONTINUE-WITH-AI.md#bright-handset-palette-selection)

The diner ceiling fixture is visible in the native Metal captures, while illumination around it still varies. [Ceiling comparison](CONTINUE-WITH-AI.md#diner-ceiling-lighting-and-victory-xmem)

On `main`, six and eight DirectStorage workers reduced the worst measured stall around the prison cut, with walls and bunks appearing later in both trials. The ten-worker profile remains the control for the next streaming fix. [Storage comparison](CONTINUE-WITH-AI.md#storage-concurrency-on-main)

## Run the measured MIXVI profile

Follow the [MIXVI reproduction guide](docs/reproduce-mixvi.md) to build the native Metal bridge, set up your local title files and prepare the shader and pipeline caches. Use the private MIXVI checkout on `main`. Wine hosts the x86-64 game and runtime under Rosetta 2. The Series S profile renders at 1066×600 and presents at 1920×1080 with spatial MetalFX.

The guide includes the M4 opening test windows, the optional storage and memory settings, and the logs to check when results differ between machines.

## Upstream ViMac benchmarks (1 December 2026)

| | Before ViMac | Earlier ViMac (`m3-no-flat-flags`) | ViMac now (`vimac-res-fix`) |
|---|---|---|---|
| **18 GB M3 Pro** | Out of memory + kernel panic (`IOGPUGroupMemory` double remove) | Runs into the world, 0 GPU errors | Runs cleanly through intro, cell, hallway, and crowded dayroom (`gpu_errors=0`) |
| **Speed in gameplay** | — | 9–17 fps (dipped to ~1.4 fps on residency stalls) | **15–23 fps sustained** (`15.1–23.3` intro/office, `17.1–22.5` window & hallway, `16.7–19.7` crowded dayroom with 15+ NPCs) |
| **Residency commits** | Panic / monolithic set | 86–181 ms/frame | **0.0–0.2 ms/frame** (32 sharded `MTLResidencySet`s) |
| **Texture uploads & cull** | — | 40–160 ms upload / 121–145 ms reap | **1.2–4.6 ms upload / 1.1–1.8 ms reap** |
| **Zero-copy textures** | None | None | **15,750+ zero-copy 2D linear `MTLTexture`s** directly over wrapped unified memory |
| **GPU memory (`device_mib`)** | Past 13.6 GB working set | 10.5–12.6 GB peak | **~10.4–10.8 GB steady** (~2.3 GiB saved via lazy `XMemVirtualAlloc` wrapping) |
| **Faces, hair & models** | Hair crashed Metal compiler | Torso/limbs/skin regressions under pressure | **All solid & clean** (Lucia + 15+ NPC faces, skin, hair, torso, hands, and world textures) |

**What ViMac changes on top of the fork:**

| Area | Change |
|---|---|
| **Sharded residency sets** | 32 `MTLResidencySet` shards (pooled `MTLHeap`s on shard 0, active-bucket rotation across shards 1–31); `submit()` commits only newly added shards and removals flush periodically in `present()`, cutting residency commit stalls from ~180 ms to `0.0–0.2 ms/frame` |
| **Zero-copy 2D linear textures (ABI 22)** | Uncompressed 1-mip 2D linear textures bind directly over wrapped unified memory via `newTextureWithDescriptor:offset:bytesPerRow:` (`15,750+` textures with zero `copy_heap`, zero detiling, and zero staging/blit), safely evicted on wrap unmap |
| **Unified-memory pooling & lazy wrap** | 32 MiB pooled `MetalPhysicalHeap` sections in `buf_heaps`, lazy `XMemVirtualAlloc` wrapping (~2.3 GiB saved), 16 MiB `tex_heaps`, and 256 KiB cross-section span coalescing to keep wired memory comfortably under 18 GB |
| **Fast texture loading & batch cull** | Sparse 256-probe dirty sampling, active-mip-only write tracking, skipping uncommitted `!MEM_COMMIT` pages in `watch::take_split` with false-dirty backoff, and single-pass `forget_copies_batch()` / `strip_textures_batch()` + 4-way parallel descriptor stripe sync |
| **Metal encoding & GPU speedups** | Concurrent compute encoders (`VICTORY_METAL_SERIAL_COMPUTE=0` default), batched `K_SYNC_DEPTH` blit syncs, reused `MTLRenderPassDescriptor`, trimmed ambient SSAO taps (`12 -> 8`), and `QOS_CLASS_USER_INTERACTIVE` pinning on Metal `submit()` / `present()` |
| **Small-Mac (`< 32 GB`) defaults** | `play-main-mac.sh` uses `1280x720` title output, 600p internal rendering and 1080p MetalFX for native Metal; other backends retain `VICTORY_RENDER_SCALE=0.5`. Native Metal limits speculative full-resolution copies to `25%` of the `2304 MiB` texture-cache cap, while textures actually sampled by a draw can still use the full-resolution budget. |

**Run it on 18 GB (all small-Mac defaults are now built into `play-main-mac.sh`):**

```sh
VICTORY_GPU=metal \
tools/macos/play-main-mac.sh <the game's executable> --console series-s
```

Override any setting via environment variables (e.g. `VICTORY_RENDER_SCALE=0.6`, `VICTORY_METAL_TEXTURE_CACHE_MB=2560`, or `VICTORY_METAL_STATS=1`). Set the bridge variables as in [Try it](#try-it) below.

**Rollback points:** `m3-no-flat-flags` (`2c4e167`) preserves the earlier ViMac state, and `dbb7949` is the base commit directly before the `vimac-res-fix` optimizations.

## MIXVI development direction

Matched diner captures verified motion projection, history sampling and blend arithmetic beside Lucia's window. The sharpest tested edges followed geometry and material changes in the surrounding pixels. In the prison comparison, moving the live replay log to the internal SSD coincided with a drop in peak texture-cache cleanup from 464 to 105 ms. A 1.38-second frame gap and a washed-out transition remained. Both shoulders rendered in one replay and showed gaps in another. See the [diner measurements](CONTINUE-WITH-AI.md#window-shot-and-temporal-anti-aliasing), [prison timing](CONTINUE-WITH-AI.md#live-log-destination-and-the-prison-cut) and [screenshot index](docs/screenshots.md).

The follow-up trial skipped texture-cache scans below budget. The prison replay ran at a 3.46 FPS median with the trial and 5.15 with the control. The tested code is on a separate private branch. In the captured shoulder failure, all 299 pre-skin vertex positions for the upper-back piece were zero. The adjacent piece had valid positions and shared the same model transform. The compute pass that fills the missing positions is under investigation. [Trial results](CONTINUE-WITH-AI.md#trial-that-skips-texture-scans-below-budget) · [Shoulder investigation](CONTINUE-WITH-AI.md#prison-hair-shoulders-and-late-interior)

Before the ray-address fix, the cache-matched Rosetta 2 opening replay showed diner characters, the “Nine Months Ago” title and the sunlit prison prologue. Some diner shots still went nearly dark in that replay. The warmed replay logged 3,205 shader-cache hits, zero misses and one pipeline wait-budget warning. See the [replay measurements](CONTINUE-WITH-AI.md#verified-warm-opening-replay). A second bounded run captured Lucia’s face and patterned hoodie, with bright eye reflections still visible. It recorded a 9.27 FPS median from frame 1600 and zero GPU errors. The [shadow dispatch measurements](CONTINUE-WITH-AI.md#diner-checkerboard-shadow-dispatch) cover the same close-up.

The latest M4 prebuild completed all **27,146 queued Metal pipelines** out of 28,164 pack records. It now builds the one-eighth-resolution temporal directional-shadow shader. Its wave32 program contains a branch no lane can take. The recompiler skips the mask calculation on that edge. An exact match for a rasterizer state with 0.2 slope-scaled depth bias added one graphics pipeline. Another 1,018 records need pipeline descriptions or compatible shader stages. The previous diner replay showed dark faces and bands in direct light. See the [verification notes](CONTINUE-WITH-AI.md#directional-shadow-pipeline-recovery). Use the launcher's `--prebuild` option to warm the shader pack with the playback settings. The [prebuild and replay commands](CONTINUE-WITH-AI.md#prebuild-and-replay-with-the-same-shader-cache) include the tested Series S render profile.

The native Metal MIXVI profile (`VICTORY_MIXVI_PROFILE=1`) now waits for shader warming and pipeline preparation. Its macOS loading window shows shader cache hits, shader warmup, Metal library loading and pipeline progress. Later launches reuse matching caches. The launcher looks for `shaders.rpf` beside the executable. `VICTORY_PREWARM_PACK` selects another pack and `VICTORY_PREWARM=0` bypasses preparation. [Preparation and reuse](CONTINUE-WITH-AI.md#prewarm-and-loading-window)

Set `VICTORY_METAL_HUD=1` when launching the game to show Apple's FPS, frame timing, and memory display. The launcher hides MIXVI's own FPS overlay during that run. The shader prewarm step reuses its existing receipt when you toggle the HUD. [Apple Metal Performance HUD](https://developer.apple.com/videos/play/tech-talks/110339/)

Native Metal game launches open in macOS fullscreen by default so macOS can engage Game Mode. Fullscreen scales the picture proportionally and crops the edges as needed to fill the display. Set `VICTORY_GAME_MODE=0` for a windowed launch. The Metal HUD shows the current Game Mode status. [Apple Game Mode](https://support.apple.com/en-us/105118)

To customize the launcher icon, place an `.icns` file at `~/Library/Application Support/MIXVI/launcher.icns`. The launcher includes it whenever it rebuilds the local app bundle.

MIXVI development now uses this public ViMac Radicle project as its working base: [`rad:z2eMdsThVmw85DvnRgcYn5fjEAfhR`](https://radicle.network/nodes/iris.radicle.network/rad%3Az2eMdsThVmw85DvnRgcYn5fjEAfhR), branch `vimac-res-fix`. The local branch starts from Radicle commit `3d4e40c`; the prior private GitHub MIXVI repository is kept separately and is not this branch's history.

Current MIXVI work is focused on making the prologue render clearly and stream without severe hitches, with 15 FPS as the first sustained target. The preferred visual path is 1066×600 internal rendering with native Metal and MetalFX to 1080p; after the user judged the named depth-of-field bypass capture better, the native-Metal Mac launcher enables it by default (`VICTORY_DOF_SKIP=0` restores the title's DOF passes). The 600p bypass capture read 6.2 FPS / 162.1 ms / 12.7 GB RAM. A 720p run with DOF bypass off looked worse; a controlled 720p run with DOF bypass and alpha light 0.25 also had heavy glare, a green/black character head and a 4.9 FPS / 202.6 ms / 12.6 GB HUD sample. Keep 600p. A 600p lighting test with `VICTORY_ALPHA_LIGHT=0.25` showed more facial detail and briefly reached 16–17 FPS, but the scene remained soft and the higher rate was not sustained. A native post-MetalFX sharpening test at 0.25 also did not clearly improve the image. During that run, the HUD ranged from 6.4 to 10.0 FPS and 12.2–12.8 GB RAM; Metal allocation briefly reached 11,651 MiB against an 11,612 MiB budget, with only speculative texture copies refused. After stopping, about 8.1 GiB was free and swap use was 2.47 GiB. The user also reports early-scene stutters and temporary unrendered elements, including the main character's head appearing green or black before resolving; address this after the current clarity issue. No stable 15 FPS or fully rendered image has been verified. See [CONTINUE-WITH-AI.md](CONTINUE-WITH-AI.md) for per-run notes.

Strict SSD cache verification and the opt-in skin-bake source refresh both left intermittent facial corruption. Native readbacks show green or blue facial color before lighting while the hands, clothes and nearby geometry retain their textures. Other captures contain normal face color. Dark faces and noisy lighting also persist with the complete native ray builder enabled. Both the bake and copy-mip regression tests passed under Wine.

The deferred head and skin shaders use material indices to sample the texture heap directly. `VICTORY_METAL_CHARACTER_SOURCES=1` prepares those textures as required draw inputs. The first comparison resolved all 45 sampled bindings at full mip detail. In the prior capture, seven were missing and 14 had reduced detail. The opening character's facial color improved. The diner still had severe glare and dark areas.

The opt-in `VICTORY_METAL_FIGURE_TEXTURES=1` prepares an additional set of textures used by four verified clothing and fabric shaders. The first Rosetta 2 and native Metal replay resolved per-figure indices, then ran out of Metal memory before the comparison frame. Keep it off during gameplay. [BareMetalVI material fix](https://github.com/BareMetalVI/BareMetalVI/commit/4303010fa17dae0d9ec0710d0b1c21a206041eb1)

Later prologue captures showed incorrect character and environment materials before lighting. With the SSD texture cache bypassed, 19 of 24 compressed mips sampled by head shaders differed from their live console bytes. Seventeen had changed since their last recorded upload. The other two held nonzero GPU blocks despite an all-zero console mip and no GPU writes. A standalone BC1 fixture round-tripped through the same Metal upload byte for byte.

Opt-in texture refreshes before submission corrected Lucia's face and uniform in a cell capture. That frame matched all 26 sampled material mips to the title's texture data. The same run reached the occupied dayroom, where the uniforms and nearby walls were visible under uneven lighting. It reached frame 5554 with zero GPU errors, an 11.48 FPS scene median, and 11,383 MiB peak Metal device allocation.

The native Metal launcher orders completion writes and fence signals with `VICTORY_METAL_ORDER_COMPLETION=1`. Three bounded Rosetta 2 runs passed the recurring “Nine Months Ago” freeze, including the regular launcher with the title watchdog active. All three Metal queue tests passed under Wine. One later diagnostic run stalled before its diner capture, and subsequent runs passed the cut.

A separate freeze after the diner left the native submit worker asleep with work queued. The launcher enables `VICTORY_METAL_SUBMIT_RECHECK=1` so the worker can retry after 50 ms if a wake is missed. A 190-second scene test detected two timed rechecks with queued work, reached frame 3549 with zero GPU errors, and used scripted controls to move Lucia to the guard at the cell doorway. The guard's face remained unusually dark.

Paired Metal readbacks localized the diner flash to the title's color composite before MetalFX. The native Metal path now measures the exposure interval once per present. The first corrected-clock run avoided near-white frames in the sampled sequence, and subsequent runs reproduced the flash. The 5×1 luminance data feeding the composite comes from `LuminanceMinMaxDownsampleFinalCS`.

`VICTORY_METAL_HISTOGRAM_SYNC=1` orders the native exposure histogram passes. The synchronized run counted all 3,864 pixels in each of 14 sampled histograms. A follow-up with this change, character texture preparation, and the writable sun mask reached frame 2101 with zero GPU errors. Its 30 desktop samples did not show a nearly full-frame flash. Uneven facial lighting and glare remain visible.

The native sun-shadow pass writes to its BGR5A1 mask. GPU readbacks showed pixels changing immediately after each of three active cascade dispatches with both the packed mask and the optional RGBA8 backing. The runs sampled different frames, which limits the comparison to whether each backing receives writes. `VICTORY_METAL_WRITABLE_SUN_MASK=1` remains opt-in. The opening still showed dark faces and clipped highlights.

An opt-in Radicle fix, `VICTORY_METAL_KEEP_LINEAR_PARENTS=1`, keeps the shared buffers behind live zero-copy textures resident. With the material and histogram fixes enabled and the sun-mask change disabled, the test reached frame 2122 on schedule with zero reported GPU errors. The equivalent run without the residency fix stalled after the frame 1918 summary. Peak sampled Metal allocation was 11,703 MiB with residency enabled. The opening still showed flashes and uneven lighting, and this one comparison leaves the cause of the intermittent stall open.

With all 53 native ray-builder programs active, bright indoor flashes and uneven lighting were still visible. The prologue HDR capture shows the bright band in the scene buffer entering the title's color composite, before MetalFX. The exposure shader was already honoring the title camera's fixed exposure for those shots.

At the prison gate, a paired capture found four washed-out pixels with zero base color and depth before lighting. Sky and scattering filled those pixels later in the same frame. The opt-in `VICTORY_METAL_RECOVER_PAGE_MISSES=1` restores shared pages that the title had already made accessible to the GPU. A Wine/Metal test verified that a marked page was restored and a marked but unauthorized neighbor stayed unmapped. The title replay restored shared pages during play and showed the walls and ceiling from a different gate angle. The replay was slower, and the dayroom still had dark faces and clothing. The switch remains opt-in.

The read-only feedback experiment restored more geometry at the gate. One capture had valid depth across the frame, with Lucia’s face still missing. After prebuilding 27,132 native Metal pipeline states, a clean-checkout replay reached the gate at a 9.91 FPS scene median. Metal reported 12 out-of-memory command-buffer errors during the replay. The read-only feedback mode remains opt-in.

A narrower BVH-only recovery test reached the flashback aim prompt and responded to aiming. At the dayroom gate the sampled ray pass put all 39,358 counted rays into the default bin and the diffuse-light texture stayed zero. The replay recorded 7.97 FPS median across gameplay intervals, with an individual hallway submission gap of 1.25 seconds. The flashback reached 12.75 GiB of Metal allocation and reported 18 out-of-memory command-buffer errors. Leave BVH-only recovery off in the baseline.

`VICTORY_METAL_BVH_ROOT_VIEWS=1` fixes acceleration-structure descriptors that previously passed zero addresses to the near and far ray traversals. A focused Wine test passed, and live M4 captures matched both addresses to the title's descriptors. The sampled opening frame contained 175,403 nonzero diffuse-light pixels. The hallway sample had 14,756, with zero at the two sampled faces. All counted rays in both frames still used the default bin. The longer replay reached the flashback with zero Metal errors, but parts of the guard's uniform and the flashback room were missing. Its median was 3.67 FPS across 136 gameplay reports. Keep the descriptor fix opt-in while the builder output is checked.

A later replay left CPU-only commits lazy and reduced peak Metal allocation from 13,357 to 12,280 MiB. Metal still ran out of memory during the diner transition. The replay recovered, showed Lucia’s face in the cell and at the gate, and ended on its test timer. Gate captures confirmed the two foreground faces wrote color and depth. Sampled secondary head textures still differed from their backing data, and the guard stayed very dark in the final image.

The native Metal launcher now refreshes the primary and secondary head textures used by the standard and packed head shaders. In the later dayroom capture, all twenty sampled head mips matched their backing data and the run reported zero GPU errors. The guard still rendered too dark. The captured lighting draw read an all-zero indirect-light texture, which is being traced upstream.

A native-light replay continued through the gate into the prison office and the flashback with zero GPU errors and a 9.33 FPS scene median. The gate readback matched the screen-probe diffuse output to the texture used by tiled lighting at every pixel. Only 15,088 of 639,600 pixels contained diffuse light, and the sampled faces received zero.

A longer replay reached the first flashback interaction. Both Final Gather dispatches together covered every tile in the hallway, but their diffuse output was zero at the sampled frame. Metal reported 18 out-of-memory errors during the earlier diner transition. The prison office also showed visibly stepped shadows across Lucia’s face and clothing. A later run confirmed valid stencil and depth in the hallway while diffuse light stayed at zero. That run hit 21 Metal out-of-memory errors in the flashback, and some scene geometry disappeared. The subsequent run with merged texture upload reads reached the flashback with zero GPU errors and intact room geometry. It still showed strong overexposure and roughly 3 FPS near the aiming prompt.

A diner capture verified that three packed indirect-light inputs shared their GPU-written textures and contained lighting data. The same frame had a populated local-light tile list. This result applies to the sampled tiled lighting draw.

The native Metal launcher enables the measured clothing and body texture refreshes. In separate prologue captures, all 12 sampled clothing mips and all 26 sampled body material mips matched the title data.

In one diner capture, Lucia's head draw wrote matching color and depth changes at 64,950 pixels. Of those pixels, 58,597 received no more than 0.001 in any RGB channel from tiled lighting. Some sampled clothing draws wrote color, while others had no visible contribution in that frame. The capture directs further work toward the lighting inputs and the garment draws that made no contribution.

The replay with the restored prebuilt shader cache reached the prison dayroom with zero Metal errors and no cold shader translations. Across 65 gameplay intervals, the median was 7.34 FPS and the best interval was 16.09 FPS. The longest submission gap was 1.48 seconds and peak Metal allocation was 11,729 MiB. The dayroom still had very dark foreground characters and visible shadow artifacts.

`VICTORY_METAL_NAME_BVH_ROOT_PAGES=1` reads the screen-probe tree header and maps its recorded extent through the existing unified-memory page table. With `VICTORY_METAL_BVH_ROOT_VIEWS=1`, the diner replay recovered a previously empty BVH root. Both foreground faces were easier to see, and 430,685 pixels contained resolved diffuse lighting in the captured shot. The replay recorded 8.08 FPS median, peak Metal allocation of 11,534 MiB, and zero Metal errors. The switch remains opt-in while it is tested farther into the prologue.

The next capture covered the tree used by the indoor traversal branch as well. At diner frame 1947, 14,427 of 82,512 rays went to bins outside the fallback, and diffuse lighting contained data at 600,562 of 639,600 pixels. Both faces, hair, and clothing were visible. The replay reached the hallway without Metal errors. Lucia's uniform still had a visible cutout at the shoulder, and the game reported 6.67 FPS median during gameplay with substantial stutter.

With complete buffer ranges enabled, the guard's shirt was visible from behind at the hallway entrance. Lucia's shoulder still had missing pieces in the cell and dayroom. The 513-second replay reported zero Metal errors and a 3.18 FPS gameplay median. Complete range mapping remains opt-in while its frame-time cost and coverage are checked.

With `VICTORY_CROSS_PAGE_READS=1`, Lucia's shoulder rendered intact in a nearby cell-mirror view. The replay reached the dayroom with zero Metal errors and a 5.83 FPS gameplay median. Some foreground characters still had missing geometry, and dayroom lighting and stutter remain open. The cross-page shader variant remains opt-in.

A later cell capture found that the uniform draw's vertex positions fit on a mapped Metal page, while its texture coordinates and vertex colors occupied a skipped page. The replay reached the dayroom at a 6.50 FPS gameplay median, with peak Metal allocation of 11,816 MiB and zero GPU errors. With `VICTORY_METAL_PACKED_CLOTHING_UV_PAGES=1`, the same 151,600-byte garment layout had its attribute page mapped. Both shoulders were visible at the new cell angle, with dark patches still present. The second replay stayed in the cell and recorded 2.97 FPS median with zero GPU errors. The switch remains opt-in pending a matched-route comparison.

A switch-off repeat reproduced the missing uniform page. Two other four-group packed garment draws had all sampled attributes mapped, and some dayroom NPCs still showed missing clothing and legs. This repeat recorded 6.43 FPS median and zero GPU errors.

With `VICTORY_METAL_PACKED_CLOTHING_UV_PAGES=request`, the fixed-camera test mapped the missing page before the selected draw. The before-and-after images looked similar at that angle. The 520-second replay reported 4.54 FPS median and zero GPU errors. The remaining clothing gaps, lighting artifacts and stutter are still open.

The right-shoulder opening stayed visible in the exact Metal composite with back-face culling disabled for the active garment material. The replay reached the dayroom at a 6.41 FPS gameplay median with zero GPU errors. The sampled draw still lacked the packed UV and color page.

A second requested-page replay caught visible shoulder damage while page 1 was restored. The draw-specific readbacks in that frame had zero mesh groups, so the next test targets the affected index view. The earlier affected index payload contained 2,308 triangles with valid vertex indices. The second replay recorded 4.98 FPS median and zero GPU errors.

The targeted replay sampled an active uniform draw. The GPU selected 15 of the 19 declared mesh groups, with valid indices for all 1,911 triangles in the selected groups. All 1,644 captured positions were finite. The shoulder gaps remained visible. The replay recorded 4.37 FPS median and zero GPU errors.

Drawing all 19 declared groups in a requested Metal frame left the shoulder gap visible. The original dispatch in that shot selected 16 groups. The replay recorded 4.86 FPS median and zero GPU errors. The next comparison traces the position data the mesh shader reads from its pre-skin buffer.

The pre-skin capture established a reference pose without a visible shoulder opening. The shader's selected buffer contained 1,644 finite positions, with zero sentinel records. This reference replay reported zero GPU errors. The same data is being compared with a pose that shows the opening.

The hallway sample also contained 1,644 finite pre-skin positions. For edges shared with the cell reference, the 99th-percentile change in length was 7.5%. The hallway camera moved behind the guard before capture, and the visible shoulder opening still needs its own matched capture.

The earlier frame with a visible shoulder opening had the same opening in native depth before the garment color pass. A replay with two requested captures also found finite pre-skin positions for the same garment in both the cell and dayroom. That replay recorded 5.16 FPS median and zero GPU errors. The next test compares the depth-only and color draws against their shared pre-skin data.

The first depth trace found a 48-byte index view with a different pre-skin record from the affected uniform. That replay recorded 4.95 FPS median and zero GPU errors. The follow-up includes additional depth-only mesh shaders and direct mesh dispatches.

The broader trace identified the affected uniform's depth draw. Depth and color used the same index view and the same pre-skin record, with 14 groups in each dispatch. Their group lists began at different offsets. The next capture compares the IDs in those lists.

The follow-up matched both group lists to the same uniform in two frames. One frame selected the same 14 groups in each pass. In the close-up, the color draw selected two sleeve groups that the depth draw omitted. The depth-only comparison tests whether drawing those groups in the depth pass restores the missing coverage.

The depth-only probe drew all 19 groups in one cell frame and one hallway frame. The original group lists already matched in both poses. Bands of light across Lucia's sleeve and arm remained in the captured cell frame. The follow-up records the model and projection matrices and compares projected triangles with the native depth surface.

The next replay captured two visibly torn uniforms. The yard draw used the same 13 groups for depth and color. In the cell, the depth list contained IDs beyond the mesh's 19 declared groups, while the matching color list stayed in range. The lighting bands also appeared before MetalFX, even where the measured depth and material bytes changed smoothly.

At the gate, a paired comparison drew all 19 groups in both passes. The forced frame had 214 more garment color pixels, with a small change at the sleeve edge and deep shadows still visible. The compute culling trace confirmed both variants bind the same group-list and indirect-argument buffers the draws read. The bad sampled list still needs to be reconciled with the actual depth surface.

In a subsequent torn frame the depth draw read IDs 39–53 from a mesh with valid IDs 0–18. The compute pass that uses previous-frame data left those entries unchanged. The color draw read a valid list from the same buffer at a different offset. A targeted comparison now captures the culling records at their actual offsets and tests the complete mesh on the second requested frame.

The packed shadow-denoiser test compiled the selected shader with whole-wave memory ordering. In the captured cell frame it left the 6384×75 shadow atlas unchanged. Several props and a poster also changed from black to textured while the camera stayed in place. The launcher keeps its existing shader settings.

The checkerboard shadow generator writes four-row brightness bands into the detail atlas before lighting. `VICTORY_METAL_SHADOW_LOCKSTEP=1` tests keeping the shader's 32 lanes together for cross-lane reads. After prebuilding, both bounded Rosetta 2 and 600p-to-1080p MetalFX replays reached the cell with zero GPU errors. The experimental replay had a 10.43 FPS scene median and the baseline had 10.16 FPS. Shadow defects remained, and the different camera angles prevent a direct visual comparison. The launcher leaves the experiment off by default. See the [test handoff](CONTINUE-WITH-AI.md#packed-shadow-detail-atlas).

The late cell replays captured two complete shadow readbacks per setting from the same window area. The baseline recorded 386 and 403 half-tile brightness jumps, and the experimental shader recorded 383 and 390. Small camera differences remained, and this comparison leaves the visual effect unresolved. Both timed runs recorded zero Metal errors.

An adjacent-frame diagnostic now switches only the checkerboard generator on the second requested frame. The turned cell view still showed the same bands around the back wall and cabinet. Decoding the low and high nibbles separately gave 1,094 and 1,104 half-tile jumps in the baseline and 1,132 and 1,153 with the experimental shader. The experiment remains off by default.

The generator's input readbacks found a visible four-row lighting step where both depth inputs varied by less than 0.1%. The sharp change first appeared in the generated shadow mask and survived to tiled lighting. See the [test handoff](CONTINUE-WITH-AI.md#packed-shadow-detail-atlas) for the sampled pixels and the native Metal replay settings.

The four-row steps appear in the directly sampled shadow values as well as the reconstructed pixels. A synthetic test on the same 4×8 Metal threadgroup shape verified the lane exchanges under both tested translations. The three lights mapped to the captured bands had native Depth16Unorm array views with populated slices. A Rosetta 2 fixture also verified layer selection and comparison direction through Apple's Metal shader converter.

A test bridge batched single-record indirect commands. Its output matched the existing clamp on three Rosetta hardware checks. In two 110-second gameplay samples the median present gap at the 95th percentile fell from 555 to 397 ms, with higher peak Metal allocation. The scene timings differed, and the same diner dialogue showed stronger facial corruption on the test bridge. This change stayed out of the game build.

The prologue also generated compressed textures whose cached copies lacked their highest-resolution mip levels. With `VICTORY_METAL_SCALED_MIP_COPIES=1` and `VICTORY_METAL_FULL_BAKE_COPIES=1`, a reduced 1024×1024 BC3 destination was rebuilt before the first write. The Metal stream then submitted all 11 levels, and the bounded run reported zero GPU errors. Both switches remain opt-in while the effect on the rendered scene is checked.

`VICTORY_METAL_ALPHA_SOURCES=1` prepares the direct texture reads used by the sampled glass transmission and prepass shaders. All 32 declared textures in the comparison were present at full detail, versus two missing and 12 reduced in the baseline. The test reached frame 2032 and stopped on schedule. Strong glare and intermittent dark areas remain visible.

The native launcher defaults character and glass texture preparation and histogram synchronization on. The individual `VICTORY_METAL_CHARACTER_SOURCES`, `VICTORY_METAL_ALPHA_SOURCES`, and `VICTORY_METAL_HISTOGRAM_SYNC` overrides remain available for comparisons.

A 144-second prologue capture continued from the opening through the diner and into the prison cell. The cell capture shows textured hair, the orange uniform, wired glass, and the surrounding room. The run reached frame 2909 with zero reported GPU errors. Metal frame summaries during the scene ranged from 4.93 to 16.11 FPS, with an 8.79 FPS median and a peak device allocation of 11,797 MiB. This run observed the cell from the initial camera position.

A 285.5-second replay showed the dark startup prompt, opening artwork, diner, and playable prison cell in the game window. It reached frame 3919 at 600p internal and 1080p MetalFX under Rosetta 2, with zero logged Metal errors. The cell still showed lighting bands. The [black-screen handoff](CONTINUE-WITH-AI.md#3-dec-black-screen-check) records the presentation diagnostics.

A bounded opening replay traced an 815 ms prison-cut gap to a 793 ms interval between title present requests. With full-mip texture upgrades batched, none of the measured upgrade passes took 25 ms or more. The trial also showed a late prison wall and worse prison frame pacing. The batch stays on a private trial branch. [Replay measurements and handoff](CONTINUE-WITH-AI.md#full-mip-texture-upgrade-cost)

A 151-second Rosetta 2 test read one archive from the internal SSD. At the prologue title the wall and bunk were visible, and the sampled interior reported ready 19 seconds earlier than in the USB control. The SSD trial's median prison frame rate was 5.59 FPS versus 8.62 FPS in the control, so the storage trial stays out of the regular launcher. [Storage comparison and handoff](CONTINUE-WITH-AI.md#cpu-and-archive-reads-at-the-prison-cut)

A further test combined that SSD copy with a 1.94 GB cache of observed archive ranges. The diner phone and printed tabletop were both visible, and the prison wall and bunk were visible at the prologue title. The prison replay still had a 1.41-second present gap and a 5.27 FPS median. The archive cache is opt-in. [Archive cache measurements and setup](CONTINUE-WITH-AI.md#ssd-cache-for-observed-archive-reads)

The SSD range cache now accepts several archives at once. In one matched replay pair, it cut reads taking at least 100 ms from 504 to 200 around the prison cut. The longest frame gap still exceeded one second. A diner tabletop shot looked washed out in the collection replay. A follow-up found print in both sampled base-color frames. The cache remains opt-in. [Multi-archive replay and setup](CONTINUE-WITH-AI.md#ssd-ranges-from-multiple-archives)

Consecutive native diner readbacks show that a printed tabletop can wash out at tiled lighting. Across one adjacent-frame jump, 529 pixels with similar base color and depth lost more than tenfold luminance. An archived bright and dark comparison still differed on pixels with the same sunlight mask, so the lighting inputs remain under investigation. [Frame-matched tabletop captures](CONTINUE-WITH-AI.md#frame-matched-tabletop-lighting)

A later replay caught two indirect-light inputs dropping near zero and returning on the next frame. Across the initial drop, the tabletop's final RGB multiplier, sunlight mask and local-light membership stayed the same. [Lighting-input measurements](CONTINUE-WITH-AI.md#lighting-scale-and-local-light-inputs)

A follow-up matched 331 frames from the native compute passes to tiled lighting. On two adjacent-frame drops, diffuse light was already near zero in the Final Gather output. The temporal resolve passed that loss through to tiled lighting. The diagnostic is opt-in and the cause of the Final Gather drop remains open. [Producer and consumer captures](CONTINUE-WITH-AI.md#indirect-light-producer-and-consumer-captures)

Two more replays verified that the Gather dispatches covered the scene. A depth capture showed 956 previously lit pixels go to zero during one Gather dispatch while their input depth stayed positive. The shader has a later per-tile rejection branch that can also clear diffuse light. [Tile coverage and depth captures](CONTINUE-WITH-AI.md#final-gather-tile-coverage)

The follow-up found that the per-tile rejection branch was disabled throughout the measured diner dropouts. It matched two other inputs to the screen-space bent-cone and material-mask passes. Both textures still held data when Final Gather lost the lighting. [Rejection mask and lighting inputs](CONTINUE-WITH-AI.md#final-gather-rejection-mask-and-lighting-inputs)

The live store trace reproduced the drop inside Final Gather's normal lighting calculation. All 4,185 measured positive-depth drops to zero matched values written by that calculation. Both output bindings pointed to the same Metal texture. [Shader store trace and verification](CONTINUE-WITH-AI.md#final-gather-shader-store-trace)

The next replay followed the values before packing. All 5,534 traced drops started with zero or extremely low accumulated light. The measured material weighting and view scaling matched their inputs. [Lighting accumulation measurements](CONTINUE-WITH-AI.md#final-gather-lighting-accumulation)

An independent CPU calculation matched all 46,000 sampled single-probe projections on Metal. Frame-paired samples show that changes in the selected lighting coefficients and the projection basis can each turn previously positive light into zero after clamping. [Probe selection and projection measurements](CONTINUE-WITH-AI.md#final-gather-probe-selection-and-projection)

The traced diner probe comparisons followed their measured inputs. The raw candidate records changed between frames in both lit and dark samples. Metal binding logs connected the candidate buffer to the probe and ray activation passes, and the coefficient buffer to the radiance prefilter. [Candidate buffer measurements](CONTINUE-WITH-AI.md#final-gather-candidate-buffer-turnover)

The activation and prefilter buffers reached their next passes byte for byte in the captured diner frames. In the spread atlas capture, 164 of 418 sampled drops selected an empty tile already present at the output of radiance injection. Other drops still used populated tiles. The prefilter lockstep trial reproduced the dark faces and was removed. [Radiance input measurements](CONTINUE-WITH-AI.md#final-gather-radiance-inputs)

The injection trace matched 77,062 sampled stores to the atlas across two replays. In the repeat, all 13 sampled drops that used an empty injection tile also had zero RGB across that probe's 128 ray inputs. [Injection and ray input measurements](CONTINUE-WITH-AI.md#radiance-injection-ray-inputs)

The next diner replays verified the fallback-ray mapping and dispatch sizes. In the repeat, the ray-miss output reached injection byte for byte. Of 28 sampled lighting drops that used an empty injection tile, 26 still had some color in the probe's ray buffer. The traced injection texel read zero from the rays it selected. [Ray binning and resolve measurements](CONTINUE-WITH-AI.md#ray-binning-and-resolve-dispatches)

The whole-tile trace matched 310,016 atlas texels to a CPU calculation using the active rays. In the same replay, every active ray had zero color in the seven empty probe tiles selected by the measured lighting drops. Four of those probes lost their remaining active color during ray-miss resolve. [Whole-tile ray and lighting measurements](CONTINUE-WITH-AI.md#radiance-injection-across-the-tile)

The ray-miss trace followed 156 sampled lighting drops through ten empty probes. All 382 traced fallback rays for those probes had zero weight in both color lookups before final scaling. [Ray-miss probe sampling measurements](CONTINUE-WITH-AI.md#ray-miss-color-and-probe-sampling)

The sample trace found that 15 of 24 detailed taps feeding selected empty probes had positive weight until the ID check. They sampled the grid's ID 0 while the lookup required ID 171. The screen IDs and material lookups matched the captured native resources. [Probe grid and object ID measurements](CONTINUE-WITH-AI.md#ray-miss-sample-identity-and-probe-grid)

The allocation trace matched all 5,210 requests to their grid writes. The updater retained IDs from populated input cells and assigned ID 0 to all 200 empty input cells. [Probe allocation and retained IDs](CONTINUE-WITH-AI.md#probe-allocation-requests-and-retained-ids)

The geometry trace matched all 446 live grid writes. Only 16 of the 172 sampled probes with valid IDs reached the shader's 128-hit cutoff. The lighting issue remains visible, and the material resolve passes that supply the counts are the next point to check. [Probe geometry ID measurements](CONTINUE-WITH-AI.md#probe-geometry-id-selection)

Three sampled material resolvers counted every eligible ray. Of 15,235 lanes in the relevant modes, 11,503 reached the validity check with ID zero. Metal's count and packed-ID buffers matched the traced atomics. [Material ray accounting](CONTINUE-WITH-AI.md#probe-material-ray-accounting)

The standard resolver's zero IDs came from populated source records. All 28 paired CPU and Metal material-table captures matched byte for byte. The sampled triangle indices were present, and the lighting defect remains visible. [Material ID source records](CONTINUE-WITH-AI.md#material-id-source-records)

Matching the screen and material traces in the same frame found two lighting cells whose geometry had the required ID. Their 11 and 26 counted hits fell below the 128-hit cutoff, leaving the cells at ID zero and dropping their light contribution. [Same-frame lighting measurements](CONTINUE-WITH-AI.md#screen-and-material-ids-in-the-same-lighting-frame)

Native Metal captures show that the white diner tabletop has already lost its print in the base-color input to lighting. In a matched close-up, an optional draw-time retry left zero of 210 sampled decal bindings missing, compared with 17 of 200 in the control. The placemats were visible in both runs. The white-tabletop fix remains unverified and the retry stays opt-in. [Tabletop capture and material bindings](CONTINUE-WITH-AI.md#diner-tabletop-material)

A follow-up replay traced several prison lighting bands to the checkerboard shader's screen-space visibility pass. The optional `VICTORY_METAL_SCREEN_SHADOW_LINEAR=1` trial produced fewer sharp steps in the sampled prison view. The captures used different camera angles and bands remained in the diner. Both runs reached the prison at 600p with 1080p MetalFX under Rosetta 2 and reported zero GPU errors.

A same-shot test in the diner kept the shadow filter experimental. The bright four-row stripes on the foreground hat and shoulders appeared in the tiled lighting output with a continuous character silhouette in depth and base color. Both the point and linear frames showed the stripes before MetalFX. At one striped hat pixel column, the three measured local lights all had full shadow visibility across the repeating bands. The prison result does not establish a diner fix.

Direct Metal readbacks show that the PPPC checkerboard cascade can introduce four-row steps in the diner sunlight mask. In a 96-tile capture, every changed texel landed inside the dispatch's tile list. Most of the new internal four-row mask edges crossed nearly continuous receiver depth and equal filtered shadow values. A diner capture also showed a character whose face was already featureless in the base-color pass. [Sunlight and material tests](CONTINUE-WITH-AI.md#diner-sunlight-and-material-inputs)

In two diner frames, the halves of 451 of 452 console waves disagreed on the shadow shader's depth range. Every captured binary mask store matched the resulting pixel, including the four-row steps that persisted into lighting. The trace is opt-in. [Live shadow shader trace](CONTINUE-WITH-AI.md#live-pppc-resampling-trace)

With `VICTORY_METAL_PPPC_WAVE64=1`, all 752 sampled waves agreed on the full depth range in two live diner frames. Four-row mask steps still reached tiled lighting, and the diner median was 7.97 FPS in this bounded run. The correction is opt-in while the visual defect is investigated. [Whole-wave replay measurements](CONTINUE-WITH-AI.md#pppc-whole-wave-depth-exchange)

An opt-in Radicle shader change (`VICTORY_METAL_PPPC_SCALAR_ORIGINS=1`) produced clearer lighting on Lucia's face and hoodie in the diner. The entrance glare and uneven prison loading remain open. The trial rebuilds up to four shader variants and the standard profile leaves it off. [Radicle replay](CONTINUE-WITH-AI.md#radicle-sun-shadow-replay) · [Screenshots](docs/screenshots.md)

The diner tests matched the shader's material reads to the source stencil plane. Every sampled class-seven dark edge had zero receiver depth on its dark side. On covered geometry, 74 sampled equal-stencil, similar-depth pairs crossed the receiver-facing threshold at their actual checkerboard sample positions. The wider lighting defect remains open. [Stencil and mask measurements](CONTINUE-WITH-AI.md#pppc-binary-mask-inputs)

The following two-frame replay matched all 29,976 receiver-facing calculations to the captured normals and sun constants. All recorded mask stores used the expected checkerboard coordinates. [Receiver-facing measurements](CONTINUE-WITH-AI.md#pppc-receiver-facing-reference)

Two bounded diner replays tested reducing compute barriers at Metal encoder boundaries. Each run still recorded 67 gaps of at least 155 ms, and the longest gap with the trial enabled was 802 ms. The trial was removed from the bridge. [Frame-pacing comparison](CONTINUE-WITH-AI.md#compute-barrier-trial)

In two adjacent diner frames the tiled lighting shader used the correct 1066×600 coordinates for its sunlight mask. The mask stayed identical across both frames. Only 5 of 36 sharp lighting steps on four-row boundaries coincided with a change in the packed mask at that pixel. The mask alone does not explain the sampled lighting defects. A later shot captured both diner characters and the user reported that most of the scene loaded quickly. In this shot, the sunlight mask changed at 122 of 125 sharp four-row lighting steps while the surface normals stayed nearly continuous at most steps. The defect varies with the shot. See the [diner capture notes](CONTINUE-WITH-AI.md#diner-lighting-surfaces-and-loading).

In one diner replay with 16 storage workers, both faces were visible during the title card and fewer reads waited in the queue. Across the sampled scene interval, median FPS fell from 11.7 to 6.8 and peak Metal allocation increased by 839 MiB. The default worker count stays in place while the character-loading issue remains open.

The 600p source image is below the launcher's 1280×720 Series S title output; MetalFX then scales that output to 1920×1080. That is a lower internal render size than 720p, and the current scene also has missing or incorrect visuals and skipped ray passes. Rockstar's public documentation does not state GTA VI's Series S internal render resolution, so this does not establish a pixel-for-pixel comparison with the console.

An earlier memory sample reported 12.6 GB in the game HUD and 11,147 MiB (about 10.9 GiB) in Metal's device allocation counter. The `staging_heap` field measures the shared Metal buffer heaps backing XMem physical sections. They used 4,761 MiB of 4,864 MiB allocated. The same sample reported 1,507 MiB of copied textures, 1,259 MiB of render targets, and 2,510 MiB of standalone buffers. These allocator counters overlap. `VICTORY_GPU=metal` uses unified memory and presents through Metal directly. Wine and Rosetta run the Windows executable and its console API calls.

The native Metal launcher enables a spatial MetalFX pass from 1066×600 internal → 1280×720 title output → 1920×1080 drawable. Override it with `VICTORY_METALFX` and `VICTORY_METALFX_OUTPUT`. Native Metal logs `unified=true`; title buffers and textures are Metal-visible in Apple Silicon unified memory. The 8 GiB detiled-texture cache lives under `~/Library/Caches/MIXVI/Radicle/texcache-v1` on the internal SSD and is file-backed/reclaimable under memory pressure. It reduces repeated CPU detiling but cannot remove textures actively needed by the GPU from unified memory. On small Macs, speculative full-resolution texture copies use 25% of the texture-cache cap by default; copies sampled by a draw are still eligible for full resolution. Override with `VICTORY_METAL_TEXTURE_FULL_PCT`.

`victory translate --cache --pipelines` supports native Metal when `VICTORY_GPU=metal` is set. It resolves shader-pack pipelines through the game's Metal bridge and writes `MTLBinaryArchive` shards to the external cache. Title textures and buffers still use unified memory. With `VICTORY_METAL_WAVE32_MASK_JOINS=1`, the M4 prebuild resolved 27,146 native Metal states out of 28,164 pack records in 66.0 seconds after the shader scan. The other 1,018 records lacked usable metadata or compatible stages. `VICTORY_METAL_PREBUILD_WORKERS` sets worker count.

The 32-lane wave64 shader scan found that `VICTORY_HALVES_LDS_ORDER=1` can emit all but 14 compute programs in the shader pack; 13 remaining failures are ray-tracing shadow lane-mask joins and one is a water simulation descriptor read. The native Metal archive was rebuilt with that pass, but its 600p in-game check regressed to a blurred first scene at 1.5 FPS / 680 ms and 12.5 GB HUD RAM. The launcher therefore leaves it off until its performance cost is understood. The run log and screenshot are outside Git at `/tmp/mixvi-lds-order-600p-scene.log` and `/tmp/mixvi-lds-order-600p-scene-2.png`. The native Metal FPS HUD is explicitly enabled by the launcher; per-five-second native GPU/frame telemetry is retained in run logs.

The original MIXVI source plan named [VIctory macOS Halfwave 50](https://github.com/julianships/VIctory-macOS-halfwave50) as its main source, with [3r1 Native Metal](https://github.com/fabriziodee/3r1-Native-Metal) and [GTA6 Native macOS Metal Rust](https://github.com/Deya012/gta6-native-macos-metal-rust) as code and optimization references. This ViMac checkout has its own fork lineage, documented below. Any code carried over from those three references must be reviewed for compatibility, license, and attribution before it is described as incorporated.

### Next up (roadmap for future sessions)

- **Push toward stable 30 fps on 18 GB:**
  - Validate and enable the bit-exact Mac shader lowering switches (`VICTORY_FAST_MATH=1`, `VICTORY_FAST_FLUSH=1`, `VICTORY_HALVES_FAST_FIRST=1`) to bring `gpu_ms` from `35–44 ms` down toward `< 33 ms`.
  - Trim remaining CPU `encode_ms` (`21–33 ms`) and `sync_ms` (`10–17 ms`) overhead so heavy camera angles (e.g. crowded rooms / `sdepth=78`) never dip below 20–30 fps.
- **Eliminate remaining texture flashing / pop-in:**
  - Investigate occasional brief texture flashing during mip upgrades or cache transitions, and reduce the last ~30 startup/transition `textures_refused` hits to zero.
- **Memory headroom & sharper visuals:**
  - Reduce remaining host/wired RAM pressure during heavy scene transitions so macOS stays out of swap compression on 18 GB machines with background apps open.
  - Explore raising `VICTORY_RENDER_SCALE` above `0.5` and keeping higher mips once GPU and memory headroom are freed up.

---

## The fork ViMac builds on

> **Fork notice:** This is a fork of [halfwave50/VIctory-macOS-halfwave50](https://github.com/halfwave50/VIctory-macOS-halfwave50) (branched from `main-mac` at [`a8aecd4`](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/a8aecd4bb7f100673fbe0c8d2194a72412e9d812)). Upstream `main-mac` is preserved in this repository for clean diffs ([compare `main-mac...main`](https://github.com/0xjohnnydev/VIctory-macOS-halfwave50/compare/main-mac...main)).

<img width="1600" alt="GTA VI on an M4 Pro: player control in the prison cell at sunset, VIctory's fps line in the window title" src="https://github.com/user-attachments/assets/3ef3c9ee-b506-40e6-a2e9-7ec69acc906a" />

This fork adds an opt-in **native Metal GPU backend (`VICTORY_GPU=metal`)** on top of **Halfwave**, bypassing D3D12/D3DMetal via a Wine unix-call Metal bridge ([tools/macos/metal-bridge.sh](tools/macos/metal-bridge.sh)), zero-copy `MTLResidencySet` / `mach_vm_remap` physical memory wrapping, serialized RTS0 root signatures converted through Apple's `libmetalirconverter`, wave64 lockstep lowering, row-band detiling, linked shader disk caching, and load-time `CLZERO` / SSE4a `insertq` translation. Upstream's D3D12/D3DMetal path stays intact when `VICTORY_GPU=metal` is not set.

**Source code only, nothing from the game.** You need your own copy of the game.

## Status (30 November 2026)

**What this fork adds (with `VICTORY_GPU=metal`):**
- Direct Metal command encoding, descriptor heap mirroring, two-level GPU page table, depth/stencil compute-writable twins, indirect draw/dispatch clamping, and `CAMetalLayer` presentation with an optional live FPS HUD overlay (`VICTORY_METAL_FPS_OVERLAY=0` to disable).
- Zero-copy XMem physical-section heaps backed by shared `MTLBuffer`s (`mach_vm_remap` / direct `SYS_mmap` detach with no per-page wineserver view churn) and GPU-synchronized deferred unmapping.
- Load-time translation of `CLZERO` clear loops (`VICTORY_NATIVE_CLEAR_LOOPS=1`) and SSE4a `insertq` (`VICTORY_NATIVE_SSE4A=1`) to native instructions instead of exception traps.
- Linked mesh+pixel shader disk caching, row-band parallel texture detiling, blit-based depth-twin sync, layered render targets/clears, `ClearUnorderedAccessView*`, GPU indirect `RECTANGLE_LIST` expansion, `VICTORY_EXPOSURE_REALTIME`, `VICTORY_ALPHA_LIGHT`, and `VICTORY_TEXTURE_BACK` readbacks (`gpu_errors=0`).
- **26–30 fps** across opening cutscenes and Mission 1 gameplay (`33.3–37.4 ms/frame`, `25–37 ms GPU`, `1.1–2.9 ms upload`, `~1%` wineserver CPU with `WINEMSYNC=1`, `gpu_errors=0`) on a MacBook Pro M5 Pro (64 GB), Series S profile at 1280×720.

**Inherited from upstream Halfwave:**
- The game loads the world and gives player control. Saved games load, free roam included.
- Sunlight and shadows are right, rooms have fill light, and characters and clothes draw.
- Screen reflections reach the picture: water reflects the sky, and the steel objects in the prison cell get light. The far reflection pass runs again, without the blocks it used to draw on water.
- The water simulation runs, so the boat's wake and spray show.
- Cutscenes are sharp up to the black bars; the blurred band along the bars is fixed.
- Night scenes have their coloured light (magenta, teal) and deep shadows again.
- The sunlit interview room at the start of the boat mission has deep shadows again, with the game's fog and light shafts kept.
- Controllers reach the game: Wine is built with SDL2. A contributor reports a wireless Xbox controller working; a DualShock 4 works here after one registry step (see [docs/macos.md](docs/macos.md#controls)), and a tester reports a DualSense working with the same step.

**Speed:**

| Place | Native Metal (`VICTORY_GPU=metal`, M5 Pro 64 GB, Series S 1280×720) | Upstream D3DMetal (M4 Pro 48 GB, Series X) | Upstream D3DMetal (M4 Pro 48 GB, Series S 1280×720) |
|---|---|---|---|
| Boot / menus & loading | 29–30 fps (`33.3–34.7 ms`, `1.5–4.5 ms GPU`) | — | — |
| Opening prison cutscene (Lucia) | **29.8–30.0 fps** (`33.3–33.6 ms`, `25.4–28.2 ms GPU`, `gpu_errors=0`) | — | — |
| Boat mission opening (cutscene) | **26–29 fps** (`34.7–38.9 ms`, `31–38 ms GPU`, `gpu_errors=0`) | 4.4–5.1 fps (4.9 fps at 1080p) | 7.5 fps (one run) |
| Driving the boat (play, warm cache) | **29.8–30.0 fps** (`33.3–33.6 ms`, `32.3–33.4 ms GPU`, `gpu_errors=0`) | 2.0 fps (1080p, median of 9-min run) | — |
| Prison checkpoint | not yet measured on `VICTORY_GPU=metal` | 2.8–3.4 fps (3.9 fps at 1080p) | 3.7–4.3 fps |

On `VICTORY_GPU=metal` with `WINEMSYNC=1` and direct-mapped `MetalPhysicalHeap` reservations, world entry and cutscene transitions stay smooth (~22–30 fps with warm caches and `~1%` wineserver CPU). On a first cold launch, shaders and Metal binary archives compile and cache on disk under `VICTORY_CACHE_DIR`.

Upstream D3DMetal notes (M4 Pro 48 GB, `main-mac`): prison numbers are for the still view once the camera has settled (2.3–2.8 fps in the first minute); on the newest launcher settings (since 29 November), the prison runs at 3.2–3.3 fps and the boat opening at 5.1 fps. Driving runs around 2 fps on D3DMetal because macOS/D3DMetal submissions spend most of the frame waiting between submissions.

**Not yet:**
- Broad native-Metal coverage and Series X speed. `VICTORY_GPU=metal` reaches ~25–27+ fps steady-state on Series S at 1280×720 (M5 Pro 64 GB), but higher-resolution Series X profiles (1440p→4K), long open-world driving runs, and lower-memory Macs still need benchmarking; upstream's default D3DMetal path remains ~2–5 fps.
- Some runs fall into a slow state partway through: about a third of the runs at the prison and at the boat (25 of 84 on 28 November; about 2.2 fps in the prison's first minute). Each GPU submission then waits 3 to 4 times longer inside macOS's GPU submit call while the GPU itself is mostly idle. Slow runs show one sign: macOS takes several gigabytes of the game's GPU memory out of wired memory (3 to 13 GB, against under 1 GB in most fast runs). Kernel call stacks of a slow run show the GPU driver, inside the submit call, first freeing wired memory and then wiring what the submission needs; a fast run almost never does either. The driver's code shows when: if the memory a submission still needs wired is more than the room left under macOS's system-wide wiring limit, the driver first evicts other GPU memory, and in slow runs it runs out of memory it may evict (its kernel log says "FAILED To Free" 52 to 140 times in each slow run checked, never in a fast one). It is not general memory pressure: giving up 6.5 GB of the game's other memory didn't prevent it. None of the GPU memory settings tried so far prevents it: macOS's collector of wired GPU memory off (3 of 8 runs still slow), a fixed 30 GB floor (3 of 10), that floor without the driver's own adjustment (1 of 7), and a 40 GB limit on wired GPU memory (4 of 7). Raising macOS's system-wide wiring limit, `vm.global_user_wire_limit` (about 38 GiB on a 48 GB Mac), removed this slow state in our runs: 0 of 7 boat runs, against about 40% before (M4 Pro, 48 GB). The launcher doesn't change it because it needs your password; see [Optional: the wire limit](#optional-the-wire-limit). A second, different slow state is macOS's App Nap: while the game's window is covered or not visible, macOS puts the game at low priority (3 of the same 7 runs). Turning App Nap off removed it in our test; see [Optional: App Nap](#optional-app-nap).
- A rare crash: in about 1 run in 27 the game's own watchdog stops it, minutes into the world (1 in 64 with zero-copy buffers off). One lead: some GPU work reads game memory that isn't mapped yet, and with zero-copy buffers its wrong results land in game memory instead of being thrown away (about 20 MB a frame in the prison cell). Not proven. Since the launcher turned on the null page (`VICTORY_NULL_PAGE=1`), none of those writes land any more at the prison or the boat; `VICTORY_WITHHELD_COPIES=1` (off, no speed cost) stays as a net for other scenes. A second lead has a fix since 29 November, from VIctory for macOS ([#434](https://github.com/pragyaangaur/VIctory-macOS/pull/434)): work queued earlier now runs before a later wait in the same queue is checked, so the game can no longer wait forever at a barrier between two GPU queues, as 14 of our 21 crash logs show. Whether the crash is gone will take many more runs.
- In free roam some objects flicker black for one frame. The launcher fixes the main cause: a texture slot the game rewrites keeps its old texture until the new one is ready. It is not yet checked by eye in free roam. The launcher also keeps short button taps and lets the world run closer to real time; neither is tried in play yet.
- In one play run the controller stopped responding soon after driving began. The launcher now restarts a pad read that stops (`VICTORY_PAD_REARM=1`) and doesn't send the game's rumble to the pad, the likeliest cause; not tried with a pad yet.
- Ray tracing waits for more speed. The game's ray-tracing structures build on the Mac (`VICTORY_BVH_BUILDER=1`, off), and the builder alone kept 5.0 fps in one boat-cutscene run, but once the rays reach all their memory (`VICTORY_POINTER_PAGES=3`) the cutscene drops to about 1.1–1.3 fps.
- Distant trees and buildings appear 5 to 35 s late after a camera cut, so wide shots miss them. Until then the game shows its own low-detail models. It paces its streaming per frame, so at our frame rate it takes many seconds; it will shorten as the speed goes up.
- After some cuts in the game's opening the picture stays white for 11 to 13 s on the game's own timing; the console recovers in about 2 s. The game's exposure catches up by its own capped time step, which is slow at our frame rate. The launcher now lets the exposure step by real time (`VICTORY_EXPOSURE_REALTIME=1`) and allows a longer time step (`VICTORY_TIME_STEP_MAX=0.25`): with both, the white lasts 3 to 4 s and the shots around it look right. The rest is the game's own fade.
- At night, walls get less cyan light from nearby lamps than on the console. One black patch on water.
- At 1920x1080 output the game's interface is drawn twice too large.

Recent changes: [WHATS-NEW.md](WHATS-NEW.md).

## How it works

| Part | What it does | Status |
|---|---|---|
| Loader | VIctory's PE loader maps the game's Xbox Series executable into a Windows x64 process under Wine (Rosetta 2), translating `CLZERO` clear loops and SSE4a `insertq` to native code at load | ✅ |
| Console runtime | VIctory's HLE layer stands in for the console's system libraries (`xgameruntime`, `d3d12_xs`, `xmem` physical heaps) | ✅ |
| GPU layer | Native Metal backend (`VICTORY_GPU=metal`) through Wine unix-call bridge (`victory_metal.so`/`.dll`) bypassing D3DMetal, plus upstream's PC D3D12/D3DMetal fallback | ✅ world, sunlight, shadows, reflections · 🟡 ray tracing off by default |
| Shader recompiler | Recompiles RDNA 2 shaders to HLSL/DXIL with serialized RTS0 root signatures and wave64 lockstep lowering; converted directly by Apple's `libmetalirconverter` under `VICTORY_GPU=metal` | ✅ 374 shader tests + 53/53 Wine Metal GPU tests pass (0 skipped) |
| Textures | Detiles the console's tiled textures in parallel row bands for Metal private textures | ✅ |
| Speed | | ✅ **27.35 fps** Mission 1 steady-state (`VICTORY_GPU=metal`, M5 Pro 64 GB, Series S 720p) · 🟡 2–5.1 fps on upstream D3DMetal (M4 Pro) |

Tests: `cargo test --workspace` runs the native loader, formats, HLE, GPU, policy (`xtask`) and shader tests (`949 passed, 0 failed` across modified crates); Wine Metal GPU tests (`victory-gpu` `metal::`) pass `53/53` with `0` skipped on Apple Silicon. [docs/macos.md](docs/macos.md) has the upstream Wine test details.

## Tested on

| Mac | Memory | Speed | Note | When (UTC) | Build |
|---|---|---|---|---|---|
| **MacBook Pro M5 Pro** | **64 GB** | **27.35 fps Mission 1 steady-state** (`36.6 ms/frame`, `26.5 ms GPU`, `2.4 ms upload`, `0.22 ms present`, `gpu_errors=0`); 29–30 fps menus/loading (Series S, 1280×720, `VICTORY_GPU=metal`) | This fork's native Metal backend (`macOS 27.2.1`, GPTK4 `libmetalirconverter`, warm cache) | 1 Dec 04:33 | [`f27c246`](https://github.com/0xjohnnydev/VIctory-macOS-halfwave50/commit/f27c2469348f9cebbb4f264c0c6781491697d156) |
| MacBook Pro M4 Pro | 48 GB | 3.2–3.3 fps prison, 5.1 boat opening cutscene (Series X); 4.2–4.3 game opening and 3.7–4.3 prison on Series S at 1280x720; 2.0 driving the boat at 1080p (27 Nov) | Upstream Halfwave test Mac (D3DMetal) | 29 Nov 18:57 | [44958bc](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/44958bc10f0a) |
| MacBook Pro M5 Pro | 24 GB | 4.1 fps prison cell (243 ms median; 4K output, scale 0.5, render targets sized by the scale, `VICTORY_ALIAS_BUFFERS=0`); 3.9 fps (259 ms) on f230de6 | "the new code is about 6% faster in the cell"; six switches on top gave nothing ([1](https://github.com/pragyaangaur/VIctory-macOS/issues/455#issuecomment-7206500809), [2](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/1#issuecomment-7231869693), [3](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/1#issuecomment-7237639152)) | 28 Nov 10:03 | main-mac 5493962 + local patch |
| MacBook Air M5 | 16 GB | 1.9 fps at the start (Series S), slowing to 0.25 fps over a 20-minute run | "The best result I've seen on my 16 GB M5 MacBook Air" ([report](https://github.com/pragyaangaur/VIctory-macOS/issues/455)) | 27 Nov 01:24 | 8616bd6 + memory marks (#456) |
| MacBook Pro M2 Pro | 32 GB | 1.3 fps prison cell (2.7 fps at 1080p); 1.4 fps prologue yard (0.7 upstream) | "The picture is very close to your screenshot"; no world stall in 10 runs ([1](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/1#issuecomment-7207381523), [2](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/1#issuecomment-7208668352)) | 27 Nov 03:03 | main-mac + upstream #445 |
| Mac mini M5 Pro (Mac17,16) | 24 GB | 6.1 fps prison cell (163 ms median; 1080p output, scale 0.5); 5.1 fps (195 ms) before their picks; 4.1 fps (242 ms) on 27 Nov | Upstream picks, guard work and flights on; "21 minutes in the cell on the final build, with no panic and no crash" ([PR #8](https://github.com/halfwave50/VIctory-macOS-halfwave50/pull/8), [PR #2](https://github.com/halfwave50/VIctory-macOS-halfwave50/pull/2)) | 28 Nov 03:46 | public main-mac cbf96d2 + 54 commits (PR #8) |
| MacBook Pro M5 Pro | 64 GB | 2.85 fps prison cell (~350 ms, release build); 2.2 fps while recording | Opening cell to the guard with player control; "a backlit player goes near-black" ([clip](https://github.com/pragyaangaur/VIctory-macOS/issues/513#issuecomment-7212488761)) | 27 Nov 07:27 | their integration branch (main d2b4889 + patches) |
| M4 (model not given) | 16 GB | 1.1–1.4 fps prison cell (750–880 ms, GPU-bound; Series S, 720p output) | Inmates whole; with level 8 "0 dropped mesh pairs from the intro to the cell", haze gone with `estimate:0.7` + `VICTORY_AMBIENT_AIR=1.5` ([1](https://github.com/pragyaangaur/VIctory-macOS/issues/455#issuecomment-7214957684), [2](https://github.com/pragyaangaur/VIctory-macOS/issues/455#issuecomment-7220336191)) | 27 Nov 14:06 | current main + our mesh row merge levels 3–8 |
| MacBook Pro M5 Pro | 48 GB | 1.9 fps scripted opening (529 ms median, 342 ms GPU; Series X, warm run) | Port of our mesh row merge: all four ground pairs link, "no dropped mesh draws" ([comment](https://github.com/pragyaangaur/VIctory-macOS/issues/455#issuecomment-7221435422)) | 27 Nov 14:57 | main a31fcca1 + #578 |
| MacBook Pro M4 Pro (Mac16,8) | 48 GB | 3.2-3.3 fps prison cell, standing (304-312 ms average, 296-304 ms median, ~116 ms GPU; Series X) with `VICTORY_QUICK_SYNC=1 VICTORY_DISJOINT_SPANS=1 VICTORY_CENSUS_FAST=1`; 2.9-3.0 fps (332-348 ms) without | "The gain holds here", 9.5% on the means; brief darkening unchanged ([comment](https://github.com/pragyaangaur/VIctory-macOS/issues/131#issuecomment-7254087694)) | 29 Nov 09:55 | main 8e1c08e |
| M5 (model not given) | 16 GB | 2.7 fps (369 ms median, 113 ms GPU; Series S, native 720p) with `VICTORY_LOOP_ENTRY_EXIT=1`; 1.8 fps (559 ms) without | Strand hair pass `CS_VisHair` no longer spins to the loop cap, "with the same picture" ([comment](https://github.com/pragyaangaur/VIctory-macOS/issues/131#issuecomment-7225530964)) | 27 Nov 18:28 | upstream PR #610 |
| MacBook Pro M1 Max | 32 GB | 1.0 fps prologue cell (1,044 ms average; Series X, 1080p output) | World draws with upstream #514 (`VICTORY_BARRIER_AFTER_CAP=1`); white flashes, grey skin, an occasional crash ([clip](https://github.com/pragyaangaur/VIctory-macOS/issues/513#issuecomment-7225964806)) | 27 Nov 18:52 | main 2bb3ae9 + upstream #499, #500, #514 |
| MacBook Pro M1 Pro | 16 GB | 2.0–2.2 fps prison cell (454–500 ms a frame, minutes 4–10; Series S, 1280x720 output) with `VICTORY_VIEW_INLINE=all`; 1.7–1.9 fps without (three 15-minute runs a side); 0.6–0.9 fps on 27 Nov | The view table "stays at about 8,800 entries (4 MB)" instead of 2.4 GB ([PR #19](https://github.com/halfwave50/VIctory-macOS-halfwave50/pull/19), [issue #7](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/7)) | 29 Nov 02:23 | public main-mac 9cc9594 + 29 commits (PR #19) |
| MacBook Pro M1 Pro (MacBookPro18,1) | 16 GB | 0.70–0.85 fps prison cell (1.2–1.5 s a frame; Series S, 1080p output, `VICTORY_ALIAS_BUFFERS=0`); `VICTORY_PATCH_WIDE` and `caffeinate` make no difference, 0.20 fps was a slow-mode run | Four runs on one binary ([comment](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/1#issuecomment-7238706281)) | 28 Nov 11:40 | main-mac 5493962 + picks + 18 upstream PRs |
| M5 Pro (model not given) | 48 GB | 3.1 fps prison room, standing (318 ms, 163 ms GPU; Series X, 720p output) with `VICTORY_LOOP_ENTRY_EXIT=1`; 2.4 fps (409 ms) without | GPU time per pipeline: hair pass `CS_VisHair` 74 ms a frame, "nothing stands out" after the next one ([comment](https://github.com/pragyaangaur/VIctory-macOS/issues/131#issuecomment-7230563868)) | 27 Nov 23:59 | main d1609d9 + upstream #646 (diagnostics) |
| M5 Max (model not given) | 48 GB | 5.0 fps prologue (200–213 ms median; Series X, 1080p output, scale 0.5) with `VICTORY_ALIAS_BUFFERS=1` + flights; 4.2–4.4 fps (225–241 ms) with `VICTORY_ALIAS_BUFFERS=0` | "Keeping zero-copy buffers with flights was about 11% faster"; no null-read crash in 7 runs ([comment](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/1#issuecomment-7243212785)) | 28 Nov 17:41 | main-mac 9f8a9b6 + PR #8 settings |
| Mac Studio M3 Ultra | 512 GB | 2.95 fps opening sequence (Series S, FSR 1280x720 to 1920x1080) | Local changes on top; the XEN fork ran 8.1 fps in the prison on the same Mac ([issue #15](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/15)) | 28 Nov 18:00 | main-mac 834f816 + local changes |
| MacBook Pro M1 Max (MacBookPro18,2) | 64 GB | 2.8–2.9 fps prison cell, standing (345–355 ms, 150–154 ms GPU; Series S, 1280x720 output); 2.3–2.5 fps (393–427 ms) with a hand port of upstream #694 `VICTORY_HEAP_WALK_CACHE=1` | The cached walk halves the textures step, but "GPU time rises 150 → ~195 ms" ([report](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/1#issuecomment-7250097931)) | 29 Nov 03:31 | main-mac 9f9722b + local port of #694 |
| MacBook Pro M4 Max (Mac16,5) | 128 GB | 3.2 fps (312 ms, 90 ms GPU; Series S, 1920x1080 output); 3–4 fps prison cell, standing (233–328 ms; Series X, 1728x972) | "No crash observed during session"; title screens at ~30 fps ([report](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/21#issuecomment-7256945591)); later 14.6 fps (68 ms) in a cutscene before the cell, DualSense working with `DisableHidraw` ([report](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/21#issuecomment-7259105502), [scene](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/21#issuecomment-7260081136)) | 29 Nov 17:56 | main-mac 43f6c9b |

Tried it on your Mac? Post your Mac, memory and fps in [issue #1](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/1) and we'll add a row.

<img width="1608" alt="Four scenes on an M4 Pro: beach at sunset, boat in daylight, night street, apartment" src="https://github.com/user-attachments/assets/c89e61c0-9552-4217-b547-7fa180598d32" />

More pictures, questions and results from other Macs: [issue #1](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/1).

## Mac efforts

Public GTA VI efforts for Apple Silicon that we know of. Each status is that project's own claim, taken from its README and issues; checked daily, last on 29 Nov 2026.

| Project | Approach | Status, as stated | Speed, as reported |
|---|---|---|---|
| [VIctory for macOS](https://github.com/pragyaangaur/VIctory-macOS) | VIctory + Wine + D3DMetal | Player control in the prologue cell on several testers' Macs, from a 16 GB M1 Pro to an M5 Max; not playable yet | About 0.2 to 1 s a frame on most Macs; about 310 ms (3.2 fps) in the prison cell on an M4 Pro, 48 GB (Series X, 720p output, [#131](https://github.com/pragyaangaur/VIctory-macOS/issues/131)); about 6 fps on an M1 Max, 32 GB, with its memory switch set |
| [64bitMango/VIctory-macOS](https://github.com/64bitMango/VIctory-macOS) | VIctory + Wine + D3DMetal | A fork of VIctory for macOS with more speed work; not playable yet | About 201–209 ms a frame (4.8–5 fps) on an M5 Pro, Series S profile with the PC upscaler |
| [Native-Victory-macOS](https://github.com/LakshanSivakumar/Native-Victory-macOS) | Native: no Wine, straight to Metal | Menus at 30 fps natively; the prologue runs into the world without crashing; the world reaches the window but far too dark, with broken geometry | About 1 fps in the world, 1 to 3 in its progress table (Mac not named) |
| [gta-vi-macos-first-scene](https://github.com/AEMONET-Dev/gta-vi-macos-first-scene) | VIctory + Wine + D3DMetal: renderer branches, experiment notes and frame-time data | The first scene shows recognisable people and streets (Series S profile) | Median 2.7 s between frames on an M5 Max, diagnostics on (snapshot of 25 Nov) |
| [MetVL](https://github.com/cloverfield11/MetVL) | Native: VIctory's loader under Rosetta 2, own Metal window | The game's code runs and presents frames; Direct3D 12 to Metal translation not started yet | None reported for the world |
| [Halfwave (upstream)](https://github.com/halfwave50/VIctory-macOS-halfwave50) | VIctory + Wine + D3DMetal | Player control, lit world, saves load | About 2 fps driving, 2.8–3.4 fps in the prison cell and up to 5.1 in cutscenes on an M4 Pro, 48 GB (more in "Tested on") |
| **This fork (`0xjohnnydev/VIctory-macOS-halfwave50`)** | VIctory + Wine + native Metal unix-call bridge (`VICTORY_GPU=metal`) | Fork of Halfwave; Mission 1 gameplay & saves load cleanly with zero GPU errors | **27.35 fps** Mission 1 steady-state (`36.6 ms`, `26.5 ms GPU`) on an M5 Pro, 64 GB (Series S, 1280×720) |

Know another one? Tell us in [issue #1](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/1).

## Try it

For MIXVI on `main`, follow the [native Metal setup and reproduction guide](docs/reproduce-mixvi.md). The setup below is preserved for the historical upstream ViMac runs.

You need:
- An Apple Silicon Mac. Confirmed working with 16 GB (MacBook Air M5) and up; see "Tested on".
- macOS 15 or newer.
- [Homebrew](https://brew.sh).
- About 15 GB of free space.

1. Get the code:
   ```bash
   git clone https://github.com/0xjohnnydev/VIctory-macOS-halfwave50.git
   cd VIctory-macOS-halfwave50
   ```
2. Download Apple's **Game Porting Toolkit**, version 4.0 beta 3 or newer, from [Apple's developer downloads](https://developer.apple.com/download/all/?q=game%20porting%20toolkit). A free Apple account works. Leave the `.dmg` in Downloads, unopened.
3. Build everything:
   ```bash
   ./setup.sh
   ```
   The first run takes about an hour. If it stops, fix what it says and run it again.
4. Point `game_dir` in `victory.toml` at your game folder. Keep the game's folder layout as it is (`pack/<name>/<name>.rpf`); don't flatten or symlink it.
5. Start the game with upstream D3DMetal settings:
   ```bash
   tools/macos/play-main-mac.sh <the game's executable>
   ```
   Or build and enable this fork's **native Metal backend (`VICTORY_GPU=metal`)**:
   ```bash
   # Build the x86-64 macOS victory_metal.so and Windows victory_metal.dll
   sh tools/macos/metal-bridge.sh target/metal <path-to-x86_64-w64-mingw32-clang>

   # Launch with native Metal, load-time CLZERO/SSE4a translation, and Apple's libmetalirconverter
   VICTORY_GPU=metal \
   VICTORY_METAL_DLL="Z:$(pwd | tr '/' '\\')\\target\\metal\\x86_64-windows\\victory_metal.dll" \
   WINEDLLPATH="$(pwd)/target/metal:${WINEDLLPATH:-}" \
   VICTORY_MSC_LIB="<path-to>/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib" \
   VICTORY_NATIVE_CLEAR_LOOPS=1 VICTORY_NATIVE_SSE4A=1 \
   tools/macos/play-main-mac.sh <the game's executable> --console series-s
   ```
   Set `VICTORY_METAL_FPS_OVERLAY=0` to hide the top-left FPS HUD pill, or `VICTORY_METAL_NO_CACHE=1` to bypass the on-disk Metal IR / binary archive cache.

   On a Mac with less than 32 GB of memory the backend keeps less pipeline state in memory by itself: three shader compiles at a time instead of two thirds of the processors, one binary archive shard open at first (the rest are opened as compiles miss), and 96 converted programs kept instead of 512. `VICTORY_METAL_PIPELINE_WORKERS=<n>` sets the compiles at once (`0` makes every pipeline on the game's own thread), `VICTORY_METAL_ARCHIVE_SHARDS=<n>` the shards opened at first (`0`, all), and `VICTORY_METAL_IR_CACHE_ENTRIES=<n>` the converted programs kept (`0`, no cap); each is read once, and each logs what it decided.

   The regular launcher accepts Bluetooth controllers. For an interactive run based on a scripted test, set `VICTORY_HOST_PADS=1` and `VICTORY_PAD_REARM=1` before restarting. Scripted keyboard tests use `VICTORY_HOST_PADS=0`. On older installs, rerun `./setup.sh` to add SDL2 support, then reconnect the pad and restart the game. The keyboard mappings and controller setup are under [Controls](docs/macos.md#controls).

### Optional: the wire limit

Only for Macs with 48 GB or more. Needs `sudo`. Lasts until you restart the Mac.

```sh
sysctl vm.global_user_wire_limit                      # note the current value first
sudo sysctl vm.global_user_wire_limit=68719476736     # 64 GiB, only if the value is lower
```

- Note the current value first. Raise it to 68719476736 (64 GiB) only if it is lower; if it's already 64 GiB or more (Macs with more memory), leave it as it is. Don't set it higher than 64 GiB. On a 64 GB Mac, 64 GiB is all of its memory: untested there, so leave it unless your runs slow down.
- To undo before a restart, set the value you noted.
- It raises the system-wide limit on memory that programs may lock in RAM. It doesn't change how much the game or the GPU uses (`iogpu.wired_limit_mb` stays as it is).
- On Macs with less than 48 GB it is untested, and we give no value. A limit near the Mac's memory lets programs lock almost all of it, and that can hang the Mac.

### Optional: App Nap

No `sudo`. It stays until you undo it and takes effect from the game's next launch.

```sh
defaults write -g NSAppSleepDisabled -bool YES     # App Nap off
defaults delete -g NSAppSleepDisabled              # undo
```

- It turns App Nap off for all your apps, not only the game, so apps in the background use a little more power.
- In our test the first launch after it never entered App Nap and had no low-priority samples. One launch so far.
- A fix inside our Wine, for the game alone, is planned.

### If runs slow down partway

Two signs tell the two causes apart. Run these right after a slow run. Type `/usr/bin/log` in full: in zsh, plain `log` is a different command.

```sh
# Wire limit: above 0 means the GPU driver evicted the game's memory
/usr/bin/log show --last 30m --predicate 'process == "kernel" AND eventMessage CONTAINS "FAILED To Free"' | grep -c "FAILED To Free"
# App Nap: above 0 means macOS throttled the game
/usr/bin/log show --last 30m --predicate 'process == "runningboardd" AND eventMessage CONTAINS "Set AppNap state" AND eventMessage CONTAINS "wine"' | grep -c "cpu:Y"
```

[docs/macos.md](docs/macos.md) explains every Mac fix and problem in detail.

## Fork additions (`VICTORY_GPU=metal`)

| Area | Change | Commit |
|---|---|---|
| CPU traps (`CLZERO`, `insertq`) | Translates the title's `CLZERO` clear loops and SSE4a `insertq` instructions to native x64/SSE2 at load (`VICTORY_NATIVE_CLEAR_LOOPS=1`, `VICTORY_NATIVE_SSE4A=1`) | [`e7a288c`](https://github.com/0xjohnnydev/VIctory-macOS-halfwave50/commit/e7a288c) |
| Linked shader cache | Caches linked mesh+pixel shader translations on disk alongside single-stage entries | [`9c7c97a`](https://github.com/0xjohnnydev/VIctory-macOS-halfwave50/commit/9c7c97a) |
| Parallel texture detiling | Adds row-band detiling helpers to `victory-formats` for dirty-page partial uploads and rayon-parallel large frames | [`c3d31e5`](https://github.com/0xjohnnydev/VIctory-macOS-halfwave50/commit/c3d31e5) |
| Shader compiler for Metal | Serialized RTS0 root signatures, device-coherent views, and wave64 lockstep lowering (`emit::root`, `emit::lockstep`) | [`575d759`](https://github.com/0xjohnnydev/VIctory-macOS-halfwave50/commit/575d759) |
| Wine unix-call Metal bridge | Objective-C / MinGW bridge (`tools/macos/metal-bridge.sh`) driving Metal directly with `MTLResidencySet`, shared heaps, binary archive caching, and FPS HUD overlay | [`5a27270`](https://github.com/0xjohnnydev/VIctory-macOS-halfwave50/commit/5a27270) |
| Shared root-signature layout | Extracts backend-agnostic root-signature layout builder shared by D3D12 and Metal | [`37db9f0`](https://github.com/0xjohnnydev/VIctory-macOS-halfwave50/commit/37db9f0) |
| Native Metal GPU backend | Full opt-in `VICTORY_GPU=metal` backend: zero-copy memory/physical-section heaps, page table, descriptor mirroring, command recording/submission, textures/depth twins, and pipelines | [`f27c246`](https://github.com/0xjohnnydev/VIctory-macOS-halfwave50/commit/f27c246) |

## Upstream Halfwave fixes

| Problem | Fix | Commit |
|---|---|---|
| No direct sunlight | Packed 16-bit textures that D3DMetal can't store to are kept as R8G8B8A8 (from Belobug's fork) | [010f0f9](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/010f0f9b9d6a) |
| Characters and clothes missing | Mesh pipelines that were just over Metal's limit now fit | [df9aab4](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/df9aab472803), [f1f590a](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/f1f590a93234) |
| Black bands in sunlight | The tile-list programs run exactly | [e566e1d](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/e566e1d14b7e) |
| Dark rooms | Estimated fill light with a minimum level (`VICTORY_AMBIENT=estimate`) | [9158460](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/915846063859) |
| Blocky shadow edges | One shadow program gets its image size (`VICTORY_UAV_SIZE_LEVEL0`) | in `play-main-mac.sh` |
| Slow buffer copies | Many of the game's buffers are shared with the GPU instead of copied every frame (`VICTORY_ALIAS_BUFFERS=1`) | [f517ed2](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/f517ed2f43e1) |
| Threads waiting on one lock | The list of what each shader resource slot reads is updated in batches, once per barrier (`VICTORY_CENSUS_FAST=1`); about 20% faster in the prison cell | [bee1f89](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/bee1f89ba2e2) |
| No screen reflections | The game writes its reflection image through one texture and reads it through a second view of the same memory; that view now uses the written texture (`VICTORY_PLACED_TWIN=1`), with a minimum reflection level of 0.15 | [5b2830a](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/5b2830a7bb1f) |
| Objects black for one frame | When the game moves a texture and rewrites its shader slot, the slot no longer stays empty until a shader has read it: it keeps its old texture until the new one is ready (`VICTORY_PLACED_AT_ONCE=keep`) | [f298867](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/f298867beb74), [c4a2248](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/c4a2248b3cfb) |
| No wake or spray on water | A water-simulation program that reads raw descriptor data as numbers now translates, so the simulation gets its time step (`VICTORY_DESCRIPTOR_AS_DATA=1`, from ScarlettMac) | [e6b84a0](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/e6b84a002e3e) |
| Blocks on water in far reflections | The programs that sort and count rays work across the console's 64-lane wave instead of as two 32-lane halves that raced each other, so the far reflection pass runs again (`VICTORY_HALVES_WHOLE_WAVE=1`) | [8320ecd](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/8320ecdb98d7), [e6418b1](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/e6418b13cee9), [392cd27](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/392cd27f8082) |
| Blurred band along the cutscene bars | The program that fills the black bars wrote the nearest depth into the bar rows, and the depth-of-field pass spread that as blur into the picture. That one program no longer writes depth (`VICTORY_NO_DEPTH_WRITE=edc1cad8ffb79bc9`) | [33fb877](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/33fb877a3cf9) |
| Washed-out night colour | The fill light's minimum at night is 0.01 instead of 0.05, so the lamps' coloured light wins over it (`VICTORY_AMBIENT_SKY=0.36,0.01,0.4`) | in `play-main-mac.sh` |
| Grey veil over sunlit rooms | The game lights its fog, glass and hair from a ray-traced light volume. With no ray-tracing structures built, every ray misses and takes open-sky light, so rooms got a grey veil. Our pass clears that volume after the game's filter (`VICTORY_ALPHA_LIGHT=0`) | [97ebdbe](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/97ebdbe7c573) |
| Controllers not seen by the game | Wine is built with SDL2, so pads reach the game's XInput ([PR #20](https://github.com/halfwave50/VIctory-macOS-halfwave50/pull/20) by cgaspart, a port of VIctory for macOS [#466](https://github.com/pragyaangaur/VIctory-macOS/pull/466) by AMRL-JV). PlayStation pads also need one registry value (`DisableHidraw`, in the docs) | [1f7a50e](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/1f7a50e1cb0a), [12503a1](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/12503a1994c8) |

Merged into [VIctory for macOS](https://github.com/pragyaangaur/VIctory-macOS): the sunlight fix ([#478](https://github.com/pragyaangaur/VIctory-macOS/pull/478)) and the shadow-edge fix ([#488](https://github.com/pragyaangaur/VIctory-macOS/pull/488)).

## Develop or fork it

[DEVELOPING.md](DEVELOPING.md) covers how the work is done: one fix per commit with its source named, new code behind switches, measuring, and the asset rule. AI coding tools can start from [AGENTS.md](AGENTS.md).

## Credits and licence

This fork builds on:
- [Halfwave (`halfwave50/VIctory-macOS-halfwave50`)](https://github.com/halfwave50/VIctory-macOS-halfwave50) — the upstream macOS repository this fork is based on (`main-mac` @ `a8aecd4`)
- [VIctory](https://github.com/Marvisak/VIctory) by Marvisak
- [VIctory for macOS](https://github.com/pragyaangaur/VIctory-macOS) by pragyaangaur and its contributors. Its own README has more on how it works, testing and debugging switches.
- The forks by hyphennn, Belobug, DexNom, myokex, avatarmanz, 64bitMango, darkworldhm, trustno1-coder and paveledits (ScarlettMac)

The licence is GPL-3.0 ([LICENSE](LICENSE)).
