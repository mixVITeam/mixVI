# MIXVI screenshots

Game captures are stored on KINGSTON at `/Volumes/KINGSTON/MIXVI-local-diagnostics/screenshots/`. Each filename below is a copy of an original game-window capture from a bounded replay. Times start at GameInput initialization.

| Capture | Time | What is visible |
| --- | ---: | --- |
| `diner-entrance-control-114021.jpg` | +78 s | Both diners have visible clothing detail. The left diner wears reflective glasses. The entrance is bright behind them. |
| `diner-entrance-whole-wave-trial-114249.jpg` | +86 s | At the same line of dialogue, the left diner's face and clothing lack detail. The right diner's face is visible. The tested option was whole-wave ordering on the second temporal resolve. |
| `diner-phone-reflection-budget-121054.jpg` | +93 s | The phone displays its app and account message. Lucia's hands, sleeves and tabletop materials are visible. The HUD shows 2.9 FPS during the diagnostic replay. |
| `diner-phone-gpu-phase-121808.jpg` | +93 s | The phone is black at the same line of dialogue in the GPU phase replay. The glass, menus and hands remain visible. |
| `diner-entrance-temporal-history-122738.jpg` | +84 s | The title and both shirts are visible. The left diner's face remains dark. |
| `diner-lucia-temporal-history-122738.jpg` | +93 s | Lucia's face, curls and hoodie are visible. The wall and window frame have grainy shadows. |
| `diner-lucia-gpu-blend-123736.jpg` | +93 s | Lucia's face and curls are visible while she orders coffee. A sharply uneven band of shadow remains beside the window. |
| `diner-lucia-window-capture-124747.jpg` | +88 s | The camera is back on Lucia and the window. The lit column and shadowed wall are visible together. This image triggered the adjacent native captures. |
| `diner-lucia-taa-guides-125306.jpg` | +87 s | Lucia looks down at her phone by the window. This image triggered the capture of the motion and depth guides and the following frame's history read. |
| `diner-lucia-taa-taps-130016.jpg` | +90 s | Lucia's hair and the wall beside her have uneven highlights. This image triggered the capture of the five history taps used by temporal anti-aliasing. |
| `prison-cut-glare-130939.jpg` | +134 s | Glare at the prison cut obscures much of the window view. |
| `prison-prologue-wall-130939.jpg` | +148 s | The prologue title is visible with the cell wall, bunk, window and Lucia's uniform. |
| `diner-cull-trace-131802.jpg` | +89 s | Lucia's face, curls and hoodie are visible. The face remains dim beside the bright window. |
| `prison-shoulder-gaps-cull-trace-131802.jpg` | +148 s | The wall, wired window, bunk and ponytail are visible. Both outer shoulders of the red uniform have large gaps. |
| `prison-cut-glare-ssd-log-132102.jpg` | +134 s | Glare washes out nearly the entire window and yard during the cut. |
| `prison-uniform-ssd-log-132102.jpg` | +148 s | The window, wall, ponytail and orange uniform are visible. The shoulders are continuous in this pose. |
| `prison-downstream-shoulder-gaps-132532.jpg` | +148 s | The room and window are visible while large gaps expose the background through both shoulders. |
| `prison-shoulder-gaps-interactive-132532.jpg` | +157 s | The movement tutorial is visible and the shoulder gaps persist in direct sunlight. |
| `prison-cull-skip-trial-132918.jpg` | +148 s | Lucia's uniform and ponytail are visible in a rear cinematic close-up with the experimental scan skip enabled. |
| `prison-cull-skip-control-133155.jpg` | +148 s | The control shows the uniform and ponytail in a similar cinematic close-up. This moment precedes the playable camera. |
| `prison-garment-cutscene-133441.jpg` | +130 s | The prologue title is readable, with the visible shoulder intact in the cinematic close-up. |
| `prison-garment-gameplay-start-133441.jpg` | +146 s | Both shoulders are continuous after player control begins. Lighting on the right sleeve and the cell interior is uneven. |
| `prison-garment-gameplay-intact-133441.jpg` | +154 s | Both sleeves and the movement tutorial are visible in nearly the same camera view as the earlier capture with gaps. |
| `prison-gap-watch-ssd-134032.jpg` | +160 s | The tutorial, both shoulders, bunk and window are visible in the SSD-log repeat. |
| `prison-gap-watch-kingston-134404.jpg` | +169 s | Both shoulders are intact in the KINGSTON-log repeat. The HUD shows 1.2 FPS and lighting remains uneven around the bunk. |
| `prison-garment-mesh-inputs-135038.jpg` | +143 s | The playable reference shows continuous shoulders and uneven window lighting. This shot triggered the same-draw mesh input capture. |
| `prison-preskin-missing-135520.jpg` | +172 s | Both shoulders show large openings before the camera turns. The sampled upper-back draw received zero positions. |
| `prison-preskin-missing-after-turn-135520.jpg` | +178 s | The openings persist after a rightward camera turn. The window and bunks are visible. |
| `diner-entrance-radicle-control-141705.jpg` | +75 s | The entrance is bright behind the two men, and facial detail is dim. |
| `diner-entrance-radicle-restored-141950.jpg` | +75 s | The doorway remains overexposed and both faces still have heavy shadow. |
| `diner-phone-radicle-control-141705.jpg` | +84 s | Lucia holds a dark phone screen by the table. |
| `diner-window-face-radicle-control-141705.jpg` | +86 s | Lucia's face and most of her hoodie are in deep shadow beside the window. |
| `diner-window-face-radicle-restored-141950.jpg` | +88 s | Lucia's face, hoodie and window trim are clearly lit. The camera pose differs slightly. |
| `diner-final-closeup-radicle-control-141705.jpg` | +125 s | Lucia looks down near the end of the diner cut. Part of her hoodie appears dark. |
| `diner-final-closeup-radicle-restored-141950.jpg` | +131 s | Lucia looks down in the same sequence, and her gray hoodie is visible. |
| `prison-cell-radicle-control-141705.jpg` | +148 s | The wall, bunks and window frame are visible around Lucia. |
| `prison-open-walls-radicle-restored-141950.jpg` | +148 s | The view exposes more of the yard and parts of the cell are missing. |
| `diner-phone-side-radicle-repeat-142248.jpg` | +84 s | The repeat shows the phone interface through reflections at an angle. |
| `diner-phone-icons-radicle-repeat-142248.jpg` | +86 s | Rows of icons are visible on the phone screen. |
| `diner-window-face-radicle-repeat-142248.jpg` | +88 s | The warmed shader replay shows Lucia's face and gray hoodie beside the window again. |

The entrance captures show different poses and loading times. The replays used the M4's native Metal backend, Rosetta 2, 1066×600 scene rendering and 1920×1080 MetalFX output. The HUD records the instrumented replay at each capture. See the [lighting measurements](../CONTINUE-WITH-AI.md#indirect-light-across-alternating-output-textures) and [scene timing notes](../CONTINUE-WITH-AI.md#scene-transitions-and-individual-frame-timing).

### Prison request timing replay

The original frames are in `/Volumes/KINGSTON/MIXVI-local-diagnostics/prison-cut-current-archive-set-20261204-144243-277981-pppc-restored-resolve-watch-interior-lifecycle/0`.

| Capture | Time | What is visible |
| --- | ---: | --- |
| `window-075.jpg` | +75 s | Lucia is wearing the prison uniform in the diner. |
| `window-086.jpg` | +86 s | The wall beside Lucia is nearly black while her face and the phone reflect bright light. |
| `window-090.jpg` | +90 s | The waitress lacks facial detail and the tabletop shows harsh highlights. |
| `window-131.jpg` | +131 s | The prologue title appears while the view is open to the yard. |

### Main storage worker comparison

Original frames are in the following replay directories under `/Volumes/KINGSTON/MIXVI-local-diagnostics/`.

| Capture | Time | What is visible |
| --- | ---: | --- |
| `prison-cut-current-archive-set-20261204-145100-525543-pppc-control-interior-lifecycle-storage-10/0/window-131.jpg` | +131 s | The window frame, wall and bunk are already visible. |
| `prison-cut-current-archive-set-20261204-145416-997582-pppc-control-interior-lifecycle-storage-6/0/window-134.jpg` | +134 s | The prologue title is visible with the yard showing through the missing walls. |
| `prison-cut-current-archive-set-20261204-145738-826133-pppc-control-interior-lifecycle-storage-8/0/window-143.jpg` | +143 s | The yard is still exposed through the missing walls. |
| `prison-cut-current-archive-set-20261204-145738-826133-pppc-control-interior-lifecycle-storage-8/0/window-155.jpg` | +155 s | The wall, bunk and window frame are in view. |

### Cached read scheduling replay

Original frames are in `/Volumes/KINGSTON/MIXVI-local-diagnostics/prison-cut-current-archive-set-20261204-151142-827028-pppc-control-interior-lifecycle-storage-10-storage-timing-cache-priority/0`.

| Capture | Time | What is visible |
| --- | ---: | --- |
| `window-143.jpg` | +143 s | The prison window and yard are visible while the cell is still open around Lucia. |
| `window-155.jpg` | +155 s | The yard still fills the view around the window. |
| `window-163.jpg` | +163 s | The cell wall and bunk surround the window. |

### Prison pre-skin producer replay

Original frames are in `/Volumes/KINGSTON/MIXVI-local-diagnostics/prison-cut-current-archive-set-20261204-151709-851030-pppc-control-storage-10/0`.

| Capture | Time | What is visible |
| --- | ---: | --- |
| `window-143.jpg` | +143 s | The room and bunks are visible. Large gaps in the uniform expose the yard beside both shoulders. |
| `window-172.jpg` | +172 s | The large shoulder openings are still present before the camera turns. |
| `window-178.jpg` | +178 s | The uniform still has openings after the camera turns toward the bunk. |

The producer readback replay used `/Volumes/KINGSTON/MIXVI-local-diagnostics/prison-cut-current-archive-set-20261204-152150-376573-pppc-control-storage-10/0`. `window-172.jpg` shows continuous shoulders beside the prison window. `window-178.jpg` shows both sleeves after the turn toward the bunk.

The replay without producer readbacks used `/Volumes/KINGSTON/MIXVI-local-diagnostics/prison-cut-current-archive-set-20261204-152557-480302-pppc-control-storage-10/0`. `window-143.jpg` shows the back of the orange uniform. In `window-172.jpg` and `window-178.jpg` most of the uniform is missing behind the ponytail.

The compute boundary replay used `/Volumes/KINGSTON/MIXVI-local-diagnostics/prison-cut-current-archive-set-20261204-153012-747167-pppc-control-storage-10/0`. `window-172.jpg` shows the full back of the uniform, and `window-178.jpg` shows both shoulders after the camera turns.

The first replay applying the boundary to each skinning batch used `/Volumes/KINGSTON/MIXVI-local-diagnostics/prison-cut-current-archive-set-20261204-154259-240097-pppc-control-storage-10/0`. `window-172.jpg` and `window-178.jpg` show the full uniform beside the window and after the turn toward the bunk.

The follow-up preserved the guest barrier and disabled the producer tracing. Its captures are in `/Volumes/KINGSTON/MIXVI-local-diagnostics/prison-cut-current-archive-set-20261204-154717-912471-pppc-control-storage-10/0`. `window-168.jpg` and `window-170.jpg` show the uniform before the first capture request. `window-178.jpg` and `window-186.jpg` show both shoulders from different camera angles.

The 208-second replay with no GPU readbacks used `/Volumes/KINGSTON/MIXVI-local-diagnostics/prison-cut-current-archive-set-20261204-155219-440878-pppc-control-storage-10/0`. `window-172.jpg` and `window-178.jpg` show the uniform at the cell window and after the turn. `window-194.jpg` and `window-205.jpg` show it as Lucia faces the guard. `window-084.jpg` shows heavy shading around Lucia's eyes in the diner.

### Diner phone close-up on main

In `/Volumes/KINGSTON/MIXVI-local-diagnostics/prison-cut-current-archive-set-20261204-155613-950288-pppc-control-storage-10-phone-app/0`, `window-082.jpg` and `window-083.jpg` show a black handset. The material-based texture trigger did not fire during the shot.

In `/Volumes/KINGSTON/MIXVI-local-diagnostics/prison-cut-current-archive-set-20261204-155846-544711-pppc-control-storage-10-phone-camera/0`, `trigger-1.jpg` shows the dark display. The paired native composite is `post/post-composite-output-frame1666-w1066-h600-f90-row4352.bin`. The draw's source texture was also black.

In `/Volumes/KINGSTON/MIXVI-local-diagnostics/prison-cut-current-archive-set-20261204-160316-900913-pppc-control-storage-10-phone-trace/0`, `window-082.jpg` shows the keypad. `window-084.jpg` shows faint detail on the handset after the live app surface was bound.

In `/Volumes/KINGSTON/MIXVI-local-diagnostics/prison-cut-current-archive-set-20261204-160550-138152-pppc-control-storage-10-phone-app-trace/0/post`, `post-composite-output-frame1684-w1066-h600-f90-row4352.bin` and its frame-1692 counterpart show the dark handset. The corresponding `post-emissive-layer-source-94485-frame…` readbacks show the live header and text in both frames.

The handset shader probes save to `post-lighting-surfaces-word1264-frame…` under the following local replay directories. The diagnostic encoding changes the composite, so use its base-color and attachment readbacks to identify the handset and interpret the values.

| Replay directory under `/Volumes/KINGSTON/MIXVI-local-diagnostics/` | Frames | Captured input |
| --- | --- | --- |
| `prison-cut-current-archive-set-20261204-161507-686939-pppc-control-storage-10-phone-app-trace-samples/0/post` | 1672, 1680 | App RGB and initial gain |
| `prison-cut-current-archive-set-20261204-161928-007911-pppc-control-storage-10-phone-app-trace-vertex-tint/0/post` | 1660, 1668 | Vertex tint and initial gain |
| `prison-cut-current-archive-set-20261204-162321-622372-pppc-control-storage-10-phone-app-trace-facing/0/post` | 1666, 1674 | View-angle ratio and initial gain |

The `late-terms` diagnostic records its encoded values under `post-lighting-surfaces-word584-frame…` and preserves the handset's actual packed emissive values under `post-lighting-surfaces-word1264-frame…` in the same folder. The altered base color affects the composite. Frames 1617 and 1625 in `prison-cut-current-archive-set-20261204-163510-640049-pppc-control-storage-10-phone-app-trace-late-terms/0/post` are bright-emissive controls with the live app bound.

Frames 1626 and 1634 in `prison-cut-current-archive-set-20261204-163734-160859-pppc-control-storage-10-phone-app-trace-late-terms/0/post` repeat the bright-emissive measurement with a separate playback of the same camera shot.

The local `instrumented-native-contact.png` in `prison-cut-current-archive-set-20261204-163949-892847-pppc-control-storage-10-phone-app-trace-late-terms/0` pairs frames 1645 and 1653. The first image shows the close-up, and the second shows the camera on Lucia. Only frame 1645 is part of the emissive comparison.

In `prison-cut-current-archive-set-20261204-164606-644805-pppc-control-storage-10-phone-app-trace-late-terms-patch-series/0`, `window-085.jpg` shows a dark phone with the small diagnostic square. The `post/scene-patch-base-color-frame…` and `post/scene-patch-emissive-frame…` files contain the paired 32×32 reads across the cut. The full app source samples in frames 1636 and 1644 contain visible app colors.

The matching dim `late-inputs` replay is `prison-cut-current-archive-set-20261204-165021-183162-pppc-control-storage-10-phone-app-trace-late-inputs-patch-series/0`. Frame 1643 and frame 1651 in the same two patch files pair the per-instance brightness and the two red multipliers with the original packed output. `post/post-emissive-layer-source-95210-frame…` contains the live app samples.

Frame 1670 in `prison-cut-current-archive-set-20261204-165222-104648-pppc-control-storage-10-phone-app-trace-late-inputs-patch-series/0/post` repeats the dim comparison. The live app readback is `post-emissive-layer-source-68546-frame1670-w736-h1280-f71-row3072.bin` in that folder.

Frame 1626 in `prison-cut-current-archive-set-20261204-165941-041349-pppc-control-storage-10-phone-app-trace-late-inputs/0/post` has the exact row and brightness encoded in lighting surface 584. `phone-instance-title-36410-frame1626.bin` and `phone-instance-metal-36410-frame1626.bin` contain the matching 128-byte records. The original dim output is in lighting surface 1264.

In `prison-cut-current-archive-set-20261204-170650-579849-pppc-control-storage-10-phone-app-trace-late-inputs/0`, `window-082.jpg` shows the dark handset beside the printed table, with the small diagnostic square. The local `post/phone-palette-{title,metal}-66513-frame…` files for frames 1651 and 1659 hold the matching 16-byte palette records, alongside the instance and live-app readbacks.

Frame 1699 in `prison-cut-current-archive-set-20261204-171328-917183-pppc-control-storage-10-phone-app-trace-late-terms-whole-target/0/post` captures the earlier whole-target shader layout. Its MRT0 changes the appearance of the composite. The original dark emissive output is in `post-lighting-surfaces-word1264-frame1699-w1066-h600-f70-row4352.bin`.

In `prison-cut-current-levels-20261204-171701-791191-pppc-control-storage-10-phone-app-trace-late-inputs/0`, `window-085.jpg` shows the readable app print above the diagnostic square. Frame 1678 in `post/` contains the handset source, original emissive attachment, selected palette row and entire palette for source index 35234.

In `prison-cut-current-levels-20261204-172509-649551-pppc-control-storage-10-rt-low-phone-app-trace-late-inputs/0`, `window-086.jpg` shows the darker reduced-ray version of the same shot. The full Metal palette files for frames 1723 and 1731 contain only the low-gain entry with the handset's blue tint.

### Diner ceiling lighting

In `prison-cut-current-levels-20261204-173128-372185-pppc-control-storage-10-ceiling-sun-0/0`, `window-091.jpg` shows the fluorescent fixture behind Lucia and the surrounding ceiling. The two native composites are in `post/` at frames 1704 and 1708.

The writable sun-mask replay is `prison-cut-current-levels-20261204-173426-172068-pppc-control-storage-10-ceiling-sun-1/0`. Frame 1730 shows an earlier camera angle of the same diner. The control and trial differ in pose.

The cold-cache shadow trial is `prison-cut-current-levels-20261204-173938-680179-pppc-control-storage-10-ceiling-sun-0-shadow-args-1/0`. At `window-095.jpg`, the diner dialogue appears over black while shader translation is still in progress.

The corrected warm replay is `prison-cut-current-levels-20261204-174351-839233-pppc-control-storage-10-ceiling-sun-0-shadow-args-1/0`. `window-088.jpg` shows Lucia and the fluorescent fixture. The contacts in `ceiling-native.png` show native frames 1700 and 1703, with the lamp visible and uneven lighting still present.

### Flashback memory stall

In `/Volumes/KINGSTON/MIXVI-local-diagnostics/personal-play-20261204-175226`, `freeze-window.jpg` shows the flashback aim prompt during repeated Metal out-of-memory errors. The process sample and game log are in the same directory.

In `prison-cut-current-levels-20261204-185106-053353-pppc-control-storage-10-story-binding-span-trim/0`, `window-620.jpg` and `window-630.jpg` show the bank interior before Metal reported out of memory. `window-680.jpg` shows the 999.9 ms HUD reading immediately before the watcher stopped the test. `robbery-native-material-color.png` shows four native material passes at frame 4444, before final lighting and MetalFX. These are local captures, not repository files.

In `prison-cut-current-levels-20261204-190931-506533-pppc-control-storage-10-story-superseded-spans/0`, `native-5938.png` is the 1066×600 pre-MetalFX composite and `post/` holds matching depth and base-color captures. `window-990.jpg` shows the missing ceiling at the aim prompt before the first Metal error, and `window-1100.jpg` shows the exposed sky during the slowdown. The captures stay outside Git.

In `prison-cut-current-levels-20261204-192940-925536-pppc-control-storage-10-story-baseline-exclusive-sections/0`, `window-980.jpg` shows the overexposed office face and black areas. `window-1070.jpg` shows missing torso geometry at the bank aim prompt with exclusive physical sections. This configuration was not adopted.

### Wider physical section comparison

In the local replay folders beginning `prison-cut-current-levels-20261205-000311-296433` and `prison-cut-current-levels-20261205-000610-698886`, compare `window-163.jpg` and `window-168.jpg` in each folder's `0` subdirectory. Both show Lucia at the prison window with missing shoulder geometry. The 64 MiB trial lacks the papers visible beside the control window. The captures include the Metal HUD readings. [Measurements](../CONTINUE-WITH-AI.md#wider-physical-sections)

### Residency changes without heap statistics

In the local replay folders beginning `prison-cut-current-levels-20261205-001502-775750` and `prison-cut-current-levels-20261205-001802-734142`, `0/window-168.jpg` shows the yard surrounding the window where the prison wall should be. Both captures include the Metal HUD. [Measurements](../CONTINUE-WITH-AI.md#residency-changes-without-heap-statistics)
