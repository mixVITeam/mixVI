// The launcher window. On macOS 26 and newer the cards and buttons use
// Liquid Glass; on macOS 15 they fall back to the system materials.
import Charts
import SwiftUI

// MARK: - Glass with a fallback

extension View {
    @ViewBuilder func card(_ radius: CGFloat = 22) -> some View {
        if #available(macOS 26, *) {
            padding(16).glassEffect(.regular.tint(.black.opacity(0.38)), in: .rect(cornerRadius: radius))
        } else {
            padding(16)
                .background(.black.opacity(0.38), in: RoundedRectangle(cornerRadius: radius))
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: radius))
        }
    }

    @ViewBuilder func glassButton(prominent: Bool = false) -> some View {
        if #available(macOS 26, *) {
            if prominent { buttonStyle(.glassProminent) } else { buttonStyle(.glass) }
        } else {
            if prominent { buttonStyle(.borderedProminent) } else { buttonStyle(.bordered) }
        }
    }

    @ViewBuilder func softScrollEdges() -> some View {
        let faded = mask(
            VStack(spacing: 0) {
                LinearGradient(colors: [.clear, .black], startPoint: .top, endPoint: .bottom).frame(height: 20)
                Rectangle()
                LinearGradient(colors: [.black, .clear], startPoint: .top, endPoint: .bottom).frame(height: 20)
            })
        if #available(macOS 26, *) {
            faded.scrollEdgeEffectStyle(.soft, for: .vertical)
        } else {
            faded
        }
    }

    func inputWell() -> some View {
        padding(8)
            .background(.black.opacity(0.35), in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(.white.opacity(0.25)))
    }
}

/// Slow animated mesh backdrop driven by the chosen LauncherTheme.
/// Pauses automatically while the game is playing or the window is inactive so
/// the launcher consumes zero GPU time behind a running game.
struct Backdrop: View {
    let theme: LauncherTheme
    var paused: Bool
    @Environment(\.controlActiveState) private var activeState

    var body: some View {
        TimelineView(.animation(minimumInterval: 1 / 20, paused: paused || activeState == .inactive)) { timeline in
            let t = Float(timeline.date.timeIntervalSinceReferenceDate)
            let drift = 0.12 * sin(t * 0.25)
            MeshGradient(
                width: 3, height: 3,
                points: [
                    [0, 0], [0.5 + drift, 0], [1, 0],
                    [0, 0.5 - drift], [0.5 - drift, 0.5 + drift], [1, 0.5 + drift],
                    [0, 1], [0.5 + drift, 1], [1, 1],
                ],
                colors: theme.colors)
        }
        .overlay(.black.opacity(0.28))
        .ignoresSafeArea()
    }
}

/// The title's own splash from the game folder, darkened so Liquid Glass cards
/// and white typography stay crisp and legible everywhere.
struct SplashBackdrop: View {
    let image: NSImage

    var body: some View {
        GeometryReader { geo in
            Image(nsImage: image)
                .resizable()
                .scaledToFill()
                .frame(width: geo.size.width, height: geo.size.height)
                .blur(radius: 2)
                .clipped()
                .overlay(
                    LinearGradient(colors: [.black.opacity(0.74), .black.opacity(0.52), .black.opacity(0.76)],
                                   startPoint: .top, endPoint: .bottom))
        }
        .ignoresSafeArea()
    }
}

// MARK: - Window

struct ContentView: View {
    @EnvironmentObject var model: LauncherModel
    @State private var showOutput = false
    @State private var confirmCleanRebuild = false
    @State private var controlLayer: ControlLayer = .onFoot

    var body: some View {
        ZStack {
            if let splash = model.splash {
                SplashBackdrop(image: splash)
            } else {
                Backdrop(theme: model.theme, paused: model.activity == .playing)
            }
            if model.root == nil {
                noRepo
            } else {
                GeometryReader { geo in
                    let compact = geo.size.width < 760
                    HStack(spacing: 16) {
                        rail(compact: compact)
                        VStack(alignment: .leading, spacing: 14) {
                            ScrollView {
                                pageHost(wide: geo.size.width >= 960)
                                    .padding(.bottom, 6)
                            }
                            .scrollIndicators(.automatic)
                            .contentMargins(.vertical, 16, for: .scrollContent)
                            .softScrollEdges()
                            if showOutput { outputCard }
                            bottomBar(compact: compact)
                        }
                    }
                    .padding(compact ? 14 : 20)
                }
            }
        }
        .preferredColorScheme(.dark)
        .frame(minWidth: 680, minHeight: 560)
        .alert("mixVI", isPresented: Binding(get: { model.error != nil }, set: { if !$0 { model.error = nil } })) {
            Button("OK") { model.error = nil }
        } message: {
            Text(model.error ?? "")
        }
        .alert("Clean rebuild?", isPresented: $confirmCleanRebuild) {
            Button("Cancel", role: .cancel) {}
            Button("Start clean rebuild") { model.cleanRebuild() }
        } message: {
            Text("Creates a fresh clone beside your current checkout, runs setup.sh and the Metal bridge, and copies mix.toml and your saves. Nothing in your current build is deleted. Takes about an hour.")
        }
        .onChange(of: model.activity) { _, now in
            if now == .setup || now == .update || now == .rebuild || now == .larp {
                showOutput = true
            }
        }
    }

    private var noRepo: some View {
        VStack(spacing: 14) {
            Logo(size: 54)
            Text("Choose your mixVI checkout to start.").foregroundStyle(.white.opacity(0.85))
            Button("Choose folder…") { model.chooseRepo() }.glassButton(prominent: true).controlSize(.large)
        }
        .card(28)
    }

    // MARK: - Navigation Rail

    private func rail(compact: Bool) -> some View {
        VStack(alignment: compact ? .center : .leading, spacing: 6) {
            Logo(size: compact ? 22 : 34)
                .padding(.top, 8)
                .padding(.bottom, 10)
                .padding(.horizontal, compact ? 0 : 6)

            ForEach(AppPage.allCases) { item in
                railButton(item, compact: compact)
            }
            Spacer()
            if !compact {
                VStack(alignment: .leading, spacing: 2) {
                    Text(model.chip).font(.caption2.weight(.semibold)).lineLimit(1)
                    Text("\(model.memoryGB) GB Unified").font(.caption2).foregroundStyle(.white.opacity(0.65))
                }
                .padding(.horizontal, 8)
                .padding(.bottom, 4)
            }
        }
        .frame(width: compact ? 54 : 168)
        .card(24)
    }

    private func railButton(_ item: AppPage, compact: Bool) -> some View {
        let selected = model.page == item
        return Button {
            model.page = item
            if item == .caches { model.refreshCaches() }
            if item == .controls { model.refreshControllers() }
        } label: {
            HStack(spacing: 10) {
                Image(systemName: item.symbol)
                    .frame(width: 18)
                    .foregroundStyle(selected ? model.theme.accent : .white.opacity(0.8))
                if !compact {
                    Text(item.title)
                        .font(.callout.weight(selected ? .semibold : .regular))
                        .foregroundStyle(selected ? .white : .white.opacity(0.82))
                    Spacer()
                    if item == .runs && !model.runs.isEmpty {
                        Text("\(model.runs.count)")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.white.opacity(0.65))
                    } else if item == .builds && !model.hasLarpTables {
                        Circle().fill(.orange).frame(width: 6, height: 6)
                    }
                }
            }
            .padding(.vertical, 8)
            .padding(.horizontal, compact ? 8 : 10)
            .frame(maxWidth: .infinity, alignment: compact ? .center : .leading)
            .background(selected ? .white.opacity(0.16) : .clear, in: RoundedRectangle(cornerRadius: 12))
        }
        .buttonStyle(.plain)
        .help(item.title)
        .accessibilityLabel(item.title)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }

    // MARK: - Page Host

    @ViewBuilder
    private func pageHost(wide: Bool) -> some View {
        switch model.page {
        case .home: homePage(wide: wide)
        case .picture: picturePage
        case .performance: performancePage
        case .controls: controlsPage
        case .builds: buildsPage
        case .runs: runsPage
        case .caches: cachesPage
        case .look: lookPage
        }
    }

    // MARK: - Home Page

    private func homePage(wide: Bool) -> some View {
        VStack(alignment: .leading, spacing: 16) {
            bannerCard
            if model.isPrewarming {
                prewarmCard
            }
            if wide {
                HStack(alignment: .top, spacing: 16) {
                    VStack(spacing: 16) {
                        readiness
                        if model.activity == .playing || !model.live.isEmpty { liveCard }
                    }
                    .frame(width: 310)
                    VStack(spacing: 16) {
                        presetsCard
                        if let run = model.lastRun { lastRun(run) }
                    }
                }
            } else {
                readiness
                presetsCard
                if model.activity == .playing || !model.live.isEmpty { liveCard }
                if let run = model.lastRun { lastRun(run) }
            }
        }
    }

    private var prewarmCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label(model.prewarmStage.isEmpty ? "Warming Metal shader cache…" : model.prewarmStage,
                      systemImage: "flame.fill")
                    .font(.headline)
                    .foregroundStyle(model.theme.accent)
                Spacer()
                if let p = model.prewarmProgress {
                    Text(String(format: "%.0f%%", p * 100))
                        .font(.callout.monospacedDigit().weight(.semibold))
                } else {
                    ProgressView().controlSize(.small)
                }
            }
            if let p = model.prewarmProgress {
                ProgressView(value: p)
                    .tint(model.theme.accent)
            } else {
                ProgressView()
                    .progressViewStyle(.linear)
                    .tint(model.theme.accent)
            }
            if !model.prewarmDetail.isEmpty {
                Text(model.prewarmDetail)
                    .font(.caption.monospaced())
                    .foregroundStyle(.white.opacity(0.72))
                    .lineLimit(2)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    private var bannerCard: some View {
        HStack(alignment: .center, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text("MIXVI ON APPLE SILICON")
                    .font(.caption2.weight(.bold))
                    .tracking(1.2)
                    .foregroundStyle(model.theme.accent)
                Text(model.currentCheckout.map { "\($0.name) · \($0.branch)" } ?? "mixVI")
                    .font(.title2.weight(.bold))
                Text(model.commit.isEmpty ? "Loading git status…" : model.commit)
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.75))
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
            Spacer()
            VStack(alignment: .trailing, spacing: 6) {
                checkoutMenu
                HStack(spacing: 8) {
                    Button("Builds") { model.page = .builds }.glassButton().controlSize(.small)
                    Button("Look") { model.page = .look }.glassButton().controlSize(.small)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    private var checkoutMenu: some View {
        Menu {
            ForEach(model.checkouts) { checkout in
                Button {
                    model.select(checkout.url)
                } label: {
                    if checkout == model.currentCheckout {
                        Label("\(checkout.name) — \(checkout.branch)", systemImage: "checkmark")
                    } else {
                        Text("\(checkout.name) — \(checkout.branch)")
                    }
                }
            }
            Divider()
            Button("Add a checkout folder…") { model.chooseRepo() }
        } label: {
            Label(model.currentCheckout.map { "\($0.name) · \($0.branch)" } ?? "Choose build",
                  systemImage: "arrow.triangle.branch")
        }
        .menuStyle(.button)
        .glassButton()
        .controlSize(.small)
        .fixedSize()
        .disabled(model.busy)
    }

    private var presetsCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("Quick presets", systemImage: "sparkles.rectangle.stack").font(.headline)
                Spacer()
                Button("Customize Picture →") { model.page = .picture }
                    .buttonStyle(.plain)
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.75))
            }
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)], spacing: 10) {
                ForEach(Graphics.presets) { preset in
                    let active = model.presetName == preset.id
                    Button {
                        model.apply(preset)
                    } label: {
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text(preset.id).font(.callout.weight(.semibold))
                                Spacer()
                                if active {
                                    Image(systemName: "checkmark.circle.fill").foregroundStyle(model.theme.accent)
                                }
                            }
                            Text(preset.detail)
                                .font(.caption2)
                                .foregroundStyle(.white.opacity(0.72))
                                .multilineTextAlignment(.leading)
                        }
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(active ? .white.opacity(0.18) : .black.opacity(0.22),
                                    in: RoundedRectangle(cornerRadius: 12))
                        .overlay(RoundedRectangle(cornerRadius: 12)
                            .strokeBorder(active ? model.theme.accent.opacity(0.8) : .white.opacity(0.12)))
                    }
                    .buttonStyle(.plain)
                    .disabled(model.busy)
                }
            }
            Text("Scene \(model.sceneSize) → game \(model.titleOutput.replacingOccurrences(of: "x", with: "×"))"
                + (model.upscale == "off" ? "" : " → screen \(model.upscale.replacingOccurrences(of: "x", with: "×"))"))
                .font(.caption).foregroundStyle(.white.opacity(0.72))
            if let warning = model.graphicsWarning {
                Label(warning, systemImage: "exclamationmark.triangle.fill")
                    .font(.caption).foregroundStyle(.orange)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    private var readiness: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(model.ready ? "Ready to play" : "Setup needed",
                  systemImage: model.ready ? "checkmark.seal.fill" : "wrench.and.screwdriver.fill")
                .font(.headline)
            if model.ready {
                DisclosureGroup("Everything required is built") { checkList }
                    .font(.callout)
            } else {
                checkList
            }
            if model.requiredChecks.prefix(4).contains(where: { !$0.ok }) {
                Button("Run setup") { model.setup() }.glassButton().disabled(model.busy)
                Text("About an hour the first time. Leave Apple's Game Porting Toolkit .dmg in Downloads.")
                    .font(.caption).foregroundStyle(.white.opacity(0.72))
            }
            if !model.hasLarpTables {
                Button("Write larp tables in Builds →") { model.page = .builds }
                    .buttonStyle(.plain)
                    .font(.caption)
                    .foregroundStyle(.orange)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    private var checkList: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(model.requiredChecks) { check in checkRow(check) }
            if !model.optionalChecks.isEmpty {
                Divider().padding(.vertical, 2)
                ForEach(model.optionalChecks) { check in checkRow(check) }
            }
        }
        .padding(.top, 4)
    }

    private func checkRow(_ check: Check) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: check.ok ? "checkmark.circle.fill"
                  : (check.required ? "xmark.circle.fill" : "info.circle.fill"))
                .foregroundStyle(check.ok ? .green : (check.required ? .red : .orange.opacity(0.85)))
            VStack(alignment: .leading, spacing: 1) {
                Text(check.id).font(.callout.weight(.medium))
                Text(check.detail).font(.caption).foregroundStyle(.white.opacity(0.72))
            }
        }
    }

    // MARK: - Picture Page

    private var picturePage: some View {
        VStack(alignment: .leading, spacing: 16) {
            pageHeader("Picture", subtitle: "Game folder, resolution, upscaling, ray tracing and display")
            gameSection
            graphicsSection
            qualitySection
            displaySection
        }
    }

    private var gameSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label("Game folder & saves", systemImage: "folder.fill").font(.headline)
            HStack {
                Text(model.gameDir.map { ($0 as NSString).abbreviatingWithTildeInPath } ?? "Not chosen yet")
                    .font(.callout).lineLimit(1).truncationMode(.middle)
                    .foregroundStyle(model.gameDir == nil ? .white.opacity(0.72) : .white)
                Spacer()
                Button("Choose…") { model.chooseGame() }.glassButton().disabled(model.busy)
            }
            HStack {
                Text("Saves live in this build's Wine prefix.").font(.caption).foregroundStyle(.white.opacity(0.72))
                Spacer()
                Button("Import save…") { model.importSave() }
                    .glassButton()
                    .disabled(model.saveProviderFolder == nil || model.busy)
                Button(model.backingUpSaves ? "Backing up…" : "Back up saves") { model.backupSaves() }
                    .glassButton()
                    .disabled(model.savesFolder == nil || model.activity == .playing || model.backingUpSaves)
                Button {
                    NSWorkspace.shared.open(model.backupFolder)
                } label: { Image(systemName: "folder") }
                    .glassButton()
                    .help("Open the backups folder")
                    .disabled(!FileManager.default.fileExists(atPath: model.backupFolder.path))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    private var graphicsSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("Resolution & MetalFX", systemImage: "display").font(.headline)
                Spacer()
                Menu(model.presetName ?? "Custom") {
                    ForEach(Graphics.presets) { preset in
                        Button("\(preset.id) — \(preset.detail)") { model.apply(preset) }
                    }
                }
                .menuStyle(.button)
                .glassButton()
                .fixedSize()
            }
            Picker("Console", selection: $model.console) {
                Text("Xbox Series S").tag("series-s")
                Text("Xbox Series X").tag("series-x")
            }
            .pickerStyle(.segmented)
            Picker("Game output", selection: $model.titleOutput) {
                ForEach(Graphics.outputs, id: \.self) { Text($0.replacingOccurrences(of: "x", with: "×")).tag($0) }
            }
            HStack {
                Text("Render scale")
                Slider(value: $model.renderScale, in: 0.5...1.0, step: 0.05)
                Text("\(Int((model.renderScale * 100).rounded()))%").monospacedDigit().frame(width: 40, alignment: .trailing)
            }
            Picker("MetalFX upscale to", selection: $model.upscale) {
                Text("Off").tag("off")
                ForEach(Graphics.upscales, id: \.self) { Text($0.replacingOccurrences(of: "x", with: "×")).tag($0) }
            }
            if model.upscale != "off" {
                HStack {
                    Text("MetalFX sharpen")
                    Slider(value: $model.metalFXSharpen, in: 0.0...0.5, step: 0.05)
                    Text(model.metalFXSharpen < 0.005 ? "Off" : String(format: "%.2f", model.metalFXSharpen))
                        .monospacedDigit()
                        .frame(width: 40, alignment: .trailing)
                }
            }
            Text("Scene \(model.sceneSize) → game \(model.titleOutput.replacingOccurrences(of: "x", with: "×"))"
                + (model.upscale == "off" ? "" : " → screen \(model.upscale.replacingOccurrences(of: "x", with: "×"))"))
                .font(.caption).foregroundStyle(.white.opacity(0.72))
            if let warning = model.graphicsWarning {
                Label(warning, systemImage: "exclamationmark.triangle.fill")
                    .font(.caption).foregroundStyle(.orange)
            }
        }
        .controlSize(.small)
        .disabled(model.busy)
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    private var qualitySection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label("Lighting & post-processing", systemImage: "sparkles").font(.headline)
            Toggle("Ray tracing", isOn: $model.rayTracing)
            Toggle("Ray-traced shadows", isOn: $model.rayShadows)
                .disabled(!model.rayTracing)
                .padding(.leading, 14)
            Toggle("Depth of field", isOn: $model.depthOfField)
            Text("Turning ray tracing off is faster but flatter; screen-space shadows stay when only ray-traced shadows are off.")
                .font(.caption).foregroundStyle(.white.opacity(0.72))
        }
        .toggleStyle(.switch)
        .controlSize(.small)
        .disabled(model.busy)
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    private var displaySection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label("Window & HUD", systemImage: "macwindow").font(.headline)
            Picker("Performance HUD", selection: $model.hudMode) {
                ForEach(HUDMode.allCases) { mode in Text(mode.label).tag(mode) }
            }
            .pickerStyle(.segmented)
            Toggle("Fullscreen on launch (MIX_FULLSCREEN=1)", isOn: $model.fullscreen)
            Toggle("macOS Game Mode", isOn: $model.gameMode)
        }
        .toggleStyle(.switch)
        .controlSize(.small)
        .disabled(model.busy)
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    // MARK: - Performance Page

    private var performancePage: some View {
        VStack(alignment: .leading, spacing: 16) {
            pageHeader("Performance", subtitle: "Memory budgets, larp comparison toggles and runtime options")
            memorySection
            compareSection
            runtimeOptionsSection
        }
    }

    private var memorySection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Memory & texture cache", systemImage: "memorychip").font(.headline)
            Picker("GPU memory budget", selection: $model.gpuBudgetMB) {
                Text("Launcher default").tag(0)
                ForEach(model.budgetChoices, id: \.self) { mb in
                    Text(mb == 11100 ? "10.8 GB (measured on 16 GB)" : String(format: "%.0f GB", Double(mb) / 1024)).tag(mb)
                }
            }
            Picker("Texture cache", selection: $model.textureCacheMB) {
                Text("Launcher default").tag(0)
                ForEach(model.textureChoices, id: \.self) { mb in
                    Text(mb == 6144 ? "6.0 GB (measured on 24 GB)" : String(format: "%.1f GB", Double(mb) / 1024)).tag(mb)
                }
            }
            Text("More memory keeps more of the world and sharper textures resident. On \(model.memoryGB) GB the choices stop at what the Mac can hold.")
                .font(.caption).foregroundStyle(.white.opacity(0.72))
        }
        .controlSize(.small)
        .disabled(model.busy)
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    private var compareSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label("Compare options (larp & streaming)", systemImage: "arrow.left.arrow.right").font(.headline)
            if !model.hasLarpTables {
                HStack {
                    Label("The larp tables are missing, so the larp switches do nothing.", systemImage: "exclamationmark.triangle.fill")
                        .font(.caption).foregroundStyle(.orange)
                    Spacer()
                    Button("Open Builds") { model.page = .builds }.glassButton().controlSize(.mini)
                }
            }
            Toggle("larp streamed textures (MIX_LARP_MIPS)", isOn: $model.larpMips)
            Toggle("larp lane pairs (cascade shadows)", isOn: $model.larpLanePairs)
            Toggle("larp rain height range", isOn: $model.larpRain)
            Divider()
            Toggle("Viewed mips only (less memory on 16 GB)", isOn: $model.viewedMips)
            Toggle("Fix mips a view names later", isOn: $model.viewedMipFix)
                .disabled(!model.viewedMips)
                .padding(.leading, 14)
            Text("The larp pieces are on by default; turn one off to compare. Viewed mips keeps only the texture levels the game shows, saving memory on 16 GB Macs.")
                .font(.caption).foregroundStyle(.white.opacity(0.72))
        }
        .toggleStyle(.switch)
        .controlSize(.small)
        .disabled(model.busy)
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    private var runtimeOptionsSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label("Runtime & extra switches", systemImage: "slider.horizontal.3").font(.headline)
            Toggle("Open live log in Terminal (MIX_LOG_WINDOW=1)", isOn: $model.logWindow)
            Toggle("Discord Rich Presence", isOn: $model.discordRPC)
            Toggle("Skip intro movies (Bink)", isOn: $model.skipBink)
            Toggle("Smooth frame pacing (cuts driving stutter on M4)", isOn: $model.smoothPacing)
            Toggle("Metal 2x Frame Generation (30+ FPS feel, crisp UI)", isOn: $model.frameGen)
            Toggle("TAA Ghosting Fix (MIX_GHOST_FIX=1)", isOn: $model.ghostFix)
            Toggle("Battery Saver / Eco mode (fewer wakeups & P-core boost)", isOn: $model.batterySaver)
            Toggle("Stall / freeze diagnostics (0% overhead)", isOn: $model.stallDiagnostics)
            Toggle("Rebuild the shader cache on this launch (slow)", isOn: $model.rebuildCache)
            DisclosureGroup("Extra switches") {
                TextEditor(text: $model.extra)
                    .font(.system(.callout, design: .monospaced))
                    .foregroundStyle(.white)
                    .frame(minHeight: 68)
                    .scrollContentBackground(.hidden)
                    .inputWell()
                if let validationError = model.extraValidationError {
                    Label(validationError, systemImage: "exclamationmark.triangle.fill")
                        .font(.caption).foregroundStyle(.orange)
                } else {
                    Text("One MIX_NAME=value a line. They win over every setting in the launcher.")
                        .font(.caption).foregroundStyle(.white.opacity(0.72))
                }
            }
        }
        .toggleStyle(.switch)
        .controlSize(.small)
        .disabled(model.busy)
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    // MARK: - Controls Page

    private var controlsPage: some View {
        VStack(alignment: .leading, spacing: 16) {
            pageHeader("Controls", subtitle: "DualSense (PS5), DualShock 4 (PS4), Xbox One / Series X|S, and Keyboard & Mouse")

            // Connected controllers (live via GameController framework)
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Label("Connected controllers", systemImage: "gamecontroller.fill").font(.headline)
                    Spacer()
                    Button("Refresh") { model.refreshControllers() }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                }
                if model.connectedPads.isEmpty {
                    HStack(spacing: 10) {
                        Image(systemName: "keyboard")
                            .foregroundStyle(.white.opacity(0.65))
                        Text("No controller detected right now. Pair a DualSense, DualShock 4 or Xbox pad over Bluetooth/USB, or play with Keyboard & Mouse.")
                            .font(.caption)
                            .foregroundStyle(.white.opacity(0.75))
                    }
                } else {
                    ForEach(model.connectedPads) { pad in
                        HStack(spacing: 10) {
                            Circle().fill(.green).frame(width: 8, height: 8)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(pad.name).font(.callout.weight(.medium))
                                Text(pad.category).font(.caption2).foregroundStyle(.white.opacity(0.65))
                            }
                            Spacer()
                            if let battery = pad.battery {
                                Text(battery)
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.white.opacity(0.75))
                            }
                        }
                        .padding(.vertical, 4)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .card()

            // Visual interactive preview & live tester of the detected or selected device
            ControllerPreviewCard(
                kind: model.resolvedVisualDevice,
                isAutoDetected: model.inputProfile == .auto,
                detectedName: model.connectedPads.first?.name,
                deadzone: model.stickDeadzone,
                paused: model.activity == .playing,
                accent: model.theme.accent,
                layer: $controlLayer
            )

            // Input profile & MIX_* controller switches
            VStack(alignment: .leading, spacing: 14) {
                Label("Input device & tuning", systemImage: "slider.horizontal.3").font(.headline)

                HStack {
                    Text("Input profile").font(.callout)
                    Spacer()
                    Picker("", selection: $model.inputProfile) {
                        ForEach(InputProfile.allCases) { p in
                            Text(p.title).tag(p)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 240)
                }

                if model.inputProfile.usesGamepad {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("Stick deadzone (MIX_STICK_DEADZONE)").font(.callout)
                            Spacer()
                            Text(String(format: "%.0f%%", model.stickDeadzone * 100))
                                .font(.callout.monospacedDigit())
                                .foregroundStyle(.white.opacity(0.8))
                        }
                        Slider(value: $model.stickDeadzone, in: 0.05...0.35, step: 0.01)
                            .tint(model.theme.accent)
                    }

                    Toggle("Controller vibration / rumble (MIX_PAD_RUMBLE)", isOn: $model.padRumble)
                        .toggleStyle(.switch).controlSize(.small)
                    Toggle("Single controller mode (MIX_ONE_PAD)", isOn: $model.onePad)
                        .toggleStyle(.switch).controlSize(.small)
                }

                Toggle("Re-focus input when returning to game window (MIX_INPUT_REFOCUS)", isOn: $model.inputRefocus)
                    .toggleStyle(.switch).controlSize(.small)
                Toggle("Latch held inputs across slow frames (MIX_INPUT_LATCH)", isOn: $model.inputLatch)
                    .toggleStyle(.switch).controlSize(.small)
            }
            .disabled(model.busy)
            .frame(maxWidth: .infinity, alignment: .leading)
            .card()

            // Dynamic button reference table for the chosen/detected device and active layer
            let device = model.resolvedVisualDevice
            VStack(alignment: .leading, spacing: 10) {
                Label("Button layout — \(device.title) (\(controlLayer.title))", systemImage: device.symbol).font(.headline)
                ForEach(Array(device.mappings(for: controlLayer).enumerated()), id: \.offset) { _, row in
                    HStack {
                        Text(row.action)
                            .font(.callout)
                            .foregroundStyle(.white.opacity(0.85))
                        Spacer()
                        Text(row.control)
                            .font(.callout.monospaced())
                            .foregroundStyle(.white)
                    }
                    .padding(.vertical, 2)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .card()
        }
    }

    // MARK: - Builds Page

    private var buildsPage: some View {
        VStack(alignment: .leading, spacing: 16) {
            pageHeader("Builds", subtitle: "Checkouts on this Mac, upstream updates, clean rebuilds and larp tables")

            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Label("Builds on this Mac", systemImage: "arrow.triangle.branch").font(.headline)
                    Spacer()
                    Button("Add folder…") { model.chooseRepo() }.glassButton().controlSize(.small).disabled(model.busy)
                }
                ForEach(model.checkouts) { checkout in
                    let active = checkout == model.currentCheckout
                    HStack {
                        Image(systemName: active ? "checkmark.circle.fill" : "circle")
                            .foregroundStyle(active ? model.theme.accent : .white.opacity(0.4))
                        VStack(alignment: .leading, spacing: 2) {
                            Text("\(checkout.name) · \(checkout.branch)").font(.callout.weight(.semibold))
                            Text((checkout.url.path as NSString).abbreviatingWithTildeInPath)
                                .font(.caption2).foregroundStyle(.white.opacity(0.65))
                                .lineLimit(1).truncationMode(.middle)
                        }
                        Spacer()
                        if !active {
                            Button("Use") { model.select(checkout.url) }.glassButton().controlSize(.small).disabled(model.busy)
                        }
                    }
                    .padding(10)
                    .background(active ? .white.opacity(0.12) : .black.opacity(0.18), in: RoundedRectangle(cornerRadius: 12))
                }
                HStack(spacing: 10) {
                    Button(model.updates ?? "Check for updates") { model.checkUpdates() }.glassButton()
                    Button("Update & rebuild") { model.update() }.glassButton(prominent: true).disabled(model.busy)
                    Button("Clean rebuild…") { confirmCleanRebuild = true }.glassButton().disabled(model.busy)
                }
                .controlSize(.small)
                Text("For a big change upstream, use Clean rebuild: a fresh clone beside this one, built from zero, with this build's game folder and saves.")
                    .font(.caption).foregroundStyle(.white.opacity(0.72))
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .card()

            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Label("larp tables", systemImage: "doc.badge.gearshape").font(.headline)
                    Spacer()
                    Text("\(Repo.larpTableCount()) of \(Repo.larpFiles.count)")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(model.hasLarpTables ? .green : .orange)
                }
                Text("Written from larp's source folder (the GIMZZY build). They hold the game's own code, so they stay in ~/Library/Caches/mixVI/larp, outside every build.")
                    .font(.caption).foregroundStyle(.white.opacity(0.75))
                if let src = model.larpSource {
                    Text("Last source: \((src as NSString).abbreviatingWithTildeInPath)")
                        .font(.caption2).foregroundStyle(.white.opacity(0.65))
                }
                HStack {
                    Button("Write larp tables…") { model.writeLarpTables() }
                        .glassButton(prominent: !model.hasLarpTables)
                        .disabled(model.busy)
                    Button("Reveal folder") { NSWorkspace.shared.open(Repo.larpDir) }
                        .glassButton()
                        .disabled(!FileManager.default.fileExists(atPath: Repo.larpDir.path))
                }
                .controlSize(.small)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .card()
        }
    }

    // MARK: - Runs Page

    private var runsPage: some View {
        VStack(alignment: .leading, spacing: 16) {
            pageHeader("Runs", subtitle: "Recorded sessions started from Play, with FPS and Metal memory peaks")
            if model.runs.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Label("No runs recorded yet", systemImage: "chart.xyaxis.line").font(.headline)
                    Text("Runs started from Play appear here with their numbers so you can compare builds and switches.")
                        .font(.callout).foregroundStyle(.white.opacity(0.75))
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .card()
            } else {
                ForEach(model.runs) { entry in
                    runRow(entry, isBest: entry.id == model.bestMedianRunID)
                }
            }
        }
    }

    private func runRow(_ entry: SavedRun, isBest: Bool) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 8) {
                        Text(entry.build).font(.callout.weight(.semibold))
                        if isBest {
                            Text("Best median")
                                .font(.caption2.weight(.bold))
                                .padding(.horizontal, 7).padding(.vertical, 2)
                                .background(model.theme.accent.opacity(0.35), in: Capsule())
                        }
                    }
                    Text(entry.date.formatted(date: .abbreviated, time: .shortened))
                        .font(.caption2).foregroundStyle(.white.opacity(0.65))
                }
                Spacer()
                HStack(spacing: 14) {
                    metricBadge("Median", entry.medianFPS.map { String(format: "%.1f fps", $0) } ?? "–")
                    metricBadge("Low 10%", entry.lowFPS.map { String(format: "%.1f fps", $0) } ?? "–")
                    metricBadge("Peak", (entry.peakDeviceMiB ?? entry.peakMiB).map { String(format: "%.1f GB", Double($0) / 1024) } ?? "–")
                }
            }
            if !entry.settings.isEmpty {
                Text(entry.settings.replacingOccurrences(of: "\n", with: " · "))
                    .font(.caption).foregroundStyle(.white.opacity(0.72))
                    .lineLimit(2)
            }
            HStack(spacing: 8) {
                if let s = entry.seconds {
                    Text("\(s / 60)m \(s % 60)s").font(.caption2).foregroundStyle(.white.opacity(0.65))
                }
                if entry.outOfMemory > 0 {
                    Text("OOM: \(entry.outOfMemory)").font(.caption2.weight(.semibold)).foregroundStyle(.red)
                }
                if entry.gpuErrors > 0 {
                    Text("GPU err: \(entry.gpuErrors)").font(.caption2.weight(.semibold)).foregroundStyle(.red)
                }
                Spacer()
                Button("Copy report") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(
                        entry.summary.report(mac: "\(model.chip), \(model.memoryGB) GB", settings: entry.settings),
                        forType: .string)
                    model.status = "Report copied"
                }.glassButton().controlSize(.mini)
                if FileManager.default.fileExists(atPath: entry.logPath) {
                    Button("Show log") {
                        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: entry.logPath)])
                    }.glassButton().controlSize(.mini)
                }
                Button {
                    model.deleteRun(entry)
                } label: { Image(systemName: "trash") }
                    .buttonStyle(.plain)
                    .foregroundStyle(.white.opacity(0.6))
                    .help("Remove from history")
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    private func metricBadge(_ title: String, _ value: String) -> some View {
        VStack(alignment: .trailing, spacing: 1) {
            Text(title).font(.caption2).foregroundStyle(.white.opacity(0.6))
            Text(value).font(.callout.weight(.semibold)).monospacedDigit()
        }
    }

    // MARK: - Caches Page

    private var cachesPage: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                pageHeader("Caches", subtitle: "Shared shader caches, DirectStorage SSD store and logs")
                Spacer()
                Button("Prepare shaders") { model.prewarmShaders() }
                    .glassButton().controlSize(.small).disabled(model.busy || !model.ready || model.extraValidationError != nil)
                Button(model.scanningCaches ? "Scanning…" : "Refresh sizes") { model.refreshCaches() }
                    .glassButton().controlSize(.small).disabled(model.scanningCaches)
            }
            ForEach(model.caches) { cache in
                HStack(alignment: .top, spacing: 12) {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text(cache.title).font(.headline)
                            Spacer()
                            Text(cache.formattedSize).font(.callout.weight(.semibold)).monospacedDigit()
                        }
                        Text(cache.detail).font(.caption).foregroundStyle(.white.opacity(0.75))
                        Text((cache.url.path as NSString).abbreviatingWithTildeInPath)
                            .font(.caption2).foregroundStyle(.white.opacity(0.55))
                    }
                    VStack(spacing: 6) {
                        Button("Show") { NSWorkspace.shared.activateFileViewerSelecting([cache.url]) }
                            .glassButton().controlSize(.small).disabled(!cache.exists)
                        Button("Trash") { model.trashCache(cache) }
                            .glassButton().controlSize(.small).disabled(!cache.exists || model.busy)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .card()
            }
            Text("The game must be closed to clear a cache. Items go to the Trash, so empty it to free disk space.")
                .font(.caption).foregroundStyle(.white.opacity(0.72))
        }
    }

    // MARK: - Look Page

    private var lookPage: some View {
        VStack(alignment: .leading, spacing: 16) {
            pageHeader("Look", subtitle: "Change the theme or use the game's own splash as backdrop")
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)], spacing: 12) {
                ForEach(LauncherTheme.allCases) { item in
                    let active = model.theme == item && !model.useSplash
                    Button {
                        model.useSplash = false
                        model.theme = item
                    } label: {
                        VStack(alignment: .leading, spacing: 8) {
                            LinearGradient(colors: [item.colors[0], item.colors[4], item.colors[8]],
                                           startPoint: .topLeading, endPoint: .bottomTrailing)
                                .frame(height: 54)
                                .clipShape(RoundedRectangle(cornerRadius: 12))
                                .overlay(alignment: .topTrailing) {
                                    if active {
                                        Image(systemName: "checkmark.circle.fill")
                                            .foregroundStyle(.white)
                                            .padding(6)
                                    }
                                }
                            Text(item.title).font(.callout.weight(.semibold))
                            Text(item.subtitle).font(.caption2).foregroundStyle(.white.opacity(0.72))
                        }
                        .padding(12)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(active ? .white.opacity(0.16) : .black.opacity(0.22),
                                    in: RoundedRectangle(cornerRadius: 16))
                        .overlay(RoundedRectangle(cornerRadius: 16)
                            .strokeBorder(active ? item.accent.opacity(0.85) : .white.opacity(0.12)))
                    }
                    .buttonStyle(.plain)
                }
            }
            .card()

            VStack(alignment: .leading, spacing: 8) {
                Toggle("Use game splash as window background (from your game folder)", isOn: $model.useSplash)
                    .toggleStyle(.switch)
                    .disabled(model.splashURL == nil)
                Text(model.splashURL == nil
                     ? "Choose your game folder in Picture first to enable xbs_splash.png as background."
                     : "Read directly from your game folder at runtime; never copied into the repository.")
                    .font(.caption).foregroundStyle(.white.opacity(0.72))
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .card()
        }
    }

    // MARK: - Shared Cards & Bottom Bar

    private func pageHeader(_ title: String, subtitle: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.title.weight(.bold))
            Text(subtitle).font(.caption).foregroundStyle(.white.opacity(0.75))
        }
    }

    private var liveCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label("Live", systemImage: "waveform.path.ecg").font(.headline)
                Spacer()
                if let last = model.live.last {
                    HStack(spacing: 6) {
                        Text(String(format: "%.1f fps · %.1f GB", last.fps, last.gib))
                            .font(.callout.weight(.semibold)).monospacedDigit()
                        if last.gpuErrors > 0 {
                            Text("\(last.gpuErrors) err")
                                .font(.caption2.weight(.semibold))
                                .padding(.horizontal, 6).padding(.vertical, 2)
                                .background(.red.opacity(0.8), in: Capsule())
                        }
                    }
                }
            }
            if model.live.isEmpty {
                Text("Waiting for the first frames…").font(.callout).foregroundStyle(.white.opacity(0.72))
            } else {
                Chart(model.live) { point in
                    AreaMark(x: .value("Sample", point.id), y: .value("fps", point.fps))
                        .foregroundStyle(.linearGradient(colors: [model.theme.accent.opacity(0.5), .clear], startPoint: .top, endPoint: .bottom))
                    LineMark(x: .value("Sample", point.id), y: .value("fps", point.fps))
                        .foregroundStyle(model.theme.accent)
                }
                .chartXAxis(.hidden)
                .chartYScale(domain: 0...max(30, (model.live.map(\.fps).max() ?? 30)))
                .frame(height: 90)
                Text("fps every 5 seconds, last 10 minutes").font(.caption).foregroundStyle(.white.opacity(0.72))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    private var memoryMeter: some View {
        let (name, color): (String, Color) = switch model.pressure {
        case 4: ("Memory critical", .red)
        case 2: ("Memory tight", .orange)
        default: ("Memory OK", .green)
        }
        return HStack(spacing: 6) {
            Circle().fill(color).frame(width: 8, height: 8)
            Text(name)
            if model.swapGiB >= 0.1 { Text(String(format: "· swap %.1f GB", model.swapGiB)) }
        }
        .font(.caption.weight(.medium))
        .foregroundStyle(.white)
        .help("macOS memory pressure. If it turns red while playing, close other apps or stop the game before the Mac freezes.")
    }

    private func lastRun(_ run: RunSummary) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label("Last run", systemImage: "chart.xyaxis.line").font(.headline)
                Spacer()
                if !model.runs.isEmpty {
                    Button("All runs →") { model.page = .runs }
                        .buttonStyle(.plain).font(.caption).foregroundStyle(.white.opacity(0.75))
                }
            }
            if run.samples == 0 {
                Text("No frames were recorded.").font(.callout).foregroundStyle(.white.opacity(0.72))
            } else {
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 4) {
                    stat("Median", run.medianFPS.map { String(format: "%.1f fps", $0) })
                    stat("Low 10%", run.lowFPS.map { String(format: "%.1f fps", $0) })
                    if let devicePeak = run.peakDeviceMiB {
                        stat("Metal device peak", String(format: "%.1f GB", Double(devicePeak) / 1024))
                    }
                    stat("Wrapped peak", run.peakMiB.map { String(format: "%.1f GB", Double($0) / 1024) })
                    stat("Played", run.seconds.map { "\($0 / 60) min \($0 % 60) s" })
                    stat("Out of memory", run.outOfMemory == 0 ? "none" : "\(run.outOfMemory)",
                         highlight: run.outOfMemory > 0 ? .red : nil)
                    stat("GPU errors", run.gpuErrors == 0 ? "none" : "\(run.gpuErrors)",
                         highlight: run.gpuErrors > 0 ? .red : nil)
                    Divider().gridCellColumns(2)
                    stat("Scene", run.renderSize?.replacingOccurrences(of: "x", with: "×"))
                    stat("Game output", run.outputSize?.replacingOccurrences(of: "x", with: "×"))
                    stat("Screen", run.drawable?.replacingOccurrences(of: "x", with: "×"))
                    stat("GPU budget", run.gpuBudgetMiB.map { "\($0) MiB" })
                    stat("Working set", run.workingSetMiB.map { "\($0) MiB" })
                    stat("Texture cache", run.textureCacheMiB.map { "\($0) MiB" })
                    stat("Full-res copies", run.fullCopiesMiB.map { "\($0) MiB" })
                }
                .font(.callout)
            }
            HStack {
                Button("Copy report") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(
                        run.report(mac: "\(model.chip), \(model.memoryGB) GB", settings: model.lastSettings),
                        forType: .string)
                    model.status = "Report copied"
                }
                .glassButton()
                if let log = model.lastLog {
                    Button("Show log") { NSWorkspace.shared.activateFileViewerSelecting([log]) }.glassButton()
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    private func stat(_ name: String, _ value: String?, highlight: Color? = nil) -> some View {
        GridRow {
            Text(name).foregroundStyle(.white.opacity(0.72))
            Text(value ?? "–")
                .monospacedDigit()
                .foregroundStyle(highlight ?? .white)
        }
    }

    private var outputCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 10) {
                Label("Output", systemImage: "terminal").font(.headline)
                Spacer()
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(model.output, forType: .string)
                    model.status = "Output copied"
                } label: { Image(systemName: "doc.on.doc") }
                    .buttonStyle(.plain)
                    .help("Copy output")
                    .disabled(model.output.isEmpty)
                Button {
                    model.clearOutput()
                } label: { Image(systemName: "trash") }
                    .buttonStyle(.plain)
                    .help("Clear output")
                    .disabled(model.output.isEmpty)
                Button { showOutput = false } label: { Image(systemName: "xmark") }
                    .buttonStyle(.plain)
                    .help("Hide output")
            }
            ScrollViewReader { proxy in
                ScrollView {
                    Text(model.output.isEmpty ? "Nothing yet." : model.output)
                        .font(.system(.caption2, design: .monospaced))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    Color.clear.frame(height: 1).id("end")
                }
                .frame(height: 140)
                .onChange(of: model.output) { _, _ in proxy.scrollTo("end", anchor: .bottom) }
            }
        }
        .card()
    }

    private func bottomBar(compact: Bool) -> some View {
        HStack(spacing: 12) {
            Button {
                showOutput.toggle()
            } label: {
                Image(systemName: showOutput ? "terminal.fill" : "terminal")
            }
            .glassButton()
            .help(showOutput ? "Hide output" : "Show output")

            VStack(alignment: .leading, spacing: 2) {
                Text(model.status.isEmpty ? "Ready" : model.status).font(.callout).foregroundStyle(.white).lineLimit(1)
                memoryMeter
            }
            .layoutPriority(-1)
            Spacer(minLength: 0)
            if model.busy {
                ProgressView().controlSize(.small).tint(.white)
                Button(model.activity == .playing ? "Stop game" : "Stop") { model.stop() }
                    .glassButton()
                    .controlSize(.large)
            } else {
                Button {
                    model.play()
                } label: {
                    Label("Play", systemImage: "play.fill")
                        .font(.title3.weight(.bold))
                        .padding(.horizontal, compact ? 8 : 18)
                }
                .glassButton(prominent: true)
                .controlSize(.extraLarge)
                .keyboardShortcut(.defaultAction)
                .disabled(!model.ready || model.extraValidationError != nil)
            }
        }
        .padding(compact ? -4 : 0)
        .card(30)
    }
}
