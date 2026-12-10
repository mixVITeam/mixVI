// The launcher's state: what setup.sh produced, the game folder in
// mix.toml, the switches chosen in the window, themes, run history,
// cache management, larp table generation, and the jobs it starts.
// It runs the repository's own scripts and builds nothing itself.
import AppKit
import Foundation
import GameController
import SwiftUI
import UniformTypeIdentifiers

struct LauncherError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

/// Top-level pages in the launcher's navigation rail.
enum AppPage: String, CaseIterable, Identifiable {
    case home
    case picture
    case performance
    case controls
    case builds
    case runs
    case caches
    case look

    var id: String { rawValue }

    var title: String {
        switch self {
        case .home: "Home"
        case .picture: "Picture"
        case .performance: "Performance"
        case .controls: "Controls"
        case .builds: "Builds"
        case .runs: "Runs"
        case .caches: "Caches"
        case .look: "Look"
        }
    }

    var symbol: String {
        switch self {
        case .home: "house.fill"
        case .picture: "display"
        case .performance: "gauge.with.dots.needle.67percent"
        case .controls: "gamecontroller.fill"
        case .builds: "hammer.fill"
        case .runs: "chart.xyaxis.line"
        case .caches: "internaldrive.fill"
        case .look: "paintpalette.fill"
        }
    }
}

/// Gameplay control context layer shown in the Controls preview and layout table.
enum ControlLayer: String, CaseIterable, Identifiable {
    case onFoot
    case driving

    var id: String { rawValue }

    var title: String {
        switch self {
        case .onFoot: "On foot"
        case .driving: "Driving"
        }
    }
}

/// Visual hardware device rendered in the Launcher's Controls preview.
enum ControllerVisualKind: String, CaseIterable, Identifiable {
    case xboxSeries
    case xboxOne
    case dualsense
    case dualshock4
    case keyboardMouse

    var id: String { rawValue }

    var title: String {
        switch self {
        case .xboxSeries: "Xbox Series X|S"
        case .xboxOne: "Xbox One"
        case .dualsense: "PlayStation DualSense (PS5)"
        case .dualshock4: "PlayStation DualShock 4 (PS4)"
        case .keyboardMouse: "Keyboard & Mouse"
        }
    }

    var subtitle: String {
        switch self {
        case .xboxSeries: "Asymmetric sticks · Hybrid D-Pad · Share button"
        case .xboxOne: "Asymmetric sticks · Classic cross D-Pad"
        case .dualsense: "Symmetric sticks · Touchpad & blue light strips"
        case .dualshock4: "Symmetric sticks · Top lightbar · DualShock layout"
        case .keyboardMouse: "Native WASD + Mouse capture + Auto On-Foot / Driving layers"
        }
    }

    var symbol: String {
        switch self {
        case .keyboardMouse: "keyboard.fill"
        default: "gamecontroller.fill"
        }
    }

    func mappings(for layer: ControlLayer) -> [(action: String, control: String)] {
        switch (self, layer) {
        case (.dualsense, .onFoot), (.dualshock4, .onFoot):
            let share = self == .dualsense ? "Create" : "Share"
            return [
                ("Sprint / Climb (hold/tap)", "✕ (A)"),
                ("Reload / Melee", "○ (B)"),
                ("Jump / Vault", "□ (X)"),
                ("Enter / Exit Vehicle", "△ (Y)"),
                ("Weapon Wheel / Aim", "L1 / L2"),
                ("Cover / Fire / Punch", "R1 / R2"),
                ("Move / Look · Crouch / Back", "LS / RS · L3 / R3"),
                ("Phone / Interact / Pause", "D-Pad Up / D-Pad Right / Options · \(share)"),
            ]
        case (.dualsense, .driving), (.dualshock4, .driving):
            let share = self == .dualsense ? "Create" : "Share"
            return [
                ("Throttle / Brake & Reverse", "R2 / L2"),
                ("Steer / Lean / Pitch", "LS Left-Right / LS Up-Down"),
                ("Handbrake / Headlights", "R1 / D-Pad Right"),
                ("Drive-by Aim & Fire", "L1 / R1"),
                ("Radio / Horn", "D-Pad Left / L3"),
                ("Switch Weapon", "□ (X)"),
                ("Exit Vehicle / Cinematic", "△ (Y) / ○ (B)"),
                ("Pause Map / Camera View", "Options / \(share)"),
            ]
        case (.xboxSeries, .onFoot), (.xboxOne, .onFoot):
            let center = self == .xboxSeries ? "View / Share / Menu" : "View / Menu"
            return [
                ("Sprint / Confirm", "A"),
                ("Reload / Melee", "B"),
                ("Jump / Vault", "X"),
                ("Enter / Exit Vehicle", "Y"),
                ("Weapon Wheel / Aim", "LB / LT"),
                ("Cover / Fire / Punch", "RB / RT"),
                ("Move / Look · Crouch / Back", "LS / RS · LS Click / RS Click"),
                ("Phone / Interact / System", "D-Pad Up / Right · \(center)"),
            ]
        case (.xboxSeries, .driving), (.xboxOne, .driving):
            let center = self == .xboxSeries ? "View / Share / Menu" : "View / Menu"
            return [
                ("Throttle / Brake & Reverse", "RT / LT"),
                ("Steer / Lean / Pitch", "LS Left-Right / LS Up-Down"),
                ("Handbrake / Headlights", "RB / D-Pad Right"),
                ("Drive-by Aim & Fire", "LB / RB"),
                ("Radio / Horn", "D-Pad Left / LS Click"),
                ("Switch Weapon", "X"),
                ("Exit Vehicle / Cinematic", "Y / B"),
                ("Pause Map / Camera View", center),
            ]
        case (.keyboardMouse, .onFoot):
            return [
                ("Move / Strafe", "W A S D"),
                ("Look / Aim / Fire", "Mouse / Right Click / Left Click"),
                ("Sprint / Jump / Reload", "Shift / Space / R"),
                ("Enter or Leave Vehicle", "F"),
                ("Interact / Cover / Wheel", "E / Q / Tab"),
                ("Crouch / Look Behind / Camera", "Ctrl / C / V"),
                ("Phone & Menus", "Arrows / Enter / Backspace"),
                ("Pause Map / Resync Layer", "Esc or P / ` (Backtick)"),
            ]
        case (.keyboardMouse, .driving):
            return [
                ("Throttle / Brake & Reverse", "W / S"),
                ("Steer Left / Right", "A / D"),
                ("Handbrake / Lean & Pitch", "Space / Shift & Ctrl"),
                ("Drive-by Aim & Fire", "Left & Right Click"),
                ("Horn / Radio / Headlights", "E / Q / H"),
                ("Enter / Leave Vehicle", "F"),
                ("Camera / Menus", "V / Arrows / Enter"),
                ("Pause Map / Resync Layer", "Esc or P / ` (Backtick)"),
            ]
        }
    }
}

/// Preferred input profile shown in the Controls page and forwarded via MIX_* switches.
enum InputProfile: String, CaseIterable, Identifiable {
    case auto
    case dualsense
    case dualshock4
    case xboxSeries
    case xboxOne
    case keyboardMouse

    var id: String { rawValue }

    var title: String {
        switch self {
        case .auto: "Auto-detect (Recommended)"
        case .dualsense: "PlayStation DualSense (PS5)"
        case .dualshock4: "PlayStation DualShock 4 (PS4)"
        case .xboxSeries: "Xbox Series X|S"
        case .xboxOne: "Xbox One"
        case .keyboardMouse: "Keyboard & Mouse"
        }
    }

    var symbol: String {
        switch self {
        case .keyboardMouse: "keyboard.fill"
        default: "gamecontroller.fill"
        }
    }

    var usesGamepad: Bool { self != .keyboardMouse }

    var mappings: [(action: String, control: String)] {
        mappings(for: .onFoot)
    }

    func mappings(for layer: ControlLayer) -> [(action: String, control: String)] {
        switch self {
        case .dualsense: ControllerVisualKind.dualsense.mappings(for: layer)
        case .dualshock4: ControllerVisualKind.dualshock4.mappings(for: layer)
        case .xboxSeries, .auto: ControllerVisualKind.xboxSeries.mappings(for: layer)
        case .xboxOne: ControllerVisualKind.xboxOne.mappings(for: layer)
        case .keyboardMouse: ControllerVisualKind.keyboardMouse.mappings(for: layer)
        }
    }
}

/// Snapshot of a connected macOS GameController device.
struct ConnectedPad: Identifiable {
    let id: String
    let name: String
    let category: String
    let battery: String?
}

/// Selectable visual themes for the launcher backdrop.
enum LauncherTheme: String, CaseIterable, Identifiable {
    case sunset
    case molten
    case ocean
    case carbon

    var id: String { rawValue }

    var title: String {
        switch self {
        case .sunset: "Vice Sunset"
        case .molten: "Molten Grid"
        case .ocean: "Midnight Ocean"
        case .carbon: "Carbon Slate"
        }
    }

    var subtitle: String {
        switch self {
        case .sunset: "Warm dusk violet, magenta horizon and gold"
        case .molten: "Charcoal sky, molten sun, red grid"
        case .ocean: "Deep indigo, teal currents and cool glass"
        case .carbon: "Quiet dark graphite for maximum contrast"
        }
    }

    var colors: [Color] {
        switch self {
        case .sunset:
            return [
                Color(red: 0.16, green: 0.05, blue: 0.32), Color(red: 0.55, green: 0.12, blue: 0.48), Color(red: 0.98, green: 0.36, blue: 0.45),
                Color(red: 0.08, green: 0.12, blue: 0.38), Color(red: 0.85, green: 0.25, blue: 0.50), Color(red: 1.0, green: 0.58, blue: 0.32),
                Color(red: 0.02, green: 0.30, blue: 0.45), Color(red: 0.10, green: 0.62, blue: 0.70), Color(red: 1.0, green: 0.78, blue: 0.42),
            ]
        case .molten:
            return [
                Color(red: 0.08, green: 0.07, blue: 0.09), Color(red: 0.20, green: 0.07, blue: 0.09), Color(red: 0.42, green: 0.10, blue: 0.11),
                Color(red: 0.09, green: 0.08, blue: 0.10), Color(red: 0.65, green: 0.14, blue: 0.12), Color(red: 0.95, green: 0.42, blue: 0.16),
                Color(red: 0.06, green: 0.05, blue: 0.07), Color(red: 0.28, green: 0.06, blue: 0.08), Color(red: 0.78, green: 0.22, blue: 0.14),
            ]
        case .ocean:
            return [
                Color(red: 0.04, green: 0.08, blue: 0.22), Color(red: 0.06, green: 0.18, blue: 0.38), Color(red: 0.10, green: 0.36, blue: 0.54),
                Color(red: 0.03, green: 0.14, blue: 0.30), Color(red: 0.06, green: 0.32, blue: 0.48), Color(red: 0.12, green: 0.55, blue: 0.64),
                Color(red: 0.02, green: 0.09, blue: 0.18), Color(red: 0.04, green: 0.24, blue: 0.36), Color(red: 0.16, green: 0.48, blue: 0.58),
            ]
        case .carbon:
            return [
                Color(red: 0.07, green: 0.07, blue: 0.09), Color(red: 0.11, green: 0.12, blue: 0.15), Color(red: 0.15, green: 0.16, blue: 0.20),
                Color(red: 0.08, green: 0.09, blue: 0.11), Color(red: 0.13, green: 0.14, blue: 0.18), Color(red: 0.17, green: 0.18, blue: 0.22),
                Color(red: 0.05, green: 0.06, blue: 0.08), Color(red: 0.10, green: 0.11, blue: 0.14), Color(red: 0.13, green: 0.14, blue: 0.17),
            ]
        }
    }

    var accent: Color {
        switch self {
        case .sunset: .pink
        case .molten: .orange
        case .ocean: .cyan
        case .carbon: .white
        }
    }
}

/// A mixVI checkout the game can be started from: the main one, a worktree
/// with someone's fix on it, or a folder added by hand.
struct Checkout: Identifiable, Hashable {
    let url: URL
    let branch: String
    var id: String { url.path }
    var name: String { url.lastPathComponent }
}

struct Check: Identifiable {
    let id: String
    let ok: Bool
    let detail: String
    var required: Bool = true
}

enum HUDMode: String, CaseIterable, Identifiable {
    case overlay
    case apple
    case off

    var id: String { rawValue }

    var label: String {
        switch self {
        case .overlay: "mixVI HUD"
        case .apple: "Apple Metal HUD"
        case .off: "Off"
        }
    }
}

/// A cache directory managed from the Caches page.
struct CacheFolder: Identifiable {
    let id: String
    let title: String
    let detail: String
    let url: URL
    let bytes: UInt64
    let exists: Bool

    var formattedSize: String {
        guard exists else { return "Empty" }
        return ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file)
    }
}

/// A persisted run entry shown in the Runs page.
struct SavedRun: Identifiable, Codable {
    let id: UUID
    let date: Date
    let build: String
    let settings: String
    let logPath: String
    let samples: Int
    let medianFPS: Double?
    let lowFPS: Double?
    let peakMiB: Int?
    let peakDeviceMiB: Int?
    let seconds: Int?
    let outOfMemory: Int
    let gpuErrors: Int

    var summary: RunSummary {
        RunSummary(
            samples: samples, medianFPS: medianFPS, lowFPS: lowFPS,
            peakMiB: peakMiB, peakDeviceMiB: peakDeviceMiB,
            outOfMemory: outOfMemory, gpuErrors: gpuErrors, seconds: seconds)
    }
}

enum RunsStore {
    static var storeURL: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/mixVI/runs.json")
    }

    static func load() -> [SavedRun] {
        guard let data = try? Data(contentsOf: storeURL),
              let decoded = try? JSONDecoder().decode([SavedRun].self, from: data)
        else { return [] }
        return decoded
    }

    static func save(_ runs: [SavedRun]) {
        let dir = storeURL.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        if let data = try? JSONEncoder().encode(Array(runs.prefix(50))) {
            try? data.write(to: storeURL, options: .atomic)
        }
    }
}

enum Repo {
    static let larpFiles = ["code-patches.txt", "mips-table.rs", "pager-table.rs", "rain-table.rs"]

    static var cacheRoot: URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Caches/mixVI")
    }

    static var larpDir: URL {
        cacheRoot.appendingPathComponent("larp")
    }

    static func larpTableCount() -> Int {
        let fm = FileManager.default
        return larpFiles.filter { fm.fileExists(atPath: larpDir.appendingPathComponent($0).path) }.count
    }

    static func isRoot(_ url: URL) -> Bool {
        FileManager.default.isExecutableFile(
            atPath: url.appendingPathComponent("tools/macos/play-main-mac.sh").path)
    }

    /// MIXVI_ROOT, then the folder chosen last time, then the checkout the app
    /// was built into (`<root>/target`), or a sibling `src/` checkout.
    static func locate() -> URL? {
        if let env = ProcessInfo.processInfo.environment["MIXVI_ROOT"] {
            let url = URL(fileURLWithPath: env)
            if isRoot(url) { return url }
        }
        // The checkout chosen in the window wins over the one the app was built in.
        if let saved = UserDefaults.standard.string(forKey: "repoRoot") {
            let url = URL(fileURLWithPath: saved)
            if isRoot(url) { return url }
        }
        let bundleDir = Bundle.main.bundleURL.deletingLastPathComponent()
        let candidates = [
            bundleDir.deletingLastPathComponent(),
            bundleDir,
            bundleDir.appendingPathComponent("src"),
        ]
        for candidate in candidates where isRoot(candidate) {
            return candidate
        }
        return nil
    }

    /// The checkouts the window offers: every git worktree of the current
    /// one (`git worktree list`), and the folders added by hand.
    static func checkouts(from root: URL?) -> [Checkout] {
        var found: [Checkout] = []
        if let root {
            var path: String?
            for line in Mac.capture("/usr/bin/git", ["worktree", "list", "--porcelain"], in: root).components(separatedBy: "\n") {
                if line.hasPrefix("worktree ") {
                    path = String(line.dropFirst("worktree ".count))
                } else if line.hasPrefix("branch "), let p = path {
                    let branch = line.dropFirst("branch refs/heads/".count)
                    found.append(Checkout(url: URL(fileURLWithPath: p), branch: String(branch)))
                    path = nil
                } else if line == "detached", let p = path {
                    found.append(Checkout(url: URL(fileURLWithPath: p), branch: "detached"))
                    path = nil
                }
            }
        }
        for extra in UserDefaults.standard.stringArray(forKey: "extraRoots") ?? [] {
            let url = URL(fileURLWithPath: extra)
            guard !found.contains(where: { $0.url.standardizedFileURL == url.standardizedFileURL }) else { continue }
            let branch = Mac.capture("/usr/bin/git", ["branch", "--show-current"], in: url)
            found.append(Checkout(url: url, branch: branch.isEmpty ? "?" : branch))
        }
        if let root, !found.contains(where: { $0.url.standardizedFileURL == root.standardizedFileURL }) {
            let branch = Mac.capture("/usr/bin/git", ["branch", "--show-current"], in: root)
            found.insert(Checkout(url: root, branch: branch.isEmpty ? "detached" : branch), at: 0)
        }
        return found.filter { isRoot($0.url) }
    }

    /// The checks the window lists, in the order setup.sh makes things,
    /// followed by optional runtime accelerators (larp tables, DirectStorage).
    static func checks(root: URL, gameDir: String?) -> [Check] {
        let fm = FileManager.default
        func has(_ path: String) -> Bool { fm.fileExists(atPath: root.appendingPathComponent(path).path) }
        let wine = "target/wine-cx"
        var list = [
            Check(id: "Wine", ok: fm.isExecutableFile(atPath: root.appendingPathComponent("\(wine)/bin/wine").path),
                  detail: "CrossOver Wine built by setup.sh"),
            Check(id: "D3DMetal", ok: has("\(wine)/lib/external/D3DMetal.framework"),
                  detail: "from Apple's Game Porting Toolkit"),
            Check(id: "Mix", ok: has("target/x86_64-pc-windows-gnullvm/release/mix.exe"),
                  detail: "the runtime, built by setup.sh"),
            Check(id: "Metal bridge",
                  ok: has("target/metal/x86_64-unix/mix_metal.so")
                      && has("target/metal/x86_64-windows/mix_metal.dll"),
                  detail: "built by tools/macos/metal-bridge.sh"),
        ]
        let exe = gameDir.map { URL(fileURLWithPath: $0).appendingPathComponent(GameDir.exe).path }
        list.append(Check(id: "Game", ok: exe.map(fm.fileExists(atPath:)) ?? false,
                          detail: gameDir == nil ? "choose your game folder"
                              : "\(GameDir.exe) in the chosen folder"))

        let larpCount = larpTableCount()
        list.append(Check(
            id: "larp tables",
            ok: larpCount == larpFiles.count,
            detail: larpCount == larpFiles.count
                ? "all 4 tables in ~/Library/Caches/mixVI/larp"
                : "\(larpCount) of \(larpFiles.count): write them from the larp source in Builds",
            required: false))

        let dstorage = cacheRoot.appendingPathComponent("dstorage-store")
        let hasDStorage = fm.fileExists(atPath: dstorage.path)
        list.append(Check(
            id: "DirectStorage SSD cache",
            ok: hasDStorage,
            detail: hasDStorage ? "active in ~/Library/Caches/mixVI/dstorage-store"
                : "created automatically on first launch when ≥ 24 GB free",
            required: false))

        return list
    }

    static func directorySize(_ url: URL) -> UInt64 {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: url, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey],
            options: [.skipsHiddenFiles])
        else { return 0 }
        var total: UInt64 = 0
        for case let fileURL as URL in enumerator {
            if let values = try? fileURL.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]),
               values.isRegularFile == true, let size = values.fileSize {
                total += UInt64(size)
            }
        }
        return total
    }

    static func cacheFolders(logDir: URL) -> [CacheFolder] {
        let fm = FileManager.default
        let specs: [(String, String, String, URL)] = [
            ("shaders", "Shader & pipeline cache",
             "Shared by every build. Without it the next launch prepares shaders again (~11–20 min).",
             cacheRoot.appendingPathComponent("Radicle")),
            ("dstorage", "DirectStorage store",
             "Finished SSD reads kept locally so replayed routes load much faster.",
             cacheRoot.appendingPathComponent("dstorage-store")),
            ("larp", "larp tables",
             "Generated from the GIMZZY larp source; kept outside every git checkout.",
             larpDir),
            ("logs", "Launcher logs",
             "Play, setup and update logs written by the launcher.",
             logDir),
        ]
        return specs.map { id, title, detail, url in
            let exists = fm.fileExists(atPath: url.path)
            let bytes = exists ? directorySize(url) : 0
            return CacheFolder(id: id, title: title, detail: detail, url: url, bytes: bytes, exists: exists)
        }
    }
}

/// `game_dir` in mix.toml, which holds a Wine path (`Z:\Users\...`).
enum GameDir {
    static let exe = "game_scarlett_master.exe"

    static func read(config: URL) -> String? {
        guard let text = try? String(contentsOf: config, encoding: .utf8) else { return nil }
        for line in text.components(separatedBy: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard trimmed.hasPrefix("game_dir"), let eq = trimmed.firstIndex(of: "=") else { continue }
            var value = trimmed[trimmed.index(after: eq)...].trimmingCharacters(in: .whitespaces)
            if value.count >= 2, let quote = value.first, quote == "'" || quote == "\"", value.last == quote {
                value = String(value.dropFirst().dropLast())
            }
            return unixPath(value)
        }
        return nil
    }

    static func unixPath(_ wine: String) -> String {
        var path = wine
        if path.uppercased().hasPrefix("Z:") { path.removeFirst(2) }
        return path.replacingOccurrences(of: "\\", with: "/")
    }

    static func winePath(_ unix: String) -> String {
        "Z:" + unix.replacingOccurrences(of: "/", with: "\\")
    }

    /// Replaces the `game_dir` line, or adds one under `[paths]`. A missing
    /// mix.toml starts from mix.example.toml, as setup.sh does.
    static func write(_ unix: String, config: URL, example: URL) throws {
        guard !unix.contains("'"), !unix.contains("\n") else {
            throw LauncherError("mix.toml cannot hold a folder path with a quote or a line break in it.")
        }
        let text = try (try? String(contentsOf: config, encoding: .utf8))
            ?? String(contentsOf: example, encoding: .utf8)
        try updated(text, unix: unix).write(to: config, atomically: true, encoding: .utf8)
    }

    static func updated(_ text: String, unix: String) -> String {
        let line = "game_dir = '\(winePath(unix))'"
        var lines = text.components(separatedBy: "\n")
        if let i = lines.firstIndex(where: { $0.trimmingCharacters(in: .whitespaces).hasPrefix("game_dir") }) {
            lines[i] = line
        } else if let i = lines.firstIndex(where: { $0.trimmingCharacters(in: .whitespaces) == "[paths]" }) {
            lines.insert(line, at: i + 1)
        } else {
            lines.insert(contentsOf: ["[paths]", line, ""], at: 0)
        }
        return lines.joined(separator: "\n")
    }
}

/// What a play log says about the run, from the lines the runtime already prints.
struct RunSummary {
    var samples = 0
    var medianFPS: Double?
    var lowFPS: Double?
    var peakMiB: Int?
    var peakDeviceMiB: Int?
    var outOfMemory = 0
    var gpuErrors = 0
    var seconds: Int?
    // The memory and picture settings the run reported, whoever chose them.
    var textureCacheMiB: Int?
    var fullCopiesMiB: Int?
    var gpuBudgetMiB: Int?
    var workingSetMiB: Int?
    var renderSize: String?
    var outputSize: String?
    var drawable: String?

    static func parse(_ raw: String) -> RunSummary {
        let text = raw.replacingOccurrences(of: "\u{1B}\\[[0-9;]*m", with: "", options: .regularExpression)
        var fps: [Double] = []
        var peak: Int?
        var peakDevice: Int?
        var first: Date?
        var last: Date?
        var summary = RunSummary()
        let stamp = ISO8601DateFormatter()
        stamp.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        for line in text.components(separatedBy: "\n") {
            if line.contains("OutOfMemory") { summary.outOfMemory += 1 }
            if line.contains("(MIX_METAL_TEXTURE_CACHE_MB)") {
                summary.textureCacheMiB = field("total_mib", in: line).flatMap(Int.init)
            }
            if let value = field("full_mib", in: line).flatMap(Int.init) { summary.fullCopiesMiB = value }
            if let value = field("budget_mib", in: line).flatMap(Int.init) { summary.gpuBudgetMiB = value }
            if let value = field("working_set_mib", in: line).flatMap(Int.init) { summary.workingSetMiB = value }
            if summary.renderSize == nil, line.contains("resolution: render scale"),
               let match = line.range(of: #"(\d+x\d+) render.* for the (\d+x\d+) output"#, options: .regularExpression) {
                let sizes = line[match].split(separator: " ").map(String.init)
                    .filter { $0.range(of: "^[0-9]+x[0-9]+$", options: .regularExpression) != nil }
                if sizes.count >= 2 { summary.renderSize = sizes[0]; summary.outputSize = sizes[1] }
            }
            guard line.contains("metal frame summary"),
                  let frameFPS = field("fps", in: line).flatMap(Double.init) else { continue }
            if summary.drawable == nil { summary.drawable = field("drawable", in: line) }
            fps.append(frameFPS)
            if let value = field("wrapped_mib", in: line).flatMap(Int.init) { peak = max(peak ?? 0, value) }
            if let value = field("device_mib", in: line).flatMap(Int.init) { peakDevice = max(peakDevice ?? 0, value) }
            if let value = field("gpu_errors", in: line).flatMap(Int.init) { summary.gpuErrors = max(summary.gpuErrors, value) }
            if let token = line.split(separator: " ").first, let date = stamp.date(from: String(token)) {
                first = first ?? date
                last = date
            }
        }
        summary.samples = fps.count
        if !fps.isEmpty {
            let sorted = fps.sorted()
            summary.medianFPS = sorted[sorted.count / 2]
            summary.lowFPS = sorted[sorted.count / 10]
        }
        summary.peakMiB = peak
        summary.peakDeviceMiB = peakDevice
        if let first, let last { summary.seconds = Int(last.timeIntervalSince(first)) }
        return summary
    }

    /// A short plain-text report, to paste into a chat or an issue.
    func report(mac: String, settings: String?) -> String {
        func mb(_ v: Int?) -> String { v.map { "\($0) MiB" } ?? "–" }
        var lines = ["mixVI run on \(mac)"]
        if let settings { lines.append(settings) }
        if let renderSize, let outputSize {
            lines.append("Picture: \(renderSize) scene → \(outputSize) game" + (drawable.map { " → \($0) screen" } ?? ""))
        }
        lines.append(String(format: "FPS: median %.1f, low 10%% %.1f over %d s",
                            medianFPS ?? 0, lowFPS ?? 0, seconds ?? 0))
        let peakDetail = peakDeviceMiB.map { "device peak \($0) MiB, wrapped peak \(mb(peakMiB))" }
            ?? "wrapped peak \(mb(peakMiB))"
        lines.append("GPU memory: \(peakDetail), budget \(mb(gpuBudgetMiB)) of a \(mb(workingSetMiB)) working set")
        lines.append("Texture cache: \(mb(textureCacheMiB))"
                     + (fullCopiesMiB.map { ", \($0) MiB for speculative full-res copies" } ?? ""))
        lines.append("Errors: OOM \(outOfMemory == 0 ? "none" : String(outOfMemory)), GPU \(gpuErrors == 0 ? "none" : String(gpuErrors))")
        return lines.joined(separator: "\n")
    }

    static func field(_ name: String, in line: String) -> String? {
        guard let range = line.range(of: " \(name)=") else { return nil }
        return String(line[range.upperBound...].prefix { !$0.isWhitespace })
    }
}

enum Mac {
    static var memoryGB: Int { Int((Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824).rounded()) }

    static var chip: String {
        var size = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        guard size > 0 else { return "Mac" }
        var buffer = [CChar](repeating: 0, count: size)
        sysctlbyname("machdep.cpu.brand_string", &buffer, &size, nil, 0)
        return String(cString: buffer)
    }

    /// The kernel's memory pressure: 1 normal, 2 warning, 4 critical.
    static var pressureLevel: Int {
        var level: Int32 = 1
        var size = MemoryLayout<Int32>.size
        return sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0) == 0 ? Int(level) : 1
    }

    static var swapGiB: Double {
        var usage = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        guard sysctlbyname("vm.swapusage", &usage, &size, nil, 0) == 0 else { return 0 }
        return Double(usage.xsu_used) / 1_073_741_824
    }

    /// Runs a short command and returns what it printed.
    static func capture(_ path: String, _ args: [String], in dir: URL? = nil) -> String {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: path)
        process.arguments = args
        if let dir { process.currentDirectoryURL = dir }
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        guard (try? process.run()) != nil else { return "" }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        return String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// The game's own bundle (tools/macos/run-game-mode.sh) is running.
    static var game: NSRunningApplication? {
        NSRunningApplication.runningApplications(withBundleIdentifier: "org.mixvi.game").first
    }

    static var gameRunning: Bool { game != nil }

    /// Every process started under `pid`, deepest first.
    static func descendants(of pid: pid_t) -> [pid_t] {
        var children: [pid_t: [pid_t]] = [:]
        for row in capture("/bin/ps", ["-A", "-o", "pid=,ppid="]).components(separatedBy: "\n") {
            let parts = row.split(separator: " ").compactMap { pid_t($0) }
            if parts.count == 2 { children[parts[1], default: []].append(parts[0]) }
        }
        var order: [pid_t] = []
        func walk(_ p: pid_t) { for c in children[p] ?? [] { walk(c); order.append(c) } }
        walk(pid)
        return order
    }
}

/// The title's own output modes (docs/macos.md, MIX_OUTPUT).
enum Graphics {
    static let outputs = ["1280x720", "1664x936", "1920x1080", "2560x1440", "3840x2160"]
    static let upscales = ["1920x1080", "2560x1440", "3840x2160"]
    /// What the mixVI profile uses when nothing is chosen.
    static let profileOutput = "1280x720"
    static let profileScale = 0.833334
    static let profileUpscale = "1920x1080"

    struct Preset: Identifiable {
        let id: String
        let detail: String
        let console: String
        let output: String
        let scale: Double
        let upscale: String
    }

    static let presets = [
        Preset(id: "Performance", detail: "Series S, 640×360 scene to 1080p",
               console: "series-s", output: "1280x720", scale: 0.5, upscale: "1920x1080"),
        Preset(id: "M4 15+ FPS (RT)", detail: "Series S + RT, 922×518 scene to 1080p (verified 16–17 FPS on 16 GB M4)",
               console: "series-s", output: profileOutput, scale: 0.72, upscale: profileUpscale),
        Preset(id: "M4 20+ FPS", detail: "Series S, 832×468 scene to 1080p (20+ FPS with RT off)",
               console: "series-s", output: profileOutput, scale: 0.65, upscale: profileUpscale),
        Preset(id: "Measured", detail: "Series S, 1066×600 scene to 1080p (the mixVI profile)",
               console: "series-s", output: profileOutput, scale: profileScale, upscale: profileUpscale),
        Preset(id: "Sharper", detail: "Series S, 1386×780 scene to 1440p",
               console: "series-s", output: "1664x936", scale: profileScale, upscale: "2560x1440"),
        Preset(id: "Series X", detail: "Series X, 1600×900 scene to 1440p",
               console: "series-x", output: "1920x1080", scale: profileScale, upscale: "2560x1440"),
    ]

    static func size(_ mode: String) -> (Int, Int)? {
        let parts = mode.split(separator: "x").compactMap { Int($0) }
        return parts.count == 2 ? (parts[0], parts[1]) : nil
    }
}

/// One `metal frame summary` line while a game runs.
struct LivePoint: Identifiable {
    let id: Int
    let fps: Double
    let gib: Double
    let gpuErrors: Int
}

/// Saved choices. Values given as `-key value` arguments arrive as strings,
/// which the typed getters read too (tools/macos/tests/launcher-check.sh).
enum Stored {
    static func flag(_ key: String, _ fallback: Bool) -> Bool {
        UserDefaults.standard.object(forKey: key) == nil ? fallback : UserDefaults.standard.bool(forKey: key)
    }
    static func number(_ key: String, _ fallback: Int) -> Int {
        UserDefaults.standard.object(forKey: key) == nil ? fallback : UserDefaults.standard.integer(forKey: key)
    }
    static func decimal(_ key: String, _ fallback: Double) -> Double {
        UserDefaults.standard.object(forKey: key) == nil ? fallback : UserDefaults.standard.double(forKey: key)
    }
    static func hudMode() -> HUDMode {
        if let raw = UserDefaults.standard.string(forKey: "hudMode"), let mode = HUDMode(rawValue: raw) {
            return mode
        }
        if UserDefaults.standard.bool(forKey: "hud") {
            return .apple
        }
        return .overlay
    }
    static func theme() -> LauncherTheme {
        if let raw = UserDefaults.standard.string(forKey: "theme"), let t = LauncherTheme(rawValue: raw) {
            return t
        }
        return .sunset
    }
}

/// Serializes log file writes and line-buffered output streaming so chunks
/// split across UTF-8 or newline boundaries never corrupt parsing or race with EOF.
private final class PipeStream: @unchecked Sendable {
    private let queue = DispatchQueue(label: "org.mixvi.launcher.pipe")
    private var logHandle: FileHandle?
    private var pendingLine = ""
    private var closed = false
    private let onChunk: @Sendable (String, [String]) -> Void

    init(logHandle: FileHandle, onChunk: @escaping @Sendable (String, [String]) -> Void) {
        self.logHandle = logHandle
        self.onChunk = onChunk
    }

    func receive(_ data: Data) {
        queue.async { [self] in
            guard !closed else { return }
            if data.isEmpty {
                finishLocked()
                return
            }
            try? logHandle?.write(contentsOf: data)
            let raw = String(decoding: data, as: UTF8.self)
            let clean = raw.replacingOccurrences(of: "\u{1B}\\[[0-9;]*m", with: "", options: .regularExpression)
            let combined = pendingLine + clean
            var lines = combined.components(separatedBy: "\n")
            pendingLine = lines.removeLast()
            onChunk(clean, lines)
        }
    }

    func close() {
        queue.async { [self] in
            finishLocked()
        }
    }

    private func finishLocked() {
        guard !closed else { return }
        closed = true
        if !pendingLine.isEmpty {
            let tail = pendingLine
            pendingLine = ""
            onChunk("", [tail])
        }
        try? logHandle?.close()
        logHandle = nil
    }
}

@MainActor
final class LauncherModel: ObservableObject {
    enum Activity: Equatable { case idle, setup, update, playing, rebuild, larp, prewarm }

    @Published var page: AppPage = .home
    @Published var theme: LauncherTheme = Stored.theme() { didSet { save() } }

    @Published var root: URL?
    @Published var checkouts: [Checkout] = []
    @Published var checks: [Check] = []
    @Published var caches: [CacheFolder] = []
    @Published var scanningCaches = false
    @Published var runs: [SavedRun] = []
    @Published var gameDir: String?
    @Published var larpSource: String? = UserDefaults.standard.string(forKey: "larpSource") { didSet { save() } }
    @Published var commit = ""
    @Published var updates: String?
    @Published var activity = Activity.idle
    @Published var output = ""
    @Published var status = ""
    @Published var prewarmStage = ""
    @Published var prewarmDetail = ""
    @Published var prewarmProgress: Double?
    @Published var lastRun: RunSummary?
    @Published var lastLog: URL?
    /// The choices the last game was started with, for its report.
    @Published var lastSettings: String?
    @Published var error: String?
    @Published var backingUpSaves = false

    // Display & runtime switches, kept between launches.
    @Published var hudMode = Stored.hudMode() { didSet { save() } }
    /// Stay windowed by default (commit ec90057); toggle sets MIX_FULLSCREEN=1.
    @Published var fullscreen = Stored.flag("fullscreen", false) { didSet { save() } }
    /// macOS Game Mode (MIX_GAME_MODE=1 by default; off sets 0).
    @Published var gameMode = Stored.flag("gameMode", true) { didSet { save() } }
    /// Opens a Terminal window tailing stdout + game.log (MIX_LOG_WINDOW=1).
    @Published var logWindow = Stored.flag("logWindow", false) { didSet { save() } }
    /// Discord Rich Presence (enabled by default; off sets MIX_DISCORD_RPC=0).
    @Published var discordRPC = Stored.flag("discordRPC", true) { didSet { save() } }
    /// Skip intro logos and Bink movies (MIX_SKIP_BINK=1).
    @Published var skipBink = Stored.flag("skipBink", false) { didSet { save() } }
    /// Tuned command-buffer batching & 4 ms shader wait budget (opt-in).
    @Published var smoothPacing = Stored.flag("smoothPacing", false) { didSet { save() } }
    /// Metal 2x optical-flow frame generation on world plane (UI stays crisp; MIX_METAL_FRAMEGEN=1).
    @Published var frameGen = Stored.flag("frameGen", false) { didSet { save() } }
    /// Narrow KEEP_STALE to same-memory views to eliminate TAA ghosting trails (MIX_GHOST_FIX=1).
    @Published var ghostFix = Stored.flag("ghostFix", true) { didSet { save() } }
    /// Lower CPU/GPU wakeups and P-core boost on battery (MIX_THREAD_QOS=0, fewer sync threads & CBs).
    @Published var batterySaver = Stored.flag("batterySaver", false) { didSet { save() } }
    /// Zero-cost stall/deadlock detector (logs thread & lock only if frames stop for >2 s).
    @Published var stallDiagnostics = Stored.flag("stallDiagnostics", true) { didSet { save() } }

    // Quality switches.
    @Published var rayTracing = Stored.flag("rayTracing", true) { didSet { save() } }
    @Published var rayShadows = Stored.flag("rayShadows", true) { didSet { save() } }
    @Published var depthOfField = Stored.flag("depthOfField", true) { didSet { save() } }

    // Compare / larp switches (from Dec 6 launcher).
    @Published var larpMips = Stored.flag("larpMips", true) { didSet { save() } }
    @Published var larpLanePairs = Stored.flag("larpLanePairs", true) { didSet { save() } }
    @Published var larpRain = Stored.flag("larpRain", true) { didSet { save() } }
    @Published var viewedMips = Stored.flag("viewedMips", false) { didSet { save() } }
    @Published var viewedMipFix = Stored.flag("viewedMipFix", true) { didSet { save() } }

    // Controller & input settings (MIX_HOST_PADS, MIX_ONE_PAD, MIX_STICK_DEADZONE, MIX_PAD_RUMBLE).
    @Published var inputProfile: InputProfile = {
        let raw = UserDefaults.standard.string(forKey: "inputProfile") ?? ""
        if raw == "xbox" { return .xboxSeries }
        return InputProfile(rawValue: raw) ?? .auto
    }() { didSet { save() } }
    @Published var stickDeadzone: Double = {
        let v = UserDefaults.standard.double(forKey: "stickDeadzone")
        return (0.05...0.35).contains(v) ? v : 0.15
    }() { didSet { save() } }
    @Published var padRumble = Stored.flag("padRumble", false) { didSet { save() } }
    @Published var onePad = Stored.flag("onePad", true) { didSet { save() } }
    @Published var inputRefocus = Stored.flag("inputRefocus", true) { didSet { save() } }
    @Published var inputLatch = Stored.flag("inputLatch", true) { didSet { save() } }
    @Published var connectedPads: [ConnectedPad] = []

    /// MiB; 0 leaves the launcher's own choice.
    @Published var gpuBudgetMB = Stored.number("gpuBudgetMB", Mac.memoryGB < 20 ? 11100 : 0) { didSet { save() } }
    @Published var textureCacheMB = UserDefaults.standard.integer(forKey: "textureCacheMB") { didSet { save() } }
    @Published var rebuildCache = false
    /// Use the title's own splash from the game folder as the window background.
    /// It is read from the user's files at run time and never copied anywhere.
    @Published var useSplash = Stored.flag("useSplash", false) { didSet { save(); loadSplash() } }
    @Published var splash: NSImage?
    @Published var console = UserDefaults.standard.string(forKey: "console") ?? "series-s" { didSet { save() } }
    @Published var titleOutput = UserDefaults.standard.string(forKey: "titleOutput") ?? Graphics.profileOutput { didSet { save() } }
    @Published var renderScale = Stored.decimal("renderScale", Graphics.profileScale) { didSet { save() } }
    /// "off", or the MetalFX drawable size.
    @Published var upscale = UserDefaults.standard.string(forKey: "upscale") ?? Graphics.profileUpscale { didSet { save() } }
    /// Spatial MetalFX post-upscale sharpening strength (MIX_METALFX_SHARPEN, 0.0..0.5).
    @Published var metalFXSharpen: Double = {
        let v = UserDefaults.standard.double(forKey: "metalFXSharpen")
        return (0.0...0.5).contains(v) ? v : 0.0
    }() { didSet { save() } }

    // While a game runs, and the Mac's memory state.
    @Published var live: [LivePoint] = []
    @Published var pressure = 1
    @Published var swapGiB = 0.0
    @Published var extra = UserDefaults.standard.string(forKey: "extra") ?? "" { didSet { save() } }

    let memoryGB = Mac.memoryGB
    let chip = Mac.chip
    private var job: Process?
    private var pipeStream: PipeStream?

    var budgetChoices: [Int] {
        [8192, 10240, 11100, 12288, 16384, 20480, 24576, 32768, 49152, 65536]
            .filter { Double($0) <= Double(memoryGB) * 1024 * 0.8 }
    }

    var textureChoices: [Int] {
        [2304, 3072, 4096, 5120, 6144, 8192, 12288, 16384].filter { Double($0) <= Double(memoryGB) * 1024 / 3 }
    }

    var requiredChecks: [Check] { checks.filter(\.required) }
    var optionalChecks: [Check] { checks.filter { !$0.required } }
    var ready: Bool { !requiredChecks.isEmpty && requiredChecks.allSatisfy(\.ok) }
    var busy: Bool { activity != .idle }
    var hasLarpTables: Bool { Repo.larpTableCount() == Repo.larpFiles.count }
    var logDir: URL { FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/MIXVI") }

    var bestMedianRunID: UUID? {
        runs.filter { ($0.medianFPS ?? 0) > 0 }
            .max(by: { ($0.medianFPS ?? 0) < ($1.medianFPS ?? 0) })?.id
    }

    private var sampler: Timer?

    init(synchronous: Bool = false) {
        root = Repo.locate()
        runs = RunsStore.load()
        if synchronous {
            refreshSync()
        } else {
            refresh()
            refreshCaches()
            refreshControllers()
            loadLatestRun()
            sampleMemory()
            sampler = Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { [weak self] _ in
                Task { @MainActor in self?.sampleMemory() }
            }
            for name in [NSNotification.Name.GCControllerDidConnect, NSNotification.Name.GCControllerDidDisconnect] {
                NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                    Task { @MainActor in self?.refreshControllers() }
                }
            }
        }
    }

    var resolvedVisualDevice: ControllerVisualKind {
        switch inputProfile {
        case .dualsense: return .dualsense
        case .dualshock4: return .dualshock4
        case .xboxSeries: return .xboxSeries
        case .xboxOne: return .xboxOne
        case .keyboardMouse: return .keyboardMouse
        case .auto:
            guard let pad = connectedPads.first else { return .keyboardMouse }
            let id = "\(pad.name) \(pad.category)".lowercased()
            if id.contains("dualsense") || id.contains("ps5") { return .dualsense }
            if id.contains("dualshock") || id.contains("ps4") { return .dualshock4 }
            if id.contains("series") { return .xboxSeries }
            if id.contains("xbox") { return .xboxOne }
            return .xboxSeries
        }
    }

    func refreshControllers() {
        connectedPads = GCController.controllers().enumerated().map { idx, gc in
            let name = gc.vendorName ?? "Game Controller"
            let cat = gc.productCategory
            let battery: String? = gc.battery.map { b in
                let pct = Int((b.batteryLevel * 100).rounded())
                switch b.batteryState {
                case .charging: return "\(pct)% (charging)"
                case .full: return "100%"
                case .discharging: return "\(pct)%"
                default: return nil
                }
            } ?? nil
            return ConnectedPad(id: "\(idx)-\(name)", name: name, category: cat, battery: battery)
        }
    }

    func loadLatestRun() {
        let dir = logDir
        Task.detached(priority: .utility) {
            let fm = FileManager.default
            let logs = (try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.contentModificationDateKey])) ?? []
            guard let newest = logs.filter({ $0.lastPathComponent.hasPrefix("play-") && $0.pathExtension == "log" })
                .max(by: { a, b in
                    let da = (try? a.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                    let db = (try? b.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                    return da < db
                }),
                let text = try? String(contentsOf: newest, encoding: .utf8)
            else { return }
            let run = RunSummary.parse(text)
            guard run.samples > 0 else { return }
            await MainActor.run {
                self.lastRun = run
                self.lastLog = newest
            }
        }
    }

    func refreshCaches() {
        guard !scanningCaches else { return }
        scanningCaches = true
        let dir = logDir
        Task.detached(priority: .utility) {
            let found = Repo.cacheFolders(logDir: dir)
            await MainActor.run {
                self.caches = found
                self.scanningCaches = false
            }
        }
    }

    func trashCache(_ cache: CacheFolder) {
        guard !busy, !Mac.gameRunning else {
            error = "The game must be closed to clear a cache. Items go to the Trash, so empty it to free the space."
            return
        }
        guard cache.exists else { return }
        do {
            try FileManager.default.trashItem(at: cache.url, resultingItemURL: nil)
            status = "Moved \(cache.title) to Trash"
            refresh()
            refreshCaches()
        } catch let e {
            error = e.localizedDescription
        }
    }

    func sampleMemory() {
        pressure = Mac.pressureLevel
        swapGiB = Mac.swapGiB
    }

    func apply(_ preset: Graphics.Preset) {
        console = preset.console
        titleOutput = preset.output
        renderScale = preset.scale
        upscale = preset.upscale
    }

    var presetName: String? {
        Graphics.presets.first {
            $0.console == console && $0.output == titleOutput
                && abs($0.scale - renderScale) < 0.001 && $0.upscale == upscale
        }?.id
    }

    var sceneSize: String {
        guard let (w, h) = Graphics.size(titleOutput) else { return titleOutput }
        return "\(Int(Double(w) * renderScale))×\(Int(Double(h) * renderScale))"
    }

    var extraValidationError: String? {
        do {
            _ = try parseExtraSwitches()
            return nil
        } catch let e {
            return e.localizedDescription
        }
    }

    var graphicsWarning: String? {
        guard memoryGB < 20 else { return nil }
        var risky: [String] = []
        if console == "series-x" { risky.append("the Series X profile") }
        if titleOutput != Graphics.profileOutput { risky.append("an output above 720p") }
        if renderScale > Graphics.profileScale + 0.001 { risky.append("a render scale above 83%") }
        if upscale != "off" && upscale != Graphics.profileUpscale { risky.append("upscaling above 1080p") }
        if gpuBudgetMB == 0 || gpuBudgetMB > 11100 { risky.append("a GPU budget above 11,100 MiB") }
        if textureCacheMB > 2304 { risky.append("a texture cache above 2,304 MiB") }
        guard !risky.isEmpty else { return nil }
        return "Untested on \(memoryGB) GB: " + risky.joined(separator: ", ")
            + ". Watch the memory meter; the first launch prepares shaders again."
    }

    private func save() {
        let d = UserDefaults.standard
        d.set(theme.rawValue, forKey: "theme")
        d.set(hudMode.rawValue, forKey: "hudMode")
        d.set(hudMode == .apple, forKey: "hud")
        d.set(fullscreen, forKey: "fullscreen")
        d.set(gameMode, forKey: "gameMode")
        d.set(logWindow, forKey: "logWindow")
        d.set(discordRPC, forKey: "discordRPC")
        d.set(skipBink, forKey: "skipBink")
        d.set(smoothPacing, forKey: "smoothPacing")
        d.set(frameGen, forKey: "frameGen")
        d.set(ghostFix, forKey: "ghostFix")
        d.set(batterySaver, forKey: "batterySaver")
        d.set(stallDiagnostics, forKey: "stallDiagnostics")
        d.set(useSplash, forKey: "useSplash")
        d.set(rayTracing, forKey: "rayTracing")
        d.set(rayShadows, forKey: "rayShadows")
        d.set(depthOfField, forKey: "depthOfField")
        d.set(larpMips, forKey: "larpMips")
        d.set(larpLanePairs, forKey: "larpLanePairs")
        d.set(larpRain, forKey: "larpRain")
        d.set(viewedMips, forKey: "viewedMips")
        d.set(viewedMipFix, forKey: "viewedMipFix")
        d.set(inputProfile.rawValue, forKey: "inputProfile")
        d.set(stickDeadzone, forKey: "stickDeadzone")
        d.set(padRumble, forKey: "padRumble")
        d.set(onePad, forKey: "onePad")
        d.set(inputRefocus, forKey: "inputRefocus")
        d.set(inputLatch, forKey: "inputLatch")
        d.set(gpuBudgetMB, forKey: "gpuBudgetMB")
        d.set(textureCacheMB, forKey: "textureCacheMB")
        d.set(extra, forKey: "extra")
        d.set(console, forKey: "console")
        d.set(titleOutput, forKey: "titleOutput")
        d.set(renderScale, forKey: "renderScale")
        d.set(upscale, forKey: "upscale")
        d.set(metalFXSharpen, forKey: "metalFXSharpen")
        if let larpSource { d.set(larpSource, forKey: "larpSource") }
    }

    func refreshSync() {
        checkouts = Repo.checkouts(from: root)
        guard let root else { checks = []; return }
        gameDir = GameDir.read(config: root.appendingPathComponent("mix.toml"))
        checks = Repo.checks(root: root, gameDir: gameDir)
        loadSplash()
        commit = Mac.capture("/usr/bin/git", ["log", "-1", "--format=%h %s"], in: root)
    }

    func refresh() {
        guard let root else {
            checks = []
            checkouts = []
            commit = ""
            return
        }
        gameDir = GameDir.read(config: root.appendingPathComponent("mix.toml"))
        checks = Repo.checks(root: root, gameDir: gameDir)
        loadSplash()
        let currentRoot = root
        Task.detached(priority: .userInitiated) {
            let found = Repo.checkouts(from: currentRoot)
            let head = Mac.capture("/usr/bin/git", ["log", "-1", "--format=%h %s"], in: currentRoot)
            await MainActor.run {
                guard self.root == currentRoot else { return }
                self.checkouts = found
                self.commit = head
            }
        }
    }

    var splashURL: URL? {
        guard let gameDir else { return nil }
        let url = URL(fileURLWithPath: gameDir).appendingPathComponent("xbs_splash.png")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    private var splashPath: String?

    func loadSplash() {
        guard useSplash, let url = splashURL else { splash = nil; splashPath = nil; return }
        guard splashPath != url.path else { return }
        splashPath = url.path
        splash = NSImage(contentsOf: url)
    }

    func chooseRepo() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.message = "Choose your mixVI checkout (the folder with setup.sh)"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        guard Repo.isRoot(url) else { error = "That folder is not a mixVI checkout."; return }
        var extra = UserDefaults.standard.stringArray(forKey: "extraRoots") ?? []
        if !extra.contains(url.path) { extra.append(url.path) }
        UserDefaults.standard.set(extra, forKey: "extraRoots")
        select(url)
    }

    func select(_ url: URL) {
        guard !busy, Repo.isRoot(url) else { return }
        UserDefaults.standard.set(url.path, forKey: "repoRoot")
        root = url
        lastRun = nil
        refresh()
        loadLatestRun()
        status = "Using \(url.lastPathComponent)"
    }

    var currentCheckout: Checkout? { checkouts.first { $0.url.standardizedFileURL == root?.standardizedFileURL } }

    func chooseGame() {
        guard let root else { return }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.message = "Choose the folder with \(GameDir.exe)"
        if let gameDir { panel.directoryURL = URL(fileURLWithPath: gameDir) }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        guard FileManager.default.fileExists(atPath: url.appendingPathComponent(GameDir.exe).path) else {
            error = "\(GameDir.exe) is not in that folder. Choose the folder that holds it, keeping the game's layout as it is."
            return
        }
        let chosenPath = url.standardizedFileURL.path
        let repoPath = root.standardizedFileURL.path
        guard chosenPath != repoPath && !chosenPath.hasPrefix(repoPath + "/") else {
            error = "The game must stay outside the repository."
            return
        }
        do {
            try GameDir.write(url.path, config: root.appendingPathComponent("mix.toml"),
                              example: root.appendingPathComponent("mix.example.toml"))
        } catch let e {
            error = e.localizedDescription
        }
        refresh()
    }

    /// Picks the GIMZZY larp source folder and generates the 4 tables into ~/Library/Caches/mixVI/larp.
    func writeLarpTables() {
        guard root != nil, !busy else { return }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.message = "Choose larp's source folder (the GIMZZY build, with Cargo.toml and crates)"
        if let larpSource { panel.directoryURL = URL(fileURLWithPath: larpSource) }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        guard FileManager.default.fileExists(atPath: url.appendingPathComponent("crates").path) else {
            error = "That folder has no crates folder: choose larp's source folder."
            return
        }
        larpSource = url.path
        let outDir = Repo.larpDir.path
        let cmd = """
        mkdir -p "$LARP_OUT" && \
        python3 -I tools/macos/larp-code-patches.py "$LARP_SRC" "$LARP_OUT/code-patches.txt" && \
        python3 -I tools/macos/larp-mips-table.py "$LARP_SRC" "$LARP_OUT/mips-table.rs" && \
        python3 -I tools/macos/larp-pager-table.py "$LARP_SRC" "$LARP_OUT/pager-table.rs" && \
        python3 -I tools/macos/larp-rain-table.py "$LARP_SRC" "$LARP_OUT/rain-table.rs" && \
        echo "larp tables written to $LARP_OUT"
        """
        start(.larp, name: "larp-tables", command: cmd, env: ["LARP_SRC": url.path, "LARP_OUT": outDir])
    }

    /// Clones a fresh checkout beside the current one, runs setup.sh + metal-bridge.sh,
    /// and carries over mix.toml and saves. Nothing in the old checkout is deleted.
    func cleanRebuild() {
        guard let root, !busy else { return }
        let remote = Mac.capture("/usr/bin/git", ["remote", "get-url", "origin"], in: root)
        guard !remote.isEmpty else {
            error = "Could not read git remote 'origin' for this checkout."
            return
        }
        let format = DateFormatter()
        format.dateFormat = "yyyyMMdd-HHmm"
        let newDir = root.deletingLastPathComponent()
            .appendingPathComponent("mixVI-\(format.string(from: Date()))")
        var vars: [String: String] = [
            "MIXVI_REMOTE": remote,
            "MIXVI_OLD": root.path,
            "MIXVI_NEW": newDir.path,
        ]
        if let saves = savesFolder { vars["MIXVI_SAVES"] = saves.path }
        let cmd = """
        set -e
        git clone "$MIXVI_REMOTE" "$MIXVI_NEW"
        cd "$MIXVI_NEW"
        [ ! -f "$MIXVI_OLD/mix.toml" ] || cp "$MIXVI_OLD/mix.toml" mix.toml
        ./setup.sh
        sh tools/macos/metal-bridge.sh target/metal tools/macos/gnullvm-cc.sh
        sh tools/macos/thread-qos.sh target/metal tools/macos/gnullvm-cc.sh
        if [ -n "${MIXVI_SAVES:-}" ] && [ -d "$MIXVI_SAVES" ]; then
          user="$MIXVI_NEW/target/wineprefix-play/drive_c/users/$USER"
          mkdir -p "$user/AppData/Local/mix" && cp -Rp "$MIXVI_SAVES" "$user/AppData/Local/mix/"
          echo "saves copied to $user/AppData/Local/mix/data"
        fi
        echo "clean build ready: $MIXVI_NEW"
        """
        var extraRoots = UserDefaults.standard.stringArray(forKey: "extraRoots") ?? []
        if !extraRoots.contains(newDir.path) {
            extraRoots.append(newDir.path)
            UserDefaults.standard.set(extraRoots, forKey: "extraRoots")
        }
        start(.rebuild, name: "clean-rebuild", command: cmd, env: vars)
    }

    private func parseExtraSwitches() throws -> [String: String] {
        var parsed: [String: String] = [:]
        for raw in extra.components(separatedBy: "\n") {
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.isEmpty || line.hasPrefix("#") { continue }
            let parts = line.split(separator: "=", maxSplits: 1).map(String.init)
            guard parts.count == 2, parts[0].range(of: "^[A-Z_][A-Z0-9_]*$", options: .regularExpression) != nil else {
                throw LauncherError("Extra switches take one NAME=value a line; \"\(line)\" is not one.")
            }
            parsed[parts[0]] = parts[1]
        }
        return parsed
    }

    /// The switches the window adds to the mixVI profile, then the free-form lines.
    func switches() throws -> [String: String] {
        var env = ["MIX_MIXVI_PROFILE": "1"]
        switch hudMode {
        case .overlay: break
        case .apple: env["MIX_METAL_HUD"] = "1"
        case .off: env["MIX_METAL_FPS_OVERLAY"] = "0"
        }
        if fullscreen { env["MIX_FULLSCREEN"] = "1" }
        if !gameMode { env["MIX_GAME_MODE"] = "0" }
        if logWindow { env["MIX_LOG_WINDOW"] = "1" }
        if !discordRPC { env["MIX_DISCORD_RPC"] = "0" }
        if skipBink { env["MIX_SKIP_BINK"] = "1" }
        if smoothPacing {
            env["MIX_METAL_EARLY_COMMIT_SEGS"] = "16"
            env["MIX_METAL_EARLY_COMMIT_US"] = "3000"
            env["MIX_GRAPHICS_BUDGET_MS"] = "4"
        }
        if frameGen {
            env["MIX_METAL_FRAMEGEN"] = "1"
            env["MIX_METAL_FRAMEGEN_OCCL"] = "1"
            env["MIX_METAL_FRAMEGEN_PRESENT"] = "1"
        }
        env["MIX_GHOST_FIX"] = ghostFix ? "1" : "0"
        if batterySaver {
            env["MIX_THREAD_QOS"] = "0"
            env["MIX_HEAP_SYNC_THREADS"] = "2"
            env["MIX_METAL_EARLY_COMMIT_SEGS"] = "24"
            env["MIX_METAL_EARLY_COMMIT_US"] = "5000"
            env["MIX_METAL_NO_APP_NAP"] = "0"
        }
        if stallDiagnostics { env["MIX_METAL_STALL_DIAGNOSTICS"] = "1" }
        if !rayTracing {
            env["MIX_BVH_BUILDER"] = "0"
            env["MIX_RAY_SKIP"] = "resolve,activate,shadow"
            env["MIX_AMBIENT"] = "estimate"
        } else if !rayShadows {
            env["MIX_RAY_SKIP"] = "shadow"
            env["MIX_METAL_SCREEN_SHADOWS"] = "1"
        }
        // play-main-mac.sh defaults MIX_DOF_SKIP to 0 (DOF on).
        if !depthOfField { env["MIX_DOF_SKIP"] = "1" }

        // Compare / larp options.
        if !larpMips { env["MIX_LARP_MIPS"] = "0" }
        if !larpLanePairs { env["MIX_LARP_LANE_PAIRS"] = "0" }
        if !larpRain { env["MIX_LARP_RAIN"] = "0" }
        if viewedMips {
            env["MIX_METAL_TEXTURE_VIEWED_MIPS"] = "1"
            if viewedMipFix { env["MIX_METAL_TEXTURE_VIEWED_MIP_FIX"] = "1" }
        }

        // Controller & input switches.
        if !inputProfile.usesGamepad {
            env["MIX_HOST_PADS"] = "0"
        } else {
            env["MIX_HOST_PADS"] = "1"
            env["MIX_ONE_PAD"] = onePad ? "1" : "0"
            env["MIX_PAD_RUMBLE"] = padRumble ? "1" : "0"
            env["MIX_STICK_DEADZONE"] = String(format: "%.2f", stickDeadzone)
        }
        if !inputRefocus { env["MIX_INPUT_REFOCUS"] = "0" }
        if !inputLatch { env["MIX_INPUT_LATCH"] = "0" }

        if gpuBudgetMB > 0 { env["MIX_METAL_WRAP_BUDGET_MB"] = String(gpuBudgetMB) }
        if textureCacheMB > 0 { env["MIX_METAL_TEXTURE_CACHE_MB"] = String(textureCacheMB) }
        if rebuildCache { env["MIX_PREWARM_REBUILD"] = "1" }
        if titleOutput != Graphics.profileOutput {
            env["MIX_OUTPUT"] = titleOutput
            env["MIX_UI_SIZE"] = titleOutput
        }
        if abs(renderScale - Graphics.profileScale) > 0.001 {
            env["MIX_RENDER_SCALE"] = String(format: "%.6g", renderScale)
        }
        if upscale == "off" {
            env["MIX_METALFX"] = "0"
        } else {
            if upscale != Graphics.profileUpscale {
                env["MIX_METALFX_OUTPUT"] = upscale
            }
            if metalFXSharpen > 0.005 {
                env["MIX_METALFX_SHARPEN"] = String(format: "%.2f", min(0.5, metalFXSharpen))
            }
        }
        for (k, v) in try parseExtraSwitches() {
            env[k] = v
        }
        return env
    }

    func play() {
        guard let gameDir else { return }
        if Mac.gameRunning { error = "mixVI is already running."; return }
        let env: [String: String]
        do { env = try switches() } catch let e { error = e.localizedDescription; return }
        var vars = env
        vars["MIX_PREWARM"] = "1"
        vars["MIXVI_GAME_EXE"] = URL(fileURLWithPath: gameDir).appendingPathComponent(GameDir.exe).path
        vars["MIXVI_CONSOLE"] = console == "series-x" ? "series-x" : "series-s"
        lastRun = nil
        live = []
        lastSettings = (currentCheckout.map { "Build: \($0.name) (\($0.branch)) \(commit.split(separator: " ").first ?? "")\n" } ?? "")
            + "Settings: Xbox Series \(console == "series-x" ? "X" : "S"), "
            + (fullscreen ? "fullscreen" : "windowed")
            + ", ray tracing " + (rayTracing ? (rayShadows ? "on" : "on without ray-traced shadows") : "off")
            + ", depth of field \(depthOfField ? "on" : "off")"
            + (viewedMips ? ", viewed mips" : "")
            + (extra.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "" : ", extra switches")
        start(.playing, name: "play",
              command: "exec tools/macos/play-main-mac.sh \"$MIXVI_GAME_EXE\" --console \"$MIXVI_CONSOLE\"",
              env: vars)
        rebuildCache = false
    }

    func setup() {
        start(.setup, name: "setup",
              command: "./setup.sh && sh tools/macos/metal-bridge.sh target/metal tools/macos/gnullvm-cc.sh && sh tools/macos/thread-qos.sh target/metal tools/macos/gnullvm-cc.sh",
              env: [:])
    }

    func update() {
        start(.update, name: "update",
              command: "git pull --ff-only && ./setup.sh && sh tools/macos/metal-bridge.sh target/metal tools/macos/gnullvm-cc.sh && sh tools/macos/thread-qos.sh target/metal tools/macos/gnullvm-cc.sh",
              env: [:])
    }

    func clearOutput() {
        output = ""
    }

    func deleteRun(_ run: SavedRun) {
        runs.removeAll { $0.id == run.id }
        RunsStore.save(runs)
    }

    var savesFolder: URL? {
        guard let root else { return nil }
        let users = root.appendingPathComponent("target/wineprefix-play/drive_c/users")
        let names = (try? FileManager.default.contentsOfDirectory(atPath: users.path)) ?? []
        return names.sorted().lazy
            .map { users.appendingPathComponent("\($0)/AppData/Local/mix/data") }
            .first { FileManager.default.fileExists(atPath: $0.path) }
    }

    /// The XGameSave provider folder inside the play prefix, if initialized.
    var saveProviderFolder: URL? {
        guard let saves = savesFolder else { return nil }
        let fm = FileManager.default
        let titleDirs = (try? fm.contentsOfDirectory(at: saves, includingPropertiesForKeys: nil)) ?? []
        for title in titleDirs {
            let userRoot = title.appendingPathComponent("saves/0009000000000001")
            if let providers = try? fm.contentsOfDirectory(at: userRoot, includingPropertiesForKeys: nil),
               let provider = providers.first {
                return provider
            }
        }
        return nil
    }

    /// Imports a zipped XGameSave container (e.g. SARC0001~.../v1/...) into the play prefix.
    func importSave() {
        guard !busy, !Mac.gameRunning else {
            error = "Close the game before importing a save."
            return
        }
        guard let dest = saveProviderFolder else {
            error = "Launch the game once first so the save folder is created."
            return
        }
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowedContentTypes = [.zip]
        panel.message = "Choose a zipped save container (.zip)"
        guard panel.runModal() == .OK, let zipURL = panel.url else { return }
        status = "Importing save…"
        Task.detached(priority: .userInitiated) {
            let fm = FileManager.default
            let staging = fm.temporaryDirectory.appendingPathComponent("mixvi-save-import-\(UUID().uuidString)")
            defer { try? fm.removeItem(at: staging) }
            do {
                try fm.createDirectory(at: staging, withIntermediateDirectories: true)
                let proc = Process()
                proc.executableURL = URL(fileURLWithPath: "/usr/bin/unzip")
                proc.arguments = ["-qq", "-o", zipURL.path, "-d", staging.path]
                let errPipe = Pipe()
                proc.standardError = errPipe
                proc.standardOutput = Pipe()
                try proc.run()
                proc.waitUntilExit()
                guard proc.terminationStatus == 0 else {
                    let msg = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
                        .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                    throw LauncherError(msg.isEmpty ? "unzip exited with status \(proc.terminationStatus)." : msg)
                }
                let entries = try fm.contentsOfDirectory(
                    at: staging, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]
                ).filter { $0.lastPathComponent != "__MACOSX" }
                guard !entries.isEmpty else {
                    throw LauncherError("Archive contains no save files.")
                }
                // Replace each top-level save entry safely: move existing aside first so
                // a failed copy restores the original save intact.
                var backups: [(original: URL, backup: URL)] = []
                do {
                    for entry in entries {
                        let target = dest.appendingPathComponent(entry.lastPathComponent)
                        if fm.fileExists(atPath: target.path) {
                            let bak = dest.appendingPathComponent(".\(entry.lastPathComponent).mixvi-bak-\(UUID().uuidString)")
                            try fm.moveItem(at: target, to: bak)
                            backups.append((target, bak))
                        }
                        try fm.copyItem(at: entry, to: target)
                    }
                    for pair in backups {
                        try? fm.removeItem(at: pair.backup)
                    }
                } catch {
                    for pair in backups.reversed() {
                        try? fm.removeItem(at: pair.original)
                        try? fm.moveItem(at: pair.backup, to: pair.original)
                    }
                    throw error
                }
                await MainActor.run {
                    self.status = "Save imported from \(zipURL.lastPathComponent)"
                }
            } catch {
                let message = error.localizedDescription
                await MainActor.run {
                    self.error = "Could not import \(zipURL.lastPathComponent): \(message)"
                }
            }
        }
    }

    var backupFolder: URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Documents/MIXVI Save Backups")
    }

    func backupSaves() {
        guard !backingUpSaves else { return }
        guard let saves = savesFolder else { error = "No saves yet: play once first."; return }
        let format = DateFormatter()
        format.dateFormat = "yyyy-MM-dd HH.mm.ss"
        let folder = backupFolder
        let zip = folder.appendingPathComponent("Saves \(format.string(from: Date())).zip")
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        } catch let e { error = e.localizedDescription; return }
        backingUpSaves = true
        status = "Backing up saves…"
        Task.detached(priority: .userInitiated) {
            let result = Mac.capture("/usr/bin/ditto", ["-c", "-k", "--keepParent", saves.path, zip.path])
            let ok = FileManager.default.fileExists(atPath: zip.path)
            await MainActor.run {
                self.backingUpSaves = false
                if ok {
                    self.status = "Saves backed up"
                    NSWorkspace.shared.activateFileViewerSelecting([zip])
                } else {
                    self.error = "The backup failed. \(result)"
                }
            }
        }
    }

    func checkUpdates() {
        guard let root else { return }
        updates = "Checking…"
        Task.detached {
            _ = Mac.capture("/usr/bin/git", ["fetch", "--quiet"], in: root)
            let count = Mac.capture("/usr/bin/git", ["rev-list", "--count", "HEAD..@{u}"], in: root)
            await MainActor.run {
                switch Int(count) {
                case nil: self.updates = "Could not check"
                case 0: self.updates = "Up to date"
                case let n?: self.updates = n == 1 ? "1 new commit" : "\(n) new commits"
                }
            }
        }
    }

    func stop() {
        guard busy else { return }
        status = "Stopping…"
        if activity == .playing, let game = Mac.game {
            game.terminate()
            Task {
                for _ in 0..<40 where !game.isTerminated { try? await Task.sleep(nanoseconds: 500_000_000) }
                if !game.isTerminated {
                    kill(game.processIdentifier, SIGTERM)
                    status = "Asked the game to end; if it stays, close its window."
                }
                for _ in 0..<20 where job?.isRunning == true { try? await Task.sleep(nanoseconds: 500_000_000) }
                interruptJob()
            }
        } else {
            interruptJob()
        }
    }

    private func interruptJob() {
        guard let job, job.isRunning else { return }
        for pid in Mac.descendants(of: job.processIdentifier) { kill(pid, SIGINT) }
        job.interrupt()
    }

    private func start(_ kind: Activity, name: String, command: String, env: [String: String]) {
        guard let root, !busy else { return }
        try? FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        let format = DateFormatter()
        format.dateFormat = "yyyyMMdd-HHmmss"
        let log = logDir.appendingPathComponent("\(name)-\(format.string(from: Date())).log")
        FileManager.default.createFile(atPath: log.path, contents: nil)
        guard let handle = try? FileHandle(forWritingTo: log) else { error = "Cannot write \(log.path)"; return }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/zsh")
        process.arguments = ["-l", "-c", command]
        process.currentDirectoryURL = root
        var environment = ProcessInfo.processInfo.environment.filter { !$0.key.hasPrefix("MIX_") }
        environment.merge(env) { $1 }
        process.environment = environment
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe

        let stream = PipeStream(logHandle: handle) { [weak self] chunk, lines in
            Task { @MainActor in self?.append(chunk: chunk, lines: lines) }
        }
        pipeStream = stream

        pipe.fileHandleForReading.readabilityHandler = { reader in
            let data = reader.availableData
            if data.isEmpty {
                reader.readabilityHandler = nil
            }
            stream.receive(data)
        }
        process.terminationHandler = { [weak self] done in
            pipe.fileHandleForReading.readabilityHandler = nil
            stream.close()
            let code = done.terminationStatus
            Task { @MainActor in self?.finished(kind, code: code, log: log) }
        }
        output = ""
        lastLog = log
        activity = kind
        status = switch kind {
        case .playing: "Starting mixVI…"
        case .larp: "Writing larp tables…"
        case .rebuild: "Running clean rebuild…"
        default: "Running \(name)…"
        }
        do {
            try process.run()
            job = process
        } catch let e {
            pipe.fileHandleForReading.readabilityHandler = nil
            stream.close()
            pipeStream = nil
            activity = .idle
            error = e.localizedDescription
        }
    }

    var isPrewarming: Bool {
        activity == .prewarm || (activity == .playing && !prewarmStage.isEmpty)
    }

    func prewarmShaders() {
        guard let gameDir else {
            error = "Choose the game folder first."
            return
        }
        if Mac.gameRunning { error = "Close mixVI before prewarming shaders."; return }
        let env: [String: String]
        do { env = try switches() } catch let e { error = e.localizedDescription; return }
        var vars = env
        vars["MIX_PREWARM"] = "1"
        vars["MIXVI_GAME_EXE"] = URL(fileURLWithPath: gameDir).appendingPathComponent(GameDir.exe).path
        vars["MIXVI_CONSOLE"] = console == "series-x" ? "series-x" : "series-s"
        prewarmStage = vars["MIX_PREWARM_REBUILD"] == "1" ? "Rebuilding shader & pipeline cache…" : "Preparing Metal shader cache…"
        prewarmDetail = "Scanning game shaders"
        prewarmProgress = nil
        page = .home
        start(.prewarm, name: "prewarm",
              command: "exec tools/macos/play-main-mac.sh --prepare \"$MIXVI_GAME_EXE\" --console \"$MIXVI_CONSOLE\"",
              env: vars)
    }

    private func updatePrewarm(from line: String) {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let lower = trimmed.lowercased()
        if lower.contains("metal prewarm: using the prepared") {
            prewarmStage = ""
            prewarmDetail = ""
            prewarmProgress = nil
            return
        }
        if lower.contains("prewarm") || lower.contains("prebuild") || lower.contains("pipelines") || lower.contains("translating") || lower.contains("shader") {
            if lower.contains("pipeline") {
                prewarmStage = "Compiling Metal pipelines…"
            } else if lower.contains("translat") || lower.contains("shader") {
                prewarmStage = "Translating shaders for Apple Silicon…"
            } else if prewarmStage.isEmpty {
                prewarmStage = "Warming Metal shader cache…"
            }
            prewarmDetail = String(trimmed.prefix(120))
            if let range = trimmed.range(of: #"\b([0-9]{1,5})\s*/\s*([0-9]{1,5})\b"#, options: .regularExpression) {
                let parts = trimmed[range].split(separator: "/").map { $0.trimmingCharacters(in: .whitespaces) }
                if parts.count == 2, let a = Double(parts[0]), let b = Double(parts[1]), b > 0, a <= b {
                    prewarmProgress = a / b
                    status = String(format: "Prewarming shaders · %.0f%% (%d/%d)", (a / b) * 100, Int(a), Int(b))
                }
            }
        }
    }

    private func append(chunk: String, lines: [String]) {
        if !chunk.isEmpty {
            output += chunk
            if output.count > 60_000 { output = String(output.suffix(40_000)) }
        }
        if activity == .prewarm {
            for line in lines { updatePrewarm(from: line) }
            return
        }
        guard activity == .playing else { return }
        for line in lines {
            if line.contains("metal frame summary"),
               let fps = RunSummary.field("fps", in: line).flatMap(Double.init) {
                if !prewarmStage.isEmpty {
                    prewarmStage = ""
                    prewarmDetail = ""
                    prewarmProgress = nil
                }
                let mib = RunSummary.field("device_mib", in: line).flatMap(Double.init)
                    ?? RunSummary.field("wrapped_mib", in: line).flatMap(Double.init)
                    ?? 0
                let errors = RunSummary.field("gpu_errors", in: line).flatMap(Int.init) ?? 0
                live.append(LivePoint(id: (live.last?.id ?? 0) + 1, fps: fps, gib: mib / 1024, gpuErrors: errors))
                if live.count > 120 { live.removeFirst(live.count - 120) }
                status = String(format: "Playing · %.1f fps", fps)
            } else if live.isEmpty {
                updatePrewarm(from: line)
            }
        }
    }

    private func finished(_ kind: Activity, code: Int32, log: URL) {
        job = nil
        pipeStream = nil
        activity = .idle
        prewarmStage = ""
        prewarmDetail = ""
        prewarmProgress = nil
        let buildLabel = currentCheckout.map { "\($0.name) · \($0.branch)" } ?? (root?.lastPathComponent ?? "mixVI")
        let settingsText = lastSettings ?? ""
        if kind == .playing {
            Task.detached(priority: .userInitiated) {
                guard let text = try? String(contentsOf: log, encoding: .utf8) else { return }
                let parsed = RunSummary.parse(text)
                await MainActor.run {
                    self.lastRun = parsed
                    if parsed.samples > 0 {
                        let entry = SavedRun(
                            id: UUID(), date: Date(), build: buildLabel, settings: settingsText,
                            logPath: log.path, samples: parsed.samples, medianFPS: parsed.medianFPS,
                            lowFPS: parsed.lowFPS, peakMiB: parsed.peakMiB, peakDeviceMiB: parsed.peakDeviceMiB,
                            seconds: parsed.seconds, outOfMemory: parsed.outOfMemory, gpuErrors: parsed.gpuErrors)
                        self.runs.insert(entry, at: 0)
                        RunsStore.save(self.runs)
                    }
                }
            }
        }
        status = code == 0 ? (kind == .playing ? "Game closed" : "Done") : "Ended with code \(code). See the output."
        refresh()
        refreshCaches()
    }
}
