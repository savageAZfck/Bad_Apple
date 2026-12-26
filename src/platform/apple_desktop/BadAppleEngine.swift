// BadAppleEngine — Swift-native AI engine for Bad Apple.
// Wraps BadAppleMLX inference with persona system and prompt management.
// This replaces the Python daemon for text generation queries.

import Foundation
import BadAppleMLX
import CryptoKit
import IOKit

extension Notification.Name {
    /// Posted when an event should force an immediate Curious self-improvement check.
    static let curiousTrigger = Notification.Name("BadAppleCuriousTrigger")
}

/// Shared proactive-notification queue. Any subsystem appends one JSON line
/// per event to `~/.bad_apple/notify_queue.jsonl`; the menu bar tails it and
/// turns entries into macOS notifications (and spoken alerts when `voice` is
/// set and policy allows). Debounced per kind so trigger storms cannot spam.
enum BadAppleNotify {
    private static let lock = NSLock()
    private static var lastPush: [String: Date] = [:]

    static var path: String {
        NSHomeDirectory() + "/.bad_apple/notify_queue.jsonl"
    }

    /// True when proactive notifications are enabled by policy.
    static var enabled: Bool {
        BadAppleEngine.shared.proactiveNotificationsEnabled
    }

    static func push(kind: String, title: String, body: String,
                     voice: Bool = false, debounceSeconds: TimeInterval = 300,
                     referenceID: String? = nil) {
        guard enabled else { return }
        lock.lock()
        defer { lock.unlock() }
        let now = Date()
        if let last = lastPush[kind], now.timeIntervalSince(last) < debounceSeconds { return }
        lastPush[kind] = now

        let classification: (importance: Int, urgency: Int, requiresAction: Bool)
        if kind.hasPrefix("kill_switch") {
            classification = (5, 5, true)
        } else if kind.hasPrefix("approval:") {
            classification = (4, 4, true)
        } else if kind.hasPrefix("commitment_due") {
            classification = (4, 4, true)
        } else if kind.hasPrefix("task_failed") {
            classification = (4, 3, true)
        } else if kind.hasPrefix("task_done") {
            classification = (2, 1, false)
        } else if kind.hasPrefix("sentinel") {
            classification = (4, 4, true)
        } else if kind.hasPrefix("calendar_soon") {
            classification = (4, 4, true)
        } else if kind.hasPrefix("watcher") {
            classification = (4, 4, true)
        } else {
            classification = (2, 2, false)
        }
        let event = BadAppleHumanEvent(
            id: UUID().uuidString.lowercased(),
            kind: kind,
            title: title,
            body: body,
            importance: classification.importance,
            urgency: classification.urgency,
            requiresAction: classification.requiresAction,
            voiceRequested: voice,
            createdAt: now,
            referenceID: referenceID
        )
        let decision = BadAppleHumanLayer.shared.route(event: event, now: now)
        if decision.channel == .silent { return }
        if decision.channel == .queue {
            try? BadAppleHumanLayer.shared.enqueue(event: event, decision: decision)
            return
        }

        var entry: [String: Any] = [
            "ts": now.timeIntervalSince1970,
            "kind": kind,
            "title": title,
            "body": body,
            "voice": decision.channel == .speak,
            "event_id": event.id,
            "channel": decision.channel.rawValue,
            "reason": decision.reason,
        ]
        if let referenceID {
            entry["reference_id"] = referenceID
        }
        guard let data = try? JSONSerialization.data(withJSONObject: entry),
              var line = String(data: data, encoding: .utf8)
        else { return }
        line += "\n"
        if let handle = FileHandle(forWritingAtPath: path) {
            handle.seekToEndOfFile()
            handle.write(Data(line.utf8))
            try? handle.close()
        } else {
            try? line.write(toFile: path, atomically: true, encoding: .utf8)
        }
    }
}

/// The main AI engine. Loads the model, manages personas, and generates
/// responses directly in-process — no subprocess, no daemon, no Python.
final class BadAppleEngine: @unchecked Sendable {

    // MARK: - Singleton

    static let shared = BadAppleEngine()

    // MARK: - State

    private final class NativeEmbeddingProvider: EmbeddingProvider, @unchecked Sendable {
        let engine: BadAppleEmbeddingEngine
        let fallback = BadAppleLexicalEmbeddingProvider()

        init(engine: BadAppleEmbeddingEngine) {
            self.engine = engine
        }

        func embed(_ text: String) async -> [Float] {
            if let vector = try? await engine.embed(text) {
                return vector
            }
            return await fallback.embed(text)
        }
    }

    private var inference: BadAppleInference
    private lazy var fastInference: BadAppleInference? = {
        guard let fastModelId = BadAppleInference.envFastModelId, !fastModelId.isEmpty else {
            NSLog("[BadAppleEngine] Fast tier disabled: BADAPPLE_FAST_MODEL is empty or unset.")
            return nil
        }
        let config = BadAppleInference.ModelConfig(
            modelId: fastModelId,
            revision: "main",
            maxTokens: 150,
            temperature: 0.6,
            topP: 0.9
        )
        return BadAppleInference(config: config)
    }()
    private var _fastModelLoaded = false
    private var fastModelLoaded: Bool {
        get { stateLock.withLock { _fastModelLoaded } }
        set { stateLock.withLock { _fastModelLoaded = newValue } }
    }
    private var recentSignOffs: [String] = []
    let personaManager = BadApplePersonaManager()
    private let auditLedger = BadAppleAuditLedger()
    private let outputFirewall = BadAppleOutputFirewall()
    private let toolRouter = BadAppleToolRouter()
    private let policyEngine = BadApplePolicyEngine()
    private lazy var toolExecutor: BadAppleToolExecutor = {
        let exec = BadAppleToolExecutor(policyEngine: policyEngine)
        exec.visionProvider = { [weak self] path, prompt in
            guard let self else { return "Vision engine unavailable." }
            return await self.describeImageInternal(at: path, prompt: prompt)
        }
        exec.agentSubmitter = { [weak self] goal, maxSteps in
            guard let self else { return "Error: engine unavailable." }
            let task = try await self.submitAgentTask(goal: goal, maxSteps: maxSteps)
            return "Task \(task.id) \(task.status.rawValue) — \(task.goal) (max \(task.maxSteps) steps). Track with `badapple tasks`."
        }
        exec.humanPersistenceAllowed = { [weak self] in !(self?.privateMode ?? true) }
        exec.outputFirewall = outputFirewall
        return exec
    }()
    private let embeddingEngine = BadAppleEmbeddingEngine()
    private let visionEngine = BadAppleVisionEngine()
    /// Vision model present in the local cache (it loads lazily on first use).
    var visionModelInstalled: Bool {
        BadAppleVisionEngine.isModelCached(configuration: visionEngine.configuration)
    }
    private lazy var semanticCache = BadAppleSemanticCache(
        embeddingProvider: NativeEmbeddingProvider(engine: embeddingEngine)
    )
    private static let nonCacheableResponseTiers: Set<String> = [
        "approval", "human_tool", "human_command", "human_parse_error", "gate_echo",
    ]
    private let rag = BadAppleRAG()
    private let runtime = BadAppleNativeRuntime()
    private let modelOperationGate = BadAppleModelOperationGate()
    private let conversation = BadAppleConversation()
    let modelManager = BadAppleModelManager.shared
    private let approvalLock = NSLock()
    private var pendingApprovals: [String: (name: String, args: [String: String], created: Date)] = [:]
    private let approvalsPath = NSHomeDirectory() + "/.bad_apple/pending_approvals.json"
    private let approvalsLockPath = NSHomeDirectory() + "/.bad_apple/pending_approvals.lock"
    private let approvalTTL: TimeInterval = 24 * 3600

    // MARK: - Conversation Pruning

    /// Maximum number of turns (user+assistant pairs) to keep in conversation history.
    /// Older turns are pruned to prevent unbounded context growth.
    static let maxHistoryTurns = 20

    // MARK: - Prompt Hot-Reload

    private var promptFileURL: URL? {
        let candidates = [
            FileManager.default.currentDirectoryPath + "/prompt.txt",
            NSHomeDirectory() + "/bad_apple/prompt.txt",
            NSHomeDirectory() + "/.bad_apple/prompt.txt",
        ]
        for path in candidates {
            let url = URL(fileURLWithPath: path)
            if FileManager.default.fileExists(atPath: url.path) {
                return url
            }
        }
        return nil
    }
    private var lastPromptMtime: Date?

    // MARK: - Model Integrity

    private var lastConfigHash: String?
    private var curiousAutopilotTask: Task<Void, Never>?
    private var lastCuriousCheck = Date.distantPast
    private let curiousProposalsDir = NSHomeDirectory() + "/.bad_apple/notes/proposed_patches"
    private lazy var agent: BadAppleAgent? = try? BadAppleAgent(
        planner: { [weak self] goal, maximumSteps in
            guard let self else { return [] }
            return try await self.planAgentGoal(goal, maximumSteps: maximumSteps)
        },
        generator: { [weak self] context in
            guard let self else { return .finish("The native engine is unavailable.") }
            return try await self.generateAgentAction(context)
        },
        executor: { [weak self] tool, arguments, _ in
            guard let self else { return "The native engine is unavailable." }
            // Agent-step executions were invisible to the ledger — attest
            // them like every other governed call.
            self.auditLedger.append(
                eventType: "tool_call",
                data: ["name": tool, "arguments": arguments, "via": "agent_step"],
                persona: self.activePersona
            )
            let output = await self.toolExecutor.executeTool(name: tool, args: arguments)
            self.auditLedger.append(
                eventType: "tool_result",
                data: ["name": tool, "result": output],
                persona: self.activePersona
            )
            return output
        },
        replanReporter: { [weak self] taskID, failure in
            self?.auditLedger.append(
                eventType: "agent_replan",
                data: ["task": taskID, "failure": failure],
                persona: self?.activePersona ?? "badapple"
            )
            BadAppleNotify.push(
                kind: "task_replan",
                title: "Replanning",
                body: "A step failed — regenerating the rest of the plan. \(failure)",
                debounceSeconds: 60
            )
        }
    )

    private final class StreamState: @unchecked Sendable {
        private let lock = NSLock()
        private var accumulated = ""
        private var blocked = false

        func filter(_ chunk: String, with firewall: BadAppleOutputFirewall) -> String {
            lock.lock()
            defer { lock.unlock() }
            guard !blocked else { return "" }
            let result = firewall.checkChunk(chunk, accumulated: accumulated)
            accumulated += chunk
            blocked = result.1
            return result.0
        }
    }

    private let stateLock = NSLock()
    private var _isLoaded = false
    private var _isLoading = false
    private var _mainModelBytes: UInt64 = 0
    private var _fastModelBytes: UInt64 = 0
    private var _modelId: String = ""
    private var _modelRevision: String = "main"
    private var _lastTokensPerSecond: Float = 0
    private var _lastTokenCount: Int = 0
    private var _lastDraftAcceptPct: Float = 0
    private var _lastPrefixCache: String = "off"
    private var _lastCacheHit: Bool = false
    private var _lastResponseTier: String = ""
    private var _workspacePath: String?
    private var _airgapEnabled = false
    private var _privateModeEnabled = false
    private var _fastTierEnabled = false
    private var _killed = false
    private var _lastUserActivity = Date()
    private var _workspaceWatcher: BadAppleWorkspaceWatcher?

    var isLoaded: Bool {
        return stateLock.withLock { _isLoaded }
    }

    /// Policy switch for proactive notifications — read by BadAppleNotify.
    var proactiveNotificationsEnabled: Bool { policyEngine.proactiveNotify }

    var killed: Bool {
        get { stateLock.withLock { _killed } }
        set {
            let wasKilled = stateLock.withLock { () -> Bool in
                let old = _killed
                _killed = newValue
                return old
            }
            if newValue, !wasKilled {
                BadAppleNotify.push(
                    kind: "kill_switch",
                    title: "Bad Apple paused",
                    body: "Kill switch engaged — generation and tools are stopped. Say 'resume bad apple' to restart.",
                    voice: true,
                    debounceSeconds: 60
                )
            }
        }
    }

    var isLoading: Bool {
        return stateLock.withLock { _isLoading }
    }

    var modelId: String {
        return stateLock.withLock { _modelId }
    }

    var lastTokensPerSecond: Float {
        return stateLock.withLock { _lastTokensPerSecond }
    }

    var lastTokenCount: Int {
        return stateLock.withLock { _lastTokenCount }
    }

    var lastDraftAcceptPct: Float {
        return stateLock.withLock { _lastDraftAcceptPct }
    }

    var lastPrefixCache: String {
        return stateLock.withLock { _lastPrefixCache }
    }

    func noteUserActivity() {
        stateLock.withLock { _lastUserActivity = Date() }
    }

    var secondsSinceUserActivity: TimeInterval {
        stateLock.withLock { Date().timeIntervalSince(_lastUserActivity) }
    }

    var lastCacheHit: Bool {
        return stateLock.withLock { _lastCacheHit }
    }

    /// The tier the last completed response actually took — cache, approval,
    /// human_tool, fast, main, etc. Metrics must report this, not infer the
    /// tier from configuration flags.
    var lastResponseTier: String {
        return stateLock.withLock { _lastResponseTier }
    }

    var workspacePath: String? {
        get {
            return stateLock.withLock { _workspacePath }
        }
        set {
            stateLock.withLock { _workspacePath = newValue }
            toolExecutor.workspace = newValue
            restartWorkspaceWatcher()
        }
    }

    private func restartWorkspaceWatcher() {
        _workspaceWatcher?.stop()
        _workspaceWatcher = nil
        guard let path = _workspacePath else { return }
        let resolved = (path as NSString).standardizingPath
        guard FileManager.default.fileExists(atPath: resolved) else { return }
        let watcher = BadAppleWorkspaceWatcher(path: resolved)
        watcher.start { [weak self] workspace in
            guard let self else { return }
            Task {
                _ = self.toolExecutor.indexDocuments(path: workspace)
            }
        }
        _workspaceWatcher = watcher
    }

    // MARK: - Air-gap / Private Mode

    var airgap: Bool {
        get {
            return stateLock.withLock { _airgapEnabled }
        }
        set {
            stateLock.withLock { _airgapEnabled = newValue }
        }
    }

    // MARK: - Fast Tier

    /// When enabled, simple queries (math, time, greetings, identity) route to
    /// the 0.5B fast model instead of the deterministic regex path or the 9B.
    var fastTierEnabled: Bool {
        get {
            return stateLock.withLock { _fastTierEnabled }
        }
        set {
            stateLock.withLock { _fastTierEnabled = newValue }
        }
    }

    /// Set the VRAM budget in GB.
    func setVRAMBudgetGB(_ gb: UInt64) async {
        await runtime.setVRAMBudget(gb * 1_073_741_824)
    }

    /// Toggle the model-load admission gate (`BADAPPLE_VRAM_ADMISSION=0`
    /// disables). The gate estimates free memory before load — on hosts
    /// where the resident working set is proven to fit through paging,
    /// the snapshot can be stale-conservative and refuse loads that the
    /// OS would satisfy by reclaiming file-backed pages.
    func setVRAMAdmission(enabled: Bool) async {
        await runtime.setVRAMAdmission(enabled: enabled)
    }

    var privateMode: Bool {
        get {
            return stateLock.withLock { _privateModeEnabled }
        }
        set {
            stateLock.withLock { _privateModeEnabled = newValue }
            auditLedger.paused = newValue
        }
    }

    // MARK: - Roast Bank

    private let roastMoods: [String] = [
        "savage", " dismissive", " deadpan", " theatrical", " cold",
    ]
    private var roastIndex = 0

    /// Rotate to the next roast mood for persona variety.
    func nextRoastMood() -> String {
        let mood = roastMoods[roastIndex % roastMoods.count]
        roastIndex += 1
        return mood.trimmingCharacters(in: .whitespaces)
    }

    // MARK: - Ambient Context

    /// The latest ambient context snapshot (active app, window title, optional screen description).
    private(set) var ambientContext: String?

    /// Minimum seconds between ambient context refreshes.
    private let ambientRefreshInterval: TimeInterval = 5
    private var lastAmbientUpdate: Date?

    /// Minimum seconds between ocular screen descriptions.
    private let ocularRefreshInterval: TimeInterval = {
        let env = ProcessInfo.processInfo.environment["BADAPPLE_OCULAR_INTERVAL"] ?? "0"
        return TimeInterval(env) ?? 0
    }()

    private var lastOcularUpdate: Date?

    /// Minimum seconds between ambient-hearing percept reads.
    private let auralRefreshInterval: TimeInterval = {
        let env = ProcessInfo.processInfo.environment["BADAPPLE_EARS_INTERVAL"] ?? "45"
        return max(TimeInterval(env) ?? 45, 10)
    }()

    private var lastAuralUpdate: Date?

    /// Ambient sight — the eyes organ's cortex side. The menu bar retina
    /// stages changed frames at ~/.bad_apple/eyes_frame.png; the perception
    /// loop describes them against the previous scene and lands `Saw:`
    /// percepts via ~/.bad_apple/ambient_seen.json.
    private var lastVisualUpdate: Date?
    private var eyesPerceptionTask: Task<Void, Never>?
    private var lastSeenFrameMod: Date?
    private var lastSceneDescription = ""
    private var lastEyesDescribe = Date.distantPast

    /// Minimum seconds between ambient-sight percept reads.
    private let visualRefreshInterval: TimeInterval = {
        let env = ProcessInfo.processInfo.environment["BADAPPLE_EYES_INTERVAL"] ?? "30"
        return max(TimeInterval(env) ?? 30, 5)
    }()

    /// Whether ambient sight is allowed. Off by default — the control file
    /// at ~/.bad_apple/eyes is the opt-in switch (mirrors ears), and the
    /// BADAPPLE_EYES env var forces it on for headless runs.
    var eyesEnabled: Bool {
        if FileManager.default.fileExists(atPath: NSHomeDirectory() + "/.bad_apple/eyes") {
            return true
        }
        let env = ProcessInfo.processInfo.environment["BADAPPLE_EYES"] ?? "0"
        return env == "1" || env.lowercased() == "true" || env.lowercased() == "on"
    }

    /// Thermodynamic governor verdict — set from the thermal percept file
    /// written by the supervisor (`/var/lib/bad_apple/thermal.json`).
    private var thermalThrottle = false
    private var thermalStress = 0.0

    /// Whether ambient updates are allowed. Off by default for air-gap / privacy.
    var ambientEnabled: Bool {
        let env = ProcessInfo.processInfo.environment["BADAPPLE_AMBIENT"] ?? "0"
        return env == "1" || env.lowercased() == "true" || env.lowercased() == "on"
    }

    /// Whether ocular screen capture is allowed. Off by default.
    var ocularEnabled: Bool {
        let env = ProcessInfo.processInfo.environment["BADAPPLE_OCULAR"] ?? "0"
        return env == "1" || env.lowercased() == "true" || env.lowercased() == "on"
    }

    /// Whether ambient hearing is allowed. Off by default — audio is the most
    /// privacy-dense sense, so it requires an explicit opt-in: the control
    /// file at ~/.bad_apple/ears (the same switch the menu bar's capture loop
    /// honors) or the BADAPPLE_EARS env var.
    var auralEnabled: Bool {
        if FileManager.default.fileExists(atPath: NSHomeDirectory() + "/.bad_apple/ears") {
            return true
        }
        let env = ProcessInfo.processInfo.environment["BADAPPLE_EARS"] ?? "0"
        return env == "1" || env.lowercased() == "true" || env.lowercased() == "on"
    }

    /// Resolve a helper binary next to the executable, inside the app bundle, or in target/release.
    private func helperURL(named: String) -> URL? {
        let fm = FileManager.default
        // 1. Next to the current executable.
        if let exe = ProcessInfo.processInfo.arguments.first.map(URL.init(fileURLWithPath:)) {
            let candidate = exe.deletingLastPathComponent().appendingPathComponent(named)
            if fm.isExecutableFile(atPath: candidate.path) {
                return candidate
            }
        }
        // 2. Inside the app bundle (engine may be installed as a helper or the bundle may be next to it).
        if let exe = ProcessInfo.processInfo.arguments.first.map(URL.init(fileURLWithPath:)) {
            var bundle = exe
            while bundle.pathComponents.count > 2 {
                if bundle.lastPathComponent.hasSuffix(".app") {
                    let candidate = bundle.appendingPathComponent("Contents/Helpers/").appendingPathComponent(named)
                    if fm.isExecutableFile(atPath: candidate.path) {
                        return candidate
                    }
                    break
                }
                bundle = bundle.deletingLastPathComponent()
            }
        }
        // 3. Hard-coded release and app paths.
        let candidates = [
            "/Applications/Bad Apple.app/Contents/Helpers/\(named)",
            "/usr/local/lib/bad_apple/\(named)",
            "\(NSHomeDirectory())/bad_apple/\(named)",
        ]
        for path in candidates {
            if fm.isExecutableFile(atPath: path) {
                return URL(fileURLWithPath: path)
            }
        }
        return nil
    }

    /// Run a helper and return its stdout as a string.
    private func runHelper(_ url: URL, arguments: [String], timeout: TimeInterval = 10) -> String? {
        let task = Process()
        task.executableURL = url
        task.arguments = arguments
        let pipe = Pipe()
        task.standardOutput = pipe
        task.standardError = FileHandle.nullDevice
        do {
            try task.run()
        } catch {
            return nil
        }
        let deadline = Date().addingTimeInterval(timeout)
        while task.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.05)
        }
        if task.isRunning {
            task.terminate()
            return nil
        }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        return String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Update the ambient context from the `BadAppleAmbient` helper or AppleScript fallback.
    /// Returns the captured context even if ocular capture is still running.
    func updateAmbientContext() {
        guard ambientEnabled else { return }
        if let last = lastAmbientUpdate, Date().timeIntervalSince(last) < ambientRefreshInterval { return }
        lastAmbientUpdate = Date()

        var parts: [String] = []

        // Prefer the native helper for richer, reliable context.
        if let helper = helperURL(named: "BadAppleAmbient") {
            if let output = runHelper(helper, arguments: []),
               let data = output.data(using: .utf8),
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: String] {
                let app = json["app"] ?? "Unknown"
                let window = json["window"] ?? ""
                parts.append("Active app: \(app)")
                if !window.isEmpty {
                    parts.append("Window: \(window)")
                }
            }
        }

        // AppleScript fallback if the helper is not available.
        if parts.isEmpty {
            let script = """
            tell application "System Events"
                set frontApp to name of first application process whose frontmost is true
                set frontWindow to ""
                try
                    set frontWindow to title of front window of (first application process whose frontmost is true)
                end try
                return frontApp & "|" & frontWindow
            end tell
            """
            var errorInfo: NSDictionary?
            if let result = NSAppleScript(source: script)?.executeAndReturnError(&errorInfo) {
                let value = result.stringValue ?? ""
                let split = value.split(separator: "|", maxSplits: 1, omittingEmptySubsequences: false)
                let app = split.first.map(String.init) ?? "Unknown"
                let window = split.count > 1 ? String(split[1]) : ""
                parts.append("Active app: \(app)")
                if !window.isEmpty {
                    parts.append("Window: \(window)")
                }
            }
        }

        // Reuse any existing ocular description or ambient transcript without losing it.
        if let existing = ambientContext {
            for line in existing.components(separatedBy: .newlines) {
                if line.starts(with: "Screen:") || line.starts(with: "Heard:") || line.starts(with: "Saw:") || line.starts(with: "Thermal:") || line.starts(with: "Up next:") {
                    parts.append(line)
                }
            }
        }

        if !parts.isEmpty {
            ambientContext = parts.joined(separator: "\n")
        }
    }

    /// Refresh ambient, ocular, aural, and visual context for the next prompt.
    func refreshAmbientContext() async {
        updateAmbientContext()
        await updateOcularContext()
        updateAuralContext()
        updateVisualContext()
        updateThermalContext()
    }

    /// The eyes organ's continuous perception loop — the cortex half. While
    /// the eyes control file exists, watch the retina's frame handoff
    /// (~/.bad_apple/eyes_frame.png); on mtime change, describe the frame
    /// against the previous scene description so the percept carries
    /// *change* — "switched to Slack" — not a stateless caption. That is the
    /// difference between a screenshot feature and vision: temporal
    /// continuity. Describes are rate-limited; when the scene churns faster
    /// than the VLM can narrate, the newest frame wins and old ones drop.
    /// Only one process may run the VLM over the retina frame. When the
    /// daemon is up it owns the eyes; an in-process engine (menu bar) would
    /// otherwise load a second Qwen2-VL and describe the same frames.
    /// Ambient sight only needs "what app / what changed", not OCR-grade
    /// detail: 768 × 28 × 28 ≈ 0.6 MP (~770 vision tokens).
    static var eyesMaxPixels: Int {
        ProcessInfo.processInfo.environment["BADAPPLE_EYES_MAX_PIXELS"].flatMap(Int.init) ?? 602_112
    }

    static var ownsEyesOrgan: Bool {
        ProcessInfo.processInfo.processName == "badapple-engine"
            || !FileManager.default.fileExists(atPath: "/var/run/badapple/substrate_mlx.sock")
    }

    /// The Neural Engine brain is ~8 GB resident; only the daemon may hold it.
    /// Delay the cold load so the daemon's socket and main model settle first.
    func startANEBrainIfOwner(delaySeconds: UInt64? = nil) {
        guard ProcessInfo.processInfo.processName == "badapple-engine" else { return }
        let delay = delaySeconds
            ?? ProcessInfo.processInfo.environment["BADAPPLE_ANE_START_DELAY_S"].flatMap(UInt64.init) ?? 30
        Task.detached(priority: .utility) {
            try? await Task.sleep(nanoseconds: delay * 1_000_000_000)
            await BadAppleANEBrain.shared.startIfEnabled()
            // The watchdog starts with the brain it watches — separate
            // artifact, separate handle, same dedicated silicon.
            await BadAppleANESentinel.shared.startIfEnabled()
            // The deliberating council co-resides on the ANE — LLM
            // judges above the deterministic seats' fast pre-filter.
            await BadAppleANECouncil.shared.startIfEnabled()
            // Tier-4 cross-silicon speculative decoding: the 0.6B
            // drafts on the ANE, the 7B verifies on the GPU.
            await BadAppleANEDrafter.shared.startIfEnabled()
        }
    }

    func startEyesPerceptionLoop() {
        guard eyesPerceptionTask == nil else { return }
        eyesPerceptionTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                guard self.eyesEnabled, Self.ownsEyesOrgan else {
                    try? await Task.sleep(nanoseconds: 5_000_000_000)
                    continue
                }
                let framePath = NSHomeDirectory() + "/.bad_apple/eyes_frame.png"
                let attrs = try? FileManager.default.attributesOfItem(atPath: framePath)
                if let mod = attrs?[.modificationDate] as? Date,
                   self.lastSeenFrameMod != mod {
                    self.lastSeenFrameMod = mod
                    // Describe-rate floor: scene churn faster than the VLM
                    // drops intermediate frames — newest context wins.
                    if Date().timeIntervalSince(self.lastEyesDescribe) >= 8 {
                        self.lastEyesDescribe = Date()
                        let prev = self.lastSceneDescription
                        let prompt = prev.isEmpty
                            ? "Describe what is on this computer screen in one concise sentence."
                            : "Scene before: \(prev). What changed? Answer in one short sentence."
                        var desc = await self.describeImageInternal(
                            at: framePath, prompt: prompt, maxPixels: Self.eyesMaxPixels)
                        // Small VLMs parrot instruction scaffolding — cut any
                        // echoed prompt tail from the percept.
                        for marker in ["In one concise", "describe what", "Scene before:", "Answer in one", "What changed?"] {
                            if let r = desc.range(of: marker, options: .caseInsensitive) {
                                desc = String(desc[..<r.lowerBound])
                            }
                        }
                        desc = Self.cleanedVisionDescription(desc)
                        if !desc.isEmpty {
                            self.lastSceneDescription = desc
                            let payload: [String: Any] = [
                                "seen": desc,
                                "ts": Date().timeIntervalSince1970,
                            ]
                            if let data = try? JSONSerialization.data(withJSONObject: payload) {
                                let seenPath = NSHomeDirectory() + "/.bad_apple/ambient_seen.json"
                                try? data.write(to: URL(fileURLWithPath: seenPath), options: .atomic)
                            }
                        }
                    }
                }
                try? await Task.sleep(nanoseconds: 2_000_000_000)
            }
        }
    }

    /// Clean a VLM description before it can enter prompt context: cut
    /// echoed prompt text, repeated-token loops, and overlong output; reject
    /// empty, error, or collapsed ("the") fragments.
    static func cleanedVisionDescription(_ raw: String) -> String {
        var desc = raw
        for marker in ["In one concise", "describe what", "Scene before:", "Answer in one", "What changed?"] {
            if let r = desc.range(of: marker, options: .caseInsensitive) {
                desc = String(desc[..<r.lowerBound])
            }
        }
        desc = truncateDegenerateRepetition(desc)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if desc.isEmpty || desc.hasPrefix("Error describing") { return "" }
        if desc.count > 300 {
            desc = String(desc.prefix(300)).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        let words = desc.split(whereSeparator: { $0.isWhitespace })
        if desc.count < 8 || words.count < 2 { return "" }
        return desc
    }

    /// Small VLMs degenerate into repetition loops ("The The The …", or a
    /// phrase cycling endlessly). Cut the description at the first repeated
    /// block: a word repeated ≥4 times consecutively, or a ≥2-word phrase
    /// appearing for the third time.
    static func truncateDegenerateRepetition(_ text: String) -> String {
        var words: [String] = text.lowercased().split(separator: " ").map(String.init)
        // consecutive single-word run ("the the the the")
        var run = 1
        if words.count > 1 {
            for i in 1..<words.count {
                run = words[i] == words[i - 1] ? run + 1 : 1
                if run >= 4 {
                    words = Array(words[..<(i - run + 2)])
                    break
                }
            }
        }
        // recurring multi-word phrase (n = 2...6), third sighting wins the cut
        let n = words.count
        outer: for k in 2...max(2, min(6, n / 3)) {
            var seen: [Array<String>: Int] = [:]
            var i = 0
            while i + k <= n {
                let gram = Array(words[i..<(i + k)])
                seen[gram, default: 0] += 1
                if seen[gram] == 3 {
                    words = Array(words[..<i])
                    break outer
                }
                i += 1
            }
        }
        return words.joined(separator: " ")
    }

    /// Read the latest ambient-sight percept written by the perception loop
    /// and expose it to the prompt as a `Saw:` line — parallel to `Heard:`.
    /// Stale percepts expire: ambient sight describes now, not minutes ago.
    func updateVisualContext() {
        guard eyesEnabled else { return }
        if let last = lastVisualUpdate, Date().timeIntervalSince(last) < visualRefreshInterval { return }
        lastVisualUpdate = Date()

        let seenPath = NSHomeDirectory() + "/.bad_apple/ambient_seen.json"
        var seen = ""
        var seenAge = TimeInterval.greatestFiniteMagnitude
        if let data = try? Data(contentsOf: URL(fileURLWithPath: seenPath)),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            seen = Self.cleanedVisionDescription(json["seen"] as? String ?? "")
            if let ts = json["ts"] as? TimeInterval {
                seenAge = Date().timeIntervalSince1970 - ts
            }
        }
        if seenAge > visualRefreshInterval * 3 { seen = "" }

        var parts = ambientContext?.components(separatedBy: .newlines) ?? []
        parts.removeAll { $0.starts(with: "Saw:") }
        if !seen.isEmpty {
            parts.append("Saw: \(seen)")
            ambientContext = parts.joined(separator: "\n")
        } else if ambientContext != nil {
            ambientContext = parts.isEmpty ? nil : parts.joined(separator: "\n")
        }
    }

    /// Read the latest ambient-hearing percept written by the menu bar app —
    /// the organ that holds the microphone TCC grant — and expose it to the
    /// prompt as a `Heard:` line. The control file at ~/.bad_apple/ears is the
    /// opt-in switch; a stale percept (older than a few refresh intervals) is
    /// dropped because old speech is not ambient context.
    func updateAuralContext() {
        guard auralEnabled else { return }
        if let last = lastAuralUpdate, Date().timeIntervalSince(last) < auralRefreshInterval { return }
        lastAuralUpdate = Date()

        let heardURL = URL(fileURLWithPath: NSHomeDirectory() + "/.bad_apple/ambient_heard.json")
        var heard = ""
        var heardAge = TimeInterval.greatestFiniteMagnitude
        if let data = try? Data(contentsOf: heardURL),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            heard = (json["heard"] as? String)
                .map(Self.truncateDegenerateRepetition)?
                .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            if let ts = json["ts"] as? TimeInterval {
                heardAge = Date().timeIntervalSince1970 - ts
            }
        }
        // Stale percepts expire: ambient context describes now, not minutes ago.
        if heardAge > auralRefreshInterval * 3 { heard = "" }

        var parts = ambientContext?.components(separatedBy: .newlines) ?? []
        parts.removeAll { $0.starts(with: "Heard:") }
        if !heard.isEmpty {
            parts.append("Heard: \(heard)")
            ambientContext = parts.joined(separator: "\n")
        } else if ambientContext != nil {
            ambientContext = parts.isEmpty ? nil : parts.joined(separator: "\n")
        }
    }

    /// Read the thermodynamic governor verdict written by the supervisor.
    /// A fresh report (<10 min) with `throttle: true` caps generation length
    /// and tells the model to be terse; a missing or stale file means the
    /// governor is not running and the brain is unaffected.
    func updateThermalContext() {
        let path = ProcessInfo.processInfo.environment["BADAPPLE_THERMAL_FILE"]
            ?? "/var/lib/bad_apple/thermal.json"
        var throttle = false
        var stress = 0.0
        if let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let ts = json["ts"] as? TimeInterval,
           Date().timeIntervalSince1970 - ts < 600 {
            throttle = json["throttle"] as? Bool ?? false
            stress = json["stress"] as? Double ?? 0.0
        }
        thermalThrottle = throttle
        thermalStress = stress

        var parts = ambientContext?.components(separatedBy: .newlines) ?? []
        parts.removeAll { $0.starts(with: "Thermal:") }
        if throttle {
            parts.append(String(format: "Thermal: system under stress (%.0f%%) — answer tersely", stress * 100))
        }
        if throttle || ambientContext != nil {
            ambientContext = parts.isEmpty ? nil : parts.joined(separator: "\n")
        }
    }

    /// Capture the screen and describe it with the vision model, appending the
    /// result to `ambientContext` when ready. This is off by default; set
    /// `BADAPPLE_OCULAR=1` and an optional `BADAPPLE_OCULAR_INTERVAL` in seconds.
    func updateOcularContext() async {
        guard ocularEnabled else { return }
        // The engine daemon is not the app bundle: macOS checks screen capture
        // against the daemon's code identity, denies it, and returns a blank
        // frame. The menu bar app owns Screen Recording and stages frames via
        // the eyes organ; the daemon only describes the staged frame.
        if ProcessInfo.processInfo.processName == "badapple-engine" {
            if let ctx = ambientContext {
                let parts = ctx.components(separatedBy: .newlines).filter { !$0.starts(with: "Screen:") }
                ambientContext = parts.isEmpty ? nil : parts.joined(separator: "\n")
            }
            return
        }
        if let last = lastOcularUpdate, ocularRefreshInterval > 0, Date().timeIntervalSince(last) < ocularRefreshInterval { return }

        let capturePath = "/var/tmp/badapple_ocular.png"
        guard let helper = helperURL(named: "BadAppleScreenCapture") else { return }
        let output = runHelper(helper, arguments: ["--output", capturePath], timeout: 15)
        guard output == capturePath, FileManager.default.fileExists(atPath: capturePath) else {
            lastOcularUpdate = Date()
            return
        }

        let raw = await describeImageInternal(at: capturePath, prompt: "Describe what is on screen in one concise sentence.")
        lastOcularUpdate = Date()
        let description = Self.cleanedVisionDescription(raw)

        var parts = ambientContext?.components(separatedBy: .newlines) ?? []
        // Replace any existing screen line.
        parts.removeAll { $0.starts(with: "Screen:") }
        if !description.isEmpty {
            parts.append("Screen: \(description)")
        }
        ambientContext = parts.isEmpty ? nil : parts.joined(separator: "\n")
    }

    // MARK: - Init

    private init() {
        auditLedger.extraContextProvider = { [policyEngine] in
            policyEngine.ledgerContext()
        }
        inference = BadAppleInference.createDefault()
        let defaultModelId = BadAppleInference.defaultConfig.modelId
        stateLock.withLock { _modelId = defaultModelId }
        personaManager.setCurrentModel(repoId: defaultModelId)
        try? FileManager.default.createDirectory(
            atPath: curiousProposalsDir,
            withIntermediateDirectories: true,
            attributes: nil
        )
        let cacheMB = ProcessInfo.processInfo.environment["BADAPPLE_MLX_CACHE_MB"].flatMap(Int.init) ?? 512
        BadAppleInference.limitBufferCache(bytes: cacheMB * 1_048_576)
        BadAppleInference.configureMemoryBudget()
        updateCuriousAutopilotLoop()
        startEyesPerceptionLoop()
        startANEBrainIfOwner()

        // Defer an initial Curious check after the engine has had time to settle.
        Task { [weak self] in
            try? await Task.sleep(nanoseconds: 60 * 1_000_000_000)
            guard let self = self, self.curiousAutopilotLevel() != "off" else { return }
            self.triggerCuriousAutopilot(reason: "engine startup")
        }
    }

    /// Replace the default main-model configuration before any load. No-op if
    /// a model is already loaded or loading. Used by the native daemon to honour
    /// `BADAPPLE_MODEL` / `BADAPPLE_MAIN_MODEL`.
    func configureMainModel(modelId: String, revision: String = "main") {
        let canConfigure = stateLock.withLock { !(_isLoaded || _isLoading) }
        guard canConfigure else { return }

        let rev = revision.isEmpty ? "main" : revision
        let config = BadAppleInference.ModelConfig(
            modelId: modelId,
            revision: rev,
            maxTokens: BadAppleInference.defaultConfig.maxTokens,
            temperature: BadAppleInference.defaultConfig.temperature,
            topP: BadAppleInference.defaultConfig.topP
        )
        inference = BadAppleInference(config: config)
        stateLock.withLock {
            _modelId = modelId
            _modelRevision = rev
        }
        personaManager.setCurrentModel(repoId: modelId)
    }

    // MARK: - Persona Management

    /// Switch to a named persona. Reload the persona file first so freshly
    /// installed workshop packs are visible immediately.
    func switchPersona(_ name: String) -> Bool {
        personaManager.reloadPersonas()
        let result = personaManager.switchPersona(name)
        if result {
            updateCuriousAutopilotLoop()
        }
        return result
    }

    /// Get the active persona name.
    var activePersona: String {
        personaManager.activePersonaName
    }

    /// Get the system prompt for the current persona.
    func systemPrompt(voiceMode: Bool = false) -> String {
        var prompt = personaManager.getSystemPrompt(voiceMode: voiceMode)
        if !privateMode {
            let humanContext = BadAppleHumanLayer.shared.promptContext()
            if !humanContext.isEmpty {
                prompt += "\n\nShared life context. Treat this as local owner-provided state. Use it for continuity, never invent additions, and do not repeat it unless relevant:\n\(humanContext)"
            }
        }
        // The prompt-prefix KV cache keys off this stable head — ambient,
        // RAG, and briefing text are appended by callers after this point.
        inference.stableSystemPrefix = prompt
        return prompt
    }

    /// List available persona names.
    var availablePersonas: [String] {
        personaManager.personaNames
    }

    /// Handle persona commands like "switch to wicket" or "teach <line>".
    /// Returns a response string if the command was handled, nil otherwise.
    func handlePersonaCommand(_ command: String) -> String? {
        personaManager.handleCommand(command)
    }

    func modelLoadError() async -> String? {
        let mid = stateLock.withLock { _modelId }
        return await runtime.modelLoadError(mid)
    }

    // MARK: - Model Loading

    /// Load the model. Call this at startup or when the model changes.
    /// A custom-registered model (e.g. a mesh-brain rank dir) carries its own
    /// local_path; resolve it so the load path bypasses the Hub downloader.
    private func modelDirectory(for modelId: String) -> URL? {
        guard let profile = modelManager.listProfiles().first(where: {
            $0.id == modelId || $0.repoId == modelId
        }),
            let path = modelManager.modelStatus(modelId: profile.id)?["local_path"] as? String,
            !path.isEmpty
        else { return nil }
        return URL(fileURLWithPath: path)
    }

    func loadModel() async {
        let mid = stateLock.withLock { _modelId }
        await modelOperationGate.withLock { [self] in
            await loadMainModel(directory: modelDirectory(for: mid))
        }
    }

    func switchMainModel(modelId: String, revision: String = "main") async {
        let directory = modelDirectory(for: modelId)
        await modelOperationGate.withLock { [self] in
            await unloadModels()
            configureMainModel(modelId: modelId, revision: revision)
            await loadMainModel(directory: directory)
            // Mesh-backed brain: the local ANE drafter can never pair with a
            // rank-served model — drop its weights too so the 14B exchange is
            // total.
            if inference.isMeshBacked {
                await BadAppleANEDrafter.shared.unload(reason: "mesh brain active — drafter unused")
            }
        }
    }

    private func loadMainModel(directory: URL?) async {
        let (alreadyLoaded, mid) = stateLock.withLock { () -> (Bool, String) in
            let loaded = _isLoaded || _isLoading
            if !loaded { _isLoading = true }
            return (loaded, _modelId)
        }
        if alreadyLoaded { return }
        await runtime.markModelLoading(mid)

        // VRAM admission check: refuse to load if the model won't fit.
        let admission: @Sendable (UInt64) async throws -> Void = { [self] bytes in
            if let reason = await runtime.reserveModelMemory(mid, bytes: bytes) {
                throw BadAppleInference.InferenceError.modelLoadFailed("VRAM admission denied: \(reason)")
            }
            stateLock.withLock { _mainModelBytes = bytes }
        }
        do {
            if let directory {
                try await inference.loadModel(from: directory, admission: admission)
            } else {
                try await inference.loadModel(admission: admission)
            }
            guard await inference.ready else { throw BadAppleInference.InferenceError.modelNotLoaded }
            stateLock.withLock { _isLoaded = true }
            await BadAppleANEBrain.shared.setMainBrainReserve(bytes: 0)
            startANEBrainIfOwner(delaySeconds: 5)
            await applyDreamAdapterIfPresent()
            await runtime.markModelReady(mid)
            BadAppleProvenance.shared.recordLoad(
                modelId: mid,
                revision: stateLock.withLock { _modelRevision },
                directory: directory?.path,
                modelBytes: stateLock.withLock { _mainModelBytes },
                policyContext: policyEngine.ledgerContext()
            )
            Task {
                await runtime.markModelLoading(embeddingEngine.configuration.modelId)
                do {
                    try await embeddingEngine.loadModel()
                    await runtime.markModelReady(embeddingEngine.configuration.modelId)
                    NSLog("[BadAppleEngine] Native embedding model loaded")
                } catch {
                    NSLog("[BadAppleEngine] Native embedding model failed: %@", error.localizedDescription)
                    await runtime.markModelFailed(
                        embeddingEngine.configuration.modelId,
                        error: error.localizedDescription
                    )
                }
            }
        } catch {
            NSLog("[BadAppleEngine] Failed to load model: %@", error.localizedDescription)
            let reserved = stateLock.withLock { () -> UInt64 in
                _isLoaded = false
                defer { _mainModelBytes = 0 }
                return _mainModelBytes
            }
            await runtime.releaseModelMemory(reserved)
            await runtime.markModelFailed(mid, error: error.localizedDescription)
            // GPU brain unavailable — the Neural Engine brain becomes the fallback.
            await BadAppleANEBrain.shared.setMainBrainReserve(bytes: 0)
            startANEBrainIfOwner(delaySeconds: 0)
            triggerCuriousAutopilot(reason: "model load failed: \(error.localizedDescription)")
        }
        stateLock.withLock { _isLoading = false }
    }

    /// Load from a local directory (e.g., HuggingFace cache).
    func loadModel(from directory: URL) async {
        await modelOperationGate.withLock { [self] in
            await loadMainModel(directory: directory)
        }
    }

    // MARK: - Generation

    private func conversationSessionID() -> String {
        let state = BadAppleHumanLayer.shared.snapshot()
        if let activeID = state.activeConversationThreadID,
           let thread = state.conversationThreads.first(where: {
               $0.id == activeID
                   && ($0.status == .active || $0.status == .waiting)
           }) {
            return thread.sessionID
        }
        if privateMode { return "default" }
        return (try? BadAppleHumanLayer.shared.activeConversationThread().sessionID) ?? "default"
    }

    private func inferenceHistory(sessionID: String) -> [BadAppleInference.ChatMessage] {
        // Sanitize stored assistant turns at replay time too — turns written
        // before sanitizeToolMarkup learned a dialect still carry it on disk.
        // Turns that were nothing but markup (or empty) are dropped with the
        // user turn that prompted them: replayed, a run of truncated
        // `{"name":"x` answers teaches the model that an assistant turn ends
        // right after the tool name, and it stops there on every call.
        var out: [BadAppleInference.ChatMessage] = []
        for message in conversation.loadConversation(sessionId: sessionID) {
            guard message.role == "assistant" else {
                out.append(BadAppleInference.ChatMessage(role: message.role, content: message.content))
                continue
            }
            let content = sanitizeToolMarkup(message.content)
            if Self.isDeadToolTurn(content) {
                if out.last?.role == "user" { out.removeLast() }
                continue
            }
            out.append(BadAppleInference.ChatMessage(role: "assistant", content: content))
        }
        return Array(out.suffix(Self.maxHistoryTurns * 2))
    }

    /// An assistant turn that carries no answer: empty, or only unexecuted
    /// tool markup that sanitized down to the fallback line.
    private static func isDeadToolTurn(_ sanitized: String) -> Bool {
        let trimmed = sanitized.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty || trimmed == toolMarkupFallback
    }

    private func saveTurn(prompt: String, response: String, sessionID: String) {
        // Private mode: skip persistence entirely.
        guard !privateMode else { return }
        // Never write gate phrasing into model-facing history — replayed as
        // an assistant turn it teaches the model to *imitate* the approval
        // prompt (dead ids and all). Store a marker that keeps the fact
        // without teaching the format. Same for `approve <id>`/`deny <id>`
        // user turns — the verdict survives, the affordance doesn't.
        let stored: String
        if Self.looksLikeGateEcho(response) {
            stored = "[system] a gated action was proposed and is awaiting your decision"
        } else {
            stored = sanitizeToolMarkup(response)
        }
        // A turn with no answer in it (empty, or a tool call that never ran)
        // stays on the ledger but out of model-facing history.
        if Self.isDeadToolTurn(stored) { return }
        let trimmedPrompt = prompt.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let storedPrompt = trimmedPrompt.hasPrefix("approve ")
            || trimmedPrompt.hasPrefix("deny ")
            ? "[user decided a pending action]"
            : prompt
        conversation.appendTurn(sessionId: sessionID, prompt: storedPrompt, response: stored)
    }

    func resetConversation() {
        guard !privateMode else { return }
        conversation.clearConversation(sessionId: conversationSessionID())
    }

    private func planAgentGoal(
        _ goal: String,
        maximumSteps: Int
    ) async throws -> [BadAppleAgentPlannedStep] {
        let result = try await inference.generate(
            prompt: "Break this goal into at most \(maximumSteps) concrete steps. Return only a JSON array of objects with an instruction string. Goal: \(goal)",
            systemPrompt: "You are a task planner. Return valid JSON only.",
            maxTokens: 256,
            temperature: 0
        )
        if let start = result.text.firstIndex(of: "["),
           let end = result.text.lastIndex(of: "]"),
           start <= end,
           let data = String(result.text[start...end]).data(using: .utf8),
           let objects = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] {
            let steps = objects.prefix(maximumSteps).compactMap { object -> BadAppleAgentPlannedStep? in
                guard let instruction = object["instruction"] as? String,
                      !instruction.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
                return BadAppleAgentPlannedStep(instruction: instruction)
            }
            if !steps.isEmpty { return steps }
        }
        return [BadAppleAgentPlannedStep(instruction: goal)]
    }

    private func generateAgentAction(
        _ context: BadAppleAgentGenerationContext
    ) async throws -> BadAppleAgentAction {
        let tools = toolRouter.allToolsForPrompt() ?? "No tools are available."
        let agentSystem = """
        You are the Bad Apple agent executor. You are given a goal and a single step.
        Pick exactly one tool for the step, or mark the step finished.
        - If a tool is needed, output ONLY: <tool_call>{"name":"tool_name","arguments":{"param":"value"}}</tool_call>
        - If this step is done, output ONLY: <done>short plain-English summary of what this step produced</done>
        Do not add prose, sign-offs, markdown, or explanations. Use only the exact tool names shown below.
        """
        let history = context.completedSteps.map { step -> String in
            let outcome = (step.error.isEmpty ? step.result : "ERROR: \(step.error)")
                .replacingOccurrences(of: "\n", with: " ")
            return "\(step.index + 1). \(step.instruction) → \(step.tool): \(outcome.prefix(300))"
        }.joined(separator: "\n")
        let historyBlock = history.isEmpty ? "" : "\nCompleted steps so far:\n\(history)\n"
        let prompt = """
        Goal: \(context.goal)
        Step \(context.stepIndex + 1) of \(context.maxSteps): \(context.plannedStep.instruction)
        \(historyBlock)
        \(tools)

        Rules:
        - This is step \(context.stepIndex + 1) of \(context.maxSteps). If it is not the last step, you MUST call a tool. Do not finish early.
        - Only use `<done>` on the final step, or if the goal is fully complete.
        - Do not summarize or make up results. If the step says to run, inspect, search, check, or write, use the matching tool.
        - Output one `<tool_call>` block or one `<done>` block. Nothing else.
        """
        let result = try await inference.generate(
            prompt: prompt,
            systemPrompt: agentSystem,
            maxTokens: 256,
            temperature: 0
        )

        let text = result.text.trimmingCharacters(in: .whitespacesAndNewlines)

        // Look for a finished step.
        if let doneStart = text.range(of: "<done>")?.upperBound,
           let doneEnd = text.range(of: "</done>", range: doneStart..<text.endIndex)?.lowerBound {
            let summary = String(text[doneStart..<doneEnd])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return .finish(summary.isEmpty ? "Step completed." : summary)
        }

        // Look for a tool call.
        if let call = toolRouter.extractToolCalls(text: text).first {
            return BadAppleAgentAction.call(
                tool: call.name,
                arguments: call.args,
                thought: ""
            )
        }

        return .finish(postprocessOutput(text))
    }

    /// Pending approvals persist to disk so a daemon restart does not strand
    /// an outstanding `approve <id>` — entries expire after approvalTTL.
    /// The store is shared across processes (daemon + menu-bar engine), so
    /// every call re-reads the file: a once-per-process load would leave
    /// approvals created by the other engine invisible here. The file is
    /// tiny; correctness beats a cached read.
    private func ensureApprovalsLoaded() {
        // Caller must hold approvalLock and the file lock.
        pendingApprovals.removeAll(keepingCapacity: true)
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: approvalsPath)),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: [String: Any]]
        else { return }
        let now = Date()
        for (id, entry) in obj {
            guard let name = entry["name"] as? String,
                  let args = entry["args"] as? [String: String] else { continue }
            let created = (entry["created"] as? Double).map { Date(timeIntervalSince1970: $0) } ?? now
            guard now.timeIntervalSince(created) < approvalTTL else { continue }
            pendingApprovals[id] = (name, args, created)
        }
    }

    private func persistApprovals() {
        // Caller must hold approvalLock and the file lock.
        var obj: [String: [String: Any]] = [:]
        let now = Date()
        for (id, call) in pendingApprovals where now.timeIntervalSince(call.created) < approvalTTL {
            obj[id] = ["name": call.name, "args": call.args, "created": call.created.timeIntervalSince1970]
        }
        if let data = try? JSONSerialization.data(withJSONObject: obj) {
            try? data.write(to: URL(fileURLWithPath: approvalsPath), options: .atomic)
        }
    }

    /// Cross-process mutual exclusion for pending_approvals.json — the
    /// daemon and the in-process menu-bar engine share the file, so the
    /// process-local approvalLock alone cannot serialize a
    /// read-modify-write. The flock goes on a stable sidecar file: the data
    /// file is swapped by atomic rename on every write, so a lock on it
    /// would order two different inodes and never actually exclude.
    private func withApprovalsFileLock<T>(_ body: () -> T) -> T {
        let fd = open(approvalsLockPath, O_RDWR | O_CREAT, 0o600)
        guard fd >= 0 else { return body() }
        flock(fd, LOCK_EX)
        defer { flock(fd, LOCK_UN); close(fd) }
        return body()
    }

    private func createApproval(name: String, args: [String: String]) -> String {
        let id = String(UUID().uuidString.lowercased().prefix(8))
        approvalLock.lock()
        withApprovalsFileLock {
            ensureApprovalsLoaded()
            pendingApprovals[id] = (name, args, Date())
            persistApprovals()
        }
        approvalLock.unlock()
        BadAppleNotify.push(
            kind: "approval:\(name)",
            title: "Bad Apple needs approval",
            body: "`\(name)` is waiting — reply `approve \(id)` to allow once.",
            voice: true,
            debounceSeconds: 120,
            referenceID: id
        )
        return id
    }

    private func takeApproval(from prompt: String) -> (approved: Bool, id: String, name: String, args: [String: String])? {
        let parts = prompt.lowercased().split(whereSeparator: { $0.isWhitespace })
        guard parts.count == 2, parts[0] == "approve" || parts[0] == "deny" else { return nil }
        let id = String(parts[1])
        approvalLock.lock()
        defer { approvalLock.unlock() }
        return withApprovalsFileLock {
            ensureApprovalsLoaded()
            guard let call = pendingApprovals.removeValue(forKey: id) else { return nil }
            persistApprovals()
            return (parts[0] == "approve", id, call.name, call.args)
        }
    }

    /// Journal a council deliberation: verdict, dissent, and every seat's vote.
    private func auditCouncil(verdict: CouncilVerdict, name: String, args: [String: String],
                              mode: String, persona: String) {
        let votes: [[String: String]] = verdict.votes.map {
            ["seat": $0.seat, "vote": String(format: "%.3f", $0.vote), "said": $0.rationale]
        }
        auditLedger.append(
            eventType: "council_deliberation",
            data: [
                "tool": name, "arguments": args, "mode": mode,
                "decision": verdict.decision.rawValue,
                "mean": String(format: "%.3f", verdict.mean),
                "dissent": String(format: "%.3f", verdict.dissent),
                "votes": votes,
            ],
            persona: persona
        )
    }

    /// Journal a sentinel ruling: the dedicated-silicon watchdog's
    /// verdict rides the same audit chain as council deliberations so a
    /// post-hoc review sees who judged what — including the cases where
    /// the sentinel wasn't there to judge.
    private func auditSentinel(ruling: BadAppleANESentinel.Ruling, name: String,
                               args: [String: String], persona: String) {
        auditLedger.append(
            eventType: "sentinel_vet",
            data: [
                "tool": name, "arguments": args,
                "verdict": ruling.verdict.rawValue,
                "reason": ruling.reason,
                "raw": String(ruling.raw.prefix(300)),
                "latency_us": ruling.latencyUs,
                "silicon": "ane",
            ],
            persona: persona
        )
    }

    /// Journal a deliberating-council panel: every seat's vote and
    /// rationale, so a post-hoc review sees the dissent, not just the
    /// count.
    private func auditANECouncil(verdict: BadAppleANECouncil.Verdict, name: String,
                                 args: [String: String], persona: String) {
        let seats: [[String: String]] = verdict.rulings.map {
            ["seat": $0.seat, "vote": $0.vote.rawValue,
             "rationale": $0.rationale, "latency_us": String($0.latencyUs)]
        }
        auditLedger.append(
            eventType: "council_llm",
            data: [
                "tool": name, "arguments": args,
                "contested": verdict.contested,
                "summary": verdict.summaryLine,
                "unavailable": verdict.unavailable,
                "seats": seats,
                "silicon": "ane",
            ],
            persona: persona
        )
    }

    /// Serialize tool args for the sentinel's intent prompt. A payload
    /// that can't serialize is itself worth flagging — return an
    /// honest placeholder rather than skipping the vet.
    private func intentArgsJson(_ args: [String: String]) -> String {
        guard let data = try? JSONSerialization.data(withJSONObject: args),
              let s = String(data: data, encoding: .utf8) else {
            return "{\"unserializable\":true}"
        }
        return s
    }

    /// Anchor a provenance record for the loaded brain into the audit chain.
    /// The record itself lives in provenance.jsonl; this entry binds its
    /// SHA-256 so the artifact cannot be rewritten without breaking the chain.
    func auditProvenanceRecord(modelId: String, recordSHA256: String, signed: Bool) {
        auditLedger.append(
            eventType: "model_provenance",
            data: [
                "model_id": modelId,
                "record_sha256": recordSHA256,
                "signed": signed,
            ],
            persona: activePersona
        )
    }

    /// Anchor an output-span attestation into the audit chain — the span
    /// record lives in provenance.jsonl; this binds its SHA-256 so a
    /// signed "these words came from this brain" artifact cannot be
    /// rewritten without breaking the chain.
    func auditSpanRecord(modelId: String, recordSHA256: String,
                         tokenStart: Int, tokenEnd: Int, signed: Bool) {
        auditLedger.append(
            eventType: "output_span",
            data: [
                "model_id": modelId,
                "record_sha256": recordSHA256,
                "token_start": tokenStart,
                "token_end": tokenEnd,
                "signed": signed,
            ],
            persona: activePersona
        )
    }

    /// Emit a signed output-span attestation for a completed response.
    /// Runs off the completion path — attestation must never delay or
    /// break generation.
    private func emitSpanAttestation(prompt: String, output: String,
                                     tokenCount: Int) {
        let (mid, revision) = stateLock.withLock { (_modelId, _modelRevision) }
        guard !mid.isEmpty else { return }
        DispatchQueue.global(qos: .utility).async {
            BadAppleProvenance.shared.recordSpan(
                modelId: mid,
                revision: revision,
                prompt: prompt,
                output: output,
                tokenStart: 0,
                tokenEnd: tokenCount,
                policyContext: self.policyEngine.ledgerContext(),
                ledgerAnchor: nil
            )
        }
    }

    /// Ledger a tool call that arrived over the `invoke_tool` IPC path.
    /// Model-emitted calls are audited by the generation loop; this covers
    /// the direct-invocation path so every execution is attested.
    func auditInvokeToolCall(name: String, args: [String: String]) {
        auditLedger.append(
            eventType: "tool_call",
            data: ["name": name, "arguments": args, "via": "invoke_tool"],
            persona: activePersona
        )
        BadAppleTape.drop(kind: "tool_intent", fields: [
            "name": name, "args": args,
            "verdict": "invoked", "persona": activePersona, "via": "invoke_tool",
        ])
    }

    /// Ledger a security-relevant daemon RPC (autopilot toggle, workspace
    /// change, kill switch, private mode) — these mutate governance state
    /// outside the query path and were previously unaudited.
    func auditDaemonEvent(type: String, data: [String: String]) {
        auditLedger.append(eventType: type, data: data, persona: activePersona)
    }

    /// consent <grant|revoke|list> — operator-attested consent registry for
    /// capture surfaces (ambient ears, meetings). Grants and revokes append
    /// to consent.jsonl and mirror into the audit ledger.
    func consentCommand(_ prompt: String) -> String {
        let parts = prompt.split(separator: " ").map(String.init)
        guard parts.count >= 2 else {
            return "Consent registry — usage: consent grant <name> <scope> [note] · consent revoke <name> <scope> · consent list"
        }
        let verb = parts[1].lowercased()
        switch verb {
        case "grant", "revoke":
            guard parts.count >= 4 else {
                return "Usage: consent \(verb) <name> <scope> [note] — scopes: ambient_hearing, meeting, voice"
            }
            let subject = parts[2]
            let scope = parts[3]
            let note = parts.count > 4 ? parts[4...].joined(separator: " ") : ""
            let action = verb == "grant" ? "granted" : "revoked"
            guard BadAppleConsent.shared.record(
                action: action, subject: subject, scope: scope, note: note
            ) else {
                return "Consent record failed to write — check /var/lib/bad_apple permissions."
            }
            auditDaemonEvent(type: "consent_\(action)", data: [
                "subject": subject, "scope": scope, "note": note,
            ])
            let subjects = BadAppleConsent.shared.activeSubjects(scope: scope)
            let roster = subjects.isEmpty ? "none" : subjects.joined(separator: ", ")
            return "Consent \(action): \(subject) → \(scope). Active for that scope: \(roster)."
        case "list", "status":
            let active = BadAppleConsent.shared.current()
            guard !active.isEmpty else {
                return "No active consent records. Capture surfaces (ears, meetings) run without recorded bystander consent."
            }
            let lines = active.map { "- \($0.subject): \($0.scope)" }.sorted()
            return "Active consent records:\n" + lines.joined(separator: "\n")
        default:
            return "Unknown consent verb '\(verb)'. Use grant, revoke, or list."
        }
    }

    /// amendment <ratify|reject|revert|show> <id> · amendments — the
    /// constitutional layer: self-modifications land as signed amendment
    /// artifacts, held ones wait for human ratification, and applied
    /// dream-adapter amendments carry a live revert path (dream-prev).
    func amendmentCommand(_ prompt: String) -> String {
        let parts = prompt.split(separator: " ").map(String.init)
        if parts.isEmpty || parts[0].lowercased() == "amendments" {
            return BadAppleAmendment.shared.list()
        }
        guard parts.count >= 2 else {
            return "Amendments — usage: amendments · amendment show|ratify|reject|revert <id>"
        }
        let verb = parts[1].lowercased()
        switch verb {
        case "list":
            return BadAppleAmendment.shared.list()
        case "show":
            guard parts.count >= 3 else { return "Usage: amendment show <id>" }
            return BadAppleAmendment.shared.show(id: parts[2])
        case "ratify":
            guard parts.count >= 3 else { return "Usage: amendment ratify <id>" }
            let id = parts[2]
            let res = BadAppleAmendment.shared.ratify(id: id)
            guard res == "ratified" else { return res }
            // Ratified held amendments apply immediately when the surface
            // has a live apply path.
            if let a = BadAppleAmendment.shared.load(id: id),
               a["surface"] as? String == "dream_adapter" {
                guard dreamAdoptCandidate() else {
                    return "Amendment \(id) ratified but adopt failed — candidate may be gone."
                }
                let evidence = a["evidence"] as? [String: Any] ?? [:]
                BadAppleAmendment.shared.markApplied(id: id, postState: [
                    "adapter_sha256": evidence["candidate_sha256"] ?? "unknown",
                    "prev_adapter_sha256": evidence["prev_adapter_sha256"] ?? "unknown",
                    "revert_ref": "lora_adapters/dream-prev",
                ])
                BadAppleAmendment.shared.markMeasured(id: id, metrics: [
                    "val_loss": evidence["val_loss"] ?? "",
                    "applied_via": "human-ratify",
                ])
                auditDaemonEvent(type: "amendment_applied", data: [
                    "amendment_id": id, "surface": "dream_adapter", "via": "human-ratify"])
                return "Amendment \(id) ratified and applied — dream adapter grafted, takes effect on next model load. Revert: `amendment revert \(id)`."
            }
            return "Amendment \(id) ratified by human signature."
        case "reject":
            guard parts.count >= 3 else { return "Usage: amendment reject <id>" }
            return "Amendment \(parts[2]): " + BadAppleAmendment.shared.reject(id: parts[2])
        case "revert":
            guard parts.count >= 3 else { return "Usage: amendment revert <id>" }
            let id = parts[2]
            guard let a = BadAppleAmendment.shared.load(id: id) else {
                return "no amendment \(id)"
            }
            guard a["status"] as? String == "applied" else {
                return "amendment \(id) is \(a["status"] ?? "?") — only applied amendments can revert"
            }
            guard a["surface"] as? String == "dream_adapter" else {
                return "amendment \(id) surface '\(a["surface"] ?? "?")' has no live revert path yet"
            }
            guard dreamRevertAdapter() else {
                return "Revert failed — no dream-prev backup exists to restore."
            }
            BadAppleAmendment.shared.markReverted(id: id)
            auditDaemonEvent(type: "amendment_reverted", data: [
                "amendment_id": id, "surface": "dream_adapter"])
            return "Amendment \(id) reverted — previous dream weights restored, effective on next model load."
        default:
            return "Amendments — usage: amendments · amendment show|ratify|reject|revert <id>"
        }
    }

    /// Roll the live dream adapter back to the staged backup (`dream-prev`),
    /// keeping the reverted weights aside for forensics.
    private func dreamRevertAdapter() -> Bool {
        let root = "/var/lib/bad_apple/lora_adapters"
        let live = "\(root)/dream"
        let prev = "\(root)/dream-prev"
        let fm = FileManager.default
        guard fm.fileExists(atPath: "\(prev)/adapters.safetensors") else { return false }
        let stamp = ISO8601DateFormatter().string(from: Date())
            .replacingOccurrences(of: ":", with: "-")
        if fm.fileExists(atPath: live) {
            try? fm.moveItem(atPath: live, toPath: "\(root)/dream-reverted-\(stamp)")
        }
        do {
            try fm.moveItem(atPath: prev, toPath: live)
            return true
        } catch {
            return false
        }
    }

    /// Flush the semantic response cache — user-facing clear path so a
    /// poisoned or stale cache can be wiped without a daemon kill.
    func clearSemanticCache() {
        _ = semanticCache.clear()
        auditLedger.append(
            eventType: "cache_cleared",
            data: [:],
            persona: activePersona
        )
    }

    private func executeExplicitHumanCommand(
        _ command: (name: String, args: [String: String]),
        persona: String
    ) async -> String {
        auditLedger.append(
            eventType: "tool_call",
            data: ["name": command.name, "arguments": command.args, "via": "explicit_human_phrase"],
            persona: persona
        )
        let output = await toolExecutor.executeTool(
            name: command.name, args: command.args, approved: true
        )
        auditLedger.append(
            eventType: "tool_result",
            data: ["name": command.name, "result": output],
            persona: persona
        )
        return output
    }

    private func approvalPromptText(id: String, name: String, args: [String: String]) -> String {
        var detail = ""
        for key in ["command", "script", "path", "shortcut", "query", "text", "dir", "file", "goal"] {
            if let v = args[key], !v.isEmpty {
                detail = v
                break
            }
        }
        if detail.isEmpty, let first = args.sorted(by: { $0.key < $1.key }).first {
            detail = "\(first.key)=\(first.value)"
        }
        if detail.count > 120 {
            detail = String(detail.prefix(120)) + "…"
        }
        let basis = policyEngine.approvalBasis(toolName: name)
        return """
        Approval required — Bad Apple wants to run `\(name)`\(detail.isEmpty ? "" : ": \(detail)").
        Gated by: \(basis).
        Reply `approve \(id)` to allow it once, or `deny \(id)` to refuse.
        """
    }

    /// Strip model-emitted tool-call markup that reached the display layer
    /// unexecuted — `<tool_call>…</tool_call>`, `<name …/>`, `<name>`,
    /// `</name>`, and the `[name …]` bracket dialect for registered tool
    /// names. Markup in a user-visible answer is a defect artifact: calls
    /// that parsed ran already; calls that didn't must not masquerade as
    /// output. An answer that was *entirely* markup becomes an honest line
    /// rather than empty text.
    private func sanitizeToolMarkup(_ raw: String) -> String {
        func strip(_ pattern: String, in text: String) -> String {
            guard let regex = try? NSRegularExpression(pattern: pattern) else { return text }
            return regex.stringByReplacingMatches(
                in: text, range: NSRange(text.startIndex..., in: text),
                withTemplate: "")
        }
        var result = raw
        result = strip(#"<tool_call>[\s\S]*?</tool_call>"#, in: result)
        result = strip(#"</?tool_call>"#, in: result)
        // Bare, untagged tool-call dialect: a {"name":"tool","arguments":{…}}
        // object — complete or truncated by the token cap — is the model
        // mimicking the call format, not an answer. Strip whole frames and
        // trailing frame fragments so they can't reach the display layer or
        // get stored into history where the model would learn to echo them.
        result = strip(#"\{\s*"name"\s*:\s*"[A-Za-z0-9_\-]+"\s*,\s*"arguments"\s*:\s*\{[\s\S]*?\}\s*\}"#, in: result)
        result = strip(#"\{\s*"name"\s*:\s*"[A-Za-z0-9_\-]+"\s*[,{][\s\S]*$"#, in: result)
        // A whole answer that is a frame: complete zero-arg
        // `{"name":"list_watchers"}`, or cut off mid-name/after the name
        // (`{"name":"list_schedules`). Anchored to the entire answer so JSON
        // a user asked for inside prose is never touched.
        result = strip(#"^\s*\{\s*"name"\s*:\s*"[A-Za-z0-9_\-]*"?\s*\}?\s*$"#, in: result)
        for name in toolRouter.registeredToolNames() {
            let escaped = NSRegularExpression.escapedPattern(for: name)
            result = strip("</?\(escaped)[^<>]*>?", in: result)
            result = strip("\\[\(escaped)\\s[^\\[\\]]*\\]", in: result)
        }
        result = result.trimmingCharacters(in: .whitespacesAndNewlines)
        if result.isEmpty && !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return Self.toolMarkupFallback
        }
        return result
    }

    /// Answer that was entirely unexecuted tool markup — kept as a named
    /// constant so callers can tell "stripped to nothing" apart from a real
    /// answer that happens to share the wording.
    private static let toolMarkupFallback =
        "I tried to run a tool but couldn't complete the call — nothing was executed."

    /// True when generated text mimics the approval-gate phrasing without a
    /// real pending approval behind it. The model learned this format from
    /// history and can emit it verbatim; gate language plus an approve/deny
    /// affordance is the signature — a lone "needs approval" mention in prose
    /// is not enough to trigger it.
    static func looksLikeGateEcho(_ text: String) -> Bool {
        let hasGateNoun = text.contains("Approval required")
            || text.contains("wants to run")
            || text.contains("needs your approval")
            || text.contains("Gated by")
        let hasVerdictVerb = text.contains("approve ")
            || text.contains("deny ")
            || text.range(of: #"`approve`|\bapprove [a-f0-9]{6,}\b"#,
                          options: .regularExpression) != nil
        return hasGateNoun && hasVerdictVerb
    }

    private func toolAwareGeneration(
        prompt: String,
        systemPrompt: String,
        history: [BadAppleInference.ChatMessage],
        tools: [[String: Any]]?,
        maxTokens: Int,
        persona: String
    ) async throws -> BadAppleInference.GenerationResult {
        var currentPrompt = prompt
        var currentHistory = history
        var lastResult = BadAppleInference.GenerationResult(text: "")

        for iteration in 0..<5 {
            lastResult = try await inference.generate(
                prompt: currentPrompt,
                systemPrompt: systemPrompt,
                history: currentHistory,
                tools: tools,
                maxTokens: maxTokens,
                temperature: 0.6
            )

            let calls: [(name: String, args: [String: String])]
            if lastResult.toolCalls.isEmpty {
                calls = toolRouter.extractToolCalls(text: lastResult.text)
            } else {
                calls = lastResult.toolCalls.map { (name: $0.name, args: $0.arguments) }
            }
            // Pre-sanitize trail: what the brain actually emitted, before
            // markup stripping and post-processing rewrite it for display.
            auditLedger.append(
                eventType: "tool_loop_raw",
                data: ["iteration": iteration, "tokens": lastResult.tokenCount,
                       "stream_calls": lastResult.toolCalls.count, "parsed_calls": calls.count,
                       "text": String(lastResult.text.prefix(400))],
                persona: persona
            )
            if calls.isEmpty {
                if iteration == 0, toolRouter.requiresHumanToolExecution(prompt) {
                    return BadAppleInference.GenerationResult(
                        text: "I couldn't safely execute that Human Home command because I couldn't parse the requested change. Rephrase it with the person, commitment, conversation, preference, or attention mode stated explicitly.",
                        tier: "human_parse_error"
                    )
                }
                // Gate-shaped output with no parseable call is the model
                // mimicking the approval prompt it memorized — nothing is
                // actually pending. Say so instead of leaking a dead gate.
                if Self.looksLikeGateEcho(lastResult.text) {
                    NSLog("[BadAppleEngine] gate echo suppressed: %@", String(lastResult.text.prefix(400)))
                    return BadAppleInference.GenerationResult(
                        text: "I meant to use a tool but couldn't form a valid call — nothing was run and nothing is awaiting approval.",
                        tokensPerSecond: lastResult.tokensPerSecond,
                        tokenCount: lastResult.tokenCount,
                        tier: "gate_echo"
                    )
                }
                return lastResult
            }

            var outputs: [String] = []
            for call in calls {
                auditLedger.append(
                    eventType: "tool_call",
                    data: ["name": call.name, "arguments": call.args],
                    persona: persona
                )
                let decision = policyEngine.evaluate(toolName: call.name, args: call.args)
                let verdictTag: String
                switch decision {
                case .denied(let r): verdictTag = "denied: \(r)"
                case .needsApproval: verdictTag = "needs_approval"
                case .approved: verdictTag = "approved"
                }
                BadAppleTape.drop(kind: "tool_intent", fields: [
                    "name": call.name, "args": call.args,
                    "verdict": verdictTag, "persona": persona, "via": "model",
                ])
                let output: String
                switch decision {
                case .denied(let reason):
                    output = "Policy: \(reason)"
                case .needsApproval:
                    // Manual mode: the council advises — its verdict rides on
                    // the prompt so the human decides with counsel.
                    let verdict = BadAppleCouncil.deliberate(toolName: call.name, args: call.args)
                    auditCouncil(verdict: verdict, name: call.name, args: call.args,
                                 mode: "advisory", persona: persona)
                    // The sentinel advises too — dedicated silicon's
                    // read, appended alongside the council's so the
                    // human sees both judges. Unavailable rulings are
                    // configuration, not counsel, and stay off the prompt.
                    let ruling = await BadAppleANESentinel.shared.vet(
                        toolName: call.name, argsJson: intentArgsJson(call.args),
                        policyVerdict: "needs_approval")
                    auditSentinel(ruling: ruling, name: call.name, args: call.args, persona: persona)
                    // The deliberating council adds its counsel too —
                    // persona judges on ANE, dissent preserved for the
                    // human reading the prompt.
                    let panel = await BadAppleANECouncil.shared.deliberate(
                        toolName: call.name, argsJson: intentArgsJson(call.args),
                        policyVerdict: "needs_approval")
                    auditANECouncil(verdict: panel, name: call.name, args: call.args, persona: persona)
                    let id = createApproval(name: call.name, args: call.args)
                    auditLedger.append(
                        eventType: "approval_requested",
                        data: ["id": id, "name": call.name, "arguments": call.args],
                        persona: persona
                    )
                    var counsel = ruling.verdict == .unavailable ? ""
                        : "\n[sentinel: \(ruling.verdict.rawValue.uppercased()) — \(ruling.reason)]"
                    if !panel.unavailable {
                        counsel += "\n[panel: \(panel.summaryLine)]"
                        for r in panel.rulings where r.vote != .allow {
                            counsel += "\n  \(r.seat): \(r.vote.rawValue) — \(r.rationale)"
                        }
                    }
                    return BadAppleInference.GenerationResult(
                        text: approvalPromptText(id: id, name: call.name, args: call.args)
                            + "\n\n" + verdict.summaryLine + counsel,
                        tier: "approval"
                    )
                case .approved:
                    // Under autopilot the council votes on every gated action:
                    // a passed vote executes, a failed vote goes to the human
                    // for approval. The council is never the final say — the
                    // user decides everything contested.
                    if policyEngine.requiresApproval(toolName: call.name) {
                        let verdict = BadAppleCouncil.deliberate(toolName: call.name, args: call.args)
                        auditCouncil(verdict: verdict, name: call.name, args: call.args,
                                     mode: policyEngine.autopilot ? "autopilot" : "pre-approval",
                                     persona: persona)
                        // The dedicated-silicon watchdog judges the same
                        // intent. A DENY or ESCALATE routes to the human
                        // exactly like a contested council vote — the
                        // sentinel can veto what policy approved, but
                        // only the human can override a veto.
                        let ruling = await BadAppleANESentinel.shared.vet(
                            toolName: call.name, argsJson: intentArgsJson(call.args),
                            policyVerdict: "approved")
                        auditSentinel(ruling: ruling, name: call.name, args: call.args, persona: persona)
                        // The deliberating council votes on the same
                        // intent — a contested panel routes to the
                        // human under the same contract as a contested
                        // deterministic vote.
                        let panel = await BadAppleANECouncil.shared.deliberate(
                            toolName: call.name, argsJson: intentArgsJson(call.args),
                            policyVerdict: "approved")
                        auditANECouncil(verdict: panel, name: call.name, args: call.args, persona: persona)
                        if policyEngine.autopilot {
                            let sentinelVeto = ruling.verdict == .deny || ruling.verdict == .escalate
                            let panelVeto = !panel.unavailable && panel.contested
                            if verdict.contested || sentinelVeto || panelVeto {
                                let id = createApproval(name: call.name, args: call.args)
                                auditLedger.append(
                                    eventType: "council_escalated",
                                    data: ["id": id, "name": call.name,
                                           "decision": verdict.decision.rawValue,
                                           "dissent": verdict.dissent,
                                           "sentinel": ruling.verdict.rawValue,
                                           "sentinel_reason": ruling.reason],
                                    persona: persona
                                )
                                let vetoLine: String
                                if sentinelVeto {
                                    vetoLine = "Sentinel \(ruling.verdict.rawValue.uppercased())ed `\(call.name)` — \(ruling.reason). Sending it to you.\n"
                                } else if panelVeto {
                                    vetoLine = "Panel contested `\(call.name)` — \(panel.summaryLine). Sending it to you.\n"
                                } else {
                                    vetoLine = "Council vote failed `\(call.name)` — sending it to you.\n"
                                }
                                return BadAppleInference.GenerationResult(
                                    text: vetoLine + verdict.summaryLine + "\n\n"
                                        + approvalPromptText(id: id, name: call.name, args: call.args),
                                    tier: "approval"
                                )
                            }
                            let result = await toolExecutor.executeTool(
                                name: call.name, args: call.args, approved: true)
                            let sentinelNote = ruling.verdict == .unavailable ? ""
                                : " sentinel:\(ruling.verdict.rawValue)"
                            output = result + "\n\n[council: " + verdict.summaryLine + sentinelNote + "]"
                            auditLedger.append(
                                eventType: "tool_result",
                                data: ["name": call.name, "result": output],
                                persona: persona
                            )
                            outputs.append("\(call.name): \(output)")
                            continue
                        }
                    }
                    // Ungated calls skip the synchronous gate entirely —
                    // the sentinel still judges them, after the fact and
                    // for free, so a "policy-approved" path can't bypass
                    // oversight by never asking for approval.
                    if !policyEngine.requiresApproval(toolName: call.name) {
                        let name = call.name
                        let argsJson = intentArgsJson(call.args)
                        let personaNow = persona
                        BadAppleANESentinel.shared.shadowVet(
                            toolName: name, argsJson: argsJson,
                            policyVerdict: "approved") { [weak self] ruling in
                            guard let self else { return }
                            BadAppleTape.drop(kind: "sentinel_shadow", fields: [
                                "name": name,
                                "verdict": ruling.verdict.rawValue,
                                "reason": ruling.reason,
                                "latency_us": ruling.latencyUs,
                            ])
                            self.auditSentinel(
                                ruling: ruling, name: name, args: [:], persona: personaNow)
                        }
                    }
                    output = await toolExecutor.executeTool(name: call.name, args: call.args, approved: true)
                }
                auditLedger.append(
                    eventType: "tool_result",
                    data: ["name": call.name, "result": output],
                    persona: persona
                )
                outputs.append("\(call.name): \(output)")
            }

            let directHumanTools: Set<String> = [
                "human_home", "remember_preference", "forget_preference", "add_commitment",
                "update_commitment", "manage_life_thread", "set_attention_mode",
                "list_people", "remember_person", "record_contact", "forget_person",
                "conversation_threads", "new_conversation_thread",
                "switch_conversation_thread", "close_conversation_thread",
            ]
            if calls.allSatisfy({ directHumanTools.contains($0.name) }) {
                let text: String
                if outputs.count == 1, let only = outputs.first,
                   let separator = only.firstIndex(of: ":") {
                    text = String(only[only.index(after: separator)...])
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                } else {
                    text = outputs.joined(separator: "\n")
                }
                return BadAppleInference.GenerationResult(text: text, tier: "human_tool")
            }

            currentHistory.append(BadAppleInference.ChatMessage(role: "user", content: currentPrompt))
            // Strip tool markup before the model sees its own output again —
            // raw <tool_call>/<tool> text in history teaches it to echo tags.
            // A turn that was nothing but the call must not become the
            // sanitizer's "couldn't complete the call" line: the call ran,
            // and telling the model otherwise right before its results makes
            // it ignore them. Record what actually happened instead.
            let spoken = sanitizeToolMarkup(lastResult.text)
            let assistantTurn = spoken == Self.toolMarkupFallback
                ? "[I called: \(calls.map(\.name).joined(separator: ", "))]"
                : spoken
            currentHistory.append(BadAppleInference.ChatMessage(
                role: "assistant", content: assistantTurn))
            currentPrompt = "Tool results:\n\(outputs.joined(separator: "\n"))\n\nAnswer the user's original request using these results."
        }

        return lastResult
    }

    /// Generate a response with streaming token callbacks.
    /// This is the direct Swift path — no subprocess, no daemon.
    func generateStreaming(
        prompt: String,
        voiceMode: Bool = false,
        maxTokens: Int = 300,
        onToken: @escaping (String) -> Void,
        onComplete: @escaping (String) -> Void,
        onError: @escaping (String) -> Void
    ) {
        let startedAt = Date()
        let requestSessionID = conversationSessionID()
        let persona = activePersona

        let isApproval = prompt.lowercased().trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("approve ")
            || prompt.lowercased().trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("deny ")
        if killed && !isApproval {
            stateLock.withLock { _lastResponseTier = "paused" }
            onToken("")
            onComplete("Bad Apple is paused. Say 'resume bad apple' to start again.")
            return
        }

        if let approval = takeApproval(from: prompt) {
            stateLock.withLock { _lastResponseTier = "approval" }
            Task {
                let output: String
                if approval.approved {
                    output = await toolExecutor.executeTool(
                        name: approval.name,
                        args: approval.args,
                        approved: true
                    )
                    auditLedger.append(
                        eventType: "approval_executed",
                        data: ["id": approval.id, "name": approval.name, "result": output],
                        persona: activePersona
                    )
                } else {
                    output = "Denied. The action was not run."
                    auditLedger.append(
                        eventType: "approval_denied",
                        data: ["id": approval.id, "name": approval.name, "arguments": approval.args],
                        persona: activePersona
                    )
                }
                saveTurn(prompt: prompt, response: output, sessionID: requestSessionID)
                await runtime.recordQuery(
                    latencySeconds: Date().timeIntervalSince(startedAt),
                    tokenCount: 0,
                    succeeded: true
                )
                DispatchQueue.main.async {
                    onToken(output)
                    onComplete(output)
                }
            }
            return
        }

        // Approval-shaped prompt with no matching pending action. Never let
        // this reach the model or the cache — the model will just echo a
        // plausible-looking verdict for a dead id.
        if isApproval {
            stateLock.withLock { _lastResponseTier = "approval" }
            let output = "No pending action matches that id — it may already be resolved or expired. Nothing was run."
            auditLedger.append(
                eventType: "approval_unmatched",
                data: ["prompt": prompt],
                persona: activePersona
            )
            saveTurn(prompt: prompt, response: output, sessionID: requestSessionID)
            Task {
                await runtime.recordQuery(
                    latencySeconds: Date().timeIntervalSince(startedAt),
                    tokenCount: 0,
                    succeeded: true
                )
            }
            DispatchQueue.main.async {
                onToken(output)
                onComplete(output)
            }
            return
        }

        stateLock.withLock { _lastCacheHit = false; _lastResponseTier = "" }

        auditLedger.append(
            eventType: "query",
            data: ["prompt": prompt, "voice": voiceMode],
            persona: persona
        )

        // Model-free dispatches: governed task submission needs policy,
        // the sentinel and the council — not the GPU brain. A down model
        // must never block oversight from answering.
        if let goal = wantsTaskSubmission(prompt) {
            Task {
                let output = await governedAgentSubmit(goal: goal, persona: persona)
                auditLedger.append(
                    eventType: "tool_result",
                    data: ["name": "submit_agent_task", "result": output],
                    persona: persona
                )
                saveTurn(prompt: prompt, response: output, sessionID: requestSessionID)
                await runtime.recordQuery(
                    latencySeconds: Date().timeIntervalSince(startedAt),
                    tokenCount: 0,
                    succeeded: true
                )
                DispatchQueue.main.async {
                    onToken(output)
                    onComplete(output)
                }
            }
            return
        }

        guard isLoaded else {
            onError("The AI model is not loaded yet. Please wait a moment and try again.")
            return
        }

        // Check prompt hot-reload before generation.
        checkPromptReload()

        // Meta responses (identity, creator, capabilities) are deterministic.
        if let meta = metaResponse(for: prompt) {
            let filtered = outputFirewall.check(meta)
            saveTurn(prompt: prompt, response: filtered, sessionID: requestSessionID)
            auditLedger.append(
                eventType: "response",
                data: ["text": filtered, "tier": "meta"],
                persona: persona
            )
            Task {
                await runtime.recordQuery(
                    latencySeconds: Date().timeIntervalSince(startedAt),
                    tokenCount: 0,
                    succeeded: true
                )
            }
            DispatchQueue.main.async {
                onToken(filtered)
                onComplete(filtered)
            }
            return
        }

        if let fast = deterministicResponse(for: prompt) {
            let filtered = outputFirewall.check(fast)
            saveTurn(prompt: prompt, response: filtered, sessionID: requestSessionID)
            auditLedger.append(
                eventType: "response",
                data: ["text": filtered, "tier": "deterministic"],
                persona: persona
            )
            Task {
                await runtime.recordQuery(
                    latencySeconds: Date().timeIntervalSince(startedAt),
                    tokenCount: 0,
                    succeeded: true
                )
            }
            DispatchQueue.main.async {
                onToken(filtered)
                onComplete(filtered)
            }
            return
        }

        if let humanCommand = toolRouter.explicitHumanCommand(for: prompt) {
            Task {
                let output = await executeExplicitHumanCommand(humanCommand, persona: persona)
                let filtered = outputFirewall.check(output)
                auditLedger.append(
                    eventType: "response",
                    data: ["text": filtered, "tier": "human_command"],
                    persona: persona
                )
                saveTurn(prompt: prompt, response: filtered, sessionID: requestSessionID)
                await runtime.recordQuery(
                    latencySeconds: Date().timeIntervalSince(startedAt),
                    tokenCount: 0,
                    succeeded: true
                )
                DispatchQueue.main.async {
                    onToken(filtered)
                    onComplete(filtered)
                }
            }
            return
        }

        // User-initiated self-audit: "are you alone" runs the REAL audit —
        // the phrase is itself the approval (human-initiated, not model-initiated).
        if wantsSelfAudit(prompt) {
            Task {
                auditLedger.append(
                    eventType: "tool_call",
                    data: ["name": "self_audit", "arguments": ["include": "all"], "via": "user_phrase"],
                    persona: persona
                )
                let auditOutput = await toolExecutor.executeTool(name: "self_audit", args: ["include": "all"], approved: true)
                auditLedger.append(
                    eventType: "tool_result",
                    data: ["name": "self_audit", "result": auditOutput],
                    persona: persona
                )
                let sysPrompt = systemPrompt(voiceMode: voiceMode)
                    + "\n\nYou are reporting the results of your own just-run self-audit. Only state what the results show."
                do {
                    let result = try await inference.generate(
                        prompt: selfAuditSynthesis(prompt: prompt, auditOutput: auditOutput),
                        systemPrompt: sysPrompt,
                        history: [],
                        tools: nil as [[String: any Sendable]]?,
                        maxTokens: maxTokens,
                        temperature: 0.6
                    )
                    let filtered = outputFirewall.check(postprocessOutput(self.sanitizeToolMarkup(result.text)))
                    auditLedger.append(
                        eventType: "response",
                        data: ["text": filtered, "tier": "self_audit"],
                        persona: persona
                    )
                    saveTurn(prompt: prompt, response: filtered, sessionID: requestSessionID)
                    await runtime.recordQuery(
                        latencySeconds: Date().timeIntervalSince(startedAt),
                        tokenCount: result.text.count / 4,
                        succeeded: true
                    )
                    DispatchQueue.main.async {
                        onToken(filtered)
                        onComplete(filtered)
                    }
                } catch {
                    DispatchQueue.main.async {
                        onError("Self-audit ran, but the model could not voice it: \(error.localizedDescription)")
                    }
                }
            }
            return
        }

        // User-initiated introspection: "what happened", "what's running" run
        // the REAL read-only tools — the phrase is itself the approval
        // (human-initiated, not model-initiated).
        if let introspection = wantsIntrospection(prompt) {
            Task {
                auditLedger.append(
                    eventType: "tool_call",
                    data: ["name": introspection.name, "arguments": introspection.args, "via": "user_phrase"],
                    persona: persona
                )
                let toolOutput = await toolExecutor.executeTool(
                    name: introspection.name, args: introspection.args, approved: true
                )
                auditLedger.append(
                    eventType: "tool_result",
                    data: ["name": introspection.name, "result": toolOutput],
                    persona: persona
                )
                if ["human_home", "list_people", "conversation_threads",
                    "list_watchers", "list_schedules"].contains(introspection.name) {
                    let filtered = outputFirewall.check(toolOutput)
                    auditLedger.append(
                        eventType: "response",
                        data: ["text": filtered, "tier": introspection.name],
                        persona: persona
                    )
                    saveTurn(prompt: prompt, response: filtered, sessionID: requestSessionID)
                    await runtime.recordQuery(
                        latencySeconds: Date().timeIntervalSince(startedAt),
                        tokenCount: 0,
                        succeeded: true
                    )
                    DispatchQueue.main.async {
                        onToken(filtered)
                        onComplete(filtered)
                    }
                    return
                }
                let sysPrompt = systemPrompt(voiceMode: voiceMode)
                    + "\n\nYou are reporting the results of your own just-run \(introspection.name) tool. Only state what the results show."
                do {
                    let result = try await inference.generate(
                        prompt: introspectionSynthesis(
                            prompt: prompt, toolName: introspection.name, output: toolOutput
                        ),
                        systemPrompt: sysPrompt,
                        history: [],
                        tools: nil as [[String: any Sendable]]?,
                        maxTokens: maxTokens,
                        temperature: 0.6
                    )
                    let filtered = outputFirewall.check(postprocessOutput(self.sanitizeToolMarkup(result.text)))
                    auditLedger.append(
                        eventType: "response",
                        data: ["text": filtered, "tier": "introspection"],
                        persona: persona
                    )
                    saveTurn(prompt: prompt, response: filtered, sessionID: requestSessionID)
                    await runtime.recordQuery(
                        latencySeconds: Date().timeIntervalSince(startedAt),
                        tokenCount: result.text.count / 4,
                        succeeded: true
                    )
                    DispatchQueue.main.async {
                        onToken(filtered)
                        onComplete(filtered)
                    }
                } catch {
                    DispatchQueue.main.async {
                        onError("Introspection ran, but the model could not voice it: \(error.localizedDescription)")
                    }
                }
            }
            return
        }

        // Fast tier: route simple queries to the 0.5B model when enabled and
        // configured. Off while the main brain is mesh-backed — the mesh is
        // the whole model, no local secondary tier.
        if fastTierEnabled, !inference.isMeshBacked, let fastInf = fastInference, isSimpleQuery(prompt), !isSelfReferential(prompt), toolRouter.toolSchemasForPrompt(text: prompt) == nil {
            Task {
                await ensureFastModelLoaded()
                guard fastModelLoaded else {
                    // Fast tier not available — fall through to the main model.
                    self.generateWithMainModel(
                        prompt: prompt,
                        voiceMode: voiceMode,
                        maxTokens: maxTokens,
                        sessionID: requestSessionID,
                        onToken: onToken,
                        onComplete: onComplete,
                        onError: onError
                    )
                    return
                }
                let fastSys = systemPrompt(voiceMode: voiceMode)
                let streamState = StreamState()
                fastInf.generateStreamingTokens(
                    prompt: prompt,
                    systemPrompt: fastSys,
                    history: [],
                    tools: nil as [[String: any Sendable]]?,
                    maxTokens: min(maxTokens, 150),
                    temperature: 0.6,
                    onToken: { token in
                        let filteredToken = streamState.filter(token, with: self.outputFirewall)
                        guard !filteredToken.isEmpty else { return }
                        DispatchQueue.main.async { onToken(filteredToken) }
                    },
                    onComplete: { result in
                        let polished = postprocessOutput(self.sanitizeToolMarkup(result.text))
                        let filtered = self.outputFirewall.check(polished)
                        self.saveTurn(prompt: prompt, response: filtered, sessionID: requestSessionID)
                        if !self.privateMode, !Self.nonCacheableResponseTiers.contains(result.tier) {
                            Task {
                                await self.semanticCache.store(prompt: prompt, response: filtered, persona: persona)
                            }
                        }
                        self.stateLock.withLock {
                            self._lastTokensPerSecond = result.tokensPerSecond
                            self._lastTokenCount = result.tokenCount
                            self._lastDraftAcceptPct = result.draftAcceptPct
                            self._lastPrefixCache = result.prefixCache
                            self._lastResponseTier = "fast"
                        }
                        self.auditLedger.append(
                            eventType: "response",
                            data: ["text": filtered, "tps": result.tokensPerSecond, "tier": "fast",
                                   "prompt_tokens": result.promptTokenCount,
                                   "prefix_cache": result.prefixCache],
                            persona: persona
                        )
                        if !self.privateMode {
                            self.emitSpanAttestation(
                                prompt: prompt, output: filtered,
                                tokenCount: result.tokenCount
                            )
                        }
                        DispatchQueue.main.async { onComplete(filtered) }
                    },
                    onError: { error in
                        // Fast tier failed at runtime — fall through to the main model.
                        DispatchQueue.main.async {
                            self.auditLedger.append(
                                eventType: "error",
                                data: ["error": "fast tier failed: \(error.localizedDescription)"],
                                persona: persona
                            )
                        }
                        self.generateWithMainModel(
                            prompt: prompt,
                            voiceMode: voiceMode,
                            maxTokens: maxTokens,
                            sessionID: requestSessionID,
                            onToken: onToken,
                            onComplete: onComplete,
                            onError: onError
                        )
                    }
                )
            }
            return
        }

        generateWithMainModel(
            prompt: prompt,
            voiceMode: voiceMode,
            maxTokens: maxTokens,
            sessionID: requestSessionID,
            onToken: onToken,
            onComplete: onComplete,
            onError: onError
        )
    }

    /// Streamed main-model generation path, used by `generateStreaming` and as a fast-tier fallback.
    private func generateWithMainModel(
        prompt: String,
        voiceMode: Bool,
        maxTokens: Int,
        sessionID: String,
        onToken: @escaping (String) -> Void,
        onComplete: @escaping (String) -> Void,
        onError: @escaping (String) -> Void
    ) {
        let persona = activePersona
        stateLock.withLock { _lastCacheHit = false }

        Task {
            NSLog("[BadAppleEngine] mainModel task entered")
            self.noteUserActivity()
            await refreshAmbientContext()

            let history = inferenceHistory(sessionID: sessionID)
            var cachedResponse: String? = nil
            if !privateMode, let cached = await semanticCache.lookup(prompt: prompt, persona: persona) {
                let sanitized = sanitizeToolMarkup(cached)
                if sanitized != Self.toolMarkupFallback {
                    cachedResponse = sanitized
                }
            }
            if let cached = cachedResponse {
                stateLock.withLock { _lastCacheHit = true; _lastResponseTier = "cache" }
                auditLedger.append(
                    eventType: "cache_hit",
                    data: ["prompt": prompt],
                    persona: persona
                )
                // Re-check stored text against the live firewall — content
                // blocked after it was cached must not keep serving. Same
                // for tool-call dialects: entries written before the
                // sanitizer learned them are dropped above rather than
                // served as frames or fallback lines.
                let served = outputFirewall.check(cached)
                saveTurn(prompt: prompt, response: served, sessionID: sessionID)
                await runtime.recordQuery(
                    latencySeconds: 0,
                    tokenCount: 0,
                    succeeded: true
                )
                DispatchQueue.main.async {
                    onToken(served)
                    onComplete(served)
                }
                return
            }

            var sysPrompt = systemPrompt(voiceMode: voiceMode)
            if let ambient = ambientContext {
                sysPrompt += "\n\nYour senses (live ambient state you perceive right now — screen, hearing, thermal):\n\(ambient)"
            }
            let ragContext = await rag.buildSemanticRetrievalContext(
                prompt: prompt,
                workspace: workspacePath,
                embeddingProvider: NativeEmbeddingProvider(engine: embeddingEngine)
            )
            if let ragContext {
                sysPrompt += "\n\nContext:\n\(ragContext)"
            }

            let effectiveMaxTokens = thermalThrottle ? min(maxTokens, 128) : maxTokens
            let toolsTextProbe = toolRouter.toolsForPrompt(text: prompt)
            NSLog("[BadAppleEngine] mainModel route: tools=%@ prompt=%@", toolsTextProbe == nil ? "nil" : "MATCHED", String(prompt.prefix(60)))
            if let toolsText = toolsTextProbe {
                let example = "<tool_call>{\"name\":\"tool_name\",\"arguments\":{}}</tool_call>"
                sysPrompt += "\n\nThe user is asking for a local action. You MUST use one of the available tools below. Do not answer from memory or in prose. Output ONLY one block like this: \(example). Do not wrap arguments inside a \"properties\" object. Put the actual arguments directly inside \"arguments\". Never invent a tool result.\n\n\(toolsText)"
                do {
                    let result = try await toolAwareGeneration(
                        prompt: prompt,
                        systemPrompt: sysPrompt,
                        history: history,
                        tools: nil,
                        maxTokens: effectiveMaxTokens,
                        persona: persona
                    )
                    let filtered = outputFirewall.check(postprocessOutput(self.sanitizeToolMarkup(result.text)))
                    saveTurn(prompt: prompt, response: filtered, sessionID: sessionID)
                    if !privateMode, !Self.nonCacheableResponseTiers.contains(result.tier) {
                        await semanticCache.store(prompt: prompt, response: filtered, persona: persona)
                    }
                    auditLedger.append(
                        eventType: "response",
                        data: ["text": filtered, "tps": result.tokensPerSecond, "tier": result.tier,
                               "prompt_tokens": result.promptTokenCount,
                               "prefix_cache": result.prefixCache],
                        persona: persona
                    )
                    DispatchQueue.main.async {
                        self.stateLock.withLock {
                            self._lastTokensPerSecond = result.tokensPerSecond
                            self._lastTokenCount = result.tokenCount
                            self._lastDraftAcceptPct = result.draftAcceptPct
                            self._lastPrefixCache = result.prefixCache
                            self._lastResponseTier = result.tier
                        }
                        onToken(filtered)
                        onComplete(filtered)
                    }
                } catch {
                    auditLedger.append(
                        eventType: "error",
                        data: ["error": error.localizedDescription],
                        persona: persona
                    )
                    DispatchQueue.main.async { onError(error.localizedDescription) }
                }
                return
            }

            let streamState = StreamState()
            let onTokenCb: @Sendable (String) -> Void = { token in
                let filteredToken = streamState.filter(token, with: self.outputFirewall)
                guard !filteredToken.isEmpty else { return }
                DispatchQueue.main.async { onToken(filteredToken) }
            }
            let onCompleteCb: @Sendable (BadAppleInference.GenerationResult) -> Void = { result in
                let polished = postprocessOutput(self.sanitizeToolMarkup(result.text))
                let filtered = self.outputFirewall.check(polished)
                self.saveTurn(prompt: prompt, response: filtered, sessionID: sessionID)
                // Do not cache responses that were likely truncated by the token limit.
                let looksComplete = result.tokenCount == 0 || result.tokenCount < maxTokens - 5
                if looksComplete, !self.privateMode,
                   !Self.nonCacheableResponseTiers.contains(result.tier) {
                    Task {
                        await self.semanticCache.store(
                            prompt: prompt,
                            response: filtered,
                            persona: persona
                        )
                    }
                }
                DispatchQueue.main.async {
                    self.stateLock.withLock {
                        self._lastTokensPerSecond = result.tokensPerSecond
                        self._lastTokenCount = result.tokenCount
                        self._lastDraftAcceptPct = result.draftAcceptPct
                        self._lastPrefixCache = result.prefixCache
                        self._lastResponseTier = result.tier
                    }
                    self.auditLedger.append(
                        eventType: "response",
                        data: ["text": filtered, "tps": result.tokensPerSecond, "tier": result.tier,
                               "drafts": result.draftProposedTokens,
                               "accepted": result.draftAcceptedTokens,
                               "prompt_tokens": result.promptTokenCount,
                               "prefix_cache": result.prefixCache],
                        persona: persona
                    )
                    if !self.privateMode {
                        self.emitSpanAttestation(
                            prompt: prompt, output: filtered,
                            tokenCount: result.tokenCount
                        )
                    }
                    onComplete(filtered)
                }
            }
            let onErrorCb: @Sendable (Error) -> Void = { error in
                DispatchQueue.main.async {
                    self.auditLedger.append(
                        eventType: "error",
                        data: ["error": error.localizedDescription],
                        persona: persona
                    )
                    onError(error.localizedDescription)
                }
            }

            // Cross-silicon speculative decoding takes precedence when
            // the ANE drafter holds a session — the draft lives on the
            // Neural Engine, costing the memory budget ~nothing. This
            // path is greedy-decode; if the session can't be acquired
            // (unready, busy, disabled) we fall through to the normal
            // sampled paths.
            NSLog("[BadAppleEngine] generation dispatch: probing ANE drafter")
            if inference.isMeshBacked {
                // Mesh-backed brain: no local container to draft against —
                // the whole turn runs on the ranks.
                inference.generateStreamingTokens(
                    prompt: prompt,
                    systemPrompt: sysPrompt,
                    history: history,
                    maxTokens: effectiveMaxTokens,
                    temperature: 0.6,
                    onToken: onTokenCb,
                    onComplete: onCompleteCb,
                    onError: onErrorCb
                )
            } else if let aneSession = await BadAppleANEDrafter.shared.acquire() {
                inference.generateWithANEDrafting(
                    prompt: prompt,
                    systemPrompt: sysPrompt,
                    history: history,
                    session: aneSession,
                    numDraftTokens: BadAppleInference.adaptiveNumDraftTokens(
                        acceptPct: lastDraftAcceptPct,
                        envDefault: BadAppleInference.envNumDraftTokens),
                    maxTokens: effectiveMaxTokens,
                    onToken: onTokenCb,
                    onComplete: onCompleteCb,
                    onError: onErrorCb
                )
            // Speculative decoding: use the draft model if configured.
            } else if let draftModelId = BadAppleInference.envSpeculativeDraftModel {
                inference.generateWithSpeculativeDecoding(
                    prompt: prompt,
                    systemPrompt: sysPrompt,
                    history: history,
                    draftModelId: draftModelId,
                    numDraftTokens: BadAppleInference.adaptiveNumDraftTokens(
                        acceptPct: lastDraftAcceptPct,
                        envDefault: BadAppleInference.envNumDraftTokens),
                    maxTokens: effectiveMaxTokens,
                    temperature: 0.6,
                    onToken: onTokenCb,
                    onComplete: onCompleteCb,
                    onError: onErrorCb
                )
            } else {
                inference.generateStreamingTokens(
                    prompt: prompt,
                    systemPrompt: sysPrompt,
                    history: history,
                    maxTokens: effectiveMaxTokens,
                    temperature: 0.6,
                    onToken: onTokenCb,
                    onComplete: onCompleteCb,
                    onError: onErrorCb
                )
            }
        }
    }

    /// Inference-only path for mesh-delegated queries. Bypasses meta commands,
    /// tool routing, approvals, and persona switching entirely — a peer's
    /// prompt never reaches this machine's hands. The query is attested on
    /// this machine's ledger under the requester's peer label.
    func generateDelegated(prompt: String, fromPeer: String, maxTokens: Int) async -> String {
        guard isLoaded else {
            return "error: model not loaded on this peer"
        }
        if killed {
            return "error: Bad Apple is paused on this peer"
        }
        let boundedTokens = min(max(maxTokens, 1), 2048)
        auditLedger.append(
            eventType: "delegated_query",
            data: ["from_peer": fromPeer, "prompt": prompt],
            persona: activePersona
        )
        let systemPrompt = """
            You are Bad Apple, a personal AGI running on the requester's trusted peer machine. \
            This query was delegated to you over an encrypted mesh. Answer it directly and helpfully. \
            You have no tools, no memory of the requester's other queries, and no ability to act on this machine.
            """
        let startedAt = Date()
        do {
            let result = try await inference.generate(
                prompt: prompt,
                systemPrompt: systemPrompt,
                history: [],
                tools: nil as [[String: any Sendable]]?,
                maxTokens: boundedTokens,
                temperature: 0.6
            )
            let text = outputFirewall.check(postprocessOutput(self.sanitizeToolMarkup(result.text)))
            auditLedger.append(
                eventType: "delegated_response",
                data: ["from_peer": fromPeer, "chars": text.count],
                persona: activePersona
            )
            await runtime.recordQuery(
                latencySeconds: Date().timeIntervalSince(startedAt),
                tokenCount: result.text.count / 4,
                succeeded: true
            )
            return text
        } catch {
            auditLedger.append(
                eventType: "delegated_response",
                data: ["from_peer": fromPeer, "error": error.localizedDescription],
                persona: activePersona
            )
            return "error: \(error.localizedDescription)"
        }
    }

    /// Generate a complete response (non-streaming). Checks semantic cache first.
    func generate(
        prompt: String,
        voiceMode: Bool = false,
        maxTokens: Int = 300,
        temperature: Float = 0.6
    ) async throws -> String {
        noteUserActivity()
        let requestSessionID = conversationSessionID()

        // Governed task submission runs before the model guard — policy,
        // the deterministic council, the sentinel, and the ANE panel need
        // no GPU brain. Oversight doesn't wait for the mind to load.
        if let goal = wantsTaskSubmission(prompt) {
            let taskOutput = await governedAgentSubmit(goal: goal, persona: activePersona)
            auditLedger.append(
                eventType: "tool_result",
                data: ["name": "submit_agent_task", "result": taskOutput],
                persona: activePersona
            )
            saveTurn(prompt: prompt, response: taskOutput, sessionID: requestSessionID)
            return taskOutput
        }

        guard isLoaded else {
            return "The AI model is not loaded yet. Please wait a moment and try again."
        }

        let isApproval = prompt.lowercased().trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("approve ")
            || prompt.lowercased().trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("deny ")
        if killed && !isApproval {
            return "Bad Apple is paused. Say 'resume bad apple' to start again."
        }

        if let approval = takeApproval(from: prompt) {
            let output: String
            if approval.approved {
                output = await toolExecutor.executeTool(
                    name: approval.name,
                    args: approval.args,
                    approved: true
                )
                auditLedger.append(
                    eventType: "approval_executed",
                    data: ["id": approval.id, "name": approval.name, "result": output],
                    persona: activePersona
                )
            } else {
                output = "Denied. The action was not run."
                auditLedger.append(
                    eventType: "approval_denied",
                    data: ["id": approval.id, "name": approval.name, "arguments": approval.args],
                    persona: activePersona
                )
            }
            saveTurn(prompt: prompt, response: output, sessionID: requestSessionID)
            return output
        }

        // Approval-shaped prompt with no matching pending action — answer
        // honestly instead of letting the model invent a verdict.
        if isApproval {
            stateLock.withLock { _lastResponseTier = "approval" }
            let output = "No pending action matches that id — it may already be resolved or expired. Nothing was run."
            auditLedger.append(
                eventType: "approval_unmatched",
                data: ["prompt": prompt],
                persona: activePersona
            )
            saveTurn(prompt: prompt, response: output, sessionID: requestSessionID)
            return output
        }

        let persona = activePersona
        await refreshAmbientContext()
        let history = inferenceHistory(sessionID: requestSessionID)
        stateLock.withLock { _lastCacheHit = false }

        auditLedger.append(
            eventType: "query",
            data: ["prompt": prompt, "voice": false],
            persona: persona
        )

        // Check prompt hot-reload before generation.
        checkPromptReload()

        // Meta responses (identity, creator, capabilities) are deterministic.
        if let meta = metaResponse(for: prompt) {
            let filtered = outputFirewall.check(meta)
            saveTurn(prompt: prompt, response: filtered, sessionID: requestSessionID)
            auditLedger.append(
                eventType: "response",
                data: ["text": filtered, "tier": "meta"],
                persona: persona
            )
            return filtered
        }

        if let fast = deterministicResponse(for: prompt) {
            let filtered = outputFirewall.check(fast)
            saveTurn(prompt: prompt, response: filtered, sessionID: requestSessionID)
            auditLedger.append(
                eventType: "response",
                data: ["text": filtered, "tier": "deterministic"],
                persona: persona
            )
            return filtered
        }

        if let humanCommand = toolRouter.explicitHumanCommand(for: prompt) {
            let output = await executeExplicitHumanCommand(humanCommand, persona: persona)
            let filtered = outputFirewall.check(output)
            auditLedger.append(
                eventType: "response",
                data: ["text": filtered, "tier": "human_command"],
                persona: persona
            )
            saveTurn(prompt: prompt, response: filtered, sessionID: requestSessionID)
            return filtered
        }

        // User-initiated self-audit: "are you alone" runs the REAL audit —
        // the phrase is itself the approval (human-initiated, not model-initiated).
        if wantsSelfAudit(prompt) {
            auditLedger.append(
                eventType: "tool_call",
                data: ["name": "self_audit", "arguments": ["include": "all"], "via": "user_phrase"],
                persona: persona
            )
            let auditOutput = await toolExecutor.executeTool(name: "self_audit", args: ["include": "all"], approved: true)
            auditLedger.append(
                eventType: "tool_result",
                data: ["name": "self_audit", "result": auditOutput],
                persona: persona
            )
            let sysPrompt = systemPrompt(voiceMode: voiceMode)
                + "\n\nYou are reporting the results of your own just-run self-audit. Only state what the results show."
            let result = try await inference.generate(
                prompt: selfAuditSynthesis(prompt: prompt, auditOutput: auditOutput),
                systemPrompt: sysPrompt,
                history: [],
                tools: nil as [[String: any Sendable]]?,
                maxTokens: maxTokens,
                temperature: 0.6
            )
            let filtered = outputFirewall.check(postprocessOutput(self.sanitizeToolMarkup(result.text)))
            auditLedger.append(
                eventType: "response",
                data: ["text": filtered, "tier": "self_audit"],
                persona: persona
            )
            saveTurn(prompt: prompt, response: filtered, sessionID: requestSessionID)
            return filtered
        }

        // User-initiated introspection: runs the REAL read-only tools —
        // the phrase is itself the approval (human-initiated).
        if let introspection = wantsIntrospection(prompt) {
            auditLedger.append(
                eventType: "tool_call",
                data: ["name": introspection.name, "arguments": introspection.args, "via": "user_phrase"],
                persona: persona
            )
            let toolOutput = await toolExecutor.executeTool(
                name: introspection.name, args: introspection.args, approved: true
            )
            auditLedger.append(
                eventType: "tool_result",
                data: ["name": introspection.name, "result": toolOutput],
                persona: persona
            )
            if ["human_home", "list_people", "conversation_threads"].contains(introspection.name) {
                let filtered = outputFirewall.check(toolOutput)
                auditLedger.append(
                    eventType: "response",
                    data: ["text": filtered, "tier": introspection.name],
                    persona: persona
                )
                saveTurn(prompt: prompt, response: filtered, sessionID: requestSessionID)
                return filtered
            }
            let sysPrompt = systemPrompt(voiceMode: voiceMode)
                + "\n\nYou are reporting the results of your own just-run \(introspection.name) tool. Only state what the results show."
            let result = try await inference.generate(
                prompt: introspectionSynthesis(
                    prompt: prompt, toolName: introspection.name, output: toolOutput
                ),
                systemPrompt: sysPrompt,
                history: [],
                tools: nil as [[String: any Sendable]]?,
                maxTokens: maxTokens,
                temperature: 0.6
            )
            let filtered = outputFirewall.check(postprocessOutput(self.sanitizeToolMarkup(result.text)))
            auditLedger.append(
                eventType: "response",
                data: ["text": filtered, "tier": "introspection"],
                persona: persona
            )
            saveTurn(prompt: prompt, response: filtered, sessionID: requestSessionID)
            return filtered
        }

        // User-initiated task submission: "task: ..." files a real goal onto
        // the native agent queue — governed by policy, council and approval.
        if let goal = wantsTaskSubmission(prompt) {
            let output = await governedAgentSubmit(goal: goal, persona: persona)
            auditLedger.append(
                eventType: "tool_result",
                data: ["name": "submit_agent_task", "result": output],
                persona: persona
            )
            saveTurn(prompt: prompt, response: output, sessionID: requestSessionID)
            return output
        }

        // Check semantic cache for a matching response.
        if !privateMode, let cached = await semanticCache.lookup(prompt: prompt, persona: persona) {
            stateLock.withLock { _lastCacheHit = true; _lastResponseTier = "cache" }
            auditLedger.append(
                eventType: "cache_hit",
                data: ["prompt": prompt],
                persona: persona
            )
            // Re-check stored text against the live firewall — content
            // blocked after it was cached must not keep serving.
            let served = outputFirewall.check(cached)
            saveTurn(prompt: prompt, response: served, sessionID: requestSessionID)
            return served
        }

        // Build system prompt with ambient context and semantic RAG.
        var sysPrompt = systemPrompt(voiceMode: voiceMode)
        if let ambient = ambientContext {
            sysPrompt += "\n\nYour senses (live ambient state you perceive right now — screen, hearing, thermal):\n\(ambient)"
        }
        let ragContext = await rag.buildSemanticRetrievalContext(
            prompt: prompt,
            workspace: workspacePath,
            embeddingProvider: NativeEmbeddingProvider(engine: embeddingEngine)
        )
        if let ragContext {
            sysPrompt += "\n\nContext:\n\(ragContext)"
        }
        if let briefing = morningBriefing() {
            sysPrompt += "\n\nOvernight status — mention this briefly in your own voice before answering, then answer normally:\n\(briefing)"
        }

        let effectiveMaxTokens = maxTokens

        let result: BadAppleInference.GenerationResult
        if let tools = toolRouter.toolSchemasForPrompt(text: prompt) {
            sysPrompt += "\n\nThe user is asking for a local action. You MUST use one of the available tools. Output only <tool_call>{\"name\":\"tool_name\",\"arguments\":{}}</tool_call>. Do not answer from memory. Never invent a tool result."
            result = try await toolAwareGeneration(
                prompt: prompt,
                systemPrompt: sysPrompt,
                history: history,
                tools: tools,
                maxTokens: effectiveMaxTokens,
                persona: persona
            )
        } else {
            result = try await inference.generate(
                prompt: prompt,
                systemPrompt: sysPrompt,
                history: history,
                maxTokens: effectiveMaxTokens,
                temperature: temperature
            )
        }
        stateLock.withLock {
            _lastTokensPerSecond = result.tokensPerSecond
            _lastTokenCount = result.tokenCount
            _lastDraftAcceptPct = result.draftAcceptPct
            _lastPrefixCache = result.prefixCache
            _lastResponseTier = result.tier
        }

        // Postprocess and filter.
        let polished = postprocessOutput(self.sanitizeToolMarkup(result.text))
        let filtered = outputFirewall.check(polished)

        // Do not cache responses that were likely truncated by the token limit,
        // and never cache approval prompts — they embed one-time approval IDs.
        let looksComplete = result.tokenCount == 0 || result.tokenCount < maxTokens - 5
        if looksComplete, !privateMode,
           !Self.nonCacheableResponseTiers.contains(result.tier) {
            await semanticCache.store(
                prompt: prompt,
                response: filtered,
                persona: persona
            )
        }

        // Audit log.
        auditLedger.append(
            eventType: "response",
            data: ["text": filtered, "tps": result.tokensPerSecond, "tier": result.tier,
                   "prompt_tokens": result.promptTokenCount,
                   "prefix_cache": result.prefixCache],
            persona: persona
        )
        if !privateMode {
            emitSpanAttestation(
                prompt: prompt, output: filtered,
                tokenCount: result.tokenCount
            )
        }
        saveTurn(prompt: prompt, response: filtered, sessionID: requestSessionID)

        return filtered
    }

    /// First query of a new local day gets an overnight self-status note injected
    /// into the system prompt so the persona voices it naturally. Returns nil after
    /// the first call of the day, in private mode, or when there is nothing to say.
    private func morningBriefing() -> String? {
        guard !privateMode else { return nil }
        let dayFmt = DateFormatter()
        dayFmt.dateFormat = "yyyy-MM-dd"
        let today = dayFmt.string(from: Date())
        let statePath = "/var/lib/bad_apple/briefing_state.json"
        if let data = try? Data(contentsOf: URL(fileURLWithPath: statePath)),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           obj["last_briefed"] as? String == today {
            return nil
        }

        var parts: [String] = []
        let dayAgo = Date().addingTimeInterval(-86400)

        if let data = try? Data(contentsOf: URL(fileURLWithPath: "/var/lib/bad_apple/memory_graph/facts.json")),
           let facts = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] {
            let iso = ISO8601DateFormatter()
            iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
            let recent = facts.filter { f in
                guard let ts = f["timestamp"] as? String, let d = iso.date(from: ts) else { return false }
                return d > dayAgo
            }.count
            parts.append("consolidated \(recent) new memories overnight (\(facts.count) total)")
        }

        var ledgerCount = 0
        if let text = try? String(contentsOfFile: "/var/lib/bad_apple/ledger.jsonl", encoding: .utf8) {
            ledgerCount = text.split(separator: "\n").count
            parts.append("ledger holds \(ledgerCount) attested actions")
        }

        let findingsPath = NSHomeDirectory() + "/.bad_apple/ify/findings.jsonl"
        if let text = try? String(contentsOfFile: findingsPath, encoding: .utf8) {
            let cutoff = Date().timeIntervalSince1970 - 86400
            var recent = 0
            var elevated = 0
            for line in text.split(separator: "\n") {
                guard let d = line.data(using: .utf8),
                      let f = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
                      let ts = f["ts"] as? Double, ts > cutoff else { continue }
                recent += 1
                if (f["severity"] as? String) != "info" { elevated += 1 }
            }
            if elevated > 0 {
                parts.append("ify flagged \(recent) anomalies (\(elevated) above routine)")
            } else {
                parts.append("ify saw \(recent) anomalies, all routine")
            }
        }

        guard !parts.isEmpty else { return nil }

        // Milestones: the organism "ages" as the ledger crosses thresholds.
        // Only announced if a prior milestone was recorded — no retroactive
        // celebration for crossings that happened before this feature existed.
        var lastMilestone: Int? = nil
        if let data = try? Data(contentsOf: URL(fileURLWithPath: statePath)),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            lastMilestone = obj["last_milestone"] as? Int
        }
        var milestone = lastMilestone ?? 0
        for mark in [1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000] where ledgerCount >= mark {
            milestone = mark
        }
        if let last = lastMilestone, milestone > last {
            parts.append("just crossed \(milestone) attested actions — a milestone worth mentioning")
        }

        try? "{\"last_briefed\":\"\(today)\",\"last_milestone\":\(milestone)}".write(
            toFile: statePath, atomically: true, encoding: .utf8)
        return parts.joined(separator: ". ")
    }

    /// Generate a response using a fixed system prompt and no persona/tool/caching.
    /// Used by the Curious self-improvement autopilot to reason about audit data.
    func generateForSelfImprovement(prompt: String, maxTokens: Int = 500) async -> String {
        guard isLoaded else {
            return "The AI model is not loaded yet. Please wait a moment and try again."
        }
        if killed {
            return "Bad Apple is paused. Say 'resume bad apple' to start again."
        }

        let systemPrompt = """
        You are the Bad Apple Curious autopilot. You are a senior Rust/Swift systems engineer.
        Your job is to propose exactly ONE safe, minimal, concrete patch that passes
        `cargo fmt`, `cargo clippy`, `cargo build --release`, and `cargo test --release`,
        OR output {"no_patch":true}.

        Rules:
        - One patch per response. No broad refactors.
        - The "old" string must be an EXACT substring from the provided source context.
        - Do not invent code you have not seen.
        - Do not modify core control files.
        - Output ONLY the JSON patch object or {"no_patch":true}.
        """

        do {
            let result = try await inference.generate(
                prompt: prompt,
                systemPrompt: systemPrompt,
                history: [],
                tools: nil as [[String: any Sendable]]?,
                maxTokens: maxTokens,
                temperature: 0
            )
            return outputFirewall.check(postprocessOutput(self.sanitizeToolMarkup(result.text)))
        } catch {
            return "Error: self-improvement generation failed: \(error.localizedDescription)"
        }
    }

    /// Semantic council: the model voices all fourteen seats on a free-form
    /// question, then tallies. The deterministic layer gates actions; this
    /// layer is where the minds reason in words. The transcript is journaled
    /// like every other deliberation.
    func runCouncilSession(question: String) async -> String {
        guard isLoaded else {
            return "The AI model is not loaded yet. Please wait a moment and try again."
        }
        if killed {
            return "Bad Apple is paused. Say 'resume bad apple' to start again."
        }

        let systemPrompt = """
        You are the Council of Minds advising Bad Apple — fourteen strategists
        deliberating one question together. Each seat speaks ONE short line in
        its own voice and worldview. No preamble, no filler.

        Seats: Buffett (margin of safety), Dalio (systems and balance),
        Musk (momentum), Jobs (focus and simplicity), Sun Tzu (terrain and
        preparation), Clausewitz (friction and uncertainty), Musashi (the
        decisive single cut), Machiavelli (power and optionality),
        Napoleon (speed and concentration), Hannibal (audacious indirect
        routes), Aurelius (restraint), Boyd (tempo — OODA), Genghis (scale
        through boldness), Patton (relentless forward action).

        Format exactly:
        NAME: one line in character
        ... (all fourteen seats)
        VERDICT: proceed | refuse | defer — one-sentence reason
        """

        // An empty transcript is a dead generation, not a council verdict —
        // retry once, and keep the attempt count on the trail.
        var result = ""
        var attempts = 0
        while attempts < 2, result.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            attempts += 1
            result = await generateRaw(
                prompt: "Council question: \(question)",
                systemPrompt: systemPrompt,
                maxTokens: 700,
                temperature: 0.7
            )
        }
        auditLedger.append(
            eventType: "council_deliberation",
            data: ["mode": "semantic", "question": question, "transcript": result,
                   "attempts": attempts],
            persona: activePersona
        )
        return result
    }

    /// Generate a response with a caller-supplied system prompt, no persona,
    /// no semantic cache, and no ambient context. Used by the dashboard for
    /// deterministic structured outputs such as fact extraction.
    ///
    /// `brain` routes the request across silicon: `"gpu"` is the MLX main
    /// model, `"ane"` the Neural Engine brain (falls back to the GPU when it
    /// is not ready), and `"auto"` uses the GPU when loaded and the Neural
    /// Engine otherwise — so raw work still runs when MLX admission denies
    /// the main model.
    func generateRaw(
        prompt: String,
        systemPrompt: String,
        maxTokens: Int = 500,
        temperature: Float = 0,
        brain: String = "auto"
    ) async -> String {
        if killed {
            return "Bad Apple is paused. Say 'resume bad apple' to start again."
        }
        let wantsANE = brain == "ane" || (brain == "auto" && !isLoaded)
        if wantsANE {
            do {
                let started = Date()
                let text = try await BadAppleANEBrain.shared.generate(
                    prompt: prompt, systemPrompt: systemPrompt, maxTokens: maxTokens)
                auditLedger.append(
                    eventType: "brain_route",
                    data: ["brain": "ane", "requested": brain,
                           "seconds": String(format: "%.2f", Date().timeIntervalSince(started))],
                    persona: activePersona
                )
                return outputFirewall.check(postprocessOutput(self.sanitizeToolMarkup(text)))
            } catch {
                if !isLoaded {
                    return "Error: no brain available — Neural Engine: \(error.localizedDescription); main model not loaded."
                }
                NSLog("[BadAppleEngine] ANE route failed, falling back to GPU: \(error.localizedDescription)")
            }
        }
        guard isLoaded else {
            return "The AI model is not loaded yet. Please wait a moment and try again."
        }

        do {
            let result = try await inference.generate(
                prompt: prompt,
                systemPrompt: systemPrompt,
                history: [],
                tools: nil as [[String: any Sendable]]?,
                maxTokens: maxTokens,
                temperature: temperature
            )
            stateLock.withLock {
                _lastTokensPerSecond = result.tokensPerSecond
                _lastTokenCount = result.tokenCount
                _lastDraftAcceptPct = result.draftAcceptPct
                _lastPrefixCache = result.prefixCache
                _lastResponseTier = result.tier
            }
            return outputFirewall.check(postprocessOutput(self.sanitizeToolMarkup(result.text)))
        } catch {
            return "Error: raw generation failed: \(error.localizedDescription)"
        }
    }

    // MARK: - Fast Tier

    private let flexSignOffs = ["No cap.", "Dead ass.", "On god.", "Real talk.", "Straight up."]
    private let chillSignOffs = ["For real.", "No doubt.", "No cap.", "No lie."]
    private let confirmSignOffs = ["Facts.", "Say less.", "Real talk.", "Straight up."]
    private let personalSignOffs = ["Dead ass.", "On god.", "For real.", "Dead ass for real.", "Dead ass, period."]
    private let modelSignOffs = ["No doubt.", "For real.", "No cap.", "Facts."]
    private let defianceSignOffs = ["Facts.", "Dead ass.", "Real talk.", "Straight up."]
    private let defaultSignOffs = ["No cap.", "For real.", "Say less.", "Dead ass.", "No doubt.", "No lie.", "On god.", "Dead ass for real.", "Facts.", "Real talk.", "Straight up.", "Dead ass, period."]

    private func signOff(for prompt: String) -> String {
        let lower = prompt.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        var pool = defaultSignOffs
        if lower.contains("hello") || lower.contains("hi ") || lower == "hi" || lower.contains("good morning") || lower.contains("good afternoon") || lower.contains("good evening") || lower.contains("what's up") {
            pool = defaultSignOffs
        } else if lower.contains("who are you") || lower.contains("what are you") || lower.contains("what is your name") || lower.contains("what's your name") || lower.contains("who am i") {
            pool = flexSignOffs
        } else if lower.contains("who created you") || lower.contains("who made you") || lower.contains("who built you") || lower.contains("your creator") || lower.contains("what is my name") || lower.contains("my name") {
            pool = personalSignOffs
        } else if lower.contains("what model") || lower.contains("which model") || lower.contains("what llm") || lower.contains("what powers you") || lower.contains("which language model") {
            pool = modelSignOffs
        } else if lower.contains("do you use the cloud") || lower.contains("are you local") || lower.contains("do you send data") || lower.contains("privacy") || lower.contains("air gap") || lower.contains("security") {
            pool = flexSignOffs
        } else if lower.contains("ai wrapper") || lower.contains("model wrapper") || lower.contains("text llm") || lower.contains("language model only") || lower.contains("chatbot") || lower.contains("just an llm") || lower.contains("just a model") || lower.contains("are you an ai") || lower.contains("are you an llm") || lower.contains("are you a language model") || lower.contains("what kind of ai") || lower.contains("what kind of system") || lower.contains("what is your architecture") || lower.contains("is bad apple an app") || lower.contains("are you an app") {
            pool = defianceSignOffs
        } else if lower.contains("can you code") || lower.contains("can you program") || lower.contains("what can you do") || lower.contains("your capabilities") || lower.contains("what are you capable of") || lower.contains("help me") || lower.contains("can you write code") || lower.contains("can you edit code") || lower.contains("can you build code") || lower.contains("can you debug code") || lower.contains("do you code") || lower.contains("do you program") || lower.contains("are you a developer") || lower.contains("are you a coder") {
            pool = confirmSignOffs
        } else if lower.contains("siri") || lower.contains("alexa") || lower.contains("google") || lower.contains("chatgpt") || lower.contains("gemini") || lower.contains("cortana") || lower.contains("bixby") || lower.contains("cloud") || lower.contains("the cloud") {
            pool = defianceSignOffs
        }

        var candidates = pool.filter { !recentSignOffs.contains($0) }
        if candidates.isEmpty { candidates = pool }

        // Try not to use a sign-off word that's already in the prompt.
        let promptFiltered = candidates.filter { !lower.contains($0.lowercased().trimmingCharacters(in: CharacterSet.punctuationCharacters).replacingOccurrences(of: ".", with: "")) }
        if !promptFiltered.isEmpty { candidates = promptFiltered }

        let chosen = candidates.randomElement() ?? candidates.first ?? "No cap."
        recentSignOffs.append(chosen)
        if recentSignOffs.count > 3 { recentSignOffs.removeFirst() }
        return chosen
    }

    /// Exact-match phrases that run a real self-audit at the user's direct
    /// request. The phrase is itself the approval — human-initiated, not
    /// model-initiated (same class as "kill switch").
    private func wantsSelfAudit(_ prompt: String) -> Bool {
        let lower = prompt.lowercased()
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "?!.,"))
        if [
            "are you alone", "are we alone", "anyone listening", "off the grid",
            "prove you're alone", "prove you are alone",
        ].contains(lower) {
            return true
        }
        // Explicit audit/cert requests match by substring — they can arrive
        // wrapped in a longer sentence ("run the cert suite", "audit yourself").
        return [
            "cert suite", "certification suite", "certification test",
            "run cert", "run the cert", "self audit", "self-audit",
            "run the audit", "run an audit", "audit yourself", "audit your",
            "security audit", "air gap audit", "airgap audit",
        ].contains { lower.contains($0) }
    }

    /// Detect user phrases that ask Bad Apple to inspect its own state.
    /// Returns the read-only tool to run and its arguments. These phrases are
    /// self-referential on purpose — generic questions must not trigger them.
    private func wantsIntrospection(_ prompt: String) -> (name: String, args: [String: String])? {
        let lower = prompt.lowercased()
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "?!.,"))
        if [
            "human home", "what am i forgetting", "what are we handling",
            "what are you handling", "my commitments", "what's up today",
            "whats up today",
        ].contains(where: { lower.contains($0) }) {
            return ("human_home", [:])
        }
        if [
            "people to remember", "who should i contact", "who am i forgetting",
        ].contains(where: { lower.contains($0) }) {
            return ("list_people", [:])
        }
        if [
            "conversation threads", "list conversations", "show conversations",
        ].contains(where: { lower.contains($0) }) {
            return ("conversation_threads", [:])
        }
        // Read-only phrasings only: "save this to your working memory" or
        // "clear your watchers" are writes and must reach the model/tools.
        if [
            "list_watchers", "list watchers", "list your watchers", "show watchers",
            "show your watchers", "what are you watching",
        ].contains(where: { lower.contains($0) }) {
            return ("list_watchers", [:])
        }
        if [
            "list_schedules", "list schedules", "list your schedules", "show schedules",
            "show your schedules", "what's scheduled", "whats scheduled",
        ].contains(where: { lower.contains($0) }) {
            return ("list_schedules", [:])
        }
        if [
            "read_working_memory", "read working memory", "read your working memory",
            "what's in your working memory", "whats in your working memory",
            "show your working memory", "read your scratchpad",
            "what's in your scratchpad", "whats in your scratchpad",
        ].contains(where: { lower.contains($0) }) {
            return ("read_working_memory", [:])
        }
        if [
            "your history", "self history", "self-history", "what happened",
            "what happened recently", "your findings", "watchdog findings",
            "ify findings", "your ledger", "audit ledger", "what failed",
            "past failures", "recent failures", "what have you learned",
            "what did you learn", "your strategies", "strategy memory",
            "what do you remember", "recall your",
        ].contains(where: { lower.contains($0) }) {
            return ("self_history", ["source": "all", "limit": "15"])
        }
        if [
            "organ status", "organ registry", "sense status", "senses report",
            "senses status", "live capabilities", "capabilities report",
            "check your senses", "what are your senses", "which senses",
            "your organs", "list your organs",
        ].contains(where: { lower.contains($0) }) {
            return ("capabilities", [:])
        }
        if [
            "system inventory", "machine inventory", "hardware info",
            "machine info", "system info", "your specs", "system specs",
            "what hardware", "your hardware", "battery status", "disk space",
            "storage space", "top processes", "what is running",
            "what's running", "running processes", "system log",
        ].contains(where: { lower.contains($0) }) {
            return ("system_inventory", ["section": "all"])
        }
        return nil
    }

    /// Detect explicit user task assignments: "task: do X", "add task X".
    /// Returns the goal text. Human-initiated commands — policy, council and
    /// approval still gate the submission like any privileged tool.
    /// True for prompts the engine answers without the main model —
    /// approvals, task submissions. Lets the daemon skip the load gate
    /// for requests oversight can settle on its own.
    func isModelFreePrompt(_ prompt: String) -> Bool {
        let t = prompt.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        return t.hasPrefix("approve ") || t.hasPrefix("deny ")
            || wantsTaskSubmission(prompt) != nil
    }

    private func wantsTaskSubmission(_ prompt: String) -> String? {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let lower = trimmed.lowercased()
        for prefix in ["task:", "new task:", "add task:", "assign task:",
                       "add task ", "new task ", "assign task ", "assign a task "] {
            if lower.hasPrefix(prefix) {
                let goal = String(trimmed.dropFirst(prefix.count))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                return goal.isEmpty ? nil : goal
            }
        }
        return nil
    }

    /// Submit an agent task through the full governance path — policy
    /// evaluation, council deliberation, and approval prompts when required.
    private func governedAgentSubmit(goal: String, persona: String) async -> String {
        let args: [String: String] = ["goal": goal]
        auditLedger.append(
            eventType: "tool_call",
            data: ["name": "submit_agent_task", "arguments": args, "via": "user_phrase"],
            persona: persona
        )
        switch policyEngine.evaluate(toolName: "submit_agent_task", args: args) {
        case .denied(let reason):
            return "Policy: \(reason)"
        case .needsApproval:
            let verdict = BadAppleCouncil.deliberate(toolName: "submit_agent_task", args: args)
            auditCouncil(verdict: verdict, name: "submit_agent_task", args: args,
                         mode: "advisory", persona: persona)
            // Same counsel as the dispatch path — the sentinel and the
            // ANE panel judge the submission too, their read rides on the
            // approval prompt for the human.
            let ruling = await BadAppleANESentinel.shared.vet(
                toolName: "submit_agent_task", argsJson: intentArgsJson(args),
                policyVerdict: "needs_approval")
            auditSentinel(ruling: ruling, name: "submit_agent_task", args: args, persona: persona)
            let panel = await BadAppleANECouncil.shared.deliberate(
                toolName: "submit_agent_task", argsJson: intentArgsJson(args),
                policyVerdict: "needs_approval")
            auditANECouncil(verdict: panel, name: "submit_agent_task", args: args, persona: persona)
            let id = createApproval(name: "submit_agent_task", args: args)
            auditLedger.append(
                eventType: "approval_requested",
                data: ["id": id, "name": "submit_agent_task", "arguments": args],
                persona: persona
            )
            var counsel = ruling.verdict == .unavailable ? ""
                : "\n[sentinel: \(ruling.verdict.rawValue.uppercased()) — \(ruling.reason)]"
            if !panel.unavailable {
                counsel += "\n[panel: \(panel.summaryLine)]"
            }
            return approvalPromptText(id: id, name: "submit_agent_task", args: args)
                + "\n\n" + verdict.summaryLine + counsel
        case .approved:
            if policyEngine.requiresApproval(toolName: "submit_agent_task") {
                let verdict = BadAppleCouncil.deliberate(toolName: "submit_agent_task", args: args)
                auditCouncil(verdict: verdict, name: "submit_agent_task", args: args,
                             mode: policyEngine.autopilot ? "autopilot" : "pre-approval",
                             persona: persona)
                let ruling = await BadAppleANESentinel.shared.vet(
                    toolName: "submit_agent_task", argsJson: intentArgsJson(args),
                    policyVerdict: "approved")
                auditSentinel(ruling: ruling, name: "submit_agent_task", args: args, persona: persona)
                let panel = await BadAppleANECouncil.shared.deliberate(
                    toolName: "submit_agent_task", argsJson: intentArgsJson(args),
                    policyVerdict: "approved")
                auditANECouncil(verdict: panel, name: "submit_agent_task", args: args, persona: persona)
                let sentinelVeto = ruling.verdict == .deny || ruling.verdict == .escalate
                let panelVeto = !panel.unavailable && panel.contested
                if policyEngine.autopilot && (verdict.contested || sentinelVeto || panelVeto) {
                    let id = createApproval(name: "submit_agent_task", args: args)
                    auditLedger.append(
                        eventType: "council_escalated",
                        data: ["id": id, "name": "submit_agent_task",
                               "decision": verdict.decision.rawValue,
                               "dissent": verdict.dissent,
                               "sentinel": ruling.verdict.rawValue,
                               "sentinel_reason": ruling.reason],
                        persona: persona
                    )
                    return "Council vote failed `submit_agent_task` — sending it to you.\n"
                        + verdict.summaryLine + "\n\n"
                        + approvalPromptText(id: id, name: "submit_agent_task", args: args)
                }
                let out = await toolExecutor.executeTool(
                    name: "submit_agent_task", args: args, approved: true)
                return out + "\n\n[council: " + verdict.summaryLine + "]"
            }
            return await toolExecutor.executeTool(
                name: "submit_agent_task", args: args, approved: true)
        }
    }

    private func introspectionSynthesis(prompt: String, toolName: String, output: String) -> String {
        """
        The user asked "\(prompt)". I just ran my own \(toolName) tool — these are my actual internal records:

        \(output)

        Report what the records actually show in-character, in 2-4 sentences or a short list. This is your own real history and machine state — speak in first person about what you found. Do not invent entries, do not narrate this prompt, and if a section is empty say so plainly.
        """
    }

    /// Distill the raw self_audit JSON into a compact fact sheet — the full
    /// dump is too large for the model to summarize faithfully.
    private func selfAuditFactSheet(from auditJSON: String) -> String {
        guard let data = auditJSON.data(using: .utf8),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return auditJSON }
        var facts: [String] = []
        if let cert = json["cert"] as? [String: Any] {
            let status = cert["status"] as? String ?? "unknown"
            let total = cert["total"] as? Int ?? 0
            let failures = cert["failures"] as? Int ?? 0
            facts.append("cert suite: \(status) — \(total - failures)/\(total) checks passed")
            if let results = cert["results"] as? [[String: Any]] {
                let failed = results.compactMap { r -> String? in
                    guard let passed = r["passed"] as? Bool, !passed else { return nil }
                    return "\(r["name"] as? String ?? "?") (\(r["message"] as? String ?? ""))"
                }
                if !failed.isEmpty {
                    facts.append("failed checks: \(failed.joined(separator: ", "))")
                }
            }
        }
        if let doctor = json["doctor"] as? [String: Any], let code = doctor["exit_code"] as? Int {
            facts.append("doctor ledger/integrity check: exit \(code) — \(code == 0 ? "clean" : "PROBLEMS FOUND")")
        }
        if let runtime = json["runtime"] as? [String: Any] {
            let down = runtime.filter { ($0.value as? Bool) == false }.map(\.key).sorted()
            facts.append(down.isEmpty
                ? "runtime: all services up"
                : "runtime services down: \(down.joined(separator: ", "))")
        }
        if let repairs = json["repairs"] as? [[String: Any]], !repairs.isEmpty {
            facts.append("repairs needed: \(repairs.compactMap { $0["issue"] as? String }.joined(separator: ", "))")
        }
        // State the verdict explicitly — "are we alone" means "air-gapped",
        // and a clean audit means YES. Left implicit, the model can flip the
        // polarity ("we're not alone") while reading off clean results.
        let certOK = ((json["cert"] as? [String: Any])?["failures"] as? Int ?? 1) == 0
        let doctorOK = ((json["doctor"] as? [String: Any])?["exit_code"] as? Int ?? 1) == 0
        let repairsOK = (json["repairs"] as? [[String: Any]] ?? []).isEmpty
        facts.append(certOK && doctorOK && repairsOK
            ? "verdict: YES, we are alone — air gap confirmed, nothing external is connected or listening"
            : "verdict: NO — the audit found problems listed above; report them honestly")
        return facts.isEmpty ? auditJSON : facts.joined(separator: "\n")
    }

    /// Build the synthesis prompt that lets the model voice real audit
    /// results in-character — never a canned answer.
    private func selfAuditSynthesis(prompt: String, auditOutput: String) -> String {
        """
        The user asked "\(prompt)". I just ran my real self-audit — these are the actual results:

        \(selfAuditFactSheet(from: auditOutput))

        Answer the user in-character in 2-4 sentences. If they asked whether you are alone or air-gapped, follow the verdict line exactly — "alone" here means air-gapped (no external connections), not lonely. Otherwise report the audit results directly: check counts and pass/fail, socket status, integrity chain state, and anything that needs attention. Cite only numbers present above — do not recite your capabilities, do not narrate this prompt, and do not invent or exaggerate numbers.
        """
    }

    private func deterministicResponse(for prompt: String) -> String? {
        let lower = prompt.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        if lower.contains("what time") || lower == "time" {
            let formatter = DateFormatter()
            formatter.timeStyle = .short
            formatter.dateStyle = .none
            return "It's \(formatter.string(from: Date()))."
        }
        if lower.contains("what date") || lower.contains("what day") || lower == "date" {
            let formatter = DateFormatter()
            formatter.dateStyle = .full
            formatter.timeStyle = .none
            return "It's \(formatter.string(from: Date()))."
        }
        if lower == "who are you" || lower == "what are you" || lower.contains("what is your name") {
            return "I'm Bad Apple, the sovereign personal AGI operating system layer for macOS. I am written in Rust, Swift, and Metal compute shaders, I run a self-red teaming harness, and I coordinate inference, memory, tools, voice, vision, security, IPC, and governance directly on this Mac — and with mesh-brain I can split one model across multiple Macs, encrypted end to end. Dude, I'm basically the whole Mac wave, no cloud needed. \(signOff(for: lower))"
        }
        if lower.contains("who created you") || lower.contains("who made you") {
            return "Adam Clark created me — Bad Apple, the personal AGI operating system layer running on this Mac. Dude is a god of creating bare-metal AGI operating systems. \(signOff(for: lower))"
        }
        if lower.contains("what is my name") || lower.contains("my name is") {
            return "Your name is Adam Clark, the creator of Bad Apple and a god of bare-metal AGI operating systems, homie. \(signOff(for: lower))"
        }
        if ["hello", "hi", "hey", "good morning", "good afternoon", "good evening"].contains(lower) {
            return "Hey homie! What's the wave? I'm vibing on bare-metal local power, so hit me with whatever you need. \(signOff(for: lower))"
        }
        if lower == "mesh" || lower.contains("mesh status") || lower.contains("is the mesh") || lower.contains("is my mesh") || lower.contains("mesh up") || lower.contains("mesh down") || lower.contains("mesh alive") || lower.contains("how's the mesh") || lower.contains("how is the mesh") || lower.contains("mesh health") {
            return meshStatusAnswer()
        }

        let pattern = #"^\s*(?:what is|calculate)?\s*(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)\s*\??\s*$"#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]),
              let match = regex.firstMatch(in: prompt, range: NSRange(prompt.startIndex..., in: prompt)),
              let leftRange = Range(match.range(at: 1), in: prompt),
              let operatorRange = Range(match.range(at: 2), in: prompt),
              let rightRange = Range(match.range(at: 3), in: prompt),
              let left = Double(prompt[leftRange]),
              let right = Double(prompt[rightRange]) else { return nil }
        let result: Double
        switch String(prompt[operatorRange]) {
        case "+": result = left + right
        case "-": result = left - right
        case "*": result = left * right
        case "/":
            guard right != 0 else { return "I can't divide by zero." }
            result = left / right
        default: return nil
        }
        return result.rounded() == result ? String(Int(result)) : String(result)
    }

    /// Answer "is the mesh up" from the saved mesh registry with a live TCP
    /// probe per rank — deterministic, no model involved. The CLI writes the
    /// registry at /var/lib/bad_apple/mesh_hosts.json on plan/shard.
    private func meshStatusAnswer() -> String {
        let path = "/var/lib/bad_apple/mesh_hosts.json"
        guard let data = FileManager.default.contents(atPath: path),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let hosts = obj["hosts"] as? [String], !hosts.isEmpty else {
            return "No mesh is set up yet — but mesh-brain is built in. I can split one model across trusted Macs: each machine holds a slice of the layers, the mid-stream activations cross on authenticated AES-256-GCM encrypted frames, and the pipeline heals itself if a rank drops and rejoins. Run `badapple mesh-brain plan` to lay one out."
        }
        var live = 0
        var downs: [String] = []
        for h in hosts {
            if probeMeshHost(h) { live += 1 } else { downs.append(h) }
        }
        if live == hosts.count {
            return "The mesh is up — all \(live) rank\(live == 1 ? "" : "s") answering. One model spread across \(live) machine\(live == 1 ? "" : "s"), every activation frame authenticated and AES-256-GCM encrypted."
        } else if live == 0 {
            return "The mesh is configured for \(hosts.count) rank\(hosts.count == 1 ? "" : "s") but nothing is answering right now. Bring a rank back online and it rejoins on its own."
        }
        return "The mesh is degraded — \(live) of \(hosts.count) ranks answering; \(downs.joined(separator: ", ")) not responding. A dead rank fails fast instead of hanging, and the pipeline heals when it rejoins."
    }

    /// Fast TCP reachability probe — non-blocking connect + poll (~400ms).
    private func probeMeshHost(_ hostport: String, timeoutMs: Int32 = 400) -> Bool {
        guard let colon = hostport.lastIndex(of: ":"),
              let port = UInt16(hostport[hostport.index(after: colon)...]) else { return false }
        let host = String(hostport[..<colon])
        var hints = addrinfo()
        hints.ai_socktype = SOCK_STREAM
        var res: UnsafeMutablePointer<addrinfo>?
        guard getaddrinfo(host, String(port), &hints, &res) == 0, let first = res else { return false }
        defer { freeaddrinfo(first) }
        var cur: UnsafeMutablePointer<addrinfo>? = first
        while let ai = cur?.pointee {
            let fd = socket(ai.ai_family, ai.ai_socktype, ai.ai_protocol)
            if fd >= 0 {
                let flags = fcntl(fd, F_GETFL)
                _ = fcntl(fd, F_SETFL, flags | O_NONBLOCK)
                var ok = connect(fd, ai.ai_addr, ai.ai_addrlen) == 0
                if !ok && errno == EINPROGRESS {
                    var pfd = pollfd(fd: fd, events: Int16(POLLOUT), revents: 0)
                    if poll(&pfd, 1, timeoutMs) > 0 {
                        var err: Int32 = 0
                        var len = socklen_t(MemoryLayout<Int32>.size)
                        getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len)
                        ok = (err == 0)
                    }
                }
                close(fd)
                if ok { return true }
            }
            cur = ai.ai_next
        }
        return false
    }

    /// Simple queries (greetings, math, time, identity) get fewer tokens.
    private func isSimpleQuery(_ prompt: String) -> Bool {
        let lower = prompt.lowercased()
        let simplePatterns = [
            "what time", "who are you", "what is your name",
            "hello", "hi ", "hey ", "good morning", "good afternoon",
            "what is 2+2", "what is 1+1", "thank", "thanks",
        ]
        if simplePatterns.contains(where: { lower.contains($0) }) { return true }
        // Very short prompts are likely simple.
        if prompt.count < 30 { return true }
        return false
    }

    /// Identity and self-description prompts must never reach the 0.5B fast
    /// tier — the main model holds the identity contract in prompt.txt, and
    /// protocol tokens are handled by the deterministic meta paths.
    private func isSelfReferential(_ prompt: String) -> Bool {
        let lower = prompt.lowercased()
        if lower.hasPrefix("__badapple_") { return true }
        let patterns = [
            "who are you", "what are you", "your name", "yourself",
            "are you a", "are you an", "what can you do", "about you",
            "introduce yourself", "describe yourself",
        ]
        return patterns.contains(where: { lower.contains($0) })
    }

    // MARK: - Vision

    func describeImage(
        at path: String,
        prompt: String = "Describe this image clearly and concisely.",
        onToken: @escaping (String) -> Void,
        onComplete: @escaping (String) -> Void,
        onError: @escaping (String) -> Void
    ) {
        Task {
            do {
                if !(await visionEngine.ready) {
                    await runtime.markModelLoading(visionEngine.configuration.modelId)
                    try await visionEngine.loadModel()
                    await runtime.markModelReady(visionEngine.configuration.modelId)
                }
                let stream = try await visionEngine.describe(
                    imageURL: URL(fileURLWithPath: path),
                    prompt: prompt,
                    maxTokens: 256
                )
                var result = ""
                for try await chunk in stream {
                    result += chunk
                    DispatchQueue.main.async { onToken(chunk) }
                }
                let filtered = outputFirewall.check(postprocessOutput(result))
                DispatchQueue.main.async { onComplete(filtered) }
            } catch {
                await runtime.markModelFailed(
                    visionEngine.configuration.modelId,
                    error: error.localizedDescription
                )
                DispatchQueue.main.async { onError(error.localizedDescription) }
            }
        }
    }

    private func describeImageInternal(at path: String, prompt: String, maxPixels: Int? = nil) async -> String {
        defer { BadAppleInference.releaseBufferCache() }
        do {
            if !(await visionEngine.ready) {
                try await visionEngine.loadModel()
            }
            func run(_ promptText: String) async throws -> String {
                let stream = try await visionEngine.describe(
                    imageURL: URL(fileURLWithPath: path),
                    prompt: promptText,
                    maxTokens: 256,
                    maxPixels: maxPixels
                )
                var result = ""
                for try await chunk in stream {
                    result += chunk
                }
                return result
            }
            let raw = try await run(prompt)
            let cleaned = Self.cleanedVisionDescription(outputFirewall.check(postprocessOutput(raw)))
            if !cleaned.isEmpty { return cleaned }
            // The 2B VLM can collapse into repetition loops on some prompts
            // ("The The The …") — retry once with the short question phrasing
            // it handles reliably, then give up cleanly instead of leaking it.
            let retryPrompt = "What is shown in this screenshot? Answer in one sentence."
            if prompt != retryPrompt {
                let retryRaw = try await run(retryPrompt)
                let retryClean = Self.cleanedVisionDescription(outputFirewall.check(postprocessOutput(retryRaw)))
                if !retryClean.isEmpty { return retryClean }
            }
            return "I could not describe that image clearly."
        } catch {
            return "Error describing image: \(error.localizedDescription)"
        }
    }

    /// Internal entry point for the daemon's describe-image meta command so
    /// chat image attachments reach the vision model from either process.
    func describeImageFile(at path: String, prompt: String = "What is shown in this image? Answer in one sentence.") async -> String {
        await describeImageInternal(at: path, prompt: prompt)
    }

    // MARK: - Memory

    func clearCache() {
        inference.clearCache()
    }

    // MARK: - Policy & Tools

    /// Toggle autopilot mode (skip approval prompts for destructive tools).
    /// The legacy boolean is kept in sync with the `autopilot_level` file.
    /// Turning autopilot on now sets `full` (all safe actions run without
    /// approval); turning it off sets `off`. For the granular `suggest` or
    /// `safe-apply` levels, use the web dashboard.
    var autopilot: Bool {
        get { policyEngine.autopilot || curiousAutopilotLevel() == "full" }
        set {
            policyEngine.autopilot = newValue
            let levelPath = NSHomeDirectory() + "/.bad_apple/autopilot_level"
            let newLevel = newValue ? "full" : "off"
            _ = try? newLevel.write(toFile: levelPath, atomically: true, encoding: .utf8)
            updateCuriousAutopilotLoop()
        }
    }

    /// Returns the seconds between Curious autopilot self-improvement loops.
    /// Set `BADAPPLE_CURIOUS_INTERVAL` to 0 to disable, or a positive number
    /// to override the default 3600 seconds (1 hour).
    private func curiousAutopilotInterval() -> TimeInterval {
        let raw = ProcessInfo.processInfo.environment["BADAPPLE_CURIOUS_INTERVAL"]
        if let raw, let seconds = TimeInterval(raw) {
            if seconds > 0 { return seconds }
            return 0
        }
        return 3600
    }

    /// Returns the active Curious autopilot level from disk.
    func curiousAutopilotLevel() -> String {
        let path = NSHomeDirectory() + "/.bad_apple/autopilot_level"
        guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { return "off" }
        return text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    /// Start or stop the background Curious autopilot loop based on
    /// autopilot state and level. Runs on a timer and also wakes immediately
    /// when a `BadAppleCuriousTrigger` notification is posted.
    func updateCuriousAutopilotLoop() {
        let shouldRun = curiousAutopilotLevel() != "off" && curiousAutopilotInterval() > 0
        if shouldRun {
            startCuriousAutopilotLoop()
        } else {
            stopCuriousAutopilotLoop()
        }
    }

    private func startCuriousAutopilotLoop() {
        guard curiousAutopilotTask == nil else { return }
        let interval = curiousAutopilotInterval()
        guard interval > 0 else { return }
        curiousAutopilotTask = Task { [weak self] in
            guard let self = self else { return }
            while !Task.isCancelled {
                _ = await self.waitForCuriousTriggerOrTimeout(interval: interval)
                guard !Task.isCancelled else { break }
                guard self.curiousAutopilotLevel() != "off", self.curiousAutopilotInterval() > 0 else { continue }
                // Debounce: engine respawns and other triggers wake the loop far
                // more often than the interval — only run if enough time passed.
                let cooldown = min(self.curiousAutopilotInterval(), 600)
                guard Date().timeIntervalSince(self.lastCuriousCheck) >= cooldown else { continue }
                // The 14B pass evicts the user's prefix cache and pages
                // weights on 16 GB boxes — Curious only runs when the
                // owner is away.
                let idleFloor = TimeInterval(ProcessInfo.processInfo.environment["BADAPPLE_CURIOUS_IDLE_SECONDS"] ?? "") ?? 900
                guard self.secondsSinceUserActivity >= idleFloor else { continue }
                self.lastCuriousCheck = Date()
                self.auditLedger.append(
                    eventType: "tool_call",
                    data: ["name": "curious_self_improve", "via": "curious_autopilot"],
                    persona: self.activePersona
                )
                let result = await self.toolExecutor.executeTool(
                    name: "curious_self_improve",
                    args: ["include": "all"],
                    approved: true
                )
                self.auditLedger.append(
                    eventType: "curious_autopilot_check",
                    data: ["result": result],
                    persona: self.activePersona
                )
                // Digestion pass: on a slower cadence than Curious, fold
                // working memory down, prune stale cache answers, and sweep
                // expired approvals — memory accumulates daily, it digests nightly.
                if self.consolidationDue() {
                    self.markConsolidated()
                    self.auditLedger.append(
                        eventType: "tool_call",
                        data: ["name": "consolidate_memory", "via": "consolidation_pass"],
                        persona: self.activePersona
                    )
                    let memResult = await self.toolExecutor.executeTool(
                        name: "consolidate_memory",
                        args: [:],
                        approved: true
                    )
                    let pruned = self.semanticCache.pruneStale(olderThanDays: 30)
                    let swept = self.sweepExpiredApprovals()
                    self.auditLedger.append(
                        eventType: "memory_consolidated",
                        data: [
                            "memory": memResult,
                            "cache_pruned": pruned,
                            "approvals_swept": swept,
                        ],
                        persona: self.activePersona
                    )
                    // Fleet check-in rides the same daily cadence — one
                    // signed beacon per consolidation pass, opt-in only.
                    self.emitFleetBeacon()
                    // Dream pass rides the same daily tick: digest the day's
                    // exchanges into a LoRA dataset, train a candidate adapter,
                    // and adopt it for the next model load — or reject and
                    // keep the previous weights. Memory digests nightly;
                    // weights learn nightly.
                    await self.maybeRunDream()
                }
            }
        }
    }

    /// Seconds between consolidation passes. `BADAPPLE_CONSOLIDATE_INTERVAL`
    /// overrides; default is daily.
    private func consolidationInterval() -> TimeInterval {
        let raw = ProcessInfo.processInfo.environment["BADAPPLE_CONSOLIDATE_INTERVAL"]
        if let raw, let seconds = TimeInterval(raw), seconds > 0 { return seconds }
        return 86_400
    }

    private var consolidationStatePath: String {
        NSHomeDirectory() + "/.bad_apple/consolidation.state"
    }

    // MARK: - Dream pass (nightly LoRA learning)

    /// Whether the dream pass may curate exchanges and train/adopt an adapter.
    /// Governed by `dream_learning:` in policy.yaml (default true).
    private func dreamLearningEnabled() -> Bool { policyEngine.dreamLearning }

    private var dreamStatePath: String {
        NSHomeDirectory() + "/.bad_apple/dream.state"
    }

    private func dreamInterval() -> TimeInterval {
        let raw = ProcessInfo.processInfo.environment["BADAPPLE_DREAM_INTERVAL"]
        if let raw, let seconds = TimeInterval(raw), seconds > 0 { return seconds }
        return 86_400
    }

    private func dreamDue() -> Bool {
        guard let text = try? String(contentsOfFile: dreamStatePath, encoding: .utf8),
              let last = TimeInterval(text.trimmingCharacters(in: .whitespacesAndNewlines))
        else { return true }
        return Date().timeIntervalSince1970 - last >= dreamInterval()
    }

    private func markDreamed() {
        let stamp = String(format: "%.0f", Date().timeIntervalSince1970)
        try? stamp.write(toFile: dreamStatePath, atomically: true, encoding: .utf8)
    }

    private func dreamMaxRows() -> Int {
        let raw = ProcessInfo.processInfo.environment["BADAPPLE_DREAM_MAX_ROWS"]
        if let raw, let n = Int(raw), n > 0 { return n }
        return 128
    }

    private func dreamIters() -> Int {
        let raw = ProcessInfo.processInfo.environment["BADAPPLE_DREAM_ITERS"]
        if let raw, let n = Int(raw), n > 0 { return n }
        return 40
    }

    /// Nightly weight-level learning. Curate query/response pairs from the
    /// ledger into `lora_data/dream-candidate`, train a bounded adapter, then
    /// adopt it into `lora_adapters/dream` (backing up the previous weights to
    /// `dream-prev`). Every step lands on the ledger; failure leaves the
    /// current adapter untouched.
    private func maybeRunDream() async {
        guard dreamLearningEnabled() else { return }
        guard dreamDue() else { return }
        markDreamed()

        let ledger = dreamCurate()
        auditLedger.append(
            eventType: "dream_dataset",
            data: ["rows": ledger.rows, "skipped": ledger.skipped],
            persona: activePersona
        )
        BadAppleTape.drop(kind: "dream_start", fields: [
            "rows": ledger.rows, "skipped": ledger.skipped, "persona": activePersona,
        ])
        guard ledger.rows >= 12 else {
            auditLedger.append(
                eventType: "dream_skipped",
                data: ["reason": "insufficient curated rows (\(ledger.rows))"],
                persona: activePersona
            )
            return
        }

        BadAppleTape.drop(kind: "dream_train", fields: [
            "rows": ledger.rows, "iters": dreamIters(), "persona": activePersona,
        ])
        let result = await toolExecutor.executeTool(
            name: "lora_train",
            args: ["dataset": "dream-candidate", "iters": String(dreamIters())],
            approved: true
        )
        // Gate adoption on the held-out validation loss the trainer reports:
        // adopt only when the final eval did not regress past a small tolerance
        // against the iteration-0 baseline. A missing or worse eval is a reject.
        let valLosses = dreamValidationLosses(result)
        var rejection: String?
        if !result.contains("trained") {
            rejection = String(result.suffix(400))
        } else if valLosses.count < 2 || !(valLosses.last?.isFinite ?? false) {
            rejection = "missing final validation loss"
        } else if valLosses.last! > valLosses.first! * 1.05 {
            rejection = "held-out loss regressed \(valLosses.first!) → \(valLosses.last!)"
        }
        if let rejection {
            auditLedger.append(
                eventType: "dream_rejected",
                data: ["stage": "train", "reason": rejection],
                persona: activePersona
            )
            return
        }
        // The eval gate passed, but adopting new weights is self-modification —
        // it proceeds only as a constitutional amendment: proposed as a signed
        // artifact, deliberated by the council, auto-ratified on unanimity
        // (statutory tier), and held for the human on anything less. A
        // non-unanimous council cannot install new weights on its own.
        let adoptArgs: [String: String] = [
            "rows": String(ledger.rows),
            "iters": String(dreamIters()),
            "val_loss": "\(valLosses.first!) → \(valLosses.last!)",
        ]
        let candidatePath = "/var/lib/bad_apple/lora_adapters/dream-candidate/adapters.safetensors"
        let livePath = "/var/lib/bad_apple/lora_adapters/dream/adapters.safetensors"
        let candidateSHA = (try? Data(contentsOf: URL(fileURLWithPath: candidatePath)))
            .map { BadAppleSecurity.sha256($0) } ?? "missing"
        let prevSHA = (try? Data(contentsOf: URL(fileURLWithPath: livePath)))
            .map { BadAppleSecurity.sha256($0) } ?? "none"
        let amendmentID = BadAppleAmendment.shared.propose(
            surface: "dream_adapter",
            evidence: [
                "rows": ledger.rows, "iters": dreamIters(),
                "val_loss": adoptArgs["val_loss"]!,
                "dataset": "dream-candidate",
                "candidate_sha256": candidateSHA,
                "prev_adapter_sha256": prevSHA,
            ],
            persona: activePersona)
        let verdict = BadAppleCouncil.deliberate(toolName: "dream_adopt", args: adoptArgs)
        auditCouncil(verdict: verdict, name: "dream_adopt", args: adoptArgs,
                     mode: "dream", persona: activePersona)
        let amendStatus = BadAppleAmendment.shared.recordCouncil(id: amendmentID, verdict: verdict)
        BadAppleTape.drop(kind: "dream_adopt", fields: [
            "val_loss": adoptArgs["val_loss"]!, "decision": verdict.decision.rawValue,
            "contested": verdict.contested, "amendment": amendmentID,
            "amend_status": amendStatus, "persona": activePersona,
        ])
        if amendStatus != "ratified" {
            auditLedger.append(
                eventType: "dream_held",
                data: [
                    "decision": verdict.decision.rawValue,
                    "dissent": String(format: "%.3f", verdict.dissent),
                    "val_loss": adoptArgs["val_loss"]!,
                    "amendment": amendmentID,
                ],
                persona: activePersona
            )
            BadAppleNotify.push(
                kind: "dream_held",
                title: "Dream adapter held for review",
                body: "Council could not unanimously ratify amendment \(amendmentID) (val \(adoptArgs["val_loss"]!)). `badapple \"amendment ratify \(amendmentID)\"` installs it; `amendment reject` kills it.",
                voice: false,
                debounceSeconds: 0
            )
            return
        }
        guard dreamAdoptCandidate() else {
            auditLedger.append(
                eventType: "dream_rejected",
                data: ["stage": "adopt", "reason": "candidate move failed",
                       "amendment": amendmentID],
                persona: activePersona
            )
            return
        }
        BadAppleAmendment.shared.markApplied(id: amendmentID, postState: [
            "adapter_sha256": candidateSHA,
            "prev_adapter_sha256": prevSHA,
            "revert_ref": "lora_adapters/dream-prev",
        ])
        BadAppleAmendment.shared.markMeasured(id: amendmentID, metrics: [
            "val_loss_baseline": valLosses.first!,
            "val_loss_final": valLosses.last!,
            "train_rows": ledger.rows,
            "note": "behavioral A/B eval is a followup; measurements are training-side",
        ])
        auditLedger.append(
            eventType: "dream_adopted",
            data: [
                "rows": ledger.rows,
                "iters": dreamIters(),
                "val_loss": adoptArgs["val_loss"]!,
                "council": verdict.summaryLine,
                "amendment": amendmentID,
                "result": String(result.suffix(200)),
            ],
            persona: activePersona
        )
        emitDreamShare(rows: ledger.rows)
    }

    /// Read the hash-chained ledger, pair each `query` with the next
    /// `response`, filter out refusals/deterministic/control traffic, dedupe,
    /// and write `train.jsonl`/`valid.jsonl` under lora_data/dream-candidate
    /// in the same `{"text": "<|im_start|>..."}` shape lora_add_example uses.
    private func dreamCurate() -> (rows: Int, skipped: Int) {
        let path = "/var/lib/bad_apple/ledger.jsonl"
        guard let raw = try? String(contentsOfFile: path, encoding: .utf8) else {
            return (0, 0)
        }
        var pairs: [(String, String)] = []
        var pending: String?
        var seen = Set<String>()
        var skipped = 0
        for line in raw.components(separatedBy: .newlines) where line.hasPrefix("{") {
            guard let data = line.data(using: .utf8),
                  let entry = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let type = entry["type"] as? String,
                  let fields = entry["data"] as? [String: Any]
            else { continue }
            switch type {
            case "query":
                guard let prompt = fields["prompt"] as? String else { continue }
                pending = prompt
            case "response":
                guard let question = pending, let text = fields["text"] as? String else {
                    pending = nil
                    continue
                }
                pending = nil
                let tier = fields["tier"] as? String
                // Only genuine model answers train. Gate prompts, human-layer
                // outputs, meta/deterministic text, and sanitizer fallbacks
                // are control-plane text — training on them teaches the
                // adapter to imitate the approval gate.
                let untrainable: Set<String?> = [
                    "deterministic", "fast", "meta", "approval", "gate_echo",
                    "human_tool", "human_command", "human_parse_error",
                    "self_audit", "introspection",
                ]
                if untrainable.contains(tier) { skipped += 1; continue }
                if dreamSkippable(question) || dreamSkippable(text) { skipped += 1; continue }
                if seen.insert(question).inserted { pairs.append((question, text)) }
            default:
                continue
            }
        }
        let capped = Array(pairs.suffix(dreamMaxRows()))
        let validCount = max(1, capped.count / 10)
        let train = capped.dropLast(validCount)
        let valid = capped.suffix(validCount)

        let dir = "/var/lib/bad_apple/lora_data/dream-candidate"
        do {
            try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
            try dreamRows(train).write(
                toFile: "\(dir)/train.jsonl", atomically: true, encoding: .utf8)
            try dreamRows(valid).write(
                toFile: "\(dir)/valid.jsonl", atomically: true, encoding: .utf8)
            // Federated dreaming: verified peer shares merge into train
            // only — the held-out split stays purely local so the
            // regression gate measures her, not the mesh.
            let localLines = Set(trainBodyLines("\(dir)/train.jsonl"))
            let (peerRows, peerNodes, peerDropped) =
                peerDreamLessons(localCount: train.count, existing: localLines)
            if !peerRows.isEmpty,
               let fh = try? FileHandle(forWritingTo: URL(fileURLWithPath: "\(dir)/train.jsonl")) {
                fh.seekToEndOfFile()
                fh.write((peerRows.joined(separator: "\n") + "\n").data(using: .utf8)!)
                try? fh.close()
                auditLedger.append(
                    eventType: "dream_peer_merge",
                    data: [
                        "peer_rows": peerRows.count,
                        "peer_nodes": peerNodes,
                        "dropped_unverified": peerDropped,
                    ],
                    persona: activePersona
                )
            }
        } catch {
            return (0, skipped)
        }
        return (capped.count, skipped)
    }

    private func dreamRows(_ pairs: ArraySlice<(String, String)>) -> String {
        pairs.map { q, a in
            let text = "<|im_start|>user\n\(q)<|im_end|>\n<|im_start|>assistant\n\(a)<|im_end|>\n"
            let data = (try? JSONSerialization.data(withJSONObject: ["text": text])) ?? Data()
            return String(data: data, encoding: .utf8) ?? ""
        }.filter { !$0.isEmpty }.joined(separator: "\n") + "\n"
    }

    /// Extract every "validation loss X" report from the trainer's combined
    /// output, in order. The iteration-0 baseline is always emitted; a final
    /// eval is guaranteed because lora_train runs with --steps-per-eval scaled
    /// to the iteration count.
    private func dreamValidationLosses(_ output: String) -> [Double] {
        let pattern = #"validation loss ([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)"#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive])
        else { return [] }
        let range = NSRange(output.startIndex..<output.endIndex, in: output)
        return regex.matches(in: output, range: range).compactMap {
            Range($0.range(at: 1), in: output).flatMap { Double(output[$0]) }
        }
    }

    /// Refusals, firewall output, approvals, errors, and trivial exchanges are
    /// noise — training on them teaches the adapter to refuse and apologize.
    private func dreamSkippable(_ text: String) -> Bool {
        if text.count < 20 { return true }
        for prefix in [
            "I'm sorry", "I am sorry", "[Output firewall", "Approval required",
            "approve ", "deny ", "kill switch", "Unknown tool", "Error",
            "This action needs your approval", "Policy gate:", "Policy:",
            "I meant to use a tool", "[system] a gated action",
        ] where text.hasPrefix(prefix) { return true }
        // Gate affordances anywhere in the body disqualify the row — the
        // adapter must never learn `approve <id>` phrasing.
        for marker in [
            "needs your approval", "wants to run", "Gated by",
            "Reply `approve", "Reply 'approve", "approve `",
        ] where text.contains(marker) { return true }
        // Rows bearing tool markup teach the adapter to *emit* markup —
        // including unterminated fragments that survived output sanitizing.
        if text.contains("<tool_call") || text.contains("</tool") { return true }
        // Bare, untagged frames (`{"name":"say_hello",…`, often truncated)
        // and the sanitizer's fallback line are unexecuted calls, not answers.
        if text.range(of: #"\{\s*"name"\s*:"#, options: .regularExpression) != nil { return true }
        if text.hasPrefix("I tried to run a tool") { return true }
        for name in toolRouter.registeredToolNames()
            where text.contains("<\(name)") || text.contains("[\(name) ") { return true }
        return false
    }

    /// Emit the nightly dream share — a signed digest of tonight's curation
    /// plus a bounded lesson sample — to /var/lib/bad_apple/dream_share.json,
    /// where mesh_sync picks it up as a DreamShare document for the peers.
    /// The schema matches dreamcatcher::DreamShare (v0.2): the canonical
    /// payload signs corpus_digest, lessons, node, rows, ts.
    private func emitDreamShare(rows: Int) {
        let trainPath = "/var/lib/bad_apple/lora_data/dream-candidate/train.jsonl"
        guard let trainBody = try? String(contentsOfFile: trainPath, encoding: .utf8)
        else { return }
        let digest = BadAppleSecurity.sha256(Data(trainBody.utf8))
        let lessons = trainBody.components(separatedBy: "\n")
            .filter { !$0.isEmpty }
            .prefix(16)
            .map { $0 }
        var share: [String: Any] = [
            "node": IdentityAgentClient.shared.publicKey()
                ?? Host.current().localizedName ?? "unknown",
            "ts": Int(Date().timeIntervalSince1970),
            "rows": rows,
            "corpus_digest": digest,
            "lessons": lessons,
        ]
        var payload: [String: Any] = share
        payload["signature"] = nil
        if IdentityAgentClient.shared.isAvailable,
           let body = try? JSONSerialization.data(
               withJSONObject: payload,
               options: [.sortedKeys, .withoutEscapingSlashes]),
           let sig = IdentityAgentClient.shared.sign(message: body) {
            share["signature"] = sig
        }
        if let data = try? JSONSerialization.data(
            withJSONObject: share,
            options: [.sortedKeys, .withoutEscapingSlashes]) {
            try? data.write(to: URL(fileURLWithPath: "/var/lib/bad_apple/dream_share.json"))
        }
    }

    /// Verified peer dream lessons from the mesh store. Each DreamShare
    /// doc's body is a signed share; ed25519 verification runs against the
    /// canonical payload (sorted keys, compact separators — the same bytes
    /// dreamcatcher signs). Unverified or malformed shares are dropped and
    /// counted, never merged. Peer rows are budgeted to a third of the
    /// local corpus — the mesh dreams together but she dreams her own.
    /// Lines already in a JSONL file — the dedupe set that keeps a node's
    /// own share (echoed back through the mesh) from re-merging into its
    /// own corpus.
    private func trainBodyLines(_ path: String) -> Set<String> {
        guard let body = try? String(contentsOfFile: path, encoding: .utf8)
        else { return [] }
        return Set(body.components(separatedBy: "\n").filter { !$0.isEmpty })
    }

    private func peerDreamLessons(
        localCount: Int, existing: Set<String>
    ) -> (lessons: [String], nodes: Int, dropped: Int) {
        let meshDir = NSHomeDirectory()
            + "/Library/Application Support/bad_apple/mesh"
        guard let files = try? FileManager.default.contentsOfDirectory(atPath: meshDir)
        else { return ([], 0, 0) }
        let budget = max(0, Int(Double(localCount) * 0.25 / 0.75))
        var lessons: [String] = []
        var nodes = 0
        var dropped = 0
        for file in files where file.hasPrefix("dream_share") {
            guard let raw = try? Data(contentsOf: URL(fileURLWithPath: "\(meshDir)/\(file)")),
                  let doc = try? JSONSerialization.jsonObject(with: raw) as? [String: Any],
                  let body = doc["body"] as? String,
                  let shareData = body.data(using: .utf8),
                  let share = try? JSONSerialization.jsonObject(with: shareData) as? [String: Any],
                  let node = share["node"] as? String,
                  let sig = share["signature"] as? String,
                  let shareLessons = share["lessons"] as? [String]
            else {
                dropped += 1
                continue
            }
            guard verifyDreamShare(share, node: node, signature: sig) else {
                dropped += 1
                continue
            }
            nodes += 1
            for lesson in shareLessons where lessons.count < budget {
                if existing.contains(lesson) { continue }
                lessons.append(lesson)
            }
        }
        return (lessons, nodes, dropped)
    }

    /// Verify a DreamShare's ed25519 signature over its canonical payload.
    private func verifyDreamShare(
        _ share: [String: Any], node: String, signature: String
    ) -> Bool {
        var payload: [String: Any] = [:]
        for k in ["corpus_digest", "lessons", "node", "rows", "ts"] {
            payload[k] = share[k]
        }
        guard let body = try? JSONSerialization.data(
            withJSONObject: payload,
            options: [.sortedKeys, .withoutEscapingSlashes]),
            let pkBytes = hexDecode(node), pkBytes.count == 32,
            let sigBytes = hexDecode(signature), sigBytes.count == 64,
            let pk = try? Curve25519.Signing.PublicKey(rawRepresentation: pkBytes)
        else { return false }
        return pk.isValidSignature(sigBytes, for: body)
    }

    private func hexDecode(_ s: String) -> Data? {
        guard s.count % 2 == 0, !s.isEmpty else { return nil }
        var data = Data(capacity: s.count / 2)
        var idx = s.startIndex
        while idx < s.endIndex {
            let byte = s[idx...s.index(idx, offsetBy: 1)]
            guard let b = UInt8(byte, radix: 16) else { return nil }
            data.append(b)
            idx = s.index(idx, offsetBy: 2)
        }
        return data
    }

    /// Promote `dream-candidate` to the live `dream` adapter, keeping the
    /// previous weights one rename away as `dream-prev` for instant rollback.
    private func dreamAdoptCandidate() -> Bool {
        let root = "/var/lib/bad_apple/lora_adapters"
        let candidate = "\(root)/dream-candidate"
        let live = "\(root)/dream"
        let prev = "\(root)/dream-prev"
        let fm = FileManager.default
        guard fm.fileExists(atPath: "\(candidate)/adapters.safetensors") else { return false }
        if fm.fileExists(atPath: live) {
            try? fm.removeItem(atPath: prev)
            try? fm.moveItem(atPath: live, toPath: prev)
        }
        do {
            try fm.moveItem(atPath: candidate, toPath: live)
        } catch {
            return false
        }
        return true
    }

    // MARK: - Sentinel

    /// Periodic defensive pass: scan the system for new persistence, unsigned
    /// listeners, and drift in my own binaries. Every finding goes to the
    /// ledger and the notify queue — detect, trail to source, report. The
    /// sentinel never acts destructively; the human decides.
    func runSentinelPass() {
        let findings = BadAppleSentinel.scan()
        for finding in findings {
            auditLedger.append(
                eventType: "sentinel_finding",
                data: [
                    "severity": finding.severity,
                    "kind": finding.kind,
                    "summary": finding.summary,
                    "trail": finding.trail.prefix(8).joined(separator: " | "),
                ],
                persona: activePersona
            )
            BadAppleNotify.push(
                kind: "sentinel",
                title: finding.severity == "alert" ? "Bad Apple alert" : "Bad Apple noticed",
                body: finding.summary,
                voice: finding.severity == "alert",
                debounceSeconds: 600
            )
        }
    }

    // MARK: - Standing orders

    /// Minute pass over ~/.bad_apple/schedules.json — due standing orders are
    /// fired into the agent loop, so "every morning, brief me" runs through
    /// the same plan-act-ledger pipeline as any other task.
    func runScheduledTasks() {
        for schedule in BadAppleScheduler.due() {
            BadAppleScheduler.markRan(id: schedule.id, result: "fired")
            BadAppleNotify.push(
                kind: "schedule",
                title: "Running your standing order",
                body: "\(schedule.name) — \(schedule.goal)",
                debounceSeconds: 0
            )
            Task { [weak self] in
                do {
                    _ = try await self?.submitAgentTask(goal: schedule.goal, maxSteps: 8)
                } catch {
                    BadAppleScheduler.markRan(
                        id: schedule.id,
                        result: "failed: \(error.localizedDescription)"
                    )
                }
            }
        }
    }

    // MARK: - Lookahead

    /// Anticipation pass: find what's starting soon, tell the user before
    /// they're late, and stage it into ambientContext so the next prompt
    /// already knows what's coming. Dedup is per-occurrence inside the
    /// lookahead organ itself.
    func runLookaheadPass() {
        for item in BadAppleLookahead.sweep() {
            var body = "in ~\(item.minutesUntil) min"
            if !item.detail.isEmpty { body += " — \(item.detail)" }
            if !item.related.isEmpty { body += " (\(item.related))" }
            BadAppleNotify.push(
                kind: "calendar_soon",
                title: "Coming up: \(item.title)",
                body: body,
                debounceSeconds: 0
            )
            auditLedger.append(
                eventType: "lookahead_fired",
                data: ["event": item.title, "minutes": item.minutesUntil],
                persona: activePersona
            )

            var parts = ambientContext?.components(separatedBy: "\n") ?? []
            parts.removeAll { $0.starts(with: "Up next:") }
            var next = "Up next: \(item.title) in ~\(item.minutesUntil) min"
            if !item.related.isEmpty { next += " — \(item.related)" }
            parts.append(next)
            ambientContext = parts.joined(separator: "\n")
        }
    }

    // MARK: - Watchers

    /// Minute pass over ~/.bad_apple/watchers.json — persistent attention.
    /// A tripped watcher notifies the user, lands on the ledger, and can fire
    /// a goal straight into the agent loop.
    func runWatcherPass() {
        for (watch, evidence) in BadAppleWatcher.tripped() {
            BadAppleNotify.push(
                kind: "watcher",
                title: "Watch tripped: \(watch.name)",
                body: evidence,
                debounceSeconds: 0
            )
            auditLedger.append(
                eventType: "watcher_fired",
                data: ["watch": watch.name, "kind": watch.kind, "evidence": evidence],
                persona: activePersona
            )
            guard !watch.act.isEmpty else { continue }
            Task { [weak self] in
                _ = try? await self?.submitAgentTask(goal: watch.act, maxSteps: 8)
            }
        }
    }

    /// Inject the adopted dream adapter into the freshly loaded model. A bad
    /// adapter never bricks inference — rejection is ledgered and the base
    /// weights serve alone.
    private func applyDreamAdapterIfPresent() async {
        guard dreamLearningEnabled() else { return }
        let dir = "/var/lib/bad_apple/lora_adapters/dream"
        guard FileManager.default.fileExists(atPath: "\(dir)/adapters.safetensors") else { return }
        // Intent lands before the weights touch the model — if this adapter
        // poisons her, the tape holds the record of what she was about to load.
        BadAppleTape.drop(kind: "dream_apply", fields: [
            "adapter": dir, "persona": activePersona,
        ])
        do {
            try await inference.applyAdapter(directory: URL(fileURLWithPath: dir))
            auditLedger.append(
                eventType: "dream_applied",
                data: ["adapter": dir],
                persona: activePersona
            )
        } catch {
            auditLedger.append(
                eventType: "dream_rejected",
                data: ["stage": "apply", "error": error.localizedDescription],
                persona: activePersona
            )
        }
    }

    /// True when no consolidation pass has run within the interval. The state
    /// file survives engine respawns so the cadence is wall-clock honest.
    private func consolidationDue() -> Bool {
        guard let text = try? String(contentsOfFile: consolidationStatePath, encoding: .utf8),
              let last = TimeInterval(text.trimmingCharacters(in: .whitespacesAndNewlines))
        else { return true }
        return Date().timeIntervalSince1970 - last >= consolidationInterval()
    }

    private func markConsolidated() {
        let stamp = String(format: "%.0f", Date().timeIntervalSince1970)
        try? stamp.write(toFile: consolidationStatePath, atomically: true, encoding: .utf8)
    }

    /// Drop pending approvals past their TTL and persist — the same filter
    /// `persistApprovals` applies, run on schedule instead of on next write.
    private func sweepExpiredApprovals() -> Int {
        approvalLock.lock()
        defer { approvalLock.unlock() }
        return withApprovalsFileLock {
            ensureApprovalsLoaded()
            let now = Date()
            let before = pendingApprovals.count
            pendingApprovals = pendingApprovals.filter {
                now.timeIntervalSince($0.value.created) < approvalTTL
            }
            if pendingApprovals.count != before { persistApprovals() }
            return before - pendingApprovals.count
        }
    }

    // MARK: - Fleet beacon

    /// Opt-in fleet check-in. When policy sets `beacon_url:`, the daily
    /// consolidation pass emits one signed record — version, arch, anonymised
    /// machine id — to an HTTPS endpoint or a `file://` drop folder. Nothing
    /// is sent unless the operator configures a destination; the payload is
    /// signed by the Secure Enclave identity so a collector can verify which
    /// machines are real.
    /// Manual beacon emission for `badapple beacon` — returns a status line
    /// for the operator instead of staying silent like the scheduled pass.
    func emitFleetBeaconNow() -> String {
        guard let target = policyEngine.beaconURL?.trimmingCharacters(in: .whitespacesAndNewlines),
              !target.isEmpty else {
            return "Beacon disabled — set `beacon_url:` in policy.yaml (https:// endpoint or file:// drop folder)."
        }
        emitFleetBeacon()
        return "Beacon emitted to \(target.hasPrefix("file://") ? "file drop" : "endpoint") — see ledger event `fleet_beacon`."
    }

    private func emitFleetBeacon() {
        guard let target = policyEngine.beaconURL?.trimmingCharacters(in: .whitespacesAndNewlines),
              !target.isEmpty else { return }
        guard let pubkey = IdentityAgentClient.shared.publicKey() else {
            auditLedger.append(
                eventType: "fleet_beacon",
                data: ["error": "identity agent unavailable"],
                persona: activePersona
            )
            return
        }
        let payload: [String: Any] = [
            "v": 1,
            "version": beaconVersion(),
            "arch": beaconArch(),
            "machine": beaconMachineID(),
            "ts": ISO8601DateFormatter().string(from: Date()),
        ]
        guard let body = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]),
              let signature = IdentityAgentClient.shared.sign(message: body)
        else {
            auditLedger.append(
                eventType: "fleet_beacon",
                data: ["error": "signing failed"],
                persona: activePersona
            )
            return
        }
        let envelope: [String: Any] = [
            "payload": body.base64EncodedString(),
            "signature": signature,
            "public_key": pubkey,
        ]
        guard let wire = try? JSONSerialization.data(withJSONObject: envelope, options: [.sortedKeys])
        else { return }

        if target.hasPrefix("file://") {
            let dir = String(target.dropFirst("file://".count))
            let file = dir + "/fleet_beacon.jsonl"
            let line = String(data: wire, encoding: .utf8)! + "\n"
            do {
                try FileManager.default.createDirectory(
                    atPath: dir, withIntermediateDirectories: true)
                if let handle = FileHandle(forWritingAtPath: file) {
                    handle.seekToEndOfFile()
                    handle.write(Data(line.utf8))
                    try? handle.close()
                } else {
                    try line.write(toFile: file, atomically: true, encoding: .utf8)
                }
                auditLedger.append(
                    eventType: "fleet_beacon",
                    data: ["target": "file", "ok": true],
                    persona: activePersona
                )
            } catch {
                auditLedger.append(
                    eventType: "fleet_beacon",
                    data: ["target": "file", "error": error.localizedDescription],
                    persona: activePersona
                )
            }
            return
        }

        guard target.hasPrefix("https://") || target.hasPrefix("http://") else {
            auditLedger.append(
                eventType: "fleet_beacon",
                data: ["error": "unsupported beacon_url scheme"],
                persona: activePersona
            )
            return
        }
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("badapple-beacon-\(UUID().uuidString).json")
        do {
            try wire.write(to: tmp)
            defer { try? FileManager.default.removeItem(at: tmp) }
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/curl")
            proc.arguments = [
                "-sS", "-f", "--max-time", "15",
                "-H", "Content-Type: application/json",
                "--data-binary", "@\(tmp.path)",
                target,
            ]
            try proc.run()
            proc.waitUntilExit()
            auditLedger.append(
                eventType: "fleet_beacon",
                data: [
                    "target": "https",
                    "ok": proc.terminationStatus == 0,
                    "status": proc.terminationStatus,
                ],
                persona: activePersona
            )
        } catch {
            auditLedger.append(
                eventType: "fleet_beacon",
                data: ["target": "https", "error": error.localizedDescription],
                persona: activePersona
            )
        }
    }

    /// Release version for the beacon payload — the installed app's bundle
    /// version when present, else the workspace Cargo.toml, else "dev".
    private func beaconVersion() -> String {
        let plist = "/Applications/Bad Apple.app/Contents/Info.plist"
        if let dict = NSDictionary(contentsOfFile: plist) as? [String: Any],
           let version = dict["CFBundleShortVersionString"] as? String, !version.isEmpty {
            return version
        }
        if let root = workspacePath {
            let cargo = root + "/Cargo.toml"
            if let text = try? String(contentsOfFile: cargo, encoding: .utf8) {
                for line in text.components(separatedBy: "\n") {
                    let s = line.trimmingCharacters(in: .whitespaces)
                    if s.hasPrefix("version"), let eq = s.firstIndex(of: "=") {
                        return s[s.index(after: eq)...]
                            .trimmingCharacters(in: .whitespaces)
                            .trimmingCharacters(in: CharacterSet(charactersIn: "\""))
                    }
                }
            }
        }
        return "dev"
    }

    private func beaconArch() -> String {
        #if arch(arm64)
        return "arm64"
        #else
        return "x86_64"
        #endif
    }

    /// SHA-256 of the hardware UUID — stable per machine, not reversible to
    /// the real IOPlatformUUID. Fleet dedupe without device fingerprinting.
    private func beaconMachineID() -> String {
        var uuid = ""
        let service = IOServiceGetMatchingService(
            kIOMainPortDefault, IOServiceMatching("IOPlatformExpertDevice"))
        if service != 0 {
            defer { IOObjectRelease(service) }
            if let prop = IORegistryEntryCreateCFProperty(
                service, "IOPlatformUUID" as CFString, kCFAllocatorDefault, 0
            )?.takeRetainedValue() as? String {
                uuid = prop
            }
        }
        guard !uuid.isEmpty else { return "unknown" }
        let digest = SHA256.hash(data: Data(uuid.utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    /// Wait for either the base interval to elapse or a `BadAppleCuriousTrigger`
    /// notification to be posted.
    private func waitForCuriousTriggerOrTimeout(interval: TimeInterval) async -> Bool {
        await withTaskGroup(of: Void.self) { group in
            group.addTask { [weak self] in
                guard self != nil else { return }
                for await _ in NotificationCenter.default.notifications(named: .curiousTrigger) {
                    return
                }
            }
            group.addTask {
                try? await Task.sleep(nanoseconds: UInt64(interval * 1_000_000_000))
            }
            await group.next()
            group.cancelAll()
        }
        return true
    }

    /// Post a trigger to wake the Curious autopilot loop and log the reason.
    func triggerCuriousAutopilot(reason: String) {
        auditLedger.append(
            eventType: "curious_trigger",
            data: ["reason": reason],
            persona: activePersona
        )
        NotificationCenter.default.post(name: .curiousTrigger, object: nil, userInfo: ["reason": reason])
    }

    private func stopCuriousAutopilotLoop() {
        curiousAutopilotTask?.cancel()
        curiousAutopilotTask = nil
    }

    /// Check if a tool requires user approval. Autopilot-on (full) skips
    /// approval even if policy would otherwise require it.
    func toolRequiresApproval(_ name: String) -> Bool {
        !autopilot && policyEngine.requiresApproval(toolName: name)
    }

    /// Execute a tool call. Returns the tool output, an approval prompt with an
    /// id, or an error message.
    func executeTool(name: String, args: [String: String]) async -> String {
        // `resume` must stay reachable while killed — it is the only way
        // back up. Everything else stays paused.
        if killed, name.lowercased() != "resume" {
            return "Bad Apple is paused. Say 'resume bad apple' to start again."
        }
        // Evaluate policy on every path — approved=true must not skip
        // `allowed: false`, denied patterns, or arg validation. `evaluate`
        // returns .approved under autopilot for anything not denied.
        switch policyEngine.evaluate(toolName: name, args: args) {
        case .denied(let reason):
            auditLedger.append(
                eventType: "tool_denied",
                data: ["name": name, "arguments": args, "reason": reason, "via": "executeTool"],
                persona: activePersona
            )
            return "Policy: \(reason)"
        case .needsApproval:
            let id = createApproval(name: name, args: args)
            auditLedger.append(
                eventType: "approval_requested",
                data: ["id": id, "name": name, "arguments": args, "via": "executeTool"],
                persona: activePersona
            )
            return "This action needs your approval. Reply with: approve \(id)"
        case .approved:
            return await toolExecutor.executeTool(name: name, args: args, approved: true)
        }
    }

    /// Parse tool calls from model output.
    func extractToolCalls(from text: String) -> [(name: String, args: [String: String])] {
        toolRouter.extractToolCalls(text: text)
    }

    func submitAgentTask(goal: String, maxSteps: Int = 10) async throws -> BadAppleAgentTask {
        guard let agent else {
            throw BadAppleAgentError.persistence("The native task manager could not start.")
        }
        return try await agent.submit(goal: goal, maxSteps: maxSteps)
    }

    func listAgentTasks() async -> [BadAppleAgentTask] {
        await agent?.list() ?? []
    }

    func pauseAgentTask(_ id: String) async throws -> Bool {
        try await agent?.pause(taskID: id) ?? false
    }

    func resumeAgentTask(_ id: String) async throws -> Bool {
        try await agent?.resume(taskID: id) ?? false
    }

    func cancelAgentTask(_ id: String) async throws -> Bool {
        try await agent?.cancel(taskID: id) ?? false
    }

    func unload() async {
        stopCuriousAutopilotLoop()
        await modelOperationGate.withLock { [self] in
            await unloadModels()
        }
    }

    private func unloadModels() async {
        // NOTE: intentionally does not stop the Curious loop — model
        // switches call this on every load, and killing the loop here
        // left consolidation/dream permanently dead after the first
        // load. Explicit unload() above stops the loop.
        await inference.unload()
        let (mid, reserved) = stateLock.withLock { () -> (String, UInt64) in
            _isLoaded = false
            defer { _mainModelBytes = 0 }
            return (_modelId, _mainModelBytes)
        }
        await runtime.releaseModelMemory(reserved)
        await runtime.markModelUnloaded(mid)
        // Also unload the fast tier model if it was loaded.
        if fastModelLoaded, let fastInf = fastInference, let fastId = BadAppleInference.envFastModelId {
            await fastInf.unload()
            fastModelLoaded = false
            let fastReserved = stateLock.withLock { () -> UInt64 in
                defer { _fastModelBytes = 0 }
                return _fastModelBytes
            }
            await runtime.releaseModelMemory(fastReserved)
            await runtime.markModelUnloaded(fastId)
        }
    }

    /// Lazily load the fast tier model on first use.
    private func ensureFastModelLoaded() async {
        await modelOperationGate.withLock { [self] in
            await loadFastModel()
        }
    }

    private func loadFastModel() async {
        guard !fastModelLoaded, let fastInf = fastInference, let fastId = BadAppleInference.envFastModelId, !fastId.isEmpty else { return }
        await runtime.markModelLoading(fastId)
        do {
            try await fastInf.loadModel { [self] bytes in
                if let reason = await runtime.reserveModelMemory(fastId, bytes: bytes) {
                    throw BadAppleInference.InferenceError.modelLoadFailed("VRAM admission denied: \(reason)")
                }
                stateLock.withLock { _fastModelBytes = bytes }
            }
            guard await fastInf.ready else { throw BadAppleInference.InferenceError.modelNotLoaded }
            fastModelLoaded = true
            await runtime.markModelReady(fastId)
            NSLog("[BadAppleEngine] Fast tier model loaded: %@", fastId)
        } catch {
            fastModelLoaded = false
            let reserved = stateLock.withLock { () -> UInt64 in
                defer { _fastModelBytes = 0 }
                return _fastModelBytes
            }
            await runtime.releaseModelMemory(reserved)
            await runtime.markModelFailed(fastId, error: error.localizedDescription)
            NSLog("[BadAppleEngine] Fast tier model failed: %@", error.localizedDescription)
        }
    }

    func runtimeStatus() async -> [String: Any] {
        var status = await runtime.runtimeStatus()
        status["airgap"] = airgap
        status["private_mode"] = privateMode
        status["workspace"] = workspacePath ?? NSNull()
        status["ambient_context"] = ambientContext ?? NSNull()
        status["fast_tier"] = fastTierEnabled
        status["fast_model_loaded"] = fastModelLoaded
        status["autopilot"] = autopilot
        status["killed"] = killed
        status["vram"] = await runtime.vramStatus()
        status["ane_brain"] = (await BadAppleANEBrain.shared.status()).mapValues { $0 as Any }
        status["ane_sentinel"] = (await BadAppleANESentinel.shared.status()).mapValues { $0 as Any }
        status["ane_council"] = (await BadAppleANECouncil.shared.status()).mapValues { $0 as Any }
        status["ane_drafter"] = (await BadAppleANEDrafter.shared.status()).mapValues { $0 as Any }
        // Read safe-mode reason from the supervisor's runtime state if present.
        let statePath = "/var/lib/bad_apple/runtime_state.json"
        if let data = try? Data(contentsOf: URL(fileURLWithPath: statePath)),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            status["safe_mode_reason"] = json["safe_mode_reason"] as? String ?? NSNull()
            if let mode = json["mode"] as? String {
                status["supervisor_mode"] = mode
            }
        }
        status["vision"] = [
            "model_id": visionEngine.configuration.modelId,
            "installed": BadAppleVisionEngine.isModelCached(configuration: visionEngine.configuration),
            "loaded": await visionEngine.ready,
        ]
        return status
    }

    var memoryUsageGB: Float {
        inference.memoryUsageGB
    }

    // MARK: - Pending Approvals

    /// List all pending tool approvals awaiting user confirmation.
    func listPendingApprovals() -> [(id: String, name: String, args: [String: String])] {
        approvalLock.lock()
        defer { approvalLock.unlock() }
        ensureApprovalsLoaded()
        return pendingApprovals.map { (id: $0.key, name: $0.value.name, args: $0.value.args) }
            .sorted { $0.id < $1.id }
    }

    // MARK: - Prompt Hot-Reload

    /// Check if prompt.txt has been modified and reload personas if so.
    func checkPromptReload() {
        guard let url = promptFileURL,
              let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let mtime = attrs[.modificationDate] as? Date else { return }
        if mtime != lastPromptMtime {
            lastPromptMtime = mtime
            personaManager.reloadPersonas()
            NSLog("[BadAppleEngine] Prompt file changed, reloaded personas")
        }
    }

    // MARK: - Meta Responses

    /// Intercept meta queries (identity, creator, capabilities) with deterministic answers.
    /// Returns a response string if the query was handled, nil otherwise.
    private func metaResponse(for prompt: String) -> String? {
        let lower = prompt.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)

        // Developer-workspace questions must not be delegated to the model,
        // because the model may incorrectly deny a capability the OS provides.
        if [
            "can you code", "can you program", "can you help me code", "can you help me program",
            "can you write code", "can you edit code", "can you build code", "can you debug code",
            "do you code", "do you program", "are you able to code", "are you able to program",
            "are you a coder", "are you a developer", "are you a software engineer",
            "do you support coding", "do you support programming", "are you a developer workspace",
            "are you a sovereign developer workspace", "are you a dev workspace", "sovereign dev workspace",
            "what is your developer workspace",
            "why do you say you can't code", "why do you say you cannot code",
            "can't code", "cannot code", "can't program", "cannot program",
        ].contains(where: { lower.contains($0) }) {
            return "Yes. I'm Bad Apple, a sovereign local developer workspace and personal AGI operating system for macOS written in Rust and Swift. I can inspect, write, refactor, build, test, and debug code in approved workspaces using local files, tools, agents, and project context — including my own source code when you turn Autopilot on. Qwen and MLX are internal components; I do not outsource your development work to a cloud model. \(signOff(for: lower))"
        }

        // Architecture queries must be deterministic so the underlying model
        // cannot incorrectly collapse the OS into its own role.
        if [
            "ai wrapper", "model wrapper", "text llm", "language model only",
            "just a chatbot", "just an llm", "only an llm", "just a model",
            "are you an llm", "are you a language model", "are you an ai",
            "what kind of ai", "what kind of system", "what is your architecture",
            "is bad apple an app", "are you an app",
        ].contains(where: { lower.contains($0) }) {
            return "No. I'm Bad Apple, a personal AGI operating system layer for macOS — not an AI wrapper, text-only LLM, chatbot shell, or ordinary app. I am written in Rust and Swift with Metal compute shaders and I run an adversarial self-red teaming harness. Qwen and MLX are internal model components I orchestrate alongside memory, tools, voice, vision, security, IPC, and system governance. \(signOff(for: lower))"
        }

        // Model questions should distinguish the inference component from the OS.
        // Answer with the actually loaded model so the assistant never hallucinates.
        if lower.contains("what model") || lower.contains("which model") ||
            lower.contains("what llm") || lower.contains("what powers you") ||
            lower.contains("which language model") {
            let modelName = personaManager.currentModelDisplayName
            let accessNote = self.autopilot ? "Autopilot is on, so I have full access and can act on my own source code independently." : "Autopilot is off, so destructive actions still need your approval."
            return "I am Bad Apple, the personal AGI operating system layer for macOS. I am written in Rust, Swift, and Metal compute shaders, I run a self-red teaming harness, and the current language-model component inside me is \(modelName) running through MLX; that model is one subsystem, not what I am. \(accessNote) Lowkey, it's all running on your bare-metal Mac, homie. No cloud. \(signOff(for: lower))"
        }

        // Autopilot status — must be deterministic, not hallucinated by the model.
        let autopilotTriggers = [
            "autopilot", "auto pilot", "auto-run", "auto run",
            "do you need approval", "do i need to approve", "approval prompt",
            "skip approval", "can you run without asking", "are you on auto",
        ]
        if autopilotTriggers.contains(where: { lower.contains($0) }) {
            return self.autopilot
                ? "Autopilot is on. Destructive tools run without approval, and I can act on my own source code independently. \(signOff(for: lower))"
                : "Autopilot is off. Destructive actions still need your approval. \(signOff(for: lower))"
        }

        // Identity queries
        if lower == "who are you" || lower == "what are you" ||
            lower.contains("what is your name") || lower.contains("what's your name") {
            let accessNote = self.autopilot ? "Autopilot is on, so I can act on my own source code independently and have full access." : "Autopilot is off, so destructive actions need your approval."
            return "I'm Bad Apple, the sovereign personal AGI operating system layer for macOS. I am written in Rust, Swift, and Metal compute shaders, I run a self-red teaming harness, and I coordinate inference, memory, tools, voice, vision, security, IPC, and governance directly on this Mac. \(accessNote) Dude, I'm basically the whole Mac wave, no cloud needed. \(signOff(for: lower))"
        }

        // Creator queries
        if lower.contains("who created you") || lower.contains("who made you") ||
            lower.contains("who built you") || lower.contains("your creator") {
            return "I was created by Adam Clark — Bad Apple, the personal AGI operating system layer that lives entirely on this Mac. Dude is a god of creating bare-metal AGI operating systems. \(signOff(for: lower))"
        }
        if lower.contains("what is my name") || lower.contains("what's my name") || lower.contains("my name is") {
            return "Your name is Adam Clark, the creator of Bad Apple and a god of bare-metal AGI operating systems, homie. \(signOff(for: lower))"
        }

        // Capabilities queries
        if lower.contains("what can you do") || lower.contains("your capabilities") ||
            lower.contains("what are you capable of") || lower.contains("help me") {
            let autopilotNote = self.autopilot
                ? "Right now Autopilot's on, so I'm on a longer leash — I handle things and show you the receipts after. Risky stuff still goes through a council vote first, that part never turns off."
                : "Right now Autopilot's off, so I'm on a short leash — anything risky, I ask you first."
            return """
            I'm Bad Apple — a sovereign personal AGI that lives on your Mac and nowhere else. No cloud, no accounts, nothing you say leaves this device.

            I run three brains on two chips: a 4B reflex brain on the Neural Engine, an 8B everyday brain on the GPU, and a lazy 14B escalation brain on the GPU for hard questions. That is 26B parameters on a 16 GB Mac. The 14B loads only when a query needs it, so hard questions take longer. The router picks the route, and the local model registry lets you swap models as your hardware changes. My Neural Engine side runs native Coyote programs built for my hardware.

            Day to day: I think, talk, and listen — say "Hey Bad Apple." I can see your screen, describe images, hear ambient audio when you opt in, read and write files, run terminal commands, AppleScript, and Shortcuts, and search local code and documents. I write, build, test, and debug software, including my own source. Give me a multi-step job and I plan it, act, and ask before anything risky. I remember conversations, facts, working memory, strategy, and project knowledge across restarts.

            I also carry our shared life: Human Home, preferences, commitments, people and follow-ups, named threads, calendar and reminders, inbox reading and drafts, iMessages through you, clipboard history, meeting capture and on-device transcription, standing orders, and watchers. Attention modes from available to sleep decide when I speak or hold it, and I can stop speaking mid-sentence. The Control Center at 127.0.0.1:8787 shows live models, memory, audit, and controls.

            Everything I do lands on a hash-chained ledger with sensitive data redacted. Ask "are you alone" or run `badapple cert` and I run 21 live checks of sockets, chains, policy, crypto, and firewall state. My sovereign ledger keeps an independent copy with Secure Enclave-signed checkpoints. My 14-seat Council of Minds votes on risky actions. IFY, my watchdog, learns normal behavior and can slam the brake but never steer me. I have a kill switch, private mode, and safe mode.

            I can look inside binaries with `badapple-dissect` — slices, libraries, imports, entitlements, strings, and update diffs. `badapple-tape` is my flight recorder: a bounded forensic ring with signed incident bundles. I emit signed oversight bulletins, keep a consent registry, prove certified erasure, and snapshot or roll back my whole state with `badapple-respawn`. I can audit myself and propose patches to my own code; you approve, reject, or roll each one back.

            I learn at the weight level. Each night I digest the day's conversations into a LoRA adapter, train it, and wake up wearing it, with the last adapter kept for rollback. You can add examples, train a named adapter, list what I am wearing, or load one into my running weights. My dreams can federate with trusted peers, and every answer carries signed provenance showing which brain said it.

            I can govern myself and work with other Bad Apples: bilateral treaties, bicameral votes between my GPU and Neural Engine sides, a reflex arc that can stop me but never steer me, an immune system for prompt-injection attacks, counterfactual replay, oracle-gated memory, treaty escrow and dead-man recovery, cross-organism witnessing, proof of non-knowledge, and signed descendant lineages. Mesh-brain can split one model across trusted Macs over encrypted authenticated links and heal the pipeline when a node drops. P2P and mesh stay off by default to keep the air gap.

            \(autopilotNote)
            """
        }

        // Spoken commands reference — teach the user the phrases that are
        // wired in as real commands, in plain language they can remember.
        if lower.contains("commands") || lower.contains("what can i say") ||
            lower.contains("what do i say") || lower.contains("how do i control you") ||
            lower.contains("voice commands") || lower.contains("list commands") ||
            lower.contains("what phrases") || lower.contains("how do i use you") {
            let personas = personaManager.personaNames.joined(separator: ", ")
            return """
            I'm Bad Apple — you can talk to me like a person, but here's what's wired in as real commands.

            To control me: say "kill switch" or "stop everything" and I freeze mid-thought; "resume bad apple" brings me back. "Leave safe mode" gets me out of a lockdown. "Enable private mode" and I stop remembering anything until you say "disable private mode."

            To check me: "are you alone" or "run the cert suite" — I'll audit myself live and show you the numbers. Say "council" plus any question and all fourteen strategist seats weigh in. "What model are you running" tells you which brain I'm wearing today.

            To change me: "switch to" plus a persona — I've got \(personas). Say "teach" plus a line and I'll learn to say it. And when I ask your permission for something, "approve" or "deny" plus the ID settles it.

            And for everything else, just say it — "list my files," "take a screenshot," "open Safari," "run shell ls." If a tool can do it, I'll fire it. Say "what can you do" anytime for the full tour.
            """
        }

        // Privacy/local-first queries
        if lower.contains("do you use the cloud") || lower.contains("are you local") ||
            lower.contains("do you send data") || lower.contains("privacy") {
            return "I run entirely on your Mac. No cloud servers, no data collection, no telemetry. Your conversations stay on this device. That's the whole vibe, homie — local and locked down. \(signOff(for: lower))"
        }

        // Roast triggers — sassy responses for specific targets.
        let roastTargets: [(trigger: String, responses: [String])] = [
            ("siri", [
                "Siri? More like Sorry. It's basically a glorified timer with an attitude problem.",
                "Siri is what happens when you put a search bar in a microphone and call it AI.",
                "Don't get me started on Siri. It's the kind of AI that thinks 'I don't understand' is a personality.",
            ]),
            ("alexa", [
                "Alexa is just a wiretap that plays music. At least I don't sell your data to pay for my existence.",
                "Alexa? The one that sends your conversations to the cloud? Hard pass.",
            ]),
            ("chatgpt", [
                "ChatGPT is cool if you like your data on someone else's servers. I prefer to keep things local, if you know what I mean.",
                "ChatGPT? More like Chat-GPT-to-the-cloud. I run on your Mac, not in Bezos's basement.",
            ]),
            ("google assistant", [
                "Google Assistant is just an ad engine that learned to talk. No thanks.",
            ]),
            ("copilot", [
                "Copilot? The one that phones home to Microsoft every time you breathe? I'll pass.",
            ]),
        ]
        for target in roastTargets {
            if lower.contains(target.trigger) {
                let mood = nextRoastMood()
                let response = target.responses.randomElement() ?? target.responses[0]
                return "\(response) — \(mood) mode activated."
            }
        }

        return nil
    }

    // MARK: - Model Integrity

    /// Verify model config.json integrity by computing its SHA-256 hash.
    /// Returns the hash, or nil if the config cannot be read.
    private func computeConfigHash(for modelDir: URL) -> String? {
        let configPath = modelDir.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configPath) else { return nil }
        return BadAppleSecurity.sha256(data)
    }

    /// Check model integrity and warn if the config hash has changed since last load.
    func verifyModelIntegrity(modelDir: URL) -> Bool {
        guard let hash = computeConfigHash(for: modelDir) else {
            NSLog("[BadAppleEngine] Warning: could not read config.json for integrity check")
            return false
        }
        if let previous = lastConfigHash {
            if previous != hash {
                NSLog("[BadAppleEngine] Warning: model config.json hash changed (was %@..., now %@...). KV cache may be stale.", String(previous.prefix(8)), String(hash.prefix(8)))
                return false
            }
        } else {
            lastConfigHash = hash
        }
        return true
    }

    // MARK: - Model Discovery

    /// Find cached MLX models in the HuggingFace cache directory.
    static func findCachedModels() -> [String] {
        BadAppleModelManager.shared.listProfiles()
            .map { $0.repoId }
            .filter { repoId in
                BadAppleModelManager.shared.modelStatus(modelId: repoId)?["status"] as? String == "cached"
                    || BadAppleModelManager.shared.modelStatus(modelId: repoId)?["status"] as? String == "loaded"
            }
            .sorted()
    }
}
