// BadAppleTools — Swift translation of the Python tool router, policy engine,
// and tool executor for Bad Apple.
//
// This file provides the native Swift equivalent of badapple_mlx_tools.py and
// the tool-execution helpers in badapple_tools.py, adapted for the macOS
// menu-bar / desktop client.

import Foundation
import Dispatch
import CommonCrypto
import CryptoKit
import Darwin

// MARK: - Custom Workshop Tools

/// A user-defined tool created in the Control Center Workshop and stored in
/// `~/.bad_apple/custom_tools.json`. The engine loads these and treats them as
/// first-class tools the local 7B model can invoke.
struct WorkshopCustomTool: Codable, Equatable {
    let id: String
    let name: String
    let description: String
    let kind: String
    let command: String
    let args: [String]

    /// Parameter names exposed to the model. If `args` is empty the tool
    /// takes no parameters.
    var parameters: [BadAppleToolRouter.BadAppleTool.Parameter] {
        args.map { .init(name: $0, description: "Argument \($0)", required: true) }
    }

    /// Convert to a native tool definition for prompt schema generation.
    func asBadAppleTool() -> BadAppleToolRouter.BadAppleTool {
        BadAppleToolRouter.BadAppleTool(
            name: id,
            description: description.isEmpty ? "Custom tool \(id)" : description,
            parameters: parameters,
            requiresApproval: true
        )
    }
}

/// On-disk shape of `~/.bad_apple/custom_tools.json`: the id is the map key.
private struct WorkshopCustomToolValue: Codable, Equatable {
    let name: String
    let description: String
    let kind: String
    let command: String
    let args: [String]
}

/// Shared, thread-unsafe cache for custom tools. Reads the JSON file on demand
/// and caches by mtime. Callers must externally serialize or call from a single
/// actor/queue.
final class CustomToolStore {
    static let shared = CustomToolStore()

    private var lastMtime: Date?
    private var tools: [WorkshopCustomTool] = []
    private var fileURL: URL {
        // Align with the dashboard's data directory (`dirs::data_dir()/bad_apple`).
        // Use NSHomeDirectory() so the root daemon respects the HOME env var.
        let home = URL(fileURLWithPath: NSHomeDirectory())
        let appSupport = home.appendingPathComponent("Library/Application Support")
        let dir = appSupport.appendingPathComponent("bad_apple")
        return dir.appendingPathComponent("custom_tools.json")
    }

    /// Return the current list of custom tools, reloading if the file changed.
    func reload() -> [WorkshopCustomTool] {
        let fm = FileManager.default
        let url = fileURL
        guard fm.fileExists(atPath: url.path) else {
            lastMtime = nil
            tools = []
            return []
        }

        do {
            let attrs = try fm.attributesOfItem(atPath: url.path)
            let mtime = attrs[.modificationDate] as? Date
            if let mtime, let last = lastMtime, mtime <= last {
                return tools
            }
            lastMtime = mtime
            let data = try Data(contentsOf: url)
            let decoded = try JSONDecoder().decode([String: WorkshopCustomToolValue].self, from: data)
            tools = decoded.map { (id, value) in
                WorkshopCustomTool(
                    id: id,
                    name: value.name,
                    description: value.description,
                    kind: value.kind,
                    command: value.command,
                    args: value.args
                )
            }
            return tools
        } catch {
            return tools
        }
    }
}

// MARK: - Regex Helpers

/// Replace all matches of a regex pattern in a string with a template.
private func regexReplace(
    _ pattern: String,
    in text: String,
    with template: String,
    options: NSRegularExpression.Options = []
) -> String {
    guard let regex = try? NSRegularExpression(pattern: pattern, options: options) else {
        return text
    }
    let range = NSRange(text.startIndex..., in: text)
    return regex.stringByReplacingMatches(in: text, options: [], range: range, withTemplate: template)
}

/// Return the first match of a regex pattern, or nil if no match.
private func regexFirstMatch(
    _ pattern: String,
    in text: String,
    options: NSRegularExpression.Options = []
) -> NSTextCheckingResult? {
    guard let regex = try? NSRegularExpression(pattern: pattern, options: options) else {
        return nil
    }
    let range = NSRange(text.startIndex..., in: text)
    return regex.firstMatch(in: text, options: [], range: range)
}

/// Return all matches of a regex pattern.
private func regexAllMatches(
    _ pattern: String,
    in text: String,
    options: NSRegularExpression.Options = []
) -> [NSTextCheckingResult] {
    guard let regex = try? NSRegularExpression(pattern: pattern, options: options) else {
        return []
    }
    let range = NSRange(text.startIndex..., in: text)
    return regex.matches(in: text, options: [], range: range)
}

/// Split a string on regex matches, keeping the text between delimiters.
private func regexSplit(
    _ pattern: String,
    in text: String,
    options: NSRegularExpression.Options = []
) -> [String] {
    let matches = regexAllMatches(pattern, in: text, options: options)
    if matches.isEmpty { return [text] }
    var result: [String] = []
    var lastEnd = text.startIndex
    for match in matches {
        if let r = Range(match.range, in: text) {
            if lastEnd < r.lowerBound {
                result.append(String(text[lastEnd..<r.lowerBound]))
            }
            lastEnd = r.upperBound
        }
    }
    if lastEnd < text.endIndex {
        result.append(String(text[lastEnd...]))
    }
    return result
}

// MARK: - Text Processing Helpers

/// Light cleanup for streaming model output.
/// Strips Qwen3 thinking blocks, special stop tokens, CJK artifacts, and IPA
/// characters that leak into English generation.
func polishText(_ text: String) -> String {
    var result = text

    // Strip Qwen3 thinking blocks and leaked stop tokens.
    result = regexReplace(#"^Thinking Process:.*?(?:Final Answer:|Answer:)\s*"#, in: result, with: "", options: [.dotMatchesLineSeparators, .caseInsensitive])
    result = regexReplace(#"\n?\s*<thinking>.*?\s*\n?"#, in: result, with: "", options: [.dotMatchesLineSeparators])
    result = regexReplace(#"\n?\s*\.\.\.thinking\s*.*?(?:</s>|$)"#, in: result, with: "", options: [.dotMatchesLineSeparators])
    result = regexReplace(#"</s>|<\|endoftext\|>|</thinking>"#, in: result, with: "")

    // Normalize em-dash spacing and remove markdown asterisks.
    result = result.replacingOccurrences(of: "\u{2014} \u{2014}", with: "\u{2014}")
    result = result.replacingOccurrences(of: "*", with: "")

    // Replace CJK / fullwidth character runs with a space.
    result = regexReplace(#"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]+"#, in: result, with: " ")

    // Replace stray IPA phonetic characters with ASCII approximations.
    let ipaMap: [Character: Character] = [
        "\u{028B}": "v", "\u{028C}": "v", "\u{0251}": "a", "\u{0252}": "o",
        "\u{025B}": "e", "\u{026A}": "i", "\u{028A}": "u", "\u{0254}": "o",
        "\u{0259}": "a", "\u{00E6}": "a",
    ]
    result = String(result.map { ipaMap[$0] ?? $0 })

    // Collapse runs of spaces/tabs and normalize em-dash spacing.
    result = regexReplace(#"[ \t]+"#, in: result, with: " ")
    result = regexReplace(#" ?\u{2014} ?"#, in: result, with: "\u{2014}")

    // Convert triple dots to ellipsis.
    result = result.replacingOccurrences(of: "...", with: "\u{2026}")

    // Remove space before sentence punctuation.
    result = regexReplace(#"\s+([.,!?;:])"#, in: result, with: "$1")

    // Ensure a space after sentence punctuation when the next token is a letter.
    result = regexReplace(#"([.!?\\u2026])([A-Za-z])"#, in: result, with: "$1 $2")

    // Rewrite "fr fr" / "frfr" to the full phrase for clear speech.
    result = regexReplace(#"\bfr fr\b"#, in: result, with: "for real for real", options: [.caseInsensitive])
    result = regexReplace(#"\bfrfr\b"#, in: result, with: "for real for real", options: [.caseInsensitive])

    return result.trimmingCharacters(in: .whitespacesAndNewlines)
}

/// Common first-line markers for source code across languages.
private let codeStartMarkers = [
    "def ", "class ", "import ", "from ",
    "fn ", "func ", "function ", "pub ", "public ", "private ",
    "struct ", "enum ", "impl ", "mod ", "use ", "package ",
    "#include", "#!/", "int ", "void ", "char ", "const ",
    "let ", "var ", "static ", "module ", "interface ",
    "<!DOCTYPE", "<?xml", "<html",
]

/// Returns `true` if `text` is primarily source code rather than prose.
private func isCodeLike(_ text: String) -> Bool {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.isEmpty { return false }

    // If any non-empty line starts with a known code marker, treat as code.
    let lines = trimmed.components(separatedBy: .newlines)
    for line in lines {
        let stripped = line.trimmingCharacters(in: .whitespaces)
        let lower = stripped.lowercased()
        for marker in codeStartMarkers {
            if lower.hasPrefix(marker.lowercased()) { return true }
        }
    }

    // A single line containing a function definition pattern is also code.
    if trimmed.range(of: #"\bdef\s+\w+\s*\("#, options: .regularExpression) != nil
        || trimmed.range(of: #"\bfunction\s+\w+\s*\("#, options: .regularExpression) != nil
        || trimmed.range(of: #"\bfn\s+\w+\s*\("#, options: .regularExpression) != nil
        || trimmed.range(of: #"\bfunc\s+\w+\s*\("#, options: .regularExpression) != nil
        || trimmed.range(of: #"#include\s+["<]"#, options: .regularExpression) != nil {
        return true
    }

    // Multi-line text with indentation and code-like punctuation.
    let codeLines = lines.filter {
        let s = $0.trimmingCharacters(in: .whitespaces)
        return s.hasPrefix("def ") || s.hasPrefix("class ") || s.hasPrefix("fn ")
            || s.hasPrefix("func ") || s.hasPrefix("import ") || s.hasPrefix("from ")
            || s.hasPrefix("    ") || s.hasPrefix("\t")
    }
    let hasCodePunctuation = trimmed.rangeOfCharacter(from: CharacterSet(charactersIn: "(){}[]=:;.,<>/\\\"|&!")) != nil
    if codeLines.count >= 2 && hasCodePunctuation {
        return true
    }

    // Fenced markdown code blocks only count as code if the block dominates the text.
    if let start = trimmed.range(of: "```")?.lowerBound,
       let end = trimmed[start...].range(of: "```", range: start..<trimmed.endIndex)?.upperBound,
       end > start {
        let before = trimmed[trimmed.startIndex..<start]
        let after = trimmed[end...]
        let nonCode = (before + after).trimmingCharacters(in: .whitespacesAndNewlines)
        // If the prose before/after the fence is short, this is a code response.
        if nonCode.count < 200 {
            return true
        }
    }

    return false
}

/// Strip non-code trailing lines (e.g. persona bars) from source code output.
private func stripTrailingProse(_ text: String) -> String {
    var lines = text.components(separatedBy: .newlines)
    let codePunctuation = CharacterSet(charactersIn: "(){}[]=:;.,<>/\\\"|&!0123456789")
    while let last = lines.last {
        let trimmed = last.trimmingCharacters(in: .whitespaces)
        if trimmed.isEmpty {
            lines.removeLast()
            continue
        }
        // Heuristic: a trailing line is prose if it is all lowercase and contains
        // no code-like punctuation or digits.
        let hasCodeChar = trimmed.rangeOfCharacter(from: codePunctuation) != nil
        let hasUppercase = trimmed.rangeOfCharacter(from: .uppercaseLetters) != nil
        let hasPersonaPhrase = trimmed.localizedCaseInsensitiveContains("hold the L")
            || trimmed.localizedCaseInsensitiveContains("talk facts")
            || trimmed.localizedCaseInsensitiveContains("no cap")
            || trimmed.localizedCaseInsensitiveContains("bare metal")
            || trimmed.localizedCaseInsensitiveContains("sovereign")
            || trimmed.localizedCaseInsensitiveContains("cloud")
        if hasPersonaPhrase || (!hasCodeChar && !hasUppercase) {
            lines.removeLast()
        } else {
            break
        }
    }
    return lines.joined(separator: "\n")
}

/// Clean source-code output without destroying newlines or indentation.
private func cleanCodeOutput(_ text: String) -> String {
    var result = text

    // Strip Qwen3 thinking blocks and leaked stop tokens.
    result = regexReplace(#"^Thinking Process:.*?(?:Final Answer:|Answer:)\s*"#, in: result, with: "", options: [.dotMatchesLineSeparators, .caseInsensitive])
    result = regexReplace(#"\n?\s*<thinking>.*?\s*\n?"#, in: result, with: "", options: [.dotMatchesLineSeparators])
    result = regexReplace(#"\n?\s*\.\.\.thinking\s*.*?(?:</s>|$)"#, in: result, with: "", options: [.dotMatchesLineSeparators])
    result = regexReplace(#"</s>|<\|endoftext\|>|</thinking>"#, in: result, with: "")

    // If the response is wrapped in markdown code fences, keep only the fenced block.
    // This removes prose like "Here is the code:" before or after the fence.
    if let fenceRange = result.range(of: "```") {
        let afterStart = result.index(fenceRange.upperBound, offsetBy: 0)
        if let nextFence = result[afterStart...].range(of: "```") {
            // Skip the optional language tag on the opening line.
            var content = String(result[afterStart..<nextFence.lowerBound])
            if let firstNewline = content.firstIndex(of: "\n") {
                let before = content[content.startIndex..<firstNewline].trimmingCharacters(in: .whitespaces)
                if before.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "+" || $0 == "-" || $0 == "_" }) {
                    content = String(content[content.index(after: firstNewline)...])
                }
            }
            result = content
        } else {
            // Single unclosed fence: remove the opening marker and any trailing prose.
            result = regexReplace(#"^```[a-zA-Z0-9_+-]*\n"#, in: result, with: "", options: [.anchorsMatchLines])
            result = result.replacingOccurrences(of: "```", with: "")
        }
    } else {
        // No fences: remove stray fence artifacts just in case.
        result = regexReplace(#"^```[a-zA-Z0-9_+-]*\n"#, in: result, with: "", options: [.anchorsMatchLines])
        result = regexReplace(#"\n```\s*$"#, in: result, with: "", options: [.anchorsMatchLines])
        result = result.replacingOccurrences(of: "```", with: "")
    }

    // Replace CJK / fullwidth character runs with a space.
    result = regexReplace(#"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]+"#, in: result, with: " ")

    // Replace stray IPA phonetic characters with ASCII approximations.
    let ipaMap: [Character: Character] = [
        "\u{028B}": "v", "\u{028C}": "v", "\u{0251}": "a", "\u{0252}": "o",
        "\u{025B}": "e", "\u{026A}": "i", "\u{028A}": "u", "\u{0254}": "o",
        "\u{0259}": "a", "\u{00E6}": "a",
    ]
    result = String(result.map { ipaMap[$0] ?? $0 })

    // Remove disallowed persona ticks.
    result = regexReplace(#"\b[pP]+f+[tT]+\b"#, in: result, with: "")

    // Strip leading prose before the first code-like line.
    result = stripLeadingProse(result)

    // Strip trailing persona/prose bars while preserving code.
    result = stripTrailingProse(result)

    return result.trimmingCharacters(in: .whitespacesAndNewlines)
}

/// Strip non-code leading lines (explanations like "Here is the function...").
private func stripLeadingProse(_ text: String) -> String {
    let lines = text.components(separatedBy: .newlines)
    let codePunctuation = CharacterSet(charactersIn: "(){}[]=:;.,<>/\\\"|&!0123456789")
    var firstCodeIndex: Int? = nil
    for (i, line) in lines.enumerated() {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        if trimmed.isEmpty { continue }
        // A line is considered code if it starts with a known marker or contains
        // code-like punctuation and at least some indentation.
        let lower = trimmed.lowercased()
        if codeStartMarkers.contains(where: { lower.hasPrefix($0) }) {
            firstCodeIndex = i
            break
        }
        let hasCodeChar = trimmed.rangeOfCharacter(from: codePunctuation) != nil
        let hasIndent = line.hasPrefix("    ") || line.hasPrefix("\t")
        if hasCodeChar && hasIndent {
            firstCodeIndex = i
            break
        }
    }
    guard let idx = firstCodeIndex else { return text }
    return lines[idx...].joined(separator: "\n")
}

/// Post-process final model output: remove thinking tags, code fence artifacts,
/// normalize whitespace, collapse repeated sentences.
/// For code output, preserves newlines and indentation instead of collapsing them.
func postprocessOutput(_ text: String) -> String {
    // Do not collapse whitespace for source code.
    if isCodeLike(text) {
        return cleanCodeOutput(text)
    }

    var result = text

    // Strip Qwen3 thinking blocks.
    result = regexReplace(#"^Thinking Process:.*?(?:Final Answer:|Answer:)\s*"#, in: result, with: "", options: [.dotMatchesLineSeparators, .caseInsensitive])
    result = regexReplace(#"\n?\s*<thinking>.*?\s*\n?"#, in: result, with: "", options: [.dotMatchesLineSeparators])
    result = regexReplace(#"\n?\s*\.\.\.thinking\s*.*?(?:</s>|$)"#, in: result, with: "", options: [.dotMatchesLineSeparators])
    result = regexReplace(#"</s>|<\|endoftext\|>|</thinking>"#, in: result, with: "")

    // Remove code fence artifacts (```lang ... ``` wrappers that leak into output).
    result = regexReplace(#"^```[a-zA-Z]*\n"#, in: result, with: "", options: [.anchorsMatchLines])
    result = regexReplace(#"\n```\s*$"#, in: result, with: "", options: [.anchorsMatchLines])
    result = result.replacingOccurrences(of: "```", with: "")

    // Normalize em-dash spacing.
    result = result.replacingOccurrences(of: "\u{2014} \u{2014}", with: "\u{2014}")

    // Replace CJK / fullwidth character runs with a space.
    result = regexReplace(#"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]+"#, in: result, with: " ")

    // Replace stray IPA phonetic characters.
    let ipaMap: [Character: Character] = [
        "\u{028B}": "v", "\u{028C}": "v", "\u{0251}": "a", "\u{0252}": "o",
        "\u{025B}": "e", "\u{026A}": "i", "\u{028A}": "u", "\u{0254}": "o",
        "\u{0259}": "a", "\u{00E6}": "a",
    ]
    result = String(result.map { ipaMap[$0] ?? $0 })

    // Remove disallowed persona ticks and normalize endearments.
    result = regexReplace(#"\b[pP]+f+[tT]+\b"#, in: result, with: "")
    result = regexReplace(#"\bhon\b"#, in: result, with: "hun", options: [.caseInsensitive])

    // Collapse all whitespace runs to a single space.
    result = regexReplace(#"\s+"#, in: result, with: " ")
    result = result.trimmingCharacters(in: .whitespacesAndNewlines)

    // Clean up stray commas and punctuation spacing.
    result = regexReplace(#"\s*,\s*([.!?])"#, in: result, with: "$1")
    result = regexReplace(#"\s*,\s*,"#, in: result, with: ",")
    result = regexReplace(#"\s*,\s*\u{2014}"#, in: result, with: "\u{2014}")
    result = regexReplace(#"^,\s*"#, in: result, with: "")
    result = regexReplace(#"\s*,\s*$"#, in: result, with: "")
    result = regexReplace(#"\s+([.!?])"#, in: result, with: "$1")
    result = regexReplace(#"([.!?])([\u{2014}\-])"#, in: result, with: "$1 $2")

    // Collapse immediately repeated sentences.
    let sentences = regexSplit(#"(?<=[.!?\\u2026])\s+"#, in: result)
    var deduped: [String] = []
    let stripChars = CharacterSet(charactersIn: ".!?\u{2026}")
    for s in sentences {
        let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { continue }
        let low = trimmed.lowercased().trimmingCharacters(in: stripChars)
        if let last = deduped.last {
            let lastLow = last.lowercased().trimmingCharacters(in: stripChars)
            if low == lastLow { continue }
        }
        deduped.append(trimmed)
    }
    result = deduped.joined(separator: " ")

    return result.trimmingCharacters(in: .whitespacesAndNewlines)
}

// MARK: - BadAppleToolRouter

/// Routes user prompts to relevant tools, formats tool definitions for the
/// model prompt, and extracts tool-call blocks from model output.
final class BadAppleToolRouter: @unchecked Sendable {

    /// A single tool definition.
    struct BadAppleTool: Codable, Equatable {
        let name: String
        let description: String
        let parameters: [Parameter]
        let requiresApproval: Bool

        /// A single named parameter for a tool.
        struct Parameter: Codable, Equatable {
            let name: String
            let description: String
            let required: Bool
        }
    }

    // MARK: - Tool Registry

    /// Native tools exposed to the model.
    private let tools: [BadAppleTool] = [
        BadAppleTool(
            name: "get_current_time",
            description: "Get the current local date and time on the Mac.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "read_file",
            description: "Read the text content of a local file. Only reads text files and stops at a size limit.",
            parameters: [
                .init(name: "path", description: "Absolute or tilde-expanded path to the file.", required: true),
                .init(name: "limit", description: "Max characters to return. Default 10000.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "list_directory",
            description: "List files and folders in a local directory. Defaults to the user's home directory.",
            parameters: [
                .init(name: "path", description: "Absolute or tilde-expanded path to the directory.", required: true),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "search_content",
            description: "Search for a text string inside files under a directory using grep. Returns matching lines with file paths.",
            parameters: [
                .init(name: "pattern", description: "The text pattern to search for.", required: true),
                .init(name: "path", description: "Directory to search. Defaults to the user's home directory.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "run_shell",
            description: "Run a read-only shell command from a safe allowlist (ls, cat, head, tail, find, grep, wc, file, pwd, mdfind, ps, df, du, echo, which). No redirection, pipes, or multiple commands.",
            parameters: [
                .init(name: "command", description: "The shell command to run. Must begin with an allowed command and contain no dangerous characters.", required: true),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "write_file",
            description: "Write text content to a local file. Create or overwrite.",
            parameters: [
                .init(name: "path", description: "Absolute or tilde-expanded path to the file to write.", required: true),
                .init(name: "content", description: "The text content to write.", required: true),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "evolve_organ",
            description: "Run the Darwinian organ loop on the organism's own .cy source: emit variant programs, gate each through coyote-apple parity across CPU/GPU/ANE, score the survivors on the organ self-test, and file the fittest as a proposed amendment for council ratification. The organ target is fixed — this is self-evolution, not a compiler service.",
            parameters: [
                .init(name: "pop", description: "Population size per generation (1-8, default 4).", required: false),
                .init(name: "gens", description: "Generations to run (1-5, default 2).", required: false),
                .init(name: "axis", description: "Mutation axis hint guiding variant direction.", required: false),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "screen_capture",
            description: "Capture the main Mac screen to a PNG and return the local file path.",
            parameters: [
                .init(name: "path", description: "Optional absolute path to save the screenshot. Defaults to a temp file.", required: false),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "run_applescript",
            description: "Run a short AppleScript directly with /usr/bin/osascript. Shell commands and network download commands are rejected.",
            parameters: [
                .init(name: "script", description: "The AppleScript source to run.", required: true),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "list_shortcuts",
            description: "List the names of installed macOS Shortcuts.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "run_shortcut",
            description: "Run a named macOS Shortcut. Shortcuts may mutate apps or data, so approval is required.",
            parameters: [
                .init(name: "name", description: "The exact name of the Shortcut to run.", required: true),
                .init(name: "input", description: "Optional text input for the Shortcut.", required: false),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "index_documents",
            description: "Securely enumerate local text and code files under a jailed path and return an indexing summary.",
            parameters: [
                .init(name: "path", description: "A jailed directory or text file to enumerate.", required: true),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "search_notes",
            description: "Search text documents read-only within ~/Documents and the active workspace.",
            parameters: [
                .init(name: "query", description: "Text to search for in local notes and documents.", required: true),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "read_working_memory",
            description: "Read the assistant scratchpad at ~/.bad_apple/working_memory.txt.",
            parameters: [
                .init(name: "limit", description: "Maximum characters to return. Default 5000.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "write_working_memory",
            description: "Write or append to the assistant scratchpad at ~/.bad_apple/working_memory.txt.",
            parameters: [
                .init(name: "content", description: "The text to store.", required: true),
                .init(name: "mode", description: "replace (default) or append.", required: false),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "clear_working_memory",
            description: "Clear the assistant scratchpad at ~/.bad_apple/working_memory.txt.",
            parameters: [],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "runtime_status",
            description: "Return native macOS, process, memory, uptime, and workspace status.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "self_history",
            description: "Read your own recent history: audit-ledger events, watchdog findings, or learned strategy memory. Use it to recall what happened, what failed, or what you already know.",
            parameters: [
                .init(name: "source", description: "ledger | ify | strategies | all (default all)", required: false),
                .init(name: "limit", description: "Max entries per source. Default 15, max 50.", required: false),
                .init(name: "filter", description: "Only include entries containing this text.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "system_inventory",
            description: "Read-only machine inventory: hardware model/chip, storage, power/battery, top processes by CPU and memory, recent system log errors, and live thermal state.",
            parameters: [
                .init(name: "section", description: "hardware | storage | power | processes | logs | thermal | all (default all)", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "capabilities",
            description: "List your own organs: senses (hearing, vision, thermal, speech), memory stores, integrity layer, and tool surface — reported from live state, with freshness.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "describe_image",
            description: "Use the vision engine to describe an image file. Returns a text description.",
            parameters: [
                .init(name: "path", description: "Absolute or tilde-expanded path to the image file.", required: true),
                .init(name: "prompt", description: "Optional prompt guiding the description.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "image_generation",
            description: "Generate an image from a text prompt using the local mflux FLUX.2-klein 4B model. Returns the path to the generated PNG.",
            parameters: [
                .init(name: "prompt", description: "Text description of the image to generate.", required: true),
                .init(name: "width", description: "Image width in pixels (default 512).", required: false),
                .init(name: "height", description: "Image height in pixels (default 512).", required: false),
                .init(name: "steps", description: "Number of diffusion steps (default 4).", required: false),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "translate_text",
            description: "Translate text between languages. The model handles translation natively.",
            parameters: [
                .init(name: "text", description: "The text to translate.", required: true),
                .init(name: "target_language", description: "The target language for the translation.", required: true),
                .init(name: "source_language", description: "The source language. Defaults to 'auto'.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "consolidate_memory",
            description: "Consolidate working memory by summarizing and deduplicating facts.",
            parameters: [],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "submit_agent_task",
            description: "Submit an autonomous goal to the native agent task queue. The agent plans and executes multi-step work in the background; each step still flows through normal policy gates.",
            parameters: [
                .init(name: "goal", description: "The goal or instruction for the agent task.", required: true),
                .init(name: "max_steps", description: "Maximum plan steps (default 10, bounded by the agent).", required: false),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "workspace_status",
            description: "Return the current workspace path and a brief summary.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "read_document",
            description: "Read a document file (txt, md, pdf, docx) with size limits.",
            parameters: [
                .init(name: "path", description: "Absolute or tilde-expanded path to the document.", required: true),
                .init(name: "max_chars", description: "Max characters to return. Default 10000.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "search_local_files",
            description: "Search for files by name pattern in a directory.",
            parameters: [
                .init(name: "pattern", description: "The file name pattern to search for.", required: true),
                .init(name: "path", description: "Directory to search. Defaults to the user's home directory.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "set_session_seed",
            description: "Set a session seed for deterministic generation.",
            parameters: [
                .init(name: "seed", description: "The session seed string to store.", required: true),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "get_session_seed",
            description: "Get the current session seed.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "git_status",
            description: "Run `git status` in the active workspace or a given path and return the output.",
            parameters: [
                .init(name: "path", description: "Optional directory to run git status in. Defaults to the active workspace.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "inspect_output_firewall",
            description: "Inspect the active output firewall: built-in default patterns, on-disk blocklist patterns, and the blocklist file path.",
            parameters: [
                .init(name: "show_patterns", description: "If 'true', include the on-disk blocklist patterns in the response. Default 'false'.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "update_output_firewall",
            description: "Add or remove a pattern in the output firewall blocklist file and reload the active pattern set. Patterns must be 3-256 characters with no control characters or newlines.",
            parameters: [
                .init(name: "pattern", description: "The literal pattern to add or remove.", required: true),
                .init(name: "action", description: "'add' (default) or 'remove'.", required: false),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "undo_last",
            description: "Undo the most recent user action by removing the last appended note or generated image.",
            parameters: [
                .init(name: "kind", description: "What to undo: 'note' or 'image'. Default is 'note'.", required: false),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "self_audit",
            description: "Run the local cert suite and doctor diagnostic and return a JSON summary. Use this to verify Bad Apple's own security, health, and air-gap posture.",
            parameters: [
                .init(name: "include", description: "Comma-separated list: 'cert', 'doctor', or 'all' (default 'all').", required: false),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "curious_self_improve",
            description: "Run a bounded Curious self-improvement check: self-audit, output firewall, git status, search for TODO/FIXME/HACK/XXX in the source, and write a proposal note under ~/.bad_apple/notes/proposed_patches/.",
            parameters: [
                .init(name: "include", description: "What to include in the self-audit: 'cert', 'doctor', 'runtime', or 'all' (default 'all').", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "lora_add_example",
            description: "Append one supervised user/assistant example to a named LoRA dataset under lora_data/. Use lora_train to fine-tune an adapter on it.",
            parameters: [
                .init(name: "dataset", description: "Dataset name (letters, digits, - and _).", required: true),
                .init(name: "user", description: "The user-side prompt text.", required: true),
                .init(name: "assistant", description: "The assistant-side response text to teach.", required: true),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "lora_train",
            description: "Train a LoRA adapter on a named dataset in lora_data/ and save it to lora_adapters/. Runs the native trainer as a subprocess.",
            parameters: [
                .init(name: "dataset", description: "Dataset name previously created with lora_add_example.", required: true),
                .init(name: "iters", description: "Training iterations (default 100).", required: false),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "lora_adapters",
            description: "List trained LoRA adapters under lora_adapters/ with rank and iteration info.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "lora_generate",
            description: "Generate text with a trained LoRA adapter applied to the base model.",
            parameters: [
                .init(name: "adapter", description: "Adapter name from lora_adapters.", required: true),
                .init(name: "prompt", description: "Prompt text to generate from.", required: true),
                .init(name: "max_tokens", description: "Maximum tokens to generate (default 256).", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "repair_runtime_issue",
            description: "Execute a bounded, allowlisted runtime repair such as loading a user LaunchAgent or creating a missing data file. Unknown issues are rejected.",
            parameters: [
                .init(name: "issue", description: "The repair issue id from self_audit repairs: data_dir_missing, blocklist_missing, identity_agent_not_loaded, dashboard_agent_not_loaded, tts_agent_not_loaded, menubar_agent_not_loaded, app_not_installed.", required: true),
                .init(name: "target", description: "Optional target path for the repair.", required: false),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "human_home",
            description: "Show Human Home: the shared-life state you and the user carry together — due commitments, what is waiting on the user, what you are handling, remembered preferences, life threads, and held notifications. Read-only.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "remember_preference",
            description: "Store a relationship/shared-life preference the user explicitly stated (for example 'I prefer tea'). Only store what the user stated or explicitly asked you to remember — never inferred or sensitive facts.",
            parameters: [
                .init(name: "key", description: "Short preference name, e.g. 'morning drink'.", required: true),
                .init(name: "value", description: "The preference value the user stated.", required: true),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "forget_preference",
            description: "Remove a remembered shared-life preference by key when the user asks to forget it.",
            parameters: [
                .init(name: "key", description: "The preference key to remove.", required: true),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "add_commitment",
            description: "Record a shared-life commitment — a promise, reminder, or follow-up the user stated or asked for. Never invent commitments the user did not state.",
            parameters: [
                .init(name: "title", description: "What was committed to.", required: true),
                .init(name: "owner", description: "user (default) or bad_apple — who owes it.", required: false),
                .init(name: "due_at", description: "Optional due time: ISO8601, 'yyyy-MM-dd HH:mm', 'today', 'tomorrow 9am', 'in 2 hours'.", required: false),
                .init(name: "thread_id", description: "Optional life-thread id this belongs to.", required: false),
                .init(name: "detail", description: "Optional extra context.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "update_commitment",
            description: "Update a commitment's status by id or unique id prefix: active, waiting, completed, dismissed.",
            parameters: [
                .init(name: "id", description: "Commitment id or unique prefix from Human Home.", required: true),
                .init(name: "status", description: "active | waiting | completed | dismissed", required: true),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "manage_life_thread",
            description: "Create or update a life thread — an ongoing situation you and the user are tracking together (a move, a health issue, a project). Only record what the user stated or asked you to track.",
            parameters: [
                .init(name: "id", description: "Thread id or unique prefix to update; omit to create.", required: false),
                .init(name: "title", description: "The thread's name.", required: true),
                .init(name: "summary", description: "Optional current-state summary.", required: false),
                .init(name: "next_action", description: "Optional next step.", required: false),
                .init(name: "status", description: "active (default) | waiting | completed | dismissed", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "set_attention_mode",
            description: "Set how Bad Apple delivers interruptions: available, focus, quiet, or sleep. Only when the user asks.",
            parameters: [
                .init(name: "mode", description: "available | focus | quiet | sleep", required: true),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "list_people",
            description: "List the people the owner explicitly asked you to remember, with relationship and follow-up dates. Read-only.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "remember_person",
            description: "Record a person the owner explicitly named, with an optional relationship label and follow-up date. Only store what the owner stated — never infer sensitive relationships or contact history.",
            parameters: [
                .init(name: "name", description: "The person's name as the owner stated it.", required: true),
                .init(name: "relationship", description: "Optional relationship label the owner stated.", required: false),
                .init(name: "notes", description: "Optional notes the owner stated.", required: false),
                .init(name: "follow_up_at", description: "Optional follow-up time: ISO8601, 'yyyy-MM-dd HH:mm', 'today', 'tomorrow 9am', 'in 2 days'.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "record_contact",
            description: "Record that the owner contacted a remembered person — only when the owner states it happened. Sets last contact now; optionally updates notes and next contact.",
            parameters: [
                .init(name: "person", description: "Person name, id, or unique id prefix.", required: true),
                .init(name: "notes", description: "Optional notes to store.", required: false),
                .init(name: "next_contact_at", description: "Optional next follow-up time.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "forget_person",
            description: "Remove a remembered person by name, id, or unique id prefix when the owner asks to forget them.",
            parameters: [
                .init(name: "person", description: "Person name, id, or unique id prefix.", required: true),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "conversation_threads",
            description: "List named conversation threads with the active one marked. Read-only.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "new_conversation_thread",
            description: "Create and switch to a named conversation thread when the owner asks for a separate conversation.",
            parameters: [
                .init(name: "title", description: "The thread name the owner stated.", required: true),
                .init(name: "summary", description: "Optional summary.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "switch_conversation_thread",
            description: "Switch the active conversation to a named thread by title, id, or unique id prefix.",
            parameters: [
                .init(name: "thread", description: "Thread title, id, or unique id prefix.", required: true),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "close_conversation_thread",
            description: "Close a named conversation thread by title, id, or unique id prefix when the owner asks to finish it.",
            parameters: [
                .init(name: "thread", description: "Thread title, id, or unique id prefix.", required: true),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "kill_switch",
            description: "Engage the Bad Apple kill switch. Immediately pauses all generation, tools, and ambient actions until the user says 'resume bad apple'.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "resume",
            description: "Disengage the Bad Apple kill switch and resume normal operation.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "list_calendar_events",
            description: "List upcoming events from the user's Calendar for the next N days.",
            parameters: [
                .init(name: "days_ahead", description: "How many days ahead to look. Default 7, max 90.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "create_calendar_event",
            description: "Create an event in the user's Calendar.",
            parameters: [
                .init(name: "title", description: "Event title.", required: true),
                .init(name: "start", description: "Start date/time — ISO8601, 'yyyy-MM-dd HH:mm', or natural like 'tomorrow 3pm'.", required: true),
                .init(name: "end", description: "End date/time. Defaults to one hour after start.", required: false),
                .init(name: "notes", description: "Optional notes attached to the event.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "list_reminders",
            description: "List the user's open (incomplete) reminders.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "create_reminder",
            description: "Create a reminder in the user's Reminders app.",
            parameters: [
                .init(name: "title", description: "Reminder text.", required: true),
                .init(name: "due", description: "Optional due date/time — ISO8601, 'yyyy-MM-dd HH:mm', or natural like 'in 2 hours'.", required: false),
                .init(name: "notes", description: "Optional notes.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "complete_reminder",
            description: "Mark a reminder complete by matching its title.",
            parameters: [
                .init(name: "title", description: "Text matching the reminder's title.", required: true),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "read_mail",
            description: "Read the most recent messages in the user's Mail inbox — returns date, sender, and subject lines.",
            parameters: [
                .init(name: "limit", description: "How many recent messages to list. Default 10, max 50.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "draft_mail",
            description: "Create a draft email in Mail — addressed and written but NOT sent.",
            parameters: [
                .init(name: "to", description: "Recipient email address.", required: true),
                .init(name: "subject", description: "Subject line.", required: true),
                .init(name: "body", description: "Email body text. Omit when body_file is given.", required: false),
                .init(name: "body_file", description: "Path to a text file whose full contents become the email body.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "send_mail",
            description: "Send an email immediately via Mail. Use draft_mail instead unless the user clearly asked to send.",
            parameters: [
                .init(name: "to", description: "Recipient email address.", required: true),
                .init(name: "subject", description: "Subject line.", required: true),
                .init(name: "body", description: "Email body text. Omit when body_file is given.", required: false),
                .init(name: "body_file", description: "Path to a text file whose full contents become the email body.", required: false),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "send_message",
            description: "Send an iMessage/SMS via Messages to a phone number or email address.",
            parameters: [
                .init(name: "to", description: "Recipient phone number or Apple ID email.", required: true),
                .init(name: "text", description: "Message text.", required: true),
            ],
            requiresApproval: true
        ),
        BadAppleTool(
            name: "recall_clipboard",
            description: "Search the user's clipboard history — text they copied recently, most recent first.",
            parameters: [
                .init(name: "query", description: "Optional text to filter entries by.", required: false),
                .init(name: "limit", description: "Max entries to return. Default 10.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "meeting_start",
            description: "Start recording a meeting. Audio stays on-device; a transcript is produced when the meeting ends.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "meeting_stop",
            description: "Stop the active meeting recording and transcribe it on-device.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "meeting_transcript",
            description: "Read the most recent meeting transcript. Summarize it for the user and offer to file action items as commitments.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "threat_scan",
            description: "Run a defensive scan now: new/changed startup items, unsigned processes listening on the network, and integrity of Bad Apple's own binaries. Reports findings with evidence trails.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "trace_threat",
            description: "Follow the evidence trail for a suspicious process (by pid) or file (by path) back to its source — spawn chain, signature, download origin, launchd owner, network connections.",
            parameters: [
                .init(name: "target", description: "A process id or absolute file path to trace.", required: true),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "sentinel_status",
            description: "Report the defensive sentinel's state: baseline size, recent findings.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "schedule_task",
            description: "Create a standing order — a goal Bad Apple runs on a cadence, like 'every morning' or 'daily 8am'.",
            parameters: [
                .init(name: "goal", description: "What to do each time, as a task goal.", required: true),
                .init(name: "every", description: "Cadence: 'in 30 minutes', 'every 2 hours', 'hourly', 'daily 8am', 'weekly monday 9am', 'every morning'.", required: true),
                .init(name: "name", description: "Optional short name for the standing order.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "list_schedules",
            description: "List the user's standing orders — recurring tasks Bad Apple runs on schedule.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "cancel_schedule",
            description: "Cancel a standing order by id or name.",
            parameters: [
                .init(name: "id_or_name", description: "The schedule's id, id prefix, or name text.", required: true),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "watch_for",
            description: "Hold a condition open — get told the moment it's true, and optionally run a task when it trips. Kinds: file_exists <path>, file_changed <path>, process_running <name>, process_gone <name>, text_present <path> containing <text>, mail_from <sender>.",
            parameters: [
                .init(name: "kind", description: "One of: file_exists, file_changed, process_running, process_gone, text_present, mail_from.", required: true),
                .init(name: "target", description: "Path, process name, or sender text to watch.", required: true),
                .init(name: "contains", description: "For text_present only — the text to watch for.", required: false),
                .init(name: "act", description: "Optional goal to run when it trips.", required: false),
                .init(name: "every_seconds", description: "Min seconds between checks. Default 60.", required: false),
                .init(name: "persistent", description: "'yes' to keep watching after it fires.", required: false),
                .init(name: "name", description: "Optional short name.", required: false),
            ],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "list_watchers",
            description: "List active watchers — conditions Bad Apple is holding open.",
            parameters: [],
            requiresApproval: false
        ),
        BadAppleTool(
            name: "cancel_watch",
            description: "Stop a watcher by id or name.",
            parameters: [
                .init(name: "id_or_name", description: "The watcher's id, id prefix, or name text.", required: true),
            ],
            requiresApproval: false
        ),
    ]

    /// Workshop/custom tools loaded from `~/.bad_apple/custom_tools.json`.
    /// Mutable so we can hot-reload without restarting the model.
    private var customTools: [BadAppleTool] = []
    private var customToolKeywords: [String] = []
    private var customKeywordMap: [(keywords: [String], toolNames: [String])] = []
    private var customToolExampleArgs: [String: String] = [:]

    /// Names in the native registry, exposed for discovery and logic tests.
    func registeredToolNames() -> [String] {
        reloadCustomToolsIfNeeded()
        return tools.map(\.name) + customTools.map(\.name)
    }

    /// Load or refresh the custom tool definitions from disk.
    func reloadCustomToolsIfNeeded() {
        let loaded = CustomToolStore.shared.reload()
        let converted = loaded.map { $0.asBadAppleTool() }
        guard converted != customTools else { return }
        customTools = converted

        customKeywordMap = converted.map { tool in
            let nameWords = tool.name.split(separator: "_").map(String.init)
            let descWords = tool.description
                .lowercased()
                .components(separatedBy: CharacterSet.alphanumerics.inverted)
                .filter { !$0.isEmpty && $0.count > 2 && !Self.customKeywordStopwords.contains($0) }
            let keywords = Array(Set(nameWords + descWords)).sorted()
            return (keywords: keywords, toolNames: [tool.name])
        }

        customToolKeywords = customKeywordMap.flatMap { $0.keywords }

        customToolExampleArgs = Dictionary(uniqueKeysWithValues: loaded.map { tool in
            let pairs = tool.args.enumerated().map { index, arg in
                "\"\(arg)\":\"value\(index + 1)\""
            }
            return (tool.id, pairs.joined(separator: ","))
        })
    }

    /// All tool definitions, native + workshop, with a fresh custom-tool reload.
    func allTools() -> [BadAppleTool] {
        reloadCustomToolsIfNeeded()
        return tools + customTools
    }

    /// Keyword maps for both native and custom tools.
    private func allKeywordMaps() -> [(keywords: [String], toolNames: [String])] {
        reloadCustomToolsIfNeeded()
        return keywordToolMap + customKeywordMap
    }

    // MARK: - Keyword Maps

    /// Glue words that must never become routing keywords. Custom-tool
    /// keywords are derived from free-text descriptions ("use this whenever
    /// the user asks to greet"); without a stopword filter a word like "the"
    /// becomes a keyword and substring-matches nearly every English prompt,
    /// hijacking ordinary questions into forced tool mode.
    private static let customKeywordStopwords: Set<String> = [
        "the", "and", "for", "that", "this", "with", "you", "your", "yours",
        "are", "was", "were", "use", "used", "uses", "using", "user", "users",
        "when", "whenever", "ask", "asks", "asked", "asking", "will", "would",
        "can", "could", "should", "from", "out", "not", "all", "any", "has",
        "have", "had", "its", "per", "via", "but", "who", "what", "how",
        "why", "where", "which", "them", "they", "their", "there", "here",
        "into", "onto", "than", "then", "too", "also", "just", "only",
        "some", "someone", "something", "one", "get", "got", "make", "makes",
        "made", "say", "says", "said", "tell", "tells", "told", "give",
        "gives", "print", "prints", "call", "calls", "person", "name",
        "tool", "tools", "thing", "things", "way", "new", "each", "every",
        "about", "after", "before", "off", "own", "same", "such", "very",
        "more", "most", "other", "another", "much", "many", "now", "always",
        "never", "ever", "still", "again", "once", "while", "during",
        "because", "until", "unless", "whether", "both", "either", "neither",
    ]

    /// Keywords that signal the user's prompt may benefit from tool use.
    private let toolKeywords: [String] = [
        // Time / date
        "what time", "current time", "time is it", "date and time", "today's date", "what day",
        // Files / directories
        "list files", "show files", "files in", "directory", "folder", "what's in",
        "read file", "read the file", "contents of", "show me the file",
        "write file", "save to file", "create a file", "append to file", "write a note",
        // Search
        "search for", "find file", "search content", "search in", "grep", "find text", "find in files",
        // Shell
        "run command", "run shell", "execute command", "shell command",
        // Screen
        "screenshot", "screen capture", "capture screen", "what's on my screen",
        // Math
        "calculate", "compute", "math", "how much", "how many",
        // Native automation and local knowledge
        "run applescript", "applescript", "run shortcut", "list shortcuts", "shortcut",
        "index documents", "index files", "search notes", "search my notes",
        "working memory", "scratchpad", "runtime status", "health status",
        // System
        "system", "process", "memory", "disk usage",
        // Self-audit
        "self audit", "run diagnostics", "health check", "cert suite", "air gap check",
        "are you alone", "are we alone", "anyone listening", "off the grid",
        // Output firewall
        "blocklist", "block pattern", "what is blocked", "what is output firewall", "inspect output firewall", "inspect firewall",
        "add pattern", "add output firewall", "add pattern to output firewall",
        "remove pattern", "remove output firewall", "remove pattern from output firewall",
        "block this pattern", "update firewall",
        // Curious self-improvement
        "curious", "self improve", "improve yourself", "improve bad apple", "curious check",
        // Self-introspection and machine inventory
        "your history", "what happened", "remember", "watchdog", "ify", "strategies",
        "what do you know", "your ledger", "hardware", "battery", "disk space",
        "system log", "what is running", "inventory", "specs",
        "capabilities", "what can you do", "your senses", "your organs",
        // Code
        "code", "function", "compile", "build",
        // Kill switch / resume
        "kill switch", "stop everything", "emergency stop", "resume", "resume bad apple", "start again", "leave safe mode", "exit safe mode",
        "human home", "what am i forgetting", "what are we handling", "what are you handling",
        "my commitments", "what's up today", "whats up today",
        "remember that", "i prefer", "my preference", "forget that preference", "stop remembering",
        "remind me", "don't let me forget", "dont let me forget", "commitment", "mark complete", "i promised",
        "life thread", "keep track of this", "track this situation", "next action",
        "attention mode", "focus mode", "quiet mode", "sleep mode", "available mode",
        "people to remember", "who should i contact", "who am i forgetting",
        "remember person", "remember this person", "follow up with",
        "record contact", "i talked to", "i spoke to",
        "forget person", "remove person",
        "conversation threads", "list conversations", "show conversations",
        "new conversation about", "new conversation thread", "start a conversation about",
        "switch conversation", "open conversation", "continue conversation",
        "close conversation", "finish conversation",
        // Communication
        "send email", "send an email", "send mail", "email to", "mail to",
        "draft email", "draft an email", "read mail", "read email", "check mail",
        "check email", "check inbox", "my inbox",
        "send a text", "send a message", "text message", "imessage", "send imessage",
    ]

    /// Maps keyword groups to the tools they suggest.
    private let keywordToolMap: [(keywords: [String], toolNames: [String])] = [
        (["what time", "current time", "time is it", "date and time", "today's date", "what day"], ["get_current_time"]),
        (["list files", "show files", "files in", "directory", "folder", "what's in"], ["list_directory"]),
        (["read file", "read the file", "contents of", "show me the file"], ["read_file"]),
        (["write file", "save to file", "create a file", "append to file", "write a note"], ["write_file"]),
        (["run command", "run shell", "execute command", "shell command"], ["run_shell"]),
        (["search content", "search in", "grep", "find text", "find in files", "search for"], ["search_content"]),
        (["screenshot", "screen capture", "capture screen", "what's on my screen"], ["screen_capture"]),
        (["run applescript", "run script", "applescript"], ["run_applescript"]),
        (["list shortcuts"], ["list_shortcuts"]),
        (["run shortcut", "shortcut"], ["run_shortcut", "list_shortcuts"]),
        (["index documents", "index my", "index files"], ["index_documents"]),
        (["search my notes", "search notes", "what did I write"], ["search_notes"]),
        (["working memory", "scratchpad"], ["read_working_memory", "write_working_memory", "clear_working_memory"]),
        (["runtime status", "health status", "system status", "process", "memory"], ["runtime_status", "system_inventory"]),
        (["self history", "your history", "what happened", "past events", "earlier", "previously", "remember", "your findings", "watchdog", "ify", "strategies", "what do you know", "learned", "your ledger", "recall"], ["self_history"]),
        (["hardware", "system info", "machine info", "chip", "processor", "cpu", "battery", "disk space", "storage", "system log", "processes", "what is running", "inventory", "specs"], ["system_inventory", "runtime_status"]),
        (["capabilities", "what can you do", "your senses", "your organs", "what are you capable", "your tools", "what tools"], ["capabilities"]),
        (["code", "coding", "program", "programming", "developer", "refactor", "debug", "build project", "run tests"], ["read_file", "search_content", "write_file", "run_shell", "index_documents", "workspace_status"]),
        (["describe image", "image description", "what's in this image", "analyze image"], ["describe_image"]),
        (["generate image", "make an image", "create image", "draw", "image of"], ["image_generation"]),
        (["translate", "translation", "translate text"], ["translate_text"]),
        (["consolidate memory", "deduplicate memory", "summarize memory"], ["consolidate_memory"]),
        (["task", "todo", "assign", "delegated", "work on", "goal"], ["submit_agent_task"]),
        (["lora", "adapter", "fine-tune", "fine tune", "finetune"], ["lora_add_example", "lora_train", "lora_adapters", "lora_generate"]),
        (["workspace status", "current workspace", "workspace path"], ["workspace_status"]),
        (["read document", "open document", "document content"], ["read_document"]),
        (["search files", "find files", "file search", "search local files"], ["search_local_files"]),
        (["session seed", "set seed", "deterministic seed"], ["set_session_seed", "get_session_seed"]),
        (["git status", "git diff", "what changed"], ["git_status"]),
        (["blocklist", "block pattern", "what is blocked", "what is output firewall", "inspect output firewall", "inspect firewall"], ["inspect_output_firewall"]),
        (["add pattern", "add output firewall", "add pattern to output firewall", "remove pattern", "remove output firewall", "remove pattern from output firewall", "block this pattern", "update firewall"], ["update_output_firewall"]),
        (["undo", "delete last", "remove last"], ["undo_last"]),
        (["self audit", "self_audit", "run self audit", "audit bad apple", "run diagnostics", "health check", "cert suite", "air gap check", "are you alone", "are we alone", "anyone listening", "off the grid"], ["self_audit"]),
        (["curious", "self improve", "improve yourself", "improve bad apple", "curious check"], ["curious_self_improve"]),
        (["kill switch", "stop everything", "emergency stop", "panic stop"], ["kill_switch"]),
        (["resume", "resume bad apple", "start again", "leave safe mode", "exit safe mode"], ["resume"]),
        (["human home", "what am i forgetting", "what are we handling", "what are you handling", "my commitments", "what's up today", "whats up today"], ["human_home"]),
        (["remember that", "i prefer", "my preference"], ["remember_preference"]),
        (["forget that preference", "stop remembering"], ["forget_preference"]),
        (["remind me", "don't let me forget", "dont let me forget", "commitment", "i promised"], ["add_commitment"]),
        (["mark complete"], ["update_commitment"]),
        (["life thread", "keep track of this", "track this situation", "next action"], ["manage_life_thread"]),
        (["attention mode", "focus mode", "quiet mode", "sleep mode", "available mode"], ["set_attention_mode"]),
        (["people to remember", "who should i contact", "who am i forgetting"], ["list_people"]),
        (["remember person", "remember this person", "follow up with"], ["remember_person"]),
        (["record contact", "i talked to", "i spoke to"], ["record_contact"]),
        (["forget person", "remove person"], ["forget_person"]),
        (["conversation threads", "list conversations", "show conversations"], ["conversation_threads"]),
        (["new conversation about", "new conversation thread", "start a conversation about"], ["new_conversation_thread"]),
        (["switch conversation", "open conversation", "continue conversation"], ["switch_conversation_thread"]),
        (["close conversation", "finish conversation"], ["close_conversation_thread"]),
        (["send email", "send an email", "send mail", "email to", "email him", "email her", "email them", "mail to", "send a draft", "draft email", "draft an email"], ["send_mail", "draft_mail", "read_file"]),
        (["read mail", "read email", "check mail", "check email", "check inbox", "my inbox", "my mail", "my email"], ["read_mail"]),
        (["send a text", "send a message", "text message", "imessage", "iMessage", "send imessage", "text him", "text her", "text them"], ["send_message"]),
    ]

    // MARK: - Prompt Routing

    /// Match if any keyword is a substring of `text` or if all words of the
    /// keyword appear in `text`. This catches "add testpattern to the output
    /// firewall" without matching on single words like "add" alone.
    private func matchesKeyword(_ keyword: String, in text: String) -> Bool {
        let low = text.lowercased()
        let words = Set(low.split(separator: " ").map { String($0) })
        if low.contains(keyword) { return true }
        let keywordWords = keyword.split(separator: " ").map { String($0) }
        guard !keywordWords.isEmpty else { return false }
        return Set(keywordWords).isSubset(of: words)
    }

    private let humanToolNames: Set<String> = [
        "human_home", "remember_preference", "forget_preference", "add_commitment",
        "update_commitment", "manage_life_thread", "set_attention_mode",
        "list_people", "remember_person", "record_contact", "forget_person",
        "conversation_threads", "new_conversation_thread",
        "switch_conversation_thread", "close_conversation_thread",
    ]

    func requiresHumanToolExecution(_ text: String) -> Bool {
        keywordToolMap.contains { group in
            group.toolNames.contains(where: { humanToolNames.contains($0) })
                && group.keywords.contains { matchesKeyword($0, in: text) }
        }
    }

    func explicitHumanCommand(for text: String) -> (name: String, args: [String: String])? {
        var body = text.trimmingCharacters(in: .whitespacesAndNewlines)
        while let last = body.last, ".?!".contains(last) { body.removeLast() }
        body = body.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !body.isEmpty else { return nil }
        let lower = body.lowercased()

        func remainder(after prefix: String) -> String? {
            guard lower.hasPrefix(prefix) else { return nil }
            let rest = String(body.dropFirst(prefix.count))
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return rest.isEmpty ? nil : rest
        }

        func dueSuffixSplit(_ rest: String) -> (head: String, due: String)? {
            let words = rest.components(separatedBy: .whitespaces).filter { !$0.isEmpty }
            for index in 1..<words.count {
                let suffix = words[index...].joined(separator: " ")
                if BadAppleHumanLayer.parseDueDate(suffix) != nil {
                    return (words[..<index].joined(separator: " "), suffix)
                }
            }
            return nil
        }

        let attentionModes: Set<String> = ["available", "focus", "quiet", "sleep"]
        for prefix in ["set attention mode to ", "set attention mode "] {
            if let rest = remainder(after: prefix), attentionModes.contains(rest.lowercased()) {
                return ("set_attention_mode", ["mode": rest.lowercased()])
            }
        }
        if lower.hasPrefix("switch to "), lower.hasSuffix(" mode") {
            let mode = String(body.dropFirst("switch to ".count).dropLast(" mode".count))
                .trimmingCharacters(in: .whitespaces)
            if attentionModes.contains(mode.lowercased()) {
                return ("set_attention_mode", ["mode": mode.lowercased()])
            }
        }

        for prefix in ["remember person ", "remember this person "] {
            if var rest = remainder(after: prefix) {
                if rest.lowercased().hasPrefix("named ") {
                    rest = String(rest.dropFirst(6)).trimmingCharacters(in: .whitespaces)
                }
                guard !rest.isEmpty else { return nil }
                if let split = rest.range(of: " as ", options: .caseInsensitive) {
                    let name = String(rest[..<split.lowerBound])
                        .trimmingCharacters(in: .whitespaces)
                    let relationship = String(rest[split.upperBound...])
                        .trimmingCharacters(in: .whitespaces)
                    guard !name.isEmpty else { return nil }
                    var args = ["name": name]
                    if !relationship.isEmpty { args["relationship"] = relationship }
                    return ("remember_person", args)
                }
                return ("remember_person", ["name": rest])
            }
        }
        for prefix in ["forget person ", "remove person "] {
            if let rest = remainder(after: prefix) {
                return ("forget_person", ["person": rest])
            }
        }
        for prefix in ["record contact ", "i talked to ", "i spoke to "] {
            if let rest = remainder(after: prefix) {
                return ("record_contact", ["person": rest])
            }
        }
        if let rest = remainder(after: "follow up with ") {
            if let split = dueSuffixSplit(rest) {
                return ("remember_person", ["name": split.head, "follow_up_at": split.due])
            }
            return nil
        }

        for prefix in ["new conversation about ", "new conversation thread ",
                       "start a conversation about "] {
            if let rest = remainder(after: prefix) {
                return ("new_conversation_thread", ["title": rest])
            }
        }
        for prefix in ["switch conversation ", "open conversation ", "continue conversation "] {
            if var rest = remainder(after: prefix) {
                if rest.lowercased().hasPrefix("to ") {
                    rest = String(rest.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                }
                guard !rest.isEmpty else { return nil }
                return ("switch_conversation_thread", ["thread": rest])
            }
        }
        for prefix in ["close conversation ", "finish conversation "] {
            if let rest = remainder(after: prefix) {
                return ("close_conversation_thread", ["thread": rest])
            }
        }

        if let rest = remainder(after: "mark complete ") {
            return ("update_commitment", ["id": rest, "status": "completed"])
        }
        if let rest = remainder(after: "mark commitment ") {
            for suffix in [" complete", " completed"] {
                if rest.lowercased().hasSuffix(suffix) {
                    let id = String(rest.dropLast(suffix.count))
                        .trimmingCharacters(in: .whitespaces)
                    if !id.isEmpty {
                        return ("update_commitment", ["id": id, "status": "completed"])
                    }
                }
            }
            return nil
        }
        if let rest = remainder(after: "dismiss commitment ") {
            return ("update_commitment", ["id": rest, "status": "dismissed"])
        }
        for prefix in ["remind me to ", "don't let me forget to ", "dont let me forget to "] {
            if let rest = remainder(after: prefix) {
                if let split = dueSuffixSplit(rest) {
                    var title = split.head
                    for trail in [" at", " on"] {
                        if title.lowercased().hasSuffix(trail) {
                            title = String(title.dropLast(trail.count))
                                .trimmingCharacters(in: .whitespaces)
                        }
                    }
                    if !title.isEmpty {
                        return ("add_commitment", ["title": title, "due_at": split.due])
                    }
                }
                return ("add_commitment", ["title": rest])
            }
        }

        for prefix in ["keep track of this situation", "track this situation"] {
            if lower == prefix || lower.hasPrefix(prefix + ":") || lower.hasPrefix(prefix + " ") {
                var rest = String(body.dropFirst(prefix.count))
                    .trimmingCharacters(in: .whitespaces)
                if rest.hasPrefix(":") { rest = String(rest.dropFirst()) }
                rest = rest.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !rest.isEmpty else { return nil }
                return ("manage_life_thread", ["title": rest, "status": "active"])
            }
        }

        if let rest = remainder(after: "remember that i prefer ") {
            return ("remember_preference", ["key": "preference: \(rest)", "value": rest])
        }
        if let rest = remainder(after: "i prefer ") {
            return ("remember_preference", ["key": "preference: \(rest)", "value": rest])
        }
        if let rest = remainder(after: "remember that ") {
            return ("remember_preference", ["key": rest, "value": "true"])
        }
        for prefix in ["forget preference ", "forget that preference ", "stop remembering "] {
            if let rest = remainder(after: prefix) {
                return ("forget_preference", ["key": rest])
            }
        }

        return nil
    }

    /// Return formatted definitions for all tools. Used by the agent, which
    /// may need to pick from any available tool for a planned step.
    func allToolsForPrompt() -> String? {
        let everyTool = allTools()
        guard !everyTool.isEmpty else { return nil }

        var lines: [String] = ["Available tools:"]
        for tool in everyTool {
            lines.append("")
            lines.append("[\(tool.name)] \u{2014} \(tool.description)")
            if !tool.parameters.isEmpty {
                lines.append("  Parameters:")
                for param in tool.parameters {
                    let req = param.required ? "required" : "optional"
                    lines.append("    \(param.name) (\(req)): \(param.description)")
                }
            }
            if tool.requiresApproval {
                lines.append("  Requires user approval before it runs.")
            }
            if let example = exampleForTool(tool) {
                lines.append("  Example: \(example)")
            }
        }
        return lines.joined(separator: "\n")
    }

    /// Return formatted tool definitions relevant to the prompt, or nil if no
    /// tools are needed. Uses plain English so a 7B local model can follow.
    func toolsForPrompt(text: String) -> String? {
        var selectedNames = Set<String>()

        for (keywords, toolNames) in allKeywordMaps() {
            if keywords.contains(where: { matchesKeyword($0, in: text) }) {
                selectedNames.formUnion(toolNames)
            }
        }

        guard !selectedNames.isEmpty else { return nil }

        let selected = allTools().filter { selectedNames.contains($0.name) }
        guard !selected.isEmpty else { return nil }

        var lines: [String] = ["Available tools:"]
        for tool in selected {
            lines.append("")
            lines.append("[\(tool.name)] \u{2014} \(tool.description)")
            if !tool.parameters.isEmpty {
                lines.append("  Parameters:")
                for param in tool.parameters {
                    let req = param.required ? "required" : "optional"
                    lines.append("    \(param.name) (\(req)): \(param.description)")
                }
            }
            if tool.requiresApproval {
                lines.append("  Requires user approval before it runs.")
            }
            if let example = exampleForTool(tool) {
                lines.append("  Example: \(example)")
            }
        }
        return lines.joined(separator: "\n")
    }

    /// Return tool schemas in the chat-template format expected by
    /// `BadAppleInference.generateWithTools`.
    func toolSchemasForPrompt(text: String) -> [[String: Any]]? {
        var selectedNames = Set<String>()

        for (keywords, toolNames) in allKeywordMaps() {
            if keywords.contains(where: { matchesKeyword($0, in: text) }) {
                selectedNames.formUnion(toolNames)
            }
        }

        guard !selectedNames.isEmpty else { return nil }

        let selected = allTools().filter { selectedNames.contains($0.name) }
        guard !selected.isEmpty else { return nil }

        return selected.map { tool in
            var properties: [String: Any] = [:]
            var required: [String] = []
            for param in tool.parameters {
                properties[param.name] = [
                    "type": "string",
                    "description": param.description,
                ]
                if param.required {
                    required.append(param.name)
                }
            }

            let parameters: [String: Any] = [
                "type": "object",
                "properties": properties,
                "required": required,
            ]

            let function: [String: Any] = [
                "name": tool.name,
                "description": tool.description,
                "parameters": parameters,
            ]

            return [
                "type": "function",
                "function": function,
            ]
        }
    }

    /// Build a concrete `<tool_call>` example for a single tool, with all
    /// required parameters filled in. This keeps the local 7B model from
    /// nesting the schema under `arguments.properties`.
    private func exampleForTool(_ tool: BadAppleTool) -> String? {
        let home = NSHomeDirectory()
        let argExamples: [String: String] = [
            "read_file": "\"path\":\"/var/lib/bad_apple/blocklist.txt\"",
            "write_file": "\"path\":\"\(home)/.bad_apple/notes.txt\",\"content\":\"hello\"",
            "list_directory": "\"path\":\"\(home)/.bad_apple\"",
            "search_content": "\"pattern\":\"TODO\",\"path\":\"\(home)/Documents/src\"",
            "run_shell": "\"command\":\"ls /tmp\"",
            "run_applescript": "\"script\":\"tell app \\\"Finder\\\" to activate\"",
            "run_shortcut": "\"name\":\"Good Morning\"",
            "set_workspace": "\"path\":\"\(home)/Documents\"",
            "describe_image": "\"path\":\"/var/lib/bad_apple/generated_images/image.png\"",
            "image_generation": "\"prompt\":\"a red apple on a beach\"",
            "search_local_files": "\"pattern\":\"AGENTS.md\"",
            "index_documents": "\"path\":\"\(home)/Documents\"",
            "read_document": "\"path\":\"\(home)/Documents/README.md\"",
            "translate_text": "\"text\":\"hello\",\"to\":\"spanish\"",
            "consolidate_memory": "",
            "workspace_status": "",
            "set_session_seed": "\"seed\":\"42\"",
            "get_session_seed": "",
            "git_status": "",
            "inspect_output_firewall": "\"show_patterns\":\"false\"",
            "update_output_firewall": "\"pattern\":\"badword\",\"action\":\"add\"",
            "undo_last": "\"kind\":\"image\"",
            "self_audit": "\"include\":\"all\"",
            "curious_self_improve": "\"include\":\"all\"",
            "self_history": "\"source\":\"all\",\"limit\":\"15\"",
            "system_inventory": "\"section\":\"all\"",
            "screen_capture": "",
            "kill_switch": "",
            "resume": "",
        ]

        let exampleArgs = argExamples[tool.name] ?? customToolExampleArgs[tool.name] ?? ""
        let args = exampleArgs.isEmpty ? "" : ",\"arguments\":{\(exampleArgs)}"
        let prefix = "<tool_call>{\"name\":\"" + tool.name + "\""
        let suffix = "\(args)}</tool_call>"
        return prefix + suffix
    }

    /// Heuristic: should the model be offered tools for this prompt?
    func shouldUseTools(prompt: String) -> Bool {
        let lowered = prompt.lowercased()
        if toolKeywords.contains(where: { matchesKeyword($0, in: lowered) }) { return true }
        reloadCustomToolsIfNeeded()
        return customToolKeywords.contains(where: { matchesKeyword($0, in: lowered) })
    }

    // MARK: - Tool Call Extraction

    /// Extract tool calls from model output in the format:
    ///   `<tool name="read_file"><arg name="path">/etc/hosts</arg></tool>`
    ///
    /// Returns an array of (name, args) tuples. The args dictionary maps
    /// argument names to their string values.
    func extractToolCalls(text: String) -> [(name: String, args: [String: String])] {
        var calls: [(name: String, args: [String: String])] = []

        let toolMatches = regexAllMatches(
            #"<tool\s+name="([^"]*)">\s*(.*?)\s*</tool>"#,
            in: text,
            options: [.dotMatchesLineSeparators]
        )

        for toolMatch in toolMatches {
            guard toolMatch.numberOfRanges >= 3,
                  let nameRange = Range(toolMatch.range(at: 1), in: text),
                  let contentRange = Range(toolMatch.range(at: 2), in: text) else { continue }

            let name = String(text[nameRange])
            let content = String(text[contentRange])

            var args: [String: String] = [:]
            let argMatches = regexAllMatches(
                #"<arg\s+name="([^"]*)">\s*(.*?)\s*</arg>"#,
                in: content,
                options: [.dotMatchesLineSeparators]
            )
            for argMatch in argMatches {
                guard argMatch.numberOfRanges >= 3,
                      let argNameRange = Range(argMatch.range(at: 1), in: content),
                      let argValueRange = Range(argMatch.range(at: 2), in: content) else { continue }
                args[String(content[argNameRange])] = String(content[argValueRange])
            }

            calls.append((name: name, args: args))
        }

        // Self-closing attribute form the model often emits on its own:
        //   `<tool name="run_shell" arguments="{\"command\":\"ls\"}"/>`
        // The JSON blob may carry backslash-escaped quotes — capture to '/>'.
        let attrMatches = regexAllMatches(
            #"<tool\s+name="([^"]+)"\s+arguments\s*=\s*"?([\s\S]*?)\s*/>"#,
            in: text,
            options: [.dotMatchesLineSeparators]
        )
        for match in attrMatches {
            guard match.numberOfRanges >= 3,
                  let nameRange = Range(match.range(at: 1), in: text),
                  let blobRange = Range(match.range(at: 2), in: text) else { continue }
            let name = String(text[nameRange])
            let blob = String(text[blobRange])
            for candidate in plainJSONCandidates(blob) {
                var object = candidate.data(using: .utf8)
                    .flatMap { try? JSONSerialization.jsonObject(with: $0) } as? [String: Any]
                if object == nil {
                    let unescaped = candidate.replacingOccurrences(of: "\\\"", with: "\"")
                    object = unescaped.data(using: .utf8)
                        .flatMap { try? JSONSerialization.jsonObject(with: $0) } as? [String: Any]
                }
                guard let object else { continue }
                let args = object.mapValues { value in
                    if let string = value as? String { return string }
                    return String(describing: value)
                }
                calls.append((name: name, args: args))
                break
            }
        }

        let jsonMatches = regexAllMatches(
            #"<tool_call>\s*(\{.*?\})\s*</tool_call>"#,
            in: text,
            options: [.dotMatchesLineSeparators]
        )
        for match in jsonMatches {
            guard match.numberOfRanges >= 2,
                  let jsonRange = Range(match.range(at: 1), in: text),
                  let data = String(text[jsonRange]).data(using: .utf8),
                  let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let name = object["name"] as? String else { continue }
            let rawArgs = object["arguments"] as? [String: Any] ?? [:]
            let args = rawArgs.mapValues { value in
                if let string = value as? String { return string }
                return String(describing: value)
            }
            calls.append((name: name, args: args))
        }

        let functionMatches = regexAllMatches(
            #"<tool_call>\s*<function=(\w+)>\s*(.*?)\s*</function>\s*</tool_call>"#,
            in: text,
            options: [.dotMatchesLineSeparators]
        )
        for match in functionMatches {
            guard match.numberOfRanges >= 3,
                  let nameRange = Range(match.range(at: 1), in: text),
                  let argsRange = Range(match.range(at: 2), in: text) else { continue }
            let name = String(text[nameRange])
            let raw = String(text[argsRange]).trimmingCharacters(in: .whitespacesAndNewlines)
            let candidates = [raw, "{\(raw)}"]
            var args: [String: String] = [:]
            for candidate in candidates {
                guard let data = candidate.data(using: .utf8),
                      let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { continue }
                args = object.mapValues { value in
                    if let string = value as? String { return string }
                    return String(describing: value)
                }
                break
            }
            calls.append((name: name, args: args))
        }

        // Some local models emit a bare JSON object instead of wrapping it in
        // <tool_call> tags. Extract top-level JSON objects and treat `name` +
        // `arguments` (or `arguments.properties` if the model nested the schema)
        // as a tool call.
        for candidate in plainJSONCandidates(text) {
            guard let data = candidate.data(using: .utf8),
                  let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let name = object["name"] as? String else { continue }
            var rawArgs = object["arguments"] as? [String: Any] ?? [:]
            if rawArgs.count == 1, let props = rawArgs["properties"] as? [String: Any] {
                rawArgs = props
            }
            let args = rawArgs.mapValues { value in
                if let string = value as? String { return string }
                return String(describing: value)
            }
            calls.append((name: name, args: args))
        }

        let knownNames = Set(registeredToolNames())
        // Attrs may contain '>' (e.g. command="echo x >> f") — terminate the
        // tag on '/>' rather than the first bare '>' it sees. Zero-arg tools
        // (`<self_audit/>`, `<capabilities/>`) have no attrs to parse and are
        // matched by the tag-name form below.
        let tagMatches = regexAllMatches(
            #"<([A-Za-z_][A-Za-z0-9_]*)\s+([\s\S]*?)\s*/>"#,
            in: text
        )
        for match in tagMatches {
            guard match.numberOfRanges >= 3,
                  let nameRange = Range(match.range(at: 1), in: text),
                  let attrsRange = Range(match.range(at: 2), in: text) else { continue }
            let name = String(text[nameRange])
            guard knownNames.contains(name) else { continue }
            let attrsText = String(text[attrsRange])
            let args = parseQuotedAttrs(attrsText)
            if args.isEmpty {
                // A zero-arg call is valid only when the tool's schema needs
                // nothing — otherwise it's a malformed call, not a parse.
                guard !toolRequiresArguments(name) else { continue }
            }
            calls.append((name: name, args: args))
        }

        // Bare self-closing tag with no attrs at all: `<self_audit/>`.
        let bareTagMatches = regexAllMatches(
            #"<([A-Za-z_][A-Za-z0-9_]*)\s*/>"#,
            in: text
        )
        for match in bareTagMatches {
            guard match.numberOfRanges >= 2,
                  let nameRange = Range(match.range(at: 1), in: text) else { continue }
            let name = String(text[nameRange])
            guard knownNames.contains(name), !toolRequiresArguments(name) else { continue }
            calls.append((name: name, args: [:]))
        }

        // Bare `name key="value" …` — no tags at all. Small models emit this
        // dialect inside prose, including mimicking the approval gate's
        // "wants to run `name`: name args…" text; parsing it here turns that
        // mimicry back into a real (re-gated) call. Prose needs a known tool
        // name and ≥2 quoted pairs to match; inside gate-shaped text a single
        // pair is already high-confidence intent (`self_audit include=all`).
        // The loosened rules apply only to text at or after the first gate
        // marker — a "wants to run" phrase anywhere must not downgrade
        // confidence for unrelated tool-looking prose elsewhere in the reply.
        let gateMarkerIdx = text.range(of: "wants to run")?.lowerBound
            ?? text.range(of: "Approval required")?.lowerBound
            ?? text.range(of: "Gated by")?.lowerBound
        let parseSegments: [(segment: String, gateMarked: Bool)] = gateMarkerIdx.map {
            [(String(text[..<$0]), false), (String(text[$0...]), true)]
        } ?? [(text, false)]

        for (segment, gateMarked) in parseSegments where !segment.isEmpty {
            let minPairs = gateMarked ? 1 : 2
            // Gate-mimicry drops quotes too (`self_audit include=all`) — under a
            // gate marker, unquoted `k=v` also forms a candidate pair.
            let valueForm = gateMarked
                ? #"(?:"[^"]*"|'[^']*'|[^\s"']+)"#
                : #"(?:"[^"]*"|'[^']*')"#
            let bareCallMatches = regexAllMatches(
                "\\b([A-Za-z_][A-Za-z0-9_]*)((?:\\s+[A-Za-z_][A-Za-z0-9_]*\\s*=\\s*\(valueForm))+)",
                in: segment
            )
            for match in bareCallMatches {
                guard match.numberOfRanges >= 3,
                      let nameRange = Range(match.range(at: 1), in: segment),
                      let attrsRange = Range(match.range(at: 2), in: segment) else { continue }
                let name = String(segment[nameRange])
                guard knownNames.contains(name) else { continue }
                var args = parseQuotedAttrs(String(segment[attrsRange]))
                // Gate-mimicry mixes bare `k=v` (`self_audit include=all`) with
                // quoted pairs — merge unquoted values only when gate-shaped,
                // never overwriting an explicitly quoted value.
                if gateMarked {
                    for (k, v) in parseBareAttrs(String(segment[attrsRange]))
                    where args[k] == nil {
                        args[k] = v
                    }
                }
                guard args.count >= minPairs else { continue }
                calls.append((name: name, args: args))
            }

            // Gate echo may name the tool with no args at all:
            // "… wants to run `self_audit`." — a backtick-quoted known tool
            // name inside gate-shaped text is a zero-arg call.
            if gateMarked {
                let tickMatches = regexAllMatches(
                    #"`([A-Za-z_][A-Za-z0-9_]*)`"#,
                    in: segment
                )
                // Gate-echo recovery never dispatches these: kill_switch/resume
                // bypass policy in the executor entirely, and the rest mutate
                // state — a mimicked gate must only be able to *read*.
                let gateEchoExcluded: Set<String> = [
                    "kill_switch", "resume", "resume_bad_apple",
                    "clear_working_memory", "consolidate_memory",
                    "undo_last", "submit_agent_task", "set_autopilot",
                ]
                for match in tickMatches {
                    guard match.numberOfRanges >= 2,
                          let nameRange = Range(match.range(at: 1), in: segment) else { continue }
                    let name = String(segment[nameRange])
                    // Zero-arg only for tools that genuinely take no args —
                    // backticked `kill_switch`/`run_shell` in gate text must
                    // not become an unargumented dispatch.
                    guard knownNames.contains(name), !toolRequiresArguments(name),
                          !gateEchoExcluded.contains(name) else { continue }
                    calls.append((name: name, args: [:]))
                }
            }
        }

        var seen = Set<String>()
        return calls.filter { call in
            let key = call.name + "\u{1F}"
                + call.args.keys.sorted().map { "\($0)=\(call.args[$0] ?? "")" }.joined(separator: "\u{1F}")
            return seen.insert(key).inserted
        }
    }

    /// True when the named tool's schema declares at least one required
    /// parameter — used to reject attr-less invocations of tools that need
    /// arguments while accepting genuinely zero-arg tools.
    private func toolRequiresArguments(_ name: String) -> Bool {
        allTools().first(where: { $0.name == name })?.parameters.contains(where: \.required) ?? true
    }

    /// Parse `key="value"` / `key='value'` pairs from `attrsText`, unescaping
    /// XML entities — shared by the `<tag …/>` and bare `name k="v"` dialects.
    private func parseQuotedAttrs(_ attrsText: String) -> [String: String] {
        var args: [String: String] = [:]
        let attrMatches = regexAllMatches(
            #"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:"([^"]*)"|'([^']*)')"#,
            in: attrsText
        )
        for attrMatch in attrMatches {
            guard attrMatch.numberOfRanges >= 4,
                  let keyRange = Range(attrMatch.range(at: 1), in: attrsText) else { continue }
            let rawValue: String
            if let valueRange = Range(attrMatch.range(at: 2), in: attrsText) {
                rawValue = String(attrsText[valueRange])
            } else if let valueRange = Range(attrMatch.range(at: 3), in: attrsText) {
                rawValue = String(attrsText[valueRange])
            } else { continue }
            args[String(attrsText[keyRange])] = rawValue
                .replacingOccurrences(of: "&quot;", with: "\"")
                .replacingOccurrences(of: "&apos;", with: "'")
                .replacingOccurrences(of: "&lt;", with: "<")
                .replacingOccurrences(of: "&gt;", with: ">")
                .replacingOccurrences(of: "&amp;", with: "&")
        }
        return args
    }

    /// Parse unquoted `key=value` pairs — only used inside gate-marked text
    /// where the confidence bar is already met by context.
    private func parseBareAttrs(_ attrsText: String) -> [String: String] {
        var args: [String: String] = [:]
        let matches = regexAllMatches(
            #"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^\s"']+)"#,
            in: attrsText
        )
        for match in matches {
            guard match.numberOfRanges >= 3,
                  let keyRange = Range(match.range(at: 1), in: attrsText),
                  let valueRange = Range(match.range(at: 2), in: attrsText) else { continue }
            args[String(attrsText[keyRange])] = String(attrsText[valueRange])
        }
        return args
    }

    /// Find balanced top-level JSON objects in `text` by brace counting.
    private func plainJSONCandidates(_ text: String) -> [String] {
        var candidates: [String] = []
        var depth = 0
        var start: String.Index?
        for index in text.indices {
            let c = text[index]
            if c == "{" {
                if depth == 0 { start = index }
                depth += 1
            } else if c == "}", depth > 0 {
                depth -= 1
                if depth == 0, let s = start {
                    candidates.append(String(text[s...index]))
                    start = nil
                }
            }
        }
        return candidates
    }

    // MARK: - Multi-Step Detection

    /// Heuristic: does this prompt describe a multi-step task?
    func isMultiStep(text: String) -> Bool {
        let low = text.lowercased()
        let simpleChecks = [
            "and then", "and save", "and write", "and show",
            "and list", "and read", "and run",
            "plan", "step by step",
        ]
        if simpleChecks.contains(where: { low.contains($0) }) {
            return true
        }
        // Regex for "multi-step", "multistep", "multi-task", "multitask".
        if regexFirstMatch(#"\bmulti.?(?:step|task)\b"#, in: low) != nil {
            return true
        }
        return false
    }
}

// MARK: - BadApplePolicyEngine

/// Declarative policy engine that loads rules from a YAML file and decides
/// whether a tool call is approved, denied, or needs human approval.
final class BadApplePolicyEngine: @unchecked Sendable {

    /// The result of evaluating a tool call against policy.
    enum ApprovalDecision {
        case approved
        case denied(reason: String)
        case needsApproval
    }

    /// Per-tool policy settings parsed from policy.yaml.
    private struct ToolPolicy {
        var allowed: Bool = true
        var requireApproval: Bool = true
        var allowedPaths: [String] = []
        var deniedPatterns: [String] = []
        var allowedCommands: [String] = []
        var maxTimeout: Int = 0
        var allowedApps: [String] = []
        var allowedFiles: [String] = []
        var notesDir: String?
        var maxSize: Int?
    }

    private enum Section {
        case top, defaults, tools
    }

    // MARK: - State

    private let lock = NSLock()
    private var _autopilot: Bool = false
    private var _proactiveNotify: Bool = true
    private var _proactiveVoice: Bool = true
    private var _dreamLearning: Bool = true
    private var _beaconURL: String?
    private var policyLoaded: Bool = false
    private var defaultPolicy = ToolPolicy()
    private var toolPolicies: [String: ToolPolicy] = [:]

    /// Tools that always require approval regardless of policy file.
    private let hardcodedApprovalRequired: Set<String> = [
        "run_shell", "run_applescript", "run_shortcut", "write_file",
        "write_working_memory", "clear_working_memory", "index_documents",
        "screen_capture", "consolidate_memory",
    ]

    /// Policy file path.
    private let policyPath = "/var/lib/bad_apple/policy.yaml"
    /// Org trust root (hex Ed25519 pubkey). Its presence switches policy
    /// loading into org-verified mode: policy.yaml must carry a valid
    /// detached signature or the engine fails closed.
    private let orgPubPath = "/var/lib/bad_apple/org_policy.pub"
    /// Detached hex Ed25519 signature over the policy file bytes.
    private let policySigPath = "/var/lib/bad_apple/policy.yaml.sig"
    /// Set when an org trust root is installed but the policy signature
    /// is missing or invalid. Denial reasons surface this so the failure
    /// is explicit rather than silent.
    private var _orgPolicyViolation = false
    var orgPolicyViolation: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _orgPolicyViolation
    }

    /// SHA-256 (hex) of the policy.yaml bytes last loaded — the "policy in
    /// force" fingerprint pinned into every ledger line so an auditor can
    /// reconstruct which rules were active at event time. nil = builtin
    /// defaults (no policy file present).
    private var _policyHash: String?
    var policyHash: String? {
        lock.lock()
        defer { lock.unlock() }
        return _policyHash
    }

    /// Provenance fields merged into every audit-ledger entry. "builtin"
    /// distinguishes "defaults in force" from "hash unavailable".
    func ledgerContext() -> [String: Any] {
        lock.lock()
        defer { lock.unlock() }
        var ctx: [String: Any] = ["policy_hash": _policyHash ?? "builtin"]
        if _orgPolicyViolation { ctx["org_policy_ok"] = false }
        return ctx
    }

    // MARK: - Init

    init() {
        loadPolicy()
    }

    // MARK: - Autopilot

    /// In-memory autopilot override. The canonical persistent level is
    /// `~/.bad_apple/autopilot_level`; this property is used for the current
    /// process lifetime only.
    var autopilot: Bool {
        get {
            lock.lock()
            defer { lock.unlock() }
            return _autopilot
        }
        set {
            lock.lock()
            _autopilot = newValue
            lock.unlock()
        }
    }

    // MARK: - Proactive notifications

    /// Whether Bad Apple may queue proactive notifications (menu bar banners).
    /// Top-level `proactive_notify:` in policy.yaml; default true.
    var proactiveNotify: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _proactiveNotify
    }

    /// Whether proactive notifications may also be spoken aloud.
    /// Top-level `proactive_voice:` in policy.yaml; default true.
    var proactiveVoice: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _proactiveVoice
    }

    /// Whether the nightly dream pass may curate the day's exchanges and
    /// train a LoRA adapter that is applied at next model load.
    /// Top-level `dream_learning:` in policy.yaml; default true.
    var dreamLearning: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _dreamLearning
    }

    /// Opt-in fleet beacon destination. Top-level `beacon_url:` in
    /// policy.yaml — `https://` endpoint or `file://` drop folder. nil = off.
    var beaconURL: String? {
        lock.lock()
        defer { lock.unlock() }
        return _beaconURL
    }

    // MARK: - Policy Checks

    /// Check whether a tool requires human approval.
    func requiresApproval(toolName: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }

        if hardcodedApprovalRequired.contains(toolName) { return true }
        let policy = toolPolicies[toolName] ?? defaultPolicy
        return policy.requireApproval
    }

    /// Human-readable basis for why a tool requires approval (for prompts).
    func approvalBasis(toolName: String) -> String {
        lock.lock()
        defer { lock.unlock() }

        if hardcodedApprovalRequired.contains(toolName) {
            return "restricted tool — always requires your approval"
        }
        let policy = toolPolicies[toolName] ?? defaultPolicy
        return policy.requireApproval
            ? "policy.yaml rule for '\(toolName)'"
            : "default approval policy"
    }

    /// Check whether a tool is allowed at all by policy.
    func isAllowed(toolName: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }

        let policy = toolPolicies[toolName] ?? defaultPolicy
        return policy.allowed
    }

    /// Maximum allowed timeout for a tool, in seconds.
    func maxTimeout(toolName: String, defaultTimeout: Int = 30) -> Int {
        lock.lock()
        defer { lock.unlock() }

        let policy = toolPolicies[toolName] ?? defaultPolicy
        return policy.maxTimeout > 0 ? policy.maxTimeout : defaultTimeout
    }

    /// Maximum read size for tools that return file content.
    func maxSize(toolName: String, defaultSize: Int = 100_000) -> Int {
        lock.lock()
        defer { lock.unlock() }

        let policy = toolPolicies[toolName] ?? defaultPolicy
        return policy.maxSize ?? defaultSize
    }

    /// Evaluate a tool call against the full policy and autopilot state.
    func evaluate(toolName: String, args: [String: String]) -> ApprovalDecision {
        let policy: ToolPolicy
        let auto: Bool
        lock.lock()
        policy = toolPolicies[toolName] ?? defaultPolicy
        auto = _autopilot
        lock.unlock()

        guard policy.allowed else {
            return .denied(reason: "tool '\(toolName)' is disabled by policy")
        }

        if let reason = validateArgs(toolName: toolName, args: args, policy: policy) {
            return .denied(reason: reason)
        }

        if auto {
            return .approved
        }
        if hardcodedApprovalRequired.contains(toolName) || policy.requireApproval {
            return .needsApproval
        }
        return .approved
    }

    // MARK: - Argument Validation

    private func validateArgs(toolName: String, args: [String: String], policy: ToolPolicy) -> String? {
        switch toolName {
        case "read_file", "list_directory", "search_content", "search_local_files",
             "index_documents", "read_document":
            let path = args["path"] ?? "~"
            return validatePath(path, policy: policy, tool: toolName)

        case "send_mail", "draft_mail":
            if let file = args["body_file"], !file.isEmpty {
                return validatePath(file, policy: policy, tool: toolName)
            }
            if (args["body"] ?? "").isEmpty {
                return "\(toolName) requires 'body' or 'body_file'"
            }
            return nil

        case "write_file":
            let path = args["path"] ?? ""
            if path.isEmpty { return "write_file requires a path" }
            if let notesDir = policy.notesDir, !notesDir.isEmpty {
                let expandedNotes = expandPath(notesDir)
                let expandedPath = expandPath(path)
                guard isPath(expandedPath, under: [expandedNotes]) else {
                    return "write_file path must be under notes_dir \(notesDir)"
                }
            }
            return validatePath(path, policy: policy, tool: toolName)

        case "run_shell":
            let command = args["command"] ?? ""
            if command.isEmpty { return "run_shell requires a command" }
            if !policy.allowedCommands.isEmpty {
                let first = command.trimmingCharacters(in: .whitespaces)
                    .split(separator: " ", omittingEmptySubsequences: true)
                    .first.map(String.init) ?? ""
                let base = (first as NSString).lastPathComponent
                let name = base.isEmpty ? first : base
                let lowered = name.lowercased()
                guard policy.allowedCommands.map({ $0.lowercased() }).contains(lowered) else {
                    return "command '\(name)' is not in the policy allowed_commands list"
                }
            }
            for pattern in policy.deniedPatterns {
                if matchesDeniedPattern(pattern, in: command) {
                    return "command matches denied pattern '\(pattern)'"
                }
            }
            return nil

        case "run_applescript":
            let script = args["script"] ?? ""
            if script.isEmpty { return "run_applescript requires a script" }
            for pattern in policy.deniedPatterns {
                if matchesDeniedPattern(pattern, in: script) {
                    return "AppleScript matches denied pattern '\(pattern)'"
                }
            }
            if !policy.allowedApps.isEmpty {
                let loweredAllowed = Set(policy.allowedApps.map { $0.lowercased() })
                let targeted = matchesAppTell(script)
                for app in targeted where !loweredAllowed.contains(app.lowercased()) {
                    return "AppleScript targets application '\(app)' which is not in allowed_apps"
                }
            }
            return nil

        case "run_shortcut":
            let name = args["name"] ?? ""
            if name.isEmpty { return "run_shortcut requires a name" }
            for pattern in policy.deniedPatterns {
                if matchesDeniedPattern(pattern, in: name) {
                    return "shortcut name matches denied pattern '\(pattern)'"
                }
            }
            return nil

        case "update_output_firewall":
            let pattern = args["pattern"] ?? ""
            if pattern.isEmpty { return "update_output_firewall requires a pattern" }
            if pattern.count < 3 || pattern.count > 256 {
                return "output firewall pattern must be 3-256 characters"
            }
            let action = (args["action"] ?? "add").lowercased()
            if action != "add" && action != "remove" {
                return "output firewall action must be 'add' or 'remove'"
            }
            if pattern.rangeOfCharacter(from: .controlCharacters) != nil || pattern.rangeOfCharacter(from: .newlines) != nil {
                return "output firewall pattern must not contain control characters or newlines"
            }
            return nil

        default:
            return nil
        }
    }

    private func matchesAppTell(_ script: String) -> [String] {
        var names: [String] = []
        let pattern = #"(?i)tell\s+(?:application|app)\s+\"([^\"]+)\""#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: []) else { return names }
        let range = NSRange(script.startIndex..., in: script)
        regex.enumerateMatches(in: script, options: [], range: range) { match, _, _ in
            guard let match = match, let r = Range(match.range(at: 1), in: script) else { return }
            names.append(String(script[r]))
        }
        return names
    }

    private func validatePath(_ path: String, policy: ToolPolicy, tool: String) -> String? {
        let expanded = expandPath(path)
        guard !expanded.isEmpty else { return "\(tool) path is empty" }
        if expanded.contains("..") { return "\(tool) path contains path traversal '..'" }

        // Compare every form of both sides: a `~/.ssh` pattern must also
        // deny the literal `/Users/<name>/.ssh/…` path, and an `/etc`
        // pattern must deny `~/etc/…`-style inputs after expansion.
        let home = NSHomeDirectory()
        let collapsed = expanded.hasPrefix(home)
            ? "~" + expanded.dropFirst(home.count)
            : expanded
        let targets = [path, expanded, collapsed]
        for pattern in policy.deniedPatterns {
            let patternForms = pattern.hasPrefix("~")
                ? [pattern, expandPath(pattern)]
                : [pattern]
            for pat in patternForms {
                for target in targets where target.contains(pat) {
                    return "\(tool) path matches denied pattern '\(pattern)'"
                }
            }
        }

        if !policy.allowedPaths.isEmpty {
            let expandedRoots = policy.allowedPaths.map(expandPath)
            guard isPath(expanded, under: expandedRoots) else {
                return "\(tool) path '\(path)' is not under allowed_paths"
            }
        }
        return nil
    }

    /// Match a denied pattern against command text. Patterns containing shell
    /// syntax or whitespace are literal fragments and match as substrings.
    /// Bare words are command names and match only at token boundaries —
    /// otherwise 'nc' would flag "include=all" and 'ssh' would flag
    /// "~/.ssh-agent". Tokens split on whitespace and shell separators, and
    /// each token's basename is compared so `/usr/bin/nc` still denies.
    private func matchesDeniedPattern(_ pattern: String, in text: String) -> Bool {
        let lowered = text.lowercased()
        let pat = pattern.lowercased()
        if pat.range(of: #"^[a-z0-9_.\-/]+$"#, options: .regularExpression) == nil {
            // Fragment patterns: also match a whitespace-collapsed form so
            // `bash  -c` or `do  shell  script` can't slip past "bash -c" /
            // "do shell script" with extra spacing.
            if lowered.contains(pat) { return true }
            let collapsed = lowered.replacingOccurrences(
                of: #"\s+"#, with: " ", options: .regularExpression)
            return collapsed.contains(pat)
        }
        let separators = CharacterSet(charactersIn: " \t\n|;&<>(){}\"'`=")
        for token in lowered.components(separatedBy: separators) where !token.isEmpty {
            let base = (token as NSString).lastPathComponent
            if token == pat || base == pat { return true }
        }
        return false
    }

    private func isPath(_ path: String, under roots: [String]) -> Bool {
        let resolved = (path as NSString).standardizingPath
        for root in roots {
            let resolvedRoot = (root as NSString).standardizingPath
            if resolved == resolvedRoot || resolved.hasPrefix(resolvedRoot + "/") { return true }
        }
        return false
    }

    private func expandPath(_ path: String) -> String {
        if path == "~" { return NSHomeDirectory() }
        if path.hasPrefix("~/") { return NSHomeDirectory() + "/" + String(path.dropFirst(2)) }
        if path.hasPrefix("~") { return NSHomeDirectory() + "/" + String(path.dropFirst(1)) }
        return path
    }

    // MARK: - Policy Loading

    /// Load policy from the YAML file. Supports scalars, flow lists, and block lists.
    /// Hex → Data for the org key/signature files (lowercase hex, no 0x).
    private func hexData(_ hex: String) -> Data? {
        var bytes = [UInt8]()
        bytes.reserveCapacity(hex.count / 2)
        var idx = hex.startIndex
        while idx < hex.endIndex {
            let next = hex.index(idx, offsetBy: 2, limitedBy: hex.endIndex) ?? hex.endIndex
            guard next != idx, let b = UInt8(hex[idx..<next], radix: 16) else { return nil }
            bytes.append(b)
            idx = next
        }
        return Data(bytes)
    }

    /// Verify policy bytes against the org trust root when one is pinned.
    /// No trust root -> personal sovereignty, policy loads unsigned.
    /// Trust root present -> missing or invalid signature fails closed.
    private func verifyOrgPolicySignature(_ data: Data) -> Bool {
        guard let pubHex = try? String(contentsOfFile: orgPubPath, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines),
            !pubHex.isEmpty else {
            return true
        }
        guard let pubData = hexData(pubHex),
              let pubKey = try? Curve25519.Signing.PublicKey(rawRepresentation: pubData),
              let sigHex = try? String(contentsOfFile: policySigPath, encoding: .utf8)
                .trimmingCharacters(in: .whitespacesAndNewlines),
              let sigData = hexData(sigHex), sigData.count == 64 else {
            return false
        }
        return pubKey.isValidSignature(sigData, for: data)
    }

    private func loadPolicy() {
        // Pin "no policy file" first: a removed file must reset the stamp to
        // builtin defaults rather than leave a stale hash pinned.
        lock.lock()
        _policyHash = nil
        lock.unlock()

        guard let data = try? Data(contentsOf: URL(fileURLWithPath: policyPath)),
              let content = String(data: data, encoding: .utf8) else { return }

        // Fingerprint the exact bytes in force before signature evaluation —
        // even a rejected (org-violation) policy gets its hash pinned so the
        // ledger can prove which bytes were refused.
        let policyBytesHash = SHA256.hash(data: data)
            .map { String(format: "%02x", Int($0)) }.joined()
        lock.lock()
        _policyHash = policyBytesHash
        lock.unlock()

        if !verifyOrgPolicySignature(data) {
            lock.lock()
            var locked = ToolPolicy()
            locked.allowed = false
            locked.requireApproval = true
            defaultPolicy = locked
            toolPolicies = [:]
            policyLoaded = false
            _orgPolicyViolation = true
            lock.unlock()
            FileHandle.standardError.write(
                "badapple-policy: org trust root present but policy signature missing/invalid — all tools denied\n"
                    .data(using: .utf8)!)
            return
        }

        var defaults = ToolPolicy()
        var tools: [String: ToolPolicy] = [:]
        var section: Section = .top
        var currentToolName: String?
        var currentPolicy: ToolPolicy?
        var currentListKey: String?
        var currentList: [String] = []

        let lines = content.components(separatedBy: "\n")
        for rawLine in lines {
            let stripped = rawLine.trimmingCharacters(in: .whitespaces)
            if stripped.isEmpty || stripped.hasPrefix("#") { continue }
            let indent = rawLine.prefix(while: { $0 == " " }).count

            if indent == 0 {
                // Flush any pending list/tool before changing section.
                if section == .defaults, let key = currentListKey, !currentList.isEmpty {
                    applyListField(key: key, list: currentList, policy: &defaults)
                } else if section == .tools, let key = currentListKey, !currentList.isEmpty,
                          var policy = currentPolicy, let name = currentToolName {
                    applyListField(key: key, list: currentList, policy: &policy)
                    tools[name] = policy
                    currentPolicy = policy
                }
                currentListKey = nil
                currentList = []
                if let name = currentToolName, let policy = currentPolicy {
                    tools[name] = policy
                }
                currentToolName = nil
                currentPolicy = nil

                section = .top

                if stripped == "defaults:" {
                    section = .defaults
                } else if stripped == "tools:" {
                    section = .tools
                } else if stripped.contains(":") {
                    let parts = stripped.split(separator: ":", maxSplits: 1)
                    if parts.count == 2 {
                        let key = String(parts[0]).trimmingCharacters(in: .whitespaces)
                        let value = String(parts[1]).trimmingCharacters(in: .whitespaces)
                        if key == "autopilot" {
                            lock.lock(); _autopilot = (value == "true"); lock.unlock()
                        } else if key == "proactive_notify" {
                            lock.lock(); _proactiveNotify = (value == "true"); lock.unlock()
                        } else if key == "proactive_voice" {
                            lock.lock(); _proactiveVoice = (value == "true"); lock.unlock()
                        } else if key == "dream_learning" {
                            lock.lock(); _dreamLearning = (value == "true"); lock.unlock()
                        } else if key == "beacon_url" {
                            let unquoted = value.trimmingCharacters(
                                in: CharacterSet(charactersIn: "\"'"))
                            lock.lock()
                            _beaconURL = unquoted.isEmpty ? nil : unquoted
                            lock.unlock()
                        }
                    }
                }
                continue
            }

            switch section {
            case .top:
                continue
            case .defaults:
                if let colon = stripped.firstIndex(of: ":") {
                    let key = String(stripped[..<colon]).trimmingCharacters(in: .whitespaces)
                    let value = String(stripped[stripped.index(after: colon)...]).trimmingCharacters(in: .whitespaces)
                    if value.isEmpty {
                        currentListKey = key
                        currentList = []
                    } else if value.hasPrefix("[") && value.hasSuffix("]") {
                        let inner = String(value.dropFirst().dropLast())
                        applyListField(key: key, list: parseFlowList(inner), policy: &defaults)
                    } else {
                        applyScalarField(key: key, value: value, policy: &defaults)
                    }
                } else if stripped.hasPrefix("- "), currentListKey != nil {
                    let item = String(stripped.dropFirst(2)).trimmingCharacters(in: .whitespaces)
                    currentList.append(trimQuotes(item))
                }
            case .tools:
                if indent == 2 {
                    // New tool block.
                    if let name = currentToolName, var policy = currentPolicy {
                        if let key = currentListKey, !currentList.isEmpty {
                            applyListField(key: key, list: currentList, policy: &policy)
                        }
                        tools[name] = policy
                        currentListKey = nil
                        currentList = []
                    }
                    let toolName = stripped.hasSuffix(":") ? String(stripped.dropLast()) : stripped
                    currentToolName = toolName
                    currentPolicy = defaults
                    continue
                }
                guard var policy = currentPolicy, let name = currentToolName else { continue }
                if let colon = stripped.firstIndex(of: ":") {
                    let key = String(stripped[..<colon]).trimmingCharacters(in: .whitespaces)
                    let value = String(stripped[stripped.index(after: colon)...]).trimmingCharacters(in: .whitespaces)
                    if value.isEmpty {
                        currentListKey = key
                        currentList = []
                    } else if value.hasPrefix("[") && value.hasSuffix("]") {
                        let inner = String(value.dropFirst().dropLast())
                        applyListField(key: key, list: parseFlowList(inner), policy: &policy)
                    } else {
                        applyScalarField(key: key, value: value, policy: &policy)
                    }
                    tools[name] = policy
                    currentPolicy = policy
                } else if stripped.hasPrefix("- "), currentListKey != nil {
                    let item = String(stripped.dropFirst(2)).trimmingCharacters(in: .whitespaces)
                    currentList.append(trimQuotes(item))
                }
            }
        }

        // Flush any trailing list/tool.
        if section == .tools, let key = currentListKey, !currentList.isEmpty,
           var policy = currentPolicy, let name = currentToolName {
            applyListField(key: key, list: currentList, policy: &policy)
            tools[name] = policy
        } else if section == .defaults, let key = currentListKey, !currentList.isEmpty {
            applyListField(key: key, list: currentList, policy: &defaults)
        }
        if let name = currentToolName, let policy = currentPolicy {
            tools[name] = policy
        }

        lock.lock()
        defaultPolicy = defaults
        toolPolicies = tools
        policyLoaded = true
        lock.unlock()

        // Autopilot is intentionally in-memory only; the persistent level is
        // kept in ~/.bad_apple/autopilot_level by BadAppleEngine.
        lock.unlock()
    }

    private func parseFlowList(_ inner: String) -> [String] {
        var result: [String] = []
        var current = ""
        var inQuotes = false
        var quoteChar: Character?
        for char in inner {
            if inQuotes {
                if char == quoteChar {
                    inQuotes = false
                    quoteChar = nil
                } else {
                    current.append(char)
                }
            } else if char == "\"" || char == "'" {
                inQuotes = true
                quoteChar = char
            } else if char == "," {
                result.append(current.trimmingCharacters(in: .whitespaces))
                current = ""
            } else {
                current.append(char)
            }
        }
        let last = current.trimmingCharacters(in: .whitespaces)
        if !last.isEmpty { result.append(last) }
        return result.filter { !$0.isEmpty }.map(trimQuotes)
    }

    private func applyScalarField(key: String, value: String, policy: inout ToolPolicy) {
        switch key {
        case "allowed":
            policy.allowed = parseBool(value)
        case "require_approval":
            policy.requireApproval = parseBool(value)
        case "max_timeout":
            if let i = Int(value) { policy.maxTimeout = i }
        case "max_size":
            if let i = Int(value) { policy.maxSize = i }
        case "notes_dir":
            policy.notesDir = trimQuotes(value)
        default:
            break
        }
    }

    private func applyListField(key: String, list: [String], policy: inout ToolPolicy) {
        switch key {
        case "allowed_paths":
            policy.allowedPaths = list
        case "denied_patterns":
            policy.deniedPatterns = list
        case "allowed_commands":
            policy.allowedCommands = list
        case "allowed_apps":
            policy.allowedApps = list
        case "allowed_files":
            policy.allowedFiles = list
        default:
            break
        }
    }

    private func parseBool(_ value: String) -> Bool {
        value.lowercased() == "true"
    }

    private func trimQuotes(_ s: String) -> String {
        var r = s
        if r.hasPrefix("\"") { r.removeFirst() }
        if r.hasPrefix("'") { r.removeFirst() }
        if r.hasSuffix("\"") { r.removeLast() }
        if r.hasSuffix("'") { r.removeLast() }
        return r.trimmingCharacters(in: .whitespaces)
    }
}

// MARK: - Custom Tool Execution

/// Standalone executor for user-defined workshop tools. Mirrors the dashboard's
/// Rust runner and uses the same defensive boundaries.
enum CustomToolExecutor {
    /// Replace `{{1}}`, `{{2}}`, ... placeholders in a template with the
    /// provided positional arguments.
    static func interpolate(template: String, args: [String]) -> String {
        var out = template
        for (index, arg) in args.enumerated() {
            let placeholder = String(repeating: "{", count: 2) + "\(index + 1)" + String(repeating: "}", count: 2)
            out = out.replacingOccurrences(of: placeholder, with: arg)
        }
        return out
    }

    /// Shell-escape a string for use inside single quotes.
    static func shellQuote(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    /// Run an interpolated shell command via `/bin/sh -c`. Rejects command
    /// chaining metacharacters as a defensive boundary.
    static func runShellCommand(_ command: String) -> String {
        // The template is interpolated with model-supplied args and handed to
        // `sh -c`, so every shell metachar must be refused — pipes, redirects,
        // command substitution, globbing, backgrounding, and newline injection.
        let deniedChars: Set<Character> = [
            ";", "&", "|", ">", "<", "$", "`", "\n", "\r", "{", "}", "(", ")",
        ]
        if command.contains(where: { deniedChars.contains($0) }) {
            return "Error: custom shell command contains disallowed metacharacters"
        }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = ["-c", command]

        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe

        var stdoutData = Data()
        var stderrData = Data()
        let group = DispatchGroup()
        DispatchQueue.global().async(group: group) {
            stdoutData = stdoutPipe.fileHandleForReading.readDataToEndOfFile()
        }
        DispatchQueue.global().async(group: group) {
            stderrData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
        }

        do {
            try process.run()
        } catch {
            return "Error: \(error.localizedDescription)"
        }

        let timeout: TimeInterval = 30
        let deadline = Date().addingTimeInterval(timeout)
        while process.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.05)
        }

        if process.isRunning {
            process.terminate()
            group.wait()
            return "Error: custom shell command timed out"
        }

        group.wait()
        let stdout = String(data: stdoutData, encoding: .utf8) ?? ""
        let stderr = String(data: stderrData, encoding: .utf8) ?? ""
        if process.terminationStatus != 0, !stderr.isEmpty {
            return "Error: \(stderr.trimmingCharacters(in: .whitespacesAndNewlines))"
        }
        return stdout.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? "(no output)"
            : String(stdout.prefix(10_000))
    }

    /// Run an interpolated AppleScript via `/usr/bin/osascript`. stdin is used
    /// so multi-line scripts and quotes are preserved.
    static func runAppleScript(_ script: String) -> String {
        if script.count > 10_000 || script.contains("\0") {
            return "Error: custom AppleScript is too large or contains invalid characters"
        }
        let lowered = script.lowercased()
        let denied = [
            "do shell script", "do script", "run script", "use framework",
            "do javascript", "open location",
            "current application", "current application's",
            "keystroke", "key code",
            "curl", "wget", "rm -rf",
        ]
        if let match = denied.first(where: { lowered.contains($0) }) {
            return "Error: custom AppleScript contains denied operation '\(match)'"
        }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        process.arguments = ["-"]

        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        let stdinPipe = Pipe()
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe
        process.standardInput = stdinPipe

        var stdoutData = Data()
        var stderrData = Data()
        let group = DispatchGroup()
        DispatchQueue.global().async(group: group) {
            stdoutData = stdoutPipe.fileHandleForReading.readDataToEndOfFile()
        }
        DispatchQueue.global().async(group: group) {
            stderrData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
        }

        do {
            try process.run()
            stdinPipe.fileHandleForWriting.write(script.data(using: .utf8) ?? Data())
            stdinPipe.fileHandleForWriting.closeFile()
        } catch {
            return "Error: \(error.localizedDescription)"
        }

        let timeout: TimeInterval = 30
        let deadline = Date().addingTimeInterval(timeout)
        while process.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.05)
        }

        if process.isRunning {
            process.terminate()
            group.wait()
            return "Error: custom AppleScript timed out"
        }

        group.wait()
        let stdout = String(data: stdoutData, encoding: .utf8) ?? ""
        let stderr = String(data: stderrData, encoding: .utf8) ?? ""
        if process.terminationStatus != 0, !stderr.isEmpty {
            return "Error: \(stderr.trimmingCharacters(in: .whitespacesAndNewlines))"
        }
        return stdout.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? "done"
            : String(stdout.prefix(10_000))
    }
}

// MARK: - BadAppleToolExecutor

/// Executes tool calls with filesystem jail protection and policy enforcement.
final class BadAppleToolExecutor: @unchecked Sendable {

    // MARK: - State

    private let lock = NSLock()
    private var _workspace: String?
    private let policyEngine: BadApplePolicyEngine?
    private let humanLayer: BadAppleHumanLayer
    private let startedAt = Date()
    private var sessionSeed: String?
    private var isRunningCurious = false

    /// Optional vision provider closure. When set, `describe_image` delegates
    /// to this closure with (path, prompt) and returns the description.
    var visionProvider: ((String, String) async -> String)?

    /// Optional output firewall reference. When set, `inspect_output_firewall`
    /// and `update_output_firewall` can read and modify the active blocklist.
    var outputFirewall: BadAppleOutputFirewall?

    /// Optional agent task submitter. When set, `submit_agent_task` delegates
    /// to this closure with (goal, maxSteps) and returns the task summary.
    var agentSubmitter: ((String, Int) async throws -> String)?

    var humanPersistenceAllowed: () -> Bool = { true }

    /// Optional workspace root. When set, paths within the workspace are
    /// allowed in addition to the home and temp directories.
    var workspace: String? {
        get {
            lock.lock()
            defer { lock.unlock() }
            return _workspace
        }
        set {
            lock.lock()
            _workspace = newValue
            lock.unlock()
        }
    }

    // MARK: - Init

    init(policyEngine: BadApplePolicyEngine? = nil, humanLayer: BadAppleHumanLayer = .shared) {
        self.policyEngine = policyEngine
        self.humanLayer = humanLayer
    }

    // MARK: - Tool Aliases

    /// Map common misnames the 7B model invents to the real tool names.
    private let toolAliases: [String: [String]] = [
        "update_output_firewall": ["add_output_firewall_pattern", "remove_output_firewall_pattern", "add_blocklist", "remove_blocklist"],
        "self_audit": ["run_diagnostics", "health_check", "diagnostics", "cert_suite"],
        "inspect_output_firewall": ["output_firewall", "firewall_patterns"],
    ]

    private let allKnownToolNames: [String] = [
        "get_current_time", "read_file", "write_file", "list_directory", "search_content",
        "run_shell", "run_applescript", "run_shortcut", "set_workspace", "workspace_status",
        "describe_image", "image_generation", "search_local_files", "index_documents", "read_document",
        "translate_text", "consolidate_memory", "set_session_seed", "get_session_seed", "git_status",
        "inspect_output_firewall", "update_output_firewall", "undo_last", "self_audit", "screen_capture",
        "kill_switch", "resume", "submit_agent_task",
        "human_home", "remember_preference", "forget_preference", "add_commitment",
        "update_commitment", "manage_life_thread", "set_attention_mode",
        "list_people", "remember_person", "record_contact", "forget_person",
        "conversation_threads", "new_conversation_thread", "switch_conversation_thread",
        "close_conversation_thread"
    ]

    private func resolveToolName(_ name: String) -> String {
        let lower = name.lowercased().replacingOccurrences(of: "-", with: "_")
        if allKnownToolNames.contains(lower) { return lower }
        for (real, aliases) in toolAliases {
            if aliases.contains(lower) { return real }
        }
        // No substring matching: "a_kill_switch_b" or "run_shell_now" must
        // stay unresolved and fall through to the default policy rather than
        // being coerced onto a privileged tool.

        // Finally, check the workshop custom tools. They can shadow native names
        // if the user created one with the same id.
        let custom = CustomToolStore.shared.reload()
        for tool in custom where tool.id == lower { return tool.id }
        return name
    }

    // MARK: - Tool Execution

    /// Execute a tool by name with the given arguments.
    /// Returns the tool result as a string (or an error message).
    func executeTool(name: String, args: [String: String], approved: Bool = false) async -> String {
        let resolved = resolveToolName(name)

        // Kill switch and resume bypass the normal policy/approval flow.
        switch resolved {
        case "kill_switch":
            BadAppleEngine.shared.killed = true
            return "Kill switch engaged. Bad Apple is paused. Say 'resume bad apple' to start again."
        case "resume":
            BadAppleEngine.shared.killed = false
            return "Bad Apple is back online. No cap."
        default:
            break
        }

        // Check policy if a policy engine is attached.
        if !approved, let policy = policyEngine {
            let decision = policy.evaluate(toolName: resolved, args: args)
            switch decision {
            case .denied(let reason):
                return "Policy: \(reason)"
            case .needsApproval:
                let basis = policy.approvalBasis(toolName: resolved)
                var detail = ""
                for key in ["command", "script", "path", "query", "text"] {
                    if let v = args[key], !v.isEmpty {
                        detail = v.count > 120 ? String(v.prefix(120)) + "…" : v
                        break
                    }
                }
                // This path (agent steps, direct executor callers) cannot mint
                // a real approval id — only the engine's tool loop can. Report
                // the gate honestly instead of advertising an unapprovable id.
                return "Policy gate: `\(resolved)` requires approval\(detail.isEmpty ? "" : " — \(detail)"). Gated by: \(basis). No approval was issued on this path; nothing was run. Ask the user to approve it via chat."
            case .approved:
                break
            }
        }

        let timeout = policyEngine?.maxTimeout(toolName: resolved) ?? 30

        recordToolActivity(resolved)

        switch resolved {
        case "get_current_time":
            return getCurrentTime()
        case "read_file":
            let readMax = policyEngine?.maxSize(toolName: "read_file") ?? 10_000
            let maxChars = parseLimit(args["max_chars"], defaultValue: 10_000, maximum: readMax)
            return readFile(path: args["path"] ?? "", maxChars: maxChars)
        case "list_directory":
            return listDirectory(path: args["path"] ?? "")
        case "search_content":
            let pattern = args["pattern"] ?? args["query"] ?? ""
            let path = args["path"] ?? "~"
            return searchContent(pattern: pattern, path: path, timeout: timeout)
        case "run_shell":
            return runShell(command: args["command"] ?? "", timeout: timeout)
        case "write_file":
            return writeFile(path: args["path"] ?? "", content: args["content"] ?? "")
        case "evolve_organ":
            return evolveOrgan(pop: args["pop"], gens: args["gens"], axis: args["axis"])
        case "screen_capture":
            return screenCapture(path: args["path"])
        case "run_applescript":
            return runAppleScript(script: args["script"] ?? "", timeout: timeout)
        case "list_shortcuts":
            return listShortcuts()
        case "run_shortcut":
            return runShortcut(name: args["name"] ?? "", input: args["input"], timeout: timeout)
        case "index_documents":
            return indexDocuments(path: args["path"] ?? "")
        case "search_notes":
            return searchNotes(query: args["query"] ?? "")
        case "read_working_memory":
            return readWorkingMemory(limit: parseLimit(args["limit"], defaultValue: 5_000, maximum: 50_000))
        case "write_working_memory":
            return writeWorkingMemory(content: args["content"] ?? "", mode: args["mode"] ?? "replace")
        case "clear_working_memory":
            return clearWorkingMemory()
        case "runtime_status":
            return runtimeStatus()
        case "self_history":
            let histMax = policyEngine?.maxSize(toolName: "self_history") ?? 6_000
            return selfHistory(
                source: args["source"] ?? "all",
                limit: parseLimit(args["limit"], defaultValue: 15, maximum: 50),
                filter: args["filter"],
                maxChars: min(histMax, 12_000)
            )
        case "system_inventory":
            let invMax = policyEngine?.maxSize(toolName: "system_inventory") ?? 8_000
            return systemInventory(
                section: args["section"] ?? "all",
                maxChars: min(invMax, 16_000)
            )
        case "capabilities":
            return capabilitiesReport()
        case "describe_image":
            return await describeImage(
                path: args["path"] ?? "",
                prompt: args["prompt"] ?? "What is shown in this image? Answer in one sentence."
            )
        case "image_generation":
            return generateImage(
                prompt: args["prompt"] ?? "",
                width: Int(args["width"] ?? "") ?? 512,
                height: Int(args["height"] ?? "") ?? 512,
                steps: Int(args["steps"] ?? "") ?? 4
            )
        case "translate_text":
            return translateText(
                text: args["text"] ?? "",
                targetLanguage: args["target_language"] ?? "",
                sourceLanguage: args["source_language"] ?? "auto"
            )
        case "consolidate_memory":
            return consolidateMemory()
        case "workspace_status":
            return workspaceStatus()
        case "read_document":
            let readMax = policyEngine?.maxSize(toolName: "read_document") ?? 100_000
            let maxChars = parseLimit(args["max_chars"], defaultValue: 10_000, maximum: readMax)
            return readDocument(
                path: args["path"] ?? "",
                maxChars: maxChars
            )
        case "search_local_files":
            return searchLocalFiles(
                pattern: args["pattern"] ?? "",
                path: args["path"] ?? "~",
                timeout: timeout
            )
        case "set_session_seed":
            return setSessionSeed(seed: args["seed"] ?? "")
        case "get_session_seed":
            return getSessionSeed()
        case "git_status":
            return gitStatus(path: args["path"] ?? "")
        case "inspect_output_firewall":
            return inspectOutputFirewall(showPatterns: args["show_patterns"] ?? "false")
        case "update_output_firewall":
            return updateOutputFirewall(pattern: args["pattern"] ?? "", action: args["action"] ?? "add")
        case "undo_last":
            return undoLast(kind: args["kind"] ?? "note")
        case "self_audit":
            return selfAudit(include: args["include"] ?? "all")
        case "curious_self_improve":
            return await curiousSelfImprove(include: args["include"] ?? "all", approved: approved)
        case "submit_agent_task":
            let goal = args["goal"] ?? ""
            guard !goal.isEmpty else { return "Error: submit_agent_task requires a 'goal' argument." }
            let maxSteps = parseLimit(args["max_steps"], defaultValue: 10, maximum: 25)
            guard let submitter = agentSubmitter else {
                return "Error: agent task manager is not available."
            }
            do {
                return try await submitter(goal, maxSteps)
            } catch {
                return "Error: agent task submission failed: \(error.localizedDescription)"
            }
        case "lora_add_example":
            return loraAddExample(
                dataset: args["dataset"] ?? args["name"] ?? "",
                user: args["user"] ?? args["prompt"] ?? "",
                assistant: args["assistant"] ?? args["response"] ?? args["completion"] ?? ""
            )
        case "lora_train":
            return loraTrain(
                dataset: args["dataset"] ?? args["name"] ?? "",
                iters: parseLimit(args["iters"] ?? args["iterations"], defaultValue: 100, maximum: 2000),
                timeout: timeout
            )
        case "lora_adapters":
            return loraAdapters()
        case "lora_generate":
            return loraGenerate(
                adapter: args["adapter"] ?? args["name"] ?? "",
                prompt: args["prompt"] ?? "",
                maxTokens: parseLimit(args["max_tokens"], defaultValue: 256, maximum: 2048),
                timeout: timeout
            )
        case "repair_runtime_issue":
            return repairRuntimeIssue(issue: args["issue"] ?? "", target: args["target"])
        case "human_home":
            return humanLayer.homeText()
        case "remember_preference":
            guard humanPersistenceAllowed() else {
                return "Private mode is on. I did not save that."
            }
            do {
                let pref = try humanLayer.rememberPreference(
                    key: args["key"] ?? "",
                    value: args["value"] ?? ""
                )
                return "Remembered \(pref.key): \(pref.value) [\(BadAppleHumanLayer.shortID(pref.id))]"
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        case "forget_preference":
            guard humanPersistenceAllowed() else {
                return "Private mode is on. I did not save that."
            }
            do {
                return try humanLayer.forgetPreference(key: args["key"] ?? "")
                    ? "Forgot that preference."
                    : "No preference saved under that key."
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        case "add_commitment":
            guard humanPersistenceAllowed() else {
                return "Private mode is on. I did not save that."
            }
            let ownerRaw = (args["owner"] ?? "user")
                .lowercased()
                .replacingOccurrences(of: " ", with: "_")
            guard let owner = BadAppleCommitmentOwner(rawValue: ownerRaw) else {
                return "Error: owner must be one of: \(BadAppleCommitmentOwner.allCases.map(\.rawValue).joined(separator: ", "))"
            }
            var dueAt: Date? = nil
            if let dueText = args["due_at"], !dueText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                guard let parsed = BadAppleHumanLayer.parseDueDate(dueText) else {
                    return "Error: could not parse due_at '\(dueText)'. Use ISO8601, 'yyyy-MM-dd HH:mm', 'today', 'tomorrow 9am', or 'in 2 hours'."
                }
                dueAt = parsed
            }
            do {
                let commitment = try humanLayer.addCommitment(
                    title: args["title"] ?? "",
                    owner: owner,
                    dueAt: dueAt,
                    threadID: args["thread_id"],
                    detail: args["detail"] ?? ""
                )
                var reply = "Commitment saved [\(BadAppleHumanLayer.shortID(commitment.id))]: \(commitment.title) — \(commitment.owner.rawValue)"
                if let due = commitment.dueAt {
                    reply += ", due \(BadAppleHumanLayer.formatDate(due))"
                }
                return reply
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        case "update_commitment":
            guard humanPersistenceAllowed() else {
                return "Private mode is on. I did not save that."
            }
            let statusRaw = (args["status"] ?? "").lowercased()
            guard let status = BadAppleHumanStatus(rawValue: statusRaw) else {
                return "Error: status must be one of: \(BadAppleHumanStatus.allCases.map(\.rawValue).joined(separator: ", "))"
            }
            do {
                guard let commitment = try humanLayer.updateCommitment(
                    id: args["id"] ?? "", status: status
                ) else {
                    return "No commitment found with id '\(args["id"] ?? "")'."
                }
                return "Commitment [\(BadAppleHumanLayer.shortID(commitment.id))] now \(commitment.status.rawValue): \(commitment.title)"
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        case "manage_life_thread":
            guard humanPersistenceAllowed() else {
                return "Private mode is on. I did not save that."
            }
            var threadStatus = BadAppleHumanStatus.active
            if let raw = args["status"], !raw.isEmpty {
                guard let parsed = BadAppleHumanStatus(rawValue: raw.lowercased()) else {
                    return "Error: status must be one of: \(BadAppleHumanStatus.allCases.map(\.rawValue).joined(separator: ", "))"
                }
                threadStatus = parsed
            }
            do {
                let thread = try humanLayer.upsertThread(
                    id: args["id"],
                    title: args["title"] ?? "",
                    summary: args["summary"] ?? "",
                    nextAction: args["next_action"] ?? "",
                    status: threadStatus
                )
                return "Life thread [\(BadAppleHumanLayer.shortID(thread.id))] \(thread.status.rawValue): \(thread.title)"
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        case "set_attention_mode":
            guard humanPersistenceAllowed() else {
                return "Private mode is on. I did not save that."
            }
            let modeRaw = (args["mode"] ?? "").lowercased()
            guard let mode = BadAppleAttentionMode(rawValue: modeRaw) else {
                return "Error: mode must be one of: \(BadAppleAttentionMode.allCases.map(\.rawValue).joined(separator: ", "))"
            }
            do {
                try humanLayer.setAttentionMode(mode)
                return "Attention mode set to \(mode.rawValue)."
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        case "list_people":
            do {
                let people = humanLayer.snapshot().people.filter {
                    $0.status == .active || $0.status == .waiting
                }
                guard !people.isEmpty else {
                    return "No people saved yet."
                }
                var lines: [String] = []
                for person in people.sorted(by: { $0.name < $1.name }) {
                    var line = "- [\(BadAppleHumanLayer.shortID(person.id))] \(person.name)"
                    if !person.relationship.isEmpty {
                        line += " (\(person.relationship))"
                    }
                    if let lastContactAt = person.lastContactAt {
                        line += " — last contact \(BadAppleHumanLayer.formatDate(lastContactAt))"
                    }
                    if let nextContactAt = person.nextContactAt {
                        line += " — next \(BadAppleHumanLayer.formatDate(nextContactAt))"
                    }
                    if !person.notes.isEmpty {
                        line += " — \(person.notes)"
                    }
                    lines.append(line)
                }
                return lines.joined(separator: "\n")
            }
        case "remember_person":
            guard humanPersistenceAllowed() else {
                return "Private mode is on. I did not save that."
            }
            var followUpAt: Date? = nil
            if let followText = args["follow_up_at"],
               !followText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                guard let parsed = BadAppleHumanLayer.parseDueDate(followText) else {
                    return "Error: could not parse follow_up_at '\(followText)'. Use ISO8601, 'yyyy-MM-dd HH:mm', 'today', 'tomorrow 9am', or 'in 2 days'."
                }
                followUpAt = parsed
            }
            do {
                let person = try humanLayer.rememberPerson(
                    name: args["name"] ?? "",
                    relationship: args["relationship"] ?? "",
                    notes: args["notes"] ?? "",
                    nextContactAt: followUpAt
                )
                return "Remembered \(person.name) [\(BadAppleHumanLayer.shortID(person.id))]."
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        case "record_contact":
            guard humanPersistenceAllowed() else {
                return "Private mode is on. I did not save that."
            }
            var nextContactAt: Date? = nil
            if let nextText = args["next_contact_at"],
               !nextText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                guard let parsed = BadAppleHumanLayer.parseDueDate(nextText) else {
                    return "Error: could not parse next_contact_at '\(nextText)'. Use ISO8601, 'yyyy-MM-dd HH:mm', 'today', 'tomorrow 9am', or 'in 2 days'."
                }
                nextContactAt = parsed
            }
            do {
                guard let person = try humanLayer.recordContact(
                    idOrName: args["person"] ?? "",
                    notes: args["notes"] ?? "",
                    nextContactAt: nextContactAt
                ) else {
                    return "No person found matching '\(args["person"] ?? "")'."
                }
                return "Recorded contact with \(person.name) [\(BadAppleHumanLayer.shortID(person.id))]."
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        case "forget_person":
            guard humanPersistenceAllowed() else {
                return "Private mode is on. I did not save that."
            }
            do {
                return try humanLayer.forgetPerson(idOrName: args["person"] ?? "")
                    ? "Forgot that person."
                    : "No person found matching '\(args["person"] ?? "")'."
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        case "conversation_threads":
            do {
                if humanPersistenceAllowed() {
                    _ = try humanLayer.ensureDefaultConversationThread()
                }
                let threads = try humanLayer.listConversationThreads()
                let activeID = humanLayer.snapshot().activeConversationThreadID
                guard !threads.isEmpty else {
                    return "No conversation threads yet."
                }
                var lines: [String] = []
                for thread in threads {
                    let marker = thread.id == activeID ? "*" : "-"
                    lines.append("\(marker) [\(BadAppleHumanLayer.shortID(thread.id))] \(thread.title)")
                }
                return lines.joined(separator: "\n")
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        case "new_conversation_thread":
            guard humanPersistenceAllowed() else {
                return "Private mode is on. I did not save that."
            }
            do {
                let thread = try humanLayer.createConversationThread(
                    title: args["title"] ?? "",
                    summary: args["summary"] ?? ""
                )
                return "Conversation '\(thread.title)' [\(BadAppleHumanLayer.shortID(thread.id))] is now active."
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        case "switch_conversation_thread":
            guard humanPersistenceAllowed() else {
                return "Private mode is on. I did not save that."
            }
            do {
                guard let thread = try humanLayer.switchConversationThread(
                    idOrTitle: args["thread"] ?? ""
                ) else {
                    return "No open conversation thread matching '\(args["thread"] ?? "")'."
                }
                return "Switched to conversation '\(thread.title)' [\(BadAppleHumanLayer.shortID(thread.id))]."
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        case "close_conversation_thread":
            guard humanPersistenceAllowed() else {
                return "Private mode is on. I did not save that."
            }
            do {
                guard let thread = try humanLayer.closeConversationThread(
                    idOrTitle: args["thread"] ?? ""
                ) else {
                    return "No conversation thread matching '\(args["thread"] ?? "")'."
                }
                return "Closed conversation '\(thread.title)' [\(BadAppleHumanLayer.shortID(thread.id))]."
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        case "list_calendar_events":
            let days = Int(args["days_ahead"] ?? "") ?? 7
            let res = callAqua(command: "calendar_events", payload: ["days_ahead": days], timeout: 30)
            guard let res else {
                return "Calendar is unavailable — is the Bad Apple menu bar app running?"
            }
            if let error = res["error"] as? String { return "Error: \(error)" }
            let events = (res["events"] as? [String]) ?? []
            return events.isEmpty ? "No events in the next \(days) days." : events.joined(separator: "\n")
        case "create_calendar_event":
            let res = callAqua(command: "calendar_create", payload: [
                "title": args["title"] ?? "",
                "start": args["start"] ?? "",
                "end": args["end"] ?? "",
                "notes": args["notes"] ?? "",
            ], timeout: 30)
            return aquaReply(res, missing: "Calendar is unavailable — is the Bad Apple menu bar app running?")
        case "list_reminders":
            let res = callAqua(command: "reminders_list", payload: [:], timeout: 30)
            guard let res else {
                return "Reminders are unavailable — is the Bad Apple menu bar app running?"
            }
            if let error = res["error"] as? String { return "Error: \(error)" }
            let rows = (res["reminders"] as? [String]) ?? []
            return rows.isEmpty ? "No open reminders." : rows.joined(separator: "\n")
        case "create_reminder":
            let res = callAqua(command: "reminder_create", payload: [
                "title": args["title"] ?? "",
                "due": args["due"] ?? "",
                "notes": args["notes"] ?? "",
            ], timeout: 30)
            return aquaReply(res, missing: "Reminders are unavailable — is the Bad Apple menu bar app running?")
        case "complete_reminder":
            let res = callAqua(command: "reminder_complete", payload: [
                "title": args["title"] ?? "",
            ], timeout: 30)
            return aquaReply(res, missing: "Reminders are unavailable — is the Bad Apple menu bar app running?")
        case "read_mail":
            let limit = Int(args["limit"] ?? "") ?? 10
            let res = callAqua(command: "mail_read", payload: ["limit": limit], timeout: 30)
            return aquaReply(res, missing: "Mail is unavailable — is the Bad Apple menu bar app running?")
        case "draft_mail":
            let body = mailBody(from: args)
            guard !body.isEmpty else {
                return "Error: empty email body — body_file unreadable or no body given"
            }
            let res = callAqua(command: "mail_draft", payload: [
                "to": args["to"] ?? "",
                "subject": args["subject"] ?? "",
                "body": body,
            ], timeout: 30)
            return aquaReply(res, missing: "Mail is unavailable — is the Bad Apple menu bar app running?")
        case "send_mail":
            let body = mailBody(from: args)
            guard !body.isEmpty else {
                return "Error: empty email body — body_file unreadable or no body given"
            }
            let res = callAqua(command: "mail_send", payload: [
                "to": args["to"] ?? "",
                "subject": args["subject"] ?? "",
                "body": body,
            ], timeout: 30)
            return aquaReply(res, missing: "Mail is unavailable — is the Bad Apple menu bar app running?")
        case "send_message":
            let res = callAqua(command: "message_send", payload: [
                "to": args["to"] ?? "",
                "text": args["text"] ?? "",
            ], timeout: 30)
            return aquaReply(res, missing: "Messages is unavailable — is the Bad Apple menu bar app running?")
        case "recall_clipboard":
            let path = NSHomeDirectory() + "/.bad_apple/clipboard_history.jsonl"
            guard let raw = try? String(contentsOfFile: path, encoding: .utf8) else {
                return "No clipboard history yet — it builds as you copy things."
            }
            let query = (args["query"] ?? "").lowercased()
            let limit = min(max(Int(args["limit"] ?? "") ?? 10, 1), 50)
            var entries: [String] = []
            for line in raw.components(separatedBy: "\n") where !line.isEmpty {
                guard let data = line.data(using: .utf8),
                      let entry = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                      let text = entry["text"] as? String else { continue }
                if !query.isEmpty && !text.lowercased().contains(query) { continue }
                let ts = entry["ts"] as? TimeInterval ?? 0
                let app = entry["app"] as? String ?? ""
                var head = BadAppleHumanLayer.formatDate(Date(timeIntervalSince1970: ts))
                if !app.isEmpty { head += " via \(app)" }
                entries.append("[\(head)] \(text)")
            }
            let tail = entries.suffix(limit)
            if tail.isEmpty {
                return query.isEmpty
                    ? "Clipboard history is empty."
                    : "Nothing in clipboard history matching '\(args["query"] ?? "")'."
            }
            return tail.reversed().joined(separator: "\n---\n")
        case "meeting_start":
            guard humanPersistenceAllowed() else {
                return "Private mode is on. I did not start recording."
            }
            let home = NSHomeDirectory() + "/.bad_apple"
            try? FileManager.default.createDirectory(atPath: home, withIntermediateDirectories: true)
            if FileManager.default.fileExists(atPath: home + "/meeting_record") {
                return "A meeting is already recording."
            }
            try? "{\"ts\": \(Date().timeIntervalSince1970)}"
                .write(toFile: home + "/meeting_record", atomically: true, encoding: .utf8)
            BadAppleConsent.shared.record(
                action: "attested", subject: "operator",
                scope: "meeting", note: "meeting_start")
            BadAppleEngine.shared.auditDaemonEvent(
                type: "consent_attested",
                data: ["scope": "meeting", "subject": "operator"])
            let consented = BadAppleConsent.shared.activeSubjects(scope: "meeting")
            let suffix = consented.isEmpty
                ? " No bystander consent on file — 'consent grant <name> meeting' records it."
                : " Consent on file: \(consented.joined(separator: ", "))."
            return "Recording the meeting — everything stays on this Mac. Say 'stop the meeting' or ask me to run meeting_stop when you're done; the transcript lands a few seconds later." + suffix
        case "meeting_stop":
            let controlPath = NSHomeDirectory() + "/.bad_apple/meeting_record"
            guard FileManager.default.fileExists(atPath: controlPath) else {
                return "No meeting is recording."
            }
            try? FileManager.default.removeItem(atPath: controlPath)
            return "Stopping — transcribing on-device now. Ask me for the transcript in a few seconds."
        case "meeting_transcript":
            let latestPath = NSHomeDirectory() + "/.bad_apple/meetings/latest.json"
            guard let data = try? Data(contentsOf: URL(fileURLWithPath: latestPath)),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let transcript = json["transcript"] as? String,
                  !transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return "No meeting transcript yet — recording may still be running or transcription hasn't finished."
            }
            var head = "Meeting transcript"
            if let started = json["started"] as? String { head += " (\(started))" }
            if let duration = json["duration_seconds"] as? Double {
                head += String(format: ", %.0f min", duration / 60)
            }
            return head + ":\n" + String(transcript.prefix(20_000))
        case "threat_scan":
            let findings = BadAppleSentinel.scan()
            if findings.isEmpty {
                let base = BadAppleSentinel.baselineInfo()
                if base.takenAt == 0 {
                    return "Baseline established — watching for changes from here."
                }
                return "All clear. Baseline: \(base.items) startup items, \(base.listeners) unsigned listeners — nothing changed."
            }
            return findings.map { f in
                "[\(f.severity.uppercased())] \(f.summary)\n" +
                f.trail.map { "  → \($0)" }.joined(separator: "\n")
            }.joined(separator: "\n\n")
        case "trace_threat":
            let trail = BadAppleSentinel.trace(target: args["target"] ?? "")
            return trail.joined(separator: "\n")
        case "sentinel_status":
            let base = BadAppleSentinel.baselineInfo()
            if base.takenAt == 0 {
                return "Sentinel has not established a baseline yet — it seeds one on its first pass."
            }
            let age = Int(Date().timeIntervalSince1970 - base.takenAt) / 60
            var findingsToday = 0
            if let raw = try? String(contentsOfFile: BadAppleSentinel.findingsPath, encoding: .utf8) {
                let dayStart = Calendar.current.startOfDay(for: Date()).timeIntervalSince1970
                for line in raw.components(separatedBy: "\n") where !line.isEmpty {
                    if let d = line.data(using: .utf8),
                       let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
                       let ts = j["ts"] as? TimeInterval, ts >= dayStart {
                        findingsToday += 1
                    }
                }
            }
            return "Sentinel baseline: \(base.items) startup items, \(base.listeners) unsigned listeners (snapshot \(age) min old). Findings today: \(findingsToday)."
        case "schedule_task":
            guard humanPersistenceAllowed() else {
                return "Private mode is on. I did not save that."
            }
            let goal = args["goal"] ?? ""
            guard !goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return "schedule_task requires a goal"
            }
            do {
                let schedule = try BadAppleScheduler.add(
                    name: args["name"] ?? "",
                    goal: goal,
                    every: args["every"] ?? ""
                )
                let next = BadAppleHumanLayer.formatDate(
                    Date(timeIntervalSince1970: schedule.nextRun)
                )
                return "Standing order saved [\(BadAppleHumanLayer.shortID(schedule.id))]: '\(schedule.name)' — next run \(next)."
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        case "list_schedules":
            let items = BadAppleScheduler.load()
            if items.isEmpty { return "No standing orders — ask me to run something on a schedule." }
            return items.map { s in
                let next = s.enabled
                    ? "next \(BadAppleHumanLayer.formatDate(Date(timeIntervalSince1970: s.nextRun)))"
                    : "disabled"
                var line = "[\(BadAppleHumanLayer.shortID(s.id))] \(s.name) — '\(s.goal)' every '\(s.every)' — \(next)"
                if let last = s.lastResult { line += " (last: \(last))" }
                return line
            }.joined(separator: "\n")
        case "cancel_schedule":
            guard let removed = BadAppleScheduler.remove(idOrName: args["id_or_name"] ?? "") else {
                return "No standing order matching '\(args["id_or_name"] ?? "")'."
            }
            return "Cancelled standing order '\(removed.name)'."
        case "watch_for":
            guard humanPersistenceAllowed() else {
                return "Private mode is on. I did not save that."
            }
            do {
                let every = TimeInterval(Int(args["every_seconds"] ?? "") ?? 60)
                let persistent = ["yes", "true", "1"].contains(
                    (args["persistent"] ?? "").lowercased()
                )
                let watch = try BadAppleWatcher.add(
                    kind: args["kind"] ?? "",
                    target: args["target"] ?? "",
                    contains: args["contains"] ?? "",
                    act: args["act"] ?? "",
                    every: every,
                    persistent: persistent,
                    name: args["name"] ?? ""
                )
                var reply = "Watching [\(BadAppleHumanLayer.shortID(watch.id))]: \(watch.name) — checks every \(Int(watch.every))s"
                if !watch.act.isEmpty { reply += ", runs '\(watch.act)' when it trips" }
                if persistent { reply += ", stays armed after firing" }
                return reply + "."
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        case "list_watchers":
            let items = BadAppleWatcher.load()
            if items.isEmpty { return "No watchers — ask me to watch for something." }
            return items.map { w in
                var line = "[\(BadAppleHumanLayer.shortID(w.id))] \(w.name) — \(w.kind) '\(w.target)'"
                line += w.enabled ? ", every \(Int(w.every))s" : " — fired/disabled"
                if let fired = w.firedAt {
                    line += " — fired \(BadAppleHumanLayer.formatDate(Date(timeIntervalSince1970: fired)))"
                }
                return line
            }.joined(separator: "\n")
        case "cancel_watch":
            guard let removed = BadAppleWatcher.remove(idOrName: args["id_or_name"] ?? "") else {
                return "No watcher matching '\(args["id_or_name"] ?? "")'."
            }
            return "Stopped watching '\(removed.name)'."
        default:
            if let result = await executeCustomTool(name: resolved, args: args) {
                return result
            }
            return "Unknown tool: \(resolved)"
        }
    }

    /// Run a workshop custom tool if it exists. Returns nil if no matching custom
    /// tool is registered.
    private func executeCustomTool(name: String, args: [String: String]) async -> String? {
        let custom = CustomToolStore.shared.reload()
        guard let tool = custom.first(where: { $0.id == name }) else { return nil }

        let argList = tool.args.compactMap { args[$0] }
        let interpolated = CustomToolExecutor.interpolate(template: tool.command, args: argList)

        let result: String
        switch tool.kind.lowercased() {
        case "shell":
            result = CustomToolExecutor.runShellCommand(interpolated)
        case "applescript":
            result = CustomToolExecutor.runAppleScript(interpolated)
        case "shortcut":
            result = runShortcut(name: tool.command, input: argList.first)
        default:
            return "Error: unknown custom tool kind '\(tool.kind)'"
        }
        recordStrategyOutcome(tool: tool, result: result)
        return result
    }

    /// Feed a workshop tool's outcome into strategy memory: reliability is an
    /// EMA over observed successes, so tools that work strengthen and tools
    /// that rot decay toward pruning. On failure the dialectical engine also
    /// writes a governed repair proposal — adoption is explicit, never
    /// automatic. Observation only — the tool itself was already
    /// approval-gated when created.
    private func recordStrategyOutcome(tool: WorkshopCustomTool, result: String) {
        guard let binary = badappleBinaryPath() else { return }
        let failed = result.hasPrefix("Error")
        let problem = tool.description.isEmpty ? tool.name : tool.description
        _ = runProcess(
            launchPath: binary,
            arguments: [
                "strategy", "record", "tool:\(tool.id)", failed ? "fail" : "ok",
                "--problem", problem,
                "--lang", tool.kind,
                "--code", tool.command,
            ],
            timeout: 10
        )
        if failed {
            _ = runProcess(
                launchPath: binary,
                arguments: ["strategy", "repair", "tool:\(tool.id)", String(result.prefix(500))],
                timeout: 10
            )
        }
    }

    // MARK: - Path Jail

    /// Resolve a path and verify it is within an allowed root (home, /tmp,
    /// /var/tmp, or the workspace). Rejects `..` path components and symlink
    /// escapes. Returns the resolved path or nil if the path is unsafe.
    func jailPath(_ path: String) -> String? {
        // Reject `..` as a path component to prevent traversal.
        let components = path.split(separator: "/").map { String($0) }
        if components.contains("..") {
            return nil
        }

        // Expand tilde to the home directory.
        let expanded: String
        if path.hasPrefix("~/") {
            expanded = NSHomeDirectory() + String(path.dropFirst(1))
        } else if path == "~" {
            expanded = NSHomeDirectory()
        } else {
            expanded = path
        }

        // Resolve symlinks for existing paths; for non-existing paths, resolve
        // the parent directory and re-append the filename.
        let url = URL(fileURLWithPath: expanded)
        let resolved: String
        if FileManager.default.fileExists(atPath: expanded) {
            resolved = url.resolvingSymlinksInPath().path
        } else {
            let parent = url.deletingLastPathComponent()
            let parentResolved = parent.resolvingSymlinksInPath().path
            resolved = parentResolved + "/" + url.lastPathComponent
        }

        // Normalize the resolved path (remove trailing slashes for comparison).
        let normalizedResolved = resolved.hasSuffix("/") && resolved != "/"
            ? String(resolved.dropLast())
            : resolved

        // Build the list of allowed roots.
        var allowedRoots: [String] = [NSHomeDirectory(), "/tmp", "/var/tmp"]
        if let ws = workspace, !ws.isEmpty {
            allowedRoots.append(ws)
        }

        for root in allowedRoots {
            let rootURL = URL(fileURLWithPath: root)
            let rootResolved: String
            if FileManager.default.fileExists(atPath: root) {
                rootResolved = rootURL.resolvingSymlinksInPath().path
            } else {
                rootResolved = rootURL.standardizedFileURL.path
            }
            let normalizedRoot = rootResolved.hasSuffix("/") && rootResolved != "/"
                ? String(rootResolved.dropLast())
                : rootResolved

            if normalizedResolved == normalizedRoot
                || normalizedResolved.hasPrefix(normalizedRoot + "/") {
                return resolved
            }
        }

        return nil
    }

    // MARK: - Individual Tool Implementations

    private let textFileExtensions: Set<String> = [
        "txt", "md", "markdown", "rst", "rtf", "csv", "tsv", "json", "jsonl",
        "yaml", "yml", "toml", "xml", "html", "htm", "swift", "py", "rs",
        "c", "h", "m", "mm", "cpp", "hpp", "js", "jsx", "ts", "tsx", "java",
        "kt", "go", "rb", "php", "sh", "zsh", "fish", "sql", "css", "scss",
    ]

    private var workingMemoryPath: String {
        NSHomeDirectory() + "/.bad_apple/working_memory.txt"
    }

    /// Return local time without invoking an external process.
    func getCurrentTime() -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = .current
        formatter.dateFormat = "yyyy-MM-dd HH:mm:ss Z"
        return formatter.string(from: Date())
    }

    /// Read the text content of a file, respecting the jail and a size limit.
    func readFile(path: String, maxChars: Int = 10_000) -> String {
        guard let jailed = jailPath(path) else {
            return "Error: path '\(path)' is outside allowed roots"
        }

        var isDir: ObjCBool = false
        if !FileManager.default.fileExists(atPath: jailed, isDirectory: &isDir) {
            return "Error: \(jailed) does not exist"
        }
        if isDir.boolValue {
            return "Error: \(jailed) is a directory, not a file"
        }

        // Bound the read before slurping — contents(atPath:) loads the entire
        // file, so a multi-GB target becomes a memory-exhaustion path. Read
        // only what the char limit could need plus one byte to detect overflow.
        let limit = max(1, maxChars)
        let byteCap = limit * 4 + 1
        guard let handle = FileHandle(forReadingAtPath: jailed) else {
            return "Error: could not read \(jailed)"
        }
        defer { try? handle.close() }
        let data = handle.readData(ofLength: byteCap)

        let truncatedBytes = data.count > byteCap - 1
        let text = String(data: data.prefix(byteCap - 1), encoding: .utf8)
            ?? String(data: data.prefix(byteCap - 1), encoding: .isoLatin1)
            ?? ""

        if text.count > limit || truncatedBytes {
            return String(text.prefix(limit)) + "\n... (truncated at \(limit) characters)"
        }
        return text
    }

    /// Read at most `maxBytes` of a file — callers that only need a prefix
    /// must not slurp an arbitrarily large file just to truncate it after.
    private func readBounded(path: String, maxBytes: Int) -> Data? {
        guard let handle = FileHandle(forReadingAtPath: path) else { return nil }
        defer { try? handle.close() }
        return handle.readData(ofLength: max(1, maxBytes))
    }

    /// Resolve a mail body: `body_file` wins; otherwise inline `body`. Small
    /// models often substitute an instruction like "the full contents of
    /// /path/file.md" for the body — resolve that file reference too.
    private func mailBody(from args: [String: String]) -> String {
        if let ref = args["body_file"], !ref.isEmpty {
            return readMailBodyFile(ref) ?? ""
        }
        let body = args["body"] ?? ""
        if let ref = mailFileReference(body) {
            return readMailBodyFile(ref) ?? ""
        }
        return body
    }

    /// Detect a body that is nothing but a file pointer: a bare path, or a
    /// phrase like "the full contents of /path" whose tail is a path.
    private func mailFileReference(_ body: String) -> String? {
        let t = body.trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "\"'`"))
        guard !t.isEmpty else { return nil }
        if !t.contains(" ") && !t.contains("\n")
            && (t.hasPrefix("/") || t.hasPrefix("~/")) {
            return t
        }
        let lower = t.lowercased()
        for marker in ["contents of ", "text of ", "file at ", "body from "] {
            guard let r = lower.range(of: marker) else { continue }
            let tail = String(t[r.upperBound...])
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .trimmingCharacters(in: CharacterSet(charactersIn: "\"'`"))
            if tail.hasPrefix("/") || tail.hasPrefix("~/") { return tail }
        }
        return nil
    }

    private func readMailBodyFile(_ raw: String) -> String? {
        guard let path = jailPath(raw) else { return nil }
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isDir),
              !isDir.boolValue else { return nil }
        // Bound the read — an email body doesn't need a multi-gigabyte file,
        // and unbounded reads make a mail tool an easy memory-exhaustion path.
        guard let handle = FileHandle(forReadingAtPath: path) else { return nil }
        defer { try? handle.close() }
        let cap = 256 * 1024
        let data = handle.readData(ofLength: cap + 1)
        guard data.count <= cap else { return nil }
        return String(data: data, encoding: .utf8)
            ?? String(data: data, encoding: .isoLatin1)
    }

    /// List the contents of a directory (max 50 entries).
    func listDirectory(path: String) -> String {
        let resolvedPath: String
        if path.isEmpty || path == "~" {
            resolvedPath = NSHomeDirectory()
        } else {
            guard let jailed = jailPath(path) else {
                return "Error: path '\(path)' is outside allowed roots"
            }
            resolvedPath = jailed
        }

        var isDir: ObjCBool = false
        if !FileManager.default.fileExists(atPath: resolvedPath, isDirectory: &isDir) {
            return "Error: \(resolvedPath) does not exist"
        }
        if !isDir.boolValue {
            return "Error: \(resolvedPath) is not a directory"
        }

        let entries: [String]
        do {
            entries = try FileManager.default.contentsOfDirectory(atPath: resolvedPath)
        } catch {
            return "Error: could not list \(resolvedPath): \(error.localizedDescription)"
        }

        let sorted = entries.sorted()
        let limited = Array(sorted.prefix(50))
        return limited.isEmpty ? "(empty directory)" : limited.joined(separator: "\n")
    }

    /// Search for a text pattern inside files under a directory using grep.
    func searchContent(pattern: String, path: String, timeout: Int = 15) -> String {
        if pattern.isEmpty {
            return "Error: no search pattern provided"
        }

        let resolvedPath: String
        if path.isEmpty || path == "~" {
            resolvedPath = NSHomeDirectory()
        } else {
            guard let jailed = jailPath(path) else {
                return "Error: path '\(path)' is outside allowed roots"
            }
            resolvedPath = jailed
        }

        var isDir: ObjCBool = false
        if !FileManager.default.fileExists(atPath: resolvedPath, isDirectory: &isDir) {
            return "Error: \(resolvedPath) does not exist"
        }
        if !isDir.boolValue {
            return "Error: \(resolvedPath) is not a directory"
        }

        let arguments = [
            "-r", "-n", "-i", "--max-count=1",
            "--binary-files=without-match",
            "--exclude-dir=.git", "--exclude-dir=target", "--exclude-dir=.build",
            "--exclude-dir=node_modules", "--exclude-dir=Pods",
            "--", pattern, resolvedPath,
        ]

        let result = runProcess(launchPath: "/usr/bin/grep", arguments: arguments, timeout: TimeInterval(timeout))
        if result.exitCode != 0 && result.stdout.isEmpty {
            return "No matches found"
        }

        let lines = result.stdout
            .components(separatedBy: "\n")
            .filter { !$0.isEmpty }
        let limited = Array(lines.prefix(20))
        return limited.isEmpty ? "No matches found" : limited.joined(separator: "\n")
    }

    /// Run a shell command from a safe allowlist. Rejects dangerous characters
    /// and commands not in the allowlist.
    func runShell(command: String, timeout: Int = 15) -> String {
        if command.isEmpty {
            return "Error: no command"
        }

        // Reject dangerous shell metacharacters.
        let dangerousChars: Set<Character> = [
            ";", "|", "&", "$", "`", "\"", "'", "\n", "\r",
            "<", ">", "{", "}", "[", "]", "*", "?",
        ]
        if command.contains(where: { dangerousChars.contains($0) }) {
            return "Error: command contains dangerous characters or operators"
        }

        // Split on whitespace (safe since quotes are rejected above).
        let tokens = command.split(separator: " ", omittingEmptySubsequences: true).map(String.init)
        if tokens.isEmpty {
            return "Error: empty command"
        }

        let baseName = tokens[0]
        let allowedCommands: Set<String> = [
            "ls", "cat", "head", "tail", "find", "grep", "wc", "file",
            "pwd", "mdfind", "ps", "df", "du", "echo", "which", "whoami", "id",
        ]

        // If the user passed an absolute path, extract the base name and verify
        // it resolves to the trusted binary on PATH.
        let commandName: String
        if baseName.hasPrefix("/") {
            commandName = (baseName as NSString).lastPathComponent
            if !allowedCommands.contains(commandName) {
                return "Error: '\(commandName)' is not in the allowed command list"
            }
            guard let trusted = resolveCommand(commandName) else {
                return "Error: '\(commandName)' not found on PATH"
            }
            let resolvedInput = URL(fileURLWithPath: baseName).resolvingSymlinksInPath().path
            if resolvedInput != trusted {
                return "Error: '\(baseName)' does not resolve to the trusted '\(commandName)' on PATH"
            }
        } else {
            commandName = baseName
            if !allowedCommands.contains(commandName) {
                return "Error: '\(commandName)' is not in the allowed command list"
            }
        }

        guard let resolved = resolveCommand(commandName) else {
            return "Error: '\(commandName)' not found on PATH"
        }

        let restArgs = Array(tokens.dropFirst())

        // Block execution-spawning arguments (find -exec/-ok, xargs, etc.).
        if let denied = restArgs.first(where: { arg in
            let lower = arg.lowercased()
            return lower.hasPrefix("-exec") || lower.hasPrefix("-ok") ||
                   lower == ";" || lower == "{}" ||
                   lower == "xargs" || lower == "-delete"
        }) {
            return "Error: denied argument '\(denied)'"
        }

        // Confine filesystem arguments to the jail roots. Without this the
        // allowlisted readers (cat/find/grep/head/tail/ls) can read ANY file
        // the daemon can — including /var/lib/bad_apple/slicks.key — with one
        // careless approval. Args that look like paths (leading / or ~,
        // containing / or ..) are jail-checked; bare words pass because the
        // process runs with cwd = home so relatives resolve inside the jail.
        for arg in restArgs where !arg.hasPrefix("-") {
            let looksLikePath = arg.hasPrefix("/") || arg.hasPrefix("~")
                || arg.contains("/") || arg == "." || arg == ".."
            if looksLikePath {
                let check = arg.hasPrefix("/") || arg.hasPrefix("~")
                    ? arg
                    : NSHomeDirectory() + "/" + arg
                guard jailPath(check) != nil else {
                    return "Error: path '\(arg)' is outside allowed roots"
                }
            }
        }

        let result = runProcess(
            launchPath: resolved,
            arguments: restArgs,
            timeout: TimeInterval(timeout),
            workingDirectory: NSHomeDirectory()
        )

        if result.exitCode != 0 {
            let err = result.stderr.trimmingCharacters(in: .whitespacesAndNewlines)
            return "Error (\(result.exitCode)): \(err.isEmpty ? "command failed" : err)"
        }

        let out = result.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        if out.isEmpty {
            return "(no output)"
        }
        return String(out.prefix(5000))
    }

    /// Write text content to a file. The path must be within the jail.
    func writeFile(path: String, content: String) -> String {
        guard let jailed = jailPath(path) else {
            return "Error: path '\(path)' is outside allowed roots"
        }

        let url = URL(fileURLWithPath: jailed)

        // Ensure parent directory exists.
        let parent = url.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(
                at: parent,
                withIntermediateDirectories: true,
                attributes: nil
            )
        } catch {
            return "Error: could not create parent directory: \(error.localizedDescription)"
        }

        do {
            try content.write(to: url, atomically: true, encoding: .utf8)
            return "Wrote \(jailed)"
        } catch {
            return "Error: could not write to \(jailed): \(error.localizedDescription)"
        }
    }

    /// Execute AppleScript directly. Arguments are passed to osascript without
    /// a shell, and script features that could bypass the command cage are denied.
    func runAppleScript(script: String, timeout: Int = 15) -> String {
        let source = script.trimmingCharacters(in: .whitespacesAndNewlines)
        if source.isEmpty { return "Error: no AppleScript provided" }
        if source.count > 10_000 || source.contains("\0") {
            return "Error: AppleScript is too large or contains invalid characters"
        }
        let lowered = source.lowercased()
        let denied = [
            "do shell script", "do script", "run script", "use framework",
            "do javascript", "open location",
            "current application", "current application's",
            "keystroke", "key code",
            "curl", "wget", "rm -rf",
            // AppleScript's own file verbs bypass the path jail entirely —
            // `read file "/var/lib/bad_apple/slicks.key"` and
            // `open for access`/`write ... to file`/`set eof` need no shell.
            "open for access", "read file", " to file", "set eof",
            "posix file", "load script", "store script",
        ]
        if let match = denied.first(where: { lowered.contains($0) }) {
            return "Error: AppleScript contains denied operation '\(match)'"
        }

        let result = runProcess(launchPath: "/usr/bin/osascript", arguments: ["-e", source], timeout: TimeInterval(timeout))
        if result.exitCode != 0 {
            let error = result.stderr.trimmingCharacters(in: .whitespacesAndNewlines)
            return "Error running AppleScript: \(error.isEmpty ? "osascript failed" : error)"
        }
        let output = result.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        return output.isEmpty ? "done" : String(output.prefix(10_000))
    }

    /// List Shortcuts using Apple's fixed command-line executable.
    func listShortcuts() -> String {
        let payload: [String: Any] = ["timeout": 15]
        if let response = callAqua(command: "list_shortcuts", payload: payload, timeout: 15),
           let ok = response["ok"] as? Bool {
            if ok, let shortcuts = response["shortcuts"] as? [String] {
                return shortcuts.isEmpty ? "No shortcuts found" : shortcuts.joined(separator: "\n")
            } else if let error = response["error"] as? String {
                return "Error listing shortcuts: \(error)"
            }
        }

        let result = runProcess(launchPath: "/usr/bin/shortcuts", arguments: ["list"], timeout: 15)
        if result.exitCode != 0 {
            let error = (result.stderr.isEmpty ? result.stdout : result.stderr)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return "Error listing shortcuts: \(error.isEmpty ? "shortcuts failed" : error)"
        }
        let names = result.stdout.components(separatedBy: .newlines).filter { !$0.isEmpty }
        return names.isEmpty ? "No shortcuts found" : names.prefix(100).joined(separator: "\n")
    }

    /// Run an exact Shortcut name without shell interpolation.
    func runShortcut(name: String, input: String?, timeout: Int = 60) -> String {
        let shortcutName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        if shortcutName.isEmpty || shortcutName.count > 255 || shortcutName.contains("\0") {
            return "Error: invalid shortcut name"
        }

        var payload: [String: Any] = ["name": shortcutName, "timeout": timeout]
        if let input, !input.isEmpty {
            guard input.utf8.count <= 100_000 else { return "Error: shortcut input is too large" }
            payload["input"] = input
        }
        if let response = callAqua(command: "run_shortcut", payload: payload, timeout: TimeInterval(timeout)),
           let ok = response["ok"] as? Bool {
            if ok, let output = response["output"] as? String {
                return output.isEmpty ? "done" : String(output.prefix(20_000))
            } else if let error = response["error"] as? String {
                return "Error running shortcut: \(error)"
            }
        }

        var arguments = ["run", shortcutName]
        var standardInput: Data?
        if let input, !input.isEmpty {
            guard input.utf8.count <= 100_000 else { return "Error: shortcut input is too large" }
            arguments.append(contentsOf: ["-i", "-"])
            standardInput = input.data(using: .utf8)
        }
        let result = runProcess(
            launchPath: "/usr/bin/shortcuts",
            arguments: arguments,
            timeout: TimeInterval(timeout),
            standardInput: standardInput
        )
        if result.exitCode != 0 {
            let error = (result.stderr.isEmpty ? result.stdout : result.stderr)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return "Error running shortcut: \(error.isEmpty ? "shortcuts failed" : error)"
        }
        let output = result.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        return output.isEmpty ? "done" : String(output.prefix(20_000))
    }

    /// Enumerate supported text files under a jailed path and summarize them.
    func indexDocuments(path: String) -> String {
        guard !path.isEmpty, let jailed = jailPath(path) else {
            return "Error: path '\(path)' is outside allowed roots"
        }
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: jailed, isDirectory: &isDirectory) else {
            return "Error: \(jailed) does not exist"
        }

        // Build the persistent grounded code index — real semantic recall,
        // not just enumeration. Falls back to the enumeration summary when
        // the CLI is unavailable.
        if let binary = badappleBinaryPath() {
            let result = runProcess(launchPath: binary, arguments: ["index", jailed], timeout: 180)
            if result.exitCode == 0, !result.stdout.isEmpty {
                return "Indexed \(jailed) into the semantic code index.\n" + result.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }

        let files = secureTextFiles(at: jailed, maximum: 2_000)
        if files.isEmpty { return "No supported text files found under \(jailed)" }
        var totalBytes = 0
        for url in files {
            totalBytes += (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        }
        let sample = files.prefix(20).map(\.path).joined(separator: "\n")
        let truncated = files.count == 2_000 ? " (enumeration limit reached)" : ""
        return "Indexed \(files.count) text files totaling \(totalBytes) bytes from \(jailed)\(truncated)\n\(sample)"
    }

    /// Read-only case-insensitive search limited to Documents and workspace.
    func searchNotes(query: String) -> String {
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines)
        if needle.isEmpty { return "Error: no search query provided" }
        if needle.count > 500 || needle.contains("\0") { return "Error: invalid search query" }

        var roots: [String] = []
        let documents = NSHomeDirectory() + "/Documents"
        if let jailedDocuments = jailPath(documents), FileManager.default.fileExists(atPath: jailedDocuments) {
            roots.append(jailedDocuments)
        }
        if let workspace, let jailedWorkspace = jailPath(workspace), !roots.contains(jailedWorkspace),
           FileManager.default.fileExists(atPath: jailedWorkspace) {
            roots.append(jailedWorkspace)
        }
        if roots.isEmpty { return "No searchable Documents directory or workspace found" }

        var matches: [String] = []
        for root in roots {
            for url in secureTextFiles(at: root, maximum: 1_000) {
                guard matches.count < 20,
                      let size = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize,
                      size <= 2_000_000,
                      let text = try? String(contentsOf: url, encoding: .utf8) else { continue }
                for (offset, line) in text.components(separatedBy: .newlines).enumerated()
                    where line.localizedCaseInsensitiveContains(needle) {
                    let excerpt = String(line.trimmingCharacters(in: .whitespaces).prefix(500))
                    matches.append("\(url.path):\(offset + 1): \(excerpt)")
                    if matches.count == 20 { break }
                }
            }
            if matches.count == 20 { break }
        }
        return matches.isEmpty ? "No relevant notes found." : matches.joined(separator: "\n")
    }

    func readWorkingMemory(limit: Int) -> String {
        guard let jailed = jailPath(workingMemoryPath) else {
            return "Error: working memory path is outside allowed roots"
        }
        guard FileManager.default.fileExists(atPath: jailed) else { return "Working memory is empty." }
        let text: String
        do {
            text = try String(contentsOfFile: jailed, encoding: .utf8)
        } catch {
            return "Error: could not read working memory: \(error.localizedDescription)"
        }
        if text.isEmpty { return "Working memory is empty." }
        return text.count > limit ? String(text.prefix(limit)) + "\n... (truncated)" : text
    }

    func writeWorkingMemory(content: String, mode: String) -> String {
        guard content.utf8.count <= 1_000_000 else { return "Error: working memory content is too large" }
        guard mode == "replace" || mode == "append" else {
            return "Error: mode must be 'replace' or 'append'"
        }
        guard let jailed = jailPath(workingMemoryPath) else {
            return "Error: working memory path is outside allowed roots"
        }
        let url = URL(fileURLWithPath: jailed)
        do {
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            var output = content
            if mode == "append", FileManager.default.fileExists(atPath: jailed) {
                let existing = try String(contentsOf: url, encoding: .utf8)
                output = existing + (existing.isEmpty || content.isEmpty ? "" : "\n") + content
            }
            try output.write(to: url, atomically: true, encoding: .utf8)
            return "Working memory \(mode == "append" ? "updated" : "written") (\(output.count) characters)."
        } catch {
            return "Error writing working memory: \(error.localizedDescription)"
        }
    }

    func clearWorkingMemory() -> String {
        guard let jailed = jailPath(workingMemoryPath) else {
            return "Error: working memory path is outside allowed roots"
        }
        do {
            if FileManager.default.fileExists(atPath: jailed) {
                try FileManager.default.removeItem(atPath: jailed)
            }
            return "Working memory cleared."
        } catch {
            return "Error clearing working memory: \(error.localizedDescription)"
        }
    }

    /// Native process and host information, with no shell or Python dependency.
    func runtimeStatus() -> String {
        let info = ProcessInfo.processInfo
        let uptime = max(0, info.systemUptime)
        let workspaceValue = workspace ?? "(not set)"
        return [
            "status: ready",
            "process_id: \(info.processIdentifier)",
            "process_name: \(info.processName)",
            "host: \(info.hostName)",
            "operating_system: \(info.operatingSystemVersionString)",
            "processor_count: \(info.processorCount)",
            "active_processor_count: \(info.activeProcessorCount)",
            "physical_memory_bytes: \(info.physicalMemory)",
            "system_uptime_seconds: \(Int(uptime))",
            "process_uptime_seconds: \(Int(max(0, Date().timeIntervalSince(startedAt))))",
            "thermal_state: \(thermalStateDescription(info.thermalState))",
            "low_power_mode: \(info.isLowPowerModeEnabled)",
            "workspace: \(workspaceValue)",
        ].joined(separator: "\n")
    }

    /// Read the organism's own recent history: audit-ledger events, IFY
    /// watchdog findings, or learned strategy memory. The sources live
    /// outside the path jail (/var/lib, ~/.bad_apple) so this read-only,
    /// bounded view is the sanctioned way for the model to see its own past.
    func selfHistory(source: String, limit: Int, filter: String?, maxChars: Int) -> String {
        let include = source.lowercased()
        let wantLedger = include == "all" || include == "ledger"
        let wantIfy = include == "all" || include == "ify"
        let wantStrategies = include == "all" || include == "strategies"
        guard wantLedger || wantIfy || wantStrategies else {
            return "Error: unknown source '\(source)' — use ledger, ify, strategies, or all"
        }
        var sections: [String] = []
        if wantLedger {
            sections.append(tailJsonlFile(
                "/var/lib/bad_apple/ledger.jsonl",
                limit: limit, filter: filter, label: "ledger",
                skipStatusPolls: true,
                keepStatusPolls: filter?.lowercased().contains("runtime status") ?? false
            ))
            sections.append(recentLearningSummary())
        }
        if wantIfy {
            // Findings from previous days are history, not active alarms.
            // Showing old rate_spike lines as current makes the model report
            // phantom spikes; keep the default window to the last 24 hours
            // and state how many older findings were hidden.
            sections.append(tailJsonlFile(
                NSHomeDirectory() + "/.bad_apple/ify/findings.jsonl",
                limit: limit, filter: filter, label: "ify findings",
                maxAgeSeconds: 24 * 3600
            ))
        }
        if wantStrategies, let binary = badappleBinaryPath() {
            let r = runProcess(launchPath: binary, arguments: ["strategy", "list"], timeout: 10)
            var lines = r.stdout.split(separator: "\n").map(String.init)
            if let filter, !filter.isEmpty {
                lines = lines.filter { $0.localizedCaseInsensitiveContains(filter) }
            }
            let tail = lines.suffix(limit)
            sections.append(
                "== strategies ==\n" + (tail.isEmpty ? "(none)" : tail.joined(separator: "\n"))
            )
        }
        let out = sections.joined(separator: "\n\n")
        return out.isEmpty ? "no history available" : String(out.prefix(maxChars))
    }

    /// Last `limit` lines of a JSONL file, optionally substring-filtered, each
    /// compacted to `HH:mm:ss type: detail` for prompt-sized consumption.
    private func tailJsonlFile(
        _ path: String, limit: Int, filter: String?, label: String,
        skipStatusPolls: Bool = false, keepStatusPolls: Bool = false,
        maxAgeSeconds: TimeInterval? = nil
    ) -> String {
        // Read only the tail of the file — the ledger grows unboundedly and a
        // full read would scale with history instead of with `limit`.
        let tailBytes = 512 * 1024
        var text = ""
        if let fh = try? FileHandle(forReadingFrom: URL(fileURLWithPath: path)) {
            defer { try? fh.close() }
            let size = (try? fh.seekToEnd()) ?? 0
            let offset = size > UInt64(tailBytes) ? size - UInt64(tailBytes) : 0
            try? fh.seek(toOffset: offset)
            let data = fh.readDataToEndOfFile()
            text = String(data: data, encoding: .utf8) ?? ""
            // Drop the first partial line when we sliced mid-record.
            if offset > 0, let nl = text.firstIndex(of: "\n") {
                text = String(text[text.index(after: nl)...])
            }
        }
        guard !text.isEmpty else {
            return "== \(label) ==\n(unavailable)"
        }
        var lines = text.split(separator: "\n", omittingEmptySubsequences: true).map(String.init)
        if skipStatusPolls && !keepStatusPolls {
            let pollPrompts: Set<String> = ["runtime status", "health status", "bad apple status"]
            lines = lines.filter { line in
                guard let data = line.data(using: .utf8),
                      let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                      (obj["type"] as? String) == "meta_command",
                      let fields = obj["data"] as? [String: Any],
                      let prompt = (fields["prompt"] as? String)?
                        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                else { return true }
                return !pollPrompts.contains(prompt)
            }
        }
        if let filter, !filter.isEmpty {
            lines = lines.filter { $0.localizedCaseInsensitiveContains(filter) }
        }
        var suppressedOlder = 0
        if let maxAgeSeconds {
            let cutoff = Date().timeIntervalSince1970 - maxAgeSeconds
            let kept = lines.filter { line in
                guard let data = line.data(using: .utf8),
                      let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                      let ts = obj["ts"] as? Double
                else { return true }
                return ts >= cutoff
            }
            suppressedOlder = lines.count - kept.count
            lines = kept
        }
        let tail = lines.suffix(limit).map(compactJsonlLine)
        var out = "== \(label) ==\n" + (tail.isEmpty ? "(none)" : tail.joined(separator: "\n"))
        if suppressedOlder > 0 {
            out += "\n(\(suppressedOlder) older finding(s) suppressed — none newer than 24h)"
        }
        return out
    }

    /// Compact summary of the newest nightly-learning events from the ledger:
    /// dream dataset curation, adapter adoption, application to the running
    /// brain, and rejection. The model otherwise cannot tell "I learned last
    /// night" from an empty meta-command tail.
    private func recentLearningSummary() -> String {
        let path = "/var/lib/bad_apple/ledger.jsonl"
        let tailBytes = 2 * 1024 * 1024
        var text = ""
        if let fh = try? FileHandle(forReadingFrom: URL(fileURLWithPath: path)) {
            defer { try? fh.close() }
            let size = (try? fh.seekToEnd()) ?? 0
            let offset = size > UInt64(tailBytes) ? size - UInt64(tailBytes) : 0
            try? fh.seek(toOffset: offset)
            let data = fh.readDataToEndOfFile()
            text = String(data: data, encoding: .utf8) ?? ""
            if offset > 0, let nl = text.firstIndex(of: "\n") {
                text = String(text[text.index(after: nl)...])
            }
        }
        guard !text.isEmpty else { return "== learning ==\n(unavailable)" }
        var adopted: (line: Int, stamp: String, data: [String: Any])?
        var applied: (line: Int, stamp: String)?
        var rejected: (line: Int, stamp: String, data: [String: Any])?
        var dataset: (line: Int, stamp: String, data: [String: Any])?
        let lines = text.split(separator: "\n", omittingEmptySubsequences: true)
        for (i, sub) in lines.enumerated() {
            guard let data = sub.data(using: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let type = obj["type"] as? String,
                  let fields = obj["data"] as? [String: Any]
            else { continue }
            let stamp = (obj["ts"] as? String) ?? ""
            switch type {
            case "dream_adopted": adopted = (i, stamp, fields)
            case "dream_applied": applied = (i, stamp)
            case "dream_rejected": rejected = (i, stamp, fields)
            case "dream_dataset": dataset = (i, stamp, fields)
            default: break
            }
        }
        var parts: [String] = ["== learning =="]
        if let adopted {
            let rows = adopted.data["rows"] ?? "?"
            let iters = adopted.data["iters"] ?? "?"
            let val = (adopted.data["val_loss"] as? String) ?? "?"
            let amend = (adopted.data["amendment"] as? String) ?? "?"
            parts.append("last dream adopted \(adopted.stamp): rows \(rows), iters \(iters), val_loss \(val), amendment \(amend)")
            if applied == nil || applied!.line < adopted.line {
                parts.append("staged in lora_adapters/dream — not yet applied to the running brain (loads on next model load)")
            } else {
                parts.append("applied to the running brain at \(applied!.stamp)")
            }
        } else {
            parts.append("no dream adapter adopted in the recent ledger")
        }
        if let dataset {
            let rows = dataset.data["rows"] ?? "?"
            let skipped = dataset.data["skipped"] ?? "?"
            parts.append("last dream dataset \(dataset.stamp): rows \(rows), skipped \(skipped)")
        }
        if let rejected {
            let reason = (rejected.data["reason"] as? String) ?? "?"
            parts.append("last dream rejected \(rejected.stamp): \(reason)")
        }
        let hasWeights = FileManager.default.fileExists(atPath: "/var/lib/bad_apple/lora_adapters/dream/adapters.safetensors")
        parts.append("adapter weights present: \(hasWeights ? "yes" : "no")")
        return parts.joined(separator: "\n")
    }

    private func compactJsonlLine(_ line: String) -> String {
        guard let data = line.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return String(line.prefix(160)) }
        var stamp = ""
        if let ts = obj["ts"] as? Double {
            let d = Date(timeIntervalSince1970: ts)
            let fmt = DateFormatter()
            fmt.dateFormat = "MM-dd HH:mm:ss"
            stamp = fmt.string(from: d) + " "
        }
        let type = (obj["type"] as? String) ?? (obj["rule"] as? String) ?? "?"
        // Ledger events nest their payload under `data`; findings are flat.
        let flat: [String: Any] = (obj["data"] as? [String: Any]) ?? obj
        var detail = ""
        for key in ["error", "detail", "summary", "observed", "prompt", "text",
                    "tool", "name", "action", "path", "reason", "amendment", "id"] {
            if let v = flat[key] as? String, !v.isEmpty {
                detail = v
                break
            }
        }
        if detail.isEmpty, let rows = flat["rows"] {
            detail = "rows=\(rows)"
        }
        return String("\(stamp)\(type): \(detail)".prefix(200))
    }

    /// Read-only machine inventory via bounded subprocesses — hardware model,
    /// storage, power, top processes, recent log errors, thermal percept.
    /// Hardware identifiers (serial, UUIDs) are stripped before output.
    func systemInventory(section: String, maxChars: Int) -> String {
        let s = section.lowercased()
        let known = ["hardware", "storage", "power", "processes", "logs", "thermal", "all"]
        guard known.contains(s) else {
            return "Error: unknown section '\(section)' — use \(known.joined(separator: ", "))"
        }
        var parts: [String] = []
        if s == "all" || s == "hardware" {
            var out = runProcess(
                launchPath: "/usr/sbin/system_profiler",
                arguments: ["SPHardwareDataType", "SPDisplaysDataType", "-detailLevel", "mini"],
                timeout: 20
            ).stdout
            // Strip machine identifiers — the model needs model/chip, not serials.
            out = out.components(separatedBy: "\n")
                .filter { line in
                    !["Serial Number", "Hardware UUID", "Provisioning UDID", "Activation Lock"]
                        .contains(where: { line.contains($0) })
                }
                .joined(separator: "\n")
            parts.append("== hardware ==\n" + String(out.prefix(2000)))
        }
        if s == "all" || s == "storage" {
            let out = runProcess(
                launchPath: "/bin/df",
                arguments: ["-h", "/", "/System/Volumes/Data"],
                timeout: 10
            ).stdout
            parts.append("== storage ==\n" + String(out.prefix(800)))
        }
        if s == "all" || s == "power" {
            let batt = runProcess(launchPath: "/usr/bin/pmset", arguments: ["-g", "batt"], timeout: 10).stdout
            let therm = runProcess(launchPath: "/usr/bin/pmset", arguments: ["-g", "therm"], timeout: 10).stdout
            parts.append("== power ==\n" + String((batt + therm).prefix(1200)))
        }
        if s == "all" || s == "processes" {
            let out = runProcess(
                launchPath: "/bin/ps",
                arguments: ["-Aceo", "pcpu,pmem,comm", "-r"],
                timeout: 10
            ).stdout
            parts.append("== top processes (by cpu) ==\n" + String(out.prefix(1200)))
        }
        if s == "all" || s == "logs" {
            let out = runProcess(
                launchPath: "/usr/bin/log",
                arguments: ["show", "--last", "5m", "--style", "compact"],
                timeout: 20
            ).stdout
            let interesting = out.components(separatedBy: "\n")
                .filter { line in
                    ["error", "fault", "fail", "denied", "crash"]
                        .contains(where: { line.lowercased().contains($0) })
                }
                .suffix(30)
                .joined(separator: "\n")
            parts.append("== recent log errors (5m) ==\n" + (interesting.isEmpty ? "(none)" : interesting))
        }
        if s == "all" || s == "thermal" {
            let path = "/var/lib/bad_apple/thermal.json"
            let body = (try? String(contentsOfFile: path, encoding: .utf8)) ?? "(unavailable)"
            parts.append("== thermal ==\n" + body)
        }
        return String(parts.joined(separator: "\n\n").prefix(maxChars))
    }

    /// Self-model: enumerate senses, memory stores, integrity layer, and the
    /// tool surface from live filesystem/socket state — so the model reports
    /// what it actually has, not what it guesses.
    func capabilitiesReport() -> String {
        let home = NSHomeDirectory()
        let fm = FileManager.default
        func exists(_ p: String) -> Bool { fm.fileExists(atPath: p) }
        func freshness(_ p: String, liveWithin: TimeInterval) -> String {
            guard let attr = try? fm.attributesOfItem(atPath: p),
                  let mtime = attr[.modificationDate] as? Date else { return "absent" }
            let age = Date().timeIntervalSince(mtime)
            if age < liveWithin { return "live (\(Int(age))s old)" }
            return "stale (\(Int(age / 60))m old)"
        }

        var out: [String] = ["== senses =="]
        out.append("hearing (ambient ears): \(freshness(home + "/.bad_apple/ambient_heard.json", liveWithin: 600))")
        out.append("thermal sense: \(freshness("/var/lib/bad_apple/thermal.json", liveWithin: 300))")
        out.append("vision: screen_capture tool" + (visionProvider != nil
            ? " + image-description model" : " (no vision model loaded — describe_image unavailable)"))
        out.append("speech (TTS): \(exists("/tmp/badapple_tts.sock") ? "live" : "offline")")
        // ASR backend — whisper activates when a runner exists
        // (BADAPPLE_WHISPER_BIN or ~/.bad_apple/whisper/run.sh); otherwise
        // Apple's on-device recognizer. Mirrors BadAppleASR.whisperRunner.
        let envRunner = ProcessInfo.processInfo.environment["BADAPPLE_WHISPER_BIN"]
        let whisperPresent = (envRunner.map { fm.isExecutableFile(atPath: $0) } ?? false)
            || fm.isExecutableFile(atPath: home + "/.bad_apple/whisper/run.sh")
        out.append("ASR backend: \(whisperPresent ? "whisper (runner present)" : "apple-speech (on-device)")")

        out.append("== memory ==")
        out.append("conversation ledger: \(exists("/var/lib/bad_apple/ledger.jsonl") ? "present" : "absent")")
        out.append("semantic index: \(exists("/var/lib/bad_apple/grounded_index") ? "present" : "absent")")
        out.append("strategy memory: \(exists(home + "/.bad_apple/strategies.redb") ? "present" : "absent")")
        out.append("working memory: \(exists(home + "/.bad_apple/working_memory.txt") ? "present" : "empty")")
        out.append("watchdog findings: \(freshness(home + "/.bad_apple/ify/findings.jsonl", liveWithin: 86400))")
        out.append("human layer: \(exists(home + "/.bad_apple/human/state.json") ? "present" : "empty")")
        let humanSnapshot = humanLayer.snapshot()
        out.append("people remembered: \(humanSnapshot.people.count), conversation threads: \(humanSnapshot.conversationThreads.count)")

        out.append("== integrity ==")
        out.append("sovereign checkpoint: \(freshness("/var/lib/bad_apple/ledger.sovereign.checkpoint.json", liveWithin: 129_600))")
        out.append("platform snapshots: \(exists("/var/lib/bad_apple/.respawn") ? "versioned" : "not initialized")")
        out.append("learned-state snapshots: \(exists(home + "/.bad_apple/.respawn") ? "versioned" : "not initialized")")
        out.append("identity (Secure Enclave): \(exists("/var/run/badapple/identity.sock") ? "live" : "offline")")

        out.append("== learning ==")
        out.append("dream adapter (nightly, weight-level): \(exists("/var/lib/bad_apple/lora_adapters/dream/adapters.safetensors") ? "trained + applied" : "not yet trained")")
        out.append("dream rollback adapter: \(exists("/var/lib/bad_apple/lora_adapters/dream-prev/adapters.safetensors") ? "present" : "absent")")
        out.append("user-trainable adapters: lora_add_example, lora_train, lora_adapters, lora_generate")

        let toolNames = BadAppleToolRouter().allTools().map(\.name).sorted()
        out.append("== tools (\(toolNames.count)) ==\n" + toolNames.joined(separator: ", "))

        out.append("== state ==")
        out.append("kill switch: \(BadAppleEngine.shared.killed ? "ENGAGED" : "off")")
        return out.joined(separator: "\n")
    }

    /// Describe an image file using the vision provider closure, or return a
    /// placeholder when no vision engine is attached.
    func describeImage(path: String, prompt: String) async -> String {
        let trimmedPath = path.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmedPath.isEmpty { return "Error: no image path provided" }
        guard let jailed = jailPath(trimmedPath) else {
            return "Error: path '\(trimmedPath)' is outside allowed roots"
        }
        var isDir: ObjCBool = false
        if !FileManager.default.fileExists(atPath: jailed, isDirectory: &isDir) {
            return "Error: \(jailed) does not exist"
        }
        if isDir.boolValue {
            return "Error: \(jailed) is a directory, not a file"
        }
        if let provider = visionProvider {
            return await provider(jailed, prompt)
        }
        return "Vision engine is not available. Install or enable the vision model to describe images."
    }

    /// Generate an image from a prompt using the local `mflux-generate-flux2`
    /// binary. Returns the path to the generated PNG or an error string.
    func generateImage(prompt: String, width: Int, height: Int, steps: Int) -> String {
        guard !prompt.isEmpty else { return "Error: prompt is required" }
        let dataDir = ProcessInfo.processInfo.environment["BADAPPLE_DATA_DIR"] ?? "/var/lib/bad_apple"
        let outDir = (dataDir as NSString).appendingPathComponent("generated_images")
        try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)

        let model = ProcessInfo.processInfo.environment["BADAPPLE_IMAGE_MODEL"] ?? "flux2-klein-4b"
        let seed = Int.random(in: 0...1_000_000_000)
        let output = (outDir as NSString).appendingPathComponent("badapple_gen_\(seed).png")

        // Search for the mflux binary in trusted locations only. Do not honour
        // BADAPPLE_MFLUX_PATH, since an arbitrary path could point to malware.
        let candidates = [
            "/usr/local/bin/mflux-generate-flux2",
            "/opt/homebrew/bin/mflux-generate-flux2",
            "\(NSHomeDirectory())/.local/bin/mflux-generate-flux2",
        ]
        let fm = FileManager.default
        guard let exe = candidates.first(where: { fm.isExecutableFile(atPath: $0) }) else {
            return "Error: mflux-generate-flux2 not found. Install mflux with `pip install mflux` to enable image generation."
        }

        let task = Process()
        task.executableURL = URL(fileURLWithPath: exe)
        task.arguments = [
            "--model", model,
            "--prompt", prompt,
            "--output", output,
            "--width", String(width),
            "--height", String(height),
            "--steps", String(steps),
            "--quantize", "4",
            "--no-metadata",
            "--low-ram",
            "--seed", String(seed),
        ]
        let pipe = Pipe()
        task.standardOutput = pipe
        task.standardError = pipe
        do {
            try task.run()
            task.waitUntilExit()
            if task.terminationStatus != 0 {
                let data = pipe.fileHandleForReading.readDataToEndOfFile()
                let err = String(data: data, encoding: .utf8) ?? "unknown error"
                return "Image generation failed:\n\(err)"
            }
            if fm.fileExists(atPath: output) {
                return "Generated image: \(output)"
            }
            return "Image generation completed but output file was not found."
        } catch {
            return "Image generation error: \(error.localizedDescription)"
        }
    }

    /// Translate text between languages. The LLM handles translation natively,
    /// so this returns a placeholder directing the model to perform it.
    func translateText(text: String, targetLanguage: String, sourceLanguage: String) -> String {
        if text.isEmpty { return "Error: no text provided" }
        if targetLanguage.isEmpty { return "Error: no target language provided" }
        return "Translation requires the model to handle this."
    }

    /// Consolidate working memory by deduplicating lines and returning a summary.
    func consolidateMemory() -> String {
        guard let jailed = jailPath(workingMemoryPath) else {
            return "Error: working memory path is outside allowed roots"
        }
        guard FileManager.default.fileExists(atPath: jailed) else {
            return "Working memory is empty. Nothing to consolidate."
        }
        guard let text = try? String(contentsOfFile: jailed, encoding: .utf8) else {
            return "Error: could not read working memory"
        }
        if text.isEmpty { return "Working memory is empty. Nothing to consolidate." }

        let lines = text.components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        var seen = Set<String>()
        var deduped: [String] = []
        for line in lines {
            let low = line.lowercased()
            if !seen.contains(low) {
                seen.insert(low)
                deduped.append(line)
            }
        }
        let output = deduped.joined(separator: "\n")
        do {
            try output.write(toFile: jailed, atomically: true, encoding: .utf8)
        } catch {
            return "Error writing consolidated memory: \(error.localizedDescription)"
        }
        let removed = lines.count - deduped.count
        return "Consolidated working memory: \(deduped.count) unique facts (\(removed) duplicates removed)."
    }

    /// Return the current workspace path and a brief summary.
    func workspaceStatus() -> String {
        if let ws = workspace, !ws.isEmpty {
            var isDir: ObjCBool = false
            if FileManager.default.fileExists(atPath: ws, isDirectory: &isDir) {
                return "Workspace: \(ws)\nType: \(isDir.boolValue ? "directory" : "file")"
            }
            return "Workspace: \(ws) (not found on disk)"
        }
        return "No workspace set."
    }

    /// Read a document file (txt, md, pdf, docx) with size limits.
    func readDocument(path: String, maxChars: Int) -> String {
        let trimmedPath = path.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmedPath.isEmpty { return "Error: no document path provided" }
        guard let jailed = jailPath(trimmedPath) else {
            return "Error: path '\(trimmedPath)' is outside allowed roots"
        }
        var isDir: ObjCBool = false
        if !FileManager.default.fileExists(atPath: jailed, isDirectory: &isDir) {
            return "Error: \(jailed) does not exist"
        }
        if isDir.boolValue {
            return "Error: \(jailed) is a directory, not a file"
        }

        let ext = (jailed as NSString).pathExtension.lowercased()
        var text: String

        switch ext {
        case "pdf":
            text = extractPDFText(path: jailed)
        case "docx":
            text = extractDOCXText(path: jailed)
        case "rtf":
            text = extractRTFText(path: jailed)
        case "txt", "md", "markdown", "json", "xml", "csv", "yaml", "yml", "log", "swift", "rs", "py", "sh", "js", "ts", "html", "css":
            guard let data = readBounded(path: jailed, maxBytes: maxChars * 4 + 1) else {
                return "Error: could not read \(jailed)"
            }
            text = String(data: data, encoding: .utf8)
                ?? String(data: data, encoding: .isoLatin1)
                ?? ""
        default:
            guard let data = readBounded(path: jailed, maxBytes: maxChars * 4 + 1) else {
                return "Error: could not read \(jailed)"
            }
            text = String(data: data, encoding: .utf8)
                ?? String(data: data, encoding: .isoLatin1)
                ?? ""
        }

        if text.isEmpty {
            return "Error: could not extract text from \(jailed)"
        }
        if text.count > maxChars {
            return String(text.prefix(maxChars)) + "\n... (\(text.count) characters total)"
        }
        return text
    }

    /// Extract text from a PDF using PDFKit (built into macOS).
    private func extractPDFText(path: String) -> String {
        // Use NSClassFromString to avoid a hard import dependency at build time;
        // PDFKit is always available on macOS but not all build contexts link it.
        guard let pdfDocClass = NSClassFromString("PDFDocument") as? NSObject.Type else {
            return "Error: PDFKit is not available on this system"
        }
        let url = URL(fileURLWithPath: path)
        let selector = NSSelectorFromString("initWithURL:")
        guard pdfDocClass.responds(to: selector) else {
            return "Error: PDFDocument does not respond to initWithURL:"
        }
        let doc = pdfDocClass.perform(selector, with: url)?.takeUnretainedValue() as? NSObject
        guard let doc = doc else { return "Error: could not open PDF at \(path)" }
        // Check page count to verify it loaded.
        let countSel = NSSelectorFromString("pageCount")
        guard doc.responds(to: countSel) else {
            return "Error: PDFDocument does not respond to pageCount"
        }
        let pageCount = doc.perform(countSel)?.takeUnretainedValue() as? Int ?? 0
        if pageCount == 0 { return "Error: PDF has 0 pages or failed to load" }
        // Extract full text via `string` property.
        let stringSel = NSSelectorFromString("string")
        guard doc.responds(to: stringSel) else {
            return "Error: PDFDocument does not respond to string"
        }
        let text = doc.perform(stringSel)?.takeUnretainedValue() as? String ?? ""
        return text
    }

    /// Extract text from a .docx file by unzipping word/document.xml and
    /// stripping XML tags. Uses Foundation's NSData compression helpers.
    private func extractDOCXText(path: String) -> String {
        guard let data = FileManager.default.contents(atPath: path) else {
            return "Error: could not read \(path)"
        }
        // .docx is a ZIP archive. We need to extract word/document.xml.
        // Use Process with `unzip` as a fallback since Foundation doesn't
        // have a built-in ZIP reader on macOS without importing Compression.
        let tmpDir = NSTemporaryDirectory() + "badapple_docx_\(UUID().uuidString)"
        do {
            try FileManager.default.createDirectory(atPath: tmpDir, withIntermediateDirectories: true)
        } catch {
            return "Error: could not create temp dir for DOCX extraction"
        }
        defer { try? FileManager.default.removeItem(atPath: tmpDir) }

        // Write the docx to a temp file and unzip it.
        let zipPath = tmpDir + "/input.docx"
        do {
            try data.write(to: URL(fileURLWithPath: zipPath))
        } catch {
            return "Error: could not write temp docx file"
        }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/unzip")
        process.arguments = ["-o", "-q", zipPath, "word/document.xml", "-d", tmpDir]
        do {
            try process.run()
            process.waitUntilExit()
        } catch {
            return "Error: unzip failed: \(error.localizedDescription)"
        }

        let xmlPath = tmpDir + "/word/document.xml"
        guard let xmlData = FileManager.default.contents(atPath: xmlPath),
              let xml = String(data: xmlData, encoding: .utf8) else {
            return "Error: could not extract word/document.xml from DOCX"
        }

        // Strip XML tags, preserving paragraph breaks.
        var text = xml
        // Convert paragraph and break tags to newlines.
        text = text.replacingOccurrences(of: "</w:p>", with: "\n")
        text = text.replacingOccurrences(of: "<w:br/>", with: "\n")
        text = text.replacingOccurrences(of: "<w:tab/>", with: "\t")
        // Remove all remaining XML tags.
        while let range = text.range(of: "<[^>]+>", options: .regularExpression) {
            text.removeSubrange(range)
        }
        // Decode XML entities.
        text = text.replacingOccurrences(of: "&amp;", with: "&")
        text = text.replacingOccurrences(of: "&lt;", with: "<")
        text = text.replacingOccurrences(of: "&gt;", with: ">")
        text = text.replacingOccurrences(of: "&quot;", with: "\"")
        text = text.replacingOccurrences(of: "&apos;", with: "'")
        // Collapse excessive blank lines.
        while text.contains("\n\n\n") {
            text = text.replacingOccurrences(of: "\n\n\n", with: "\n\n")
        }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Extract text from an RTF file using NSAttributedString.
    private func extractRTFText(path: String) -> String {
        guard let data = FileManager.default.contents(atPath: path) else {
            return "Error: could not read \(path)"
        }
        guard let attrStr = try? NSAttributedString(
            data: data,
            options: [.documentType: NSAttributedString.DocumentType.rtf],
            documentAttributes: nil
        ) else {
            return "Error: could not parse RTF at \(path)"
        }
        return attrStr.string
    }

    /// Search for files by name pattern in a directory using FileManager.
    func searchLocalFiles(pattern: String, path: String, timeout: Int = 15) -> String {
        if pattern.isEmpty { return "Error: no search pattern provided" }

        let resolvedPath: String
        if path.isEmpty || path == "~" {
            resolvedPath = NSHomeDirectory()
        } else {
            guard let jailed = jailPath(path) else {
                return "Error: path '\(path)' is outside allowed roots"
            }
            resolvedPath = jailed
        }

        var isDir: ObjCBool = false
        if !FileManager.default.fileExists(atPath: resolvedPath, isDirectory: &isDir) {
            return "Error: \(resolvedPath) does not exist"
        }
        if !isDir.boolValue {
            return "Error: \(resolvedPath) is not a directory"
        }

        let loweredPattern = pattern.lowercased()
        var matches: [String] = []
        let deadline = Date().addingTimeInterval(TimeInterval(timeout))
        let keys: [URLResourceKey] = [.isRegularFileKey, .isSymbolicLinkKey]
        guard let enumerator = FileManager.default.enumerator(
            at: URL(fileURLWithPath: resolvedPath),
            includingPropertiesForKeys: keys,
            options: [.skipsHiddenFiles, .skipsPackageDescendants],
            errorHandler: { _, _ in true }
        ) else { return "Error: could not enumerate \(resolvedPath)" }

        for case let url as URL in enumerator {
            if matches.count >= 50 { break }
            if Date() > deadline { break }
            let name = url.lastPathComponent.lowercased()
            if name.contains(loweredPattern) {
                matches.append(url.path)
            }
        }
        return matches.isEmpty ? "No files matching '\(pattern)' found." : matches.joined(separator: "\n")
    }

    /// Set the session seed for deterministic generation.
    func setSessionSeed(seed: String) -> String {
        let trimmed = seed.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return "Error: no session seed provided" }
        lock.lock()
        sessionSeed = trimmed
        lock.unlock()
        return "Session seed set to '\(trimmed)'."
    }

    /// Get the current session seed.
    func getSessionSeed() -> String {
        lock.lock()
        defer { lock.unlock() }
        if let seed = sessionSeed {
            return "Session seed: \(seed)"
        }
        return "No session seed set."
    }

    /// Run `git status` in the active workspace or the given path.
    func gitStatus(path: String) -> String {
        let dir: String
        if path.isEmpty {
            if let ws = workspace, !ws.isEmpty { dir = ws } else { return "No workspace set." }
        } else if let jailed = jailPath(path) {
            dir = jailed
        } else {
            return "Error: path '\(path)' is outside allowed roots"
        }
        let fm = FileManager.default
        if !fm.fileExists(atPath: (dir as NSString).appendingPathComponent(".git")) {
            return "No git repository found at \(dir)"
        }
        let result = runProcess(launchPath: "/usr/bin/git", arguments: ["-C", dir, "status", "--short"], timeout: 30)
        if result.exitCode == 0 {
            let out = result.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
            return out.isEmpty ? "Working tree clean." : out
        }
        return "Error: git status failed: \(result.stderr)"
    }

    /// Inspect the output firewall pattern counts and optional blocklist contents.
    func inspectOutputFirewall(showPatterns: String) -> String {
        let show = showPatterns.lowercased() == "true"
        let fm = FileManager.default
        let path = BadAppleOutputFirewall.blocklistPath
        let exists = fm.fileExists(atPath: path)

        if !exists, !isRunningCurious, BadAppleEngine.shared.curiousAutopilotLevel() != "off" {
            BadAppleEngine.shared.triggerCuriousAutopilot(reason: "output firewall blocklist missing")
        }

        let total = outputFirewall?.totalPatternCount() ?? 0
        let defaults = outputFirewall?.defaultPatternCount() ?? 0
        let blocklist = outputFirewall?.blocklistPatternCount() ?? 0

        var lines: [String] = [
            "Output firewall",
            "  blocklist path: \(path)",
            "  blocklist exists: \(exists)",
            "  total patterns: \(total)",
            "  built-in defaults: \(defaults)",
            "  blocklist patterns: \(blocklist)",
        ]

        if show {
            let contents = outputFirewall?.blocklistContents() ?? ""
            let patterns = contents
                .split(separator: "\n", omittingEmptySubsequences: true)
                .map { String($0).trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty && !$0.hasPrefix("#") }
            lines.append("  on-disk patterns:")
            for pattern in patterns {
                lines.append("    - \(pattern)")
            }
        }

        return lines.joined(separator: "\n")
    }

    /// Add or remove a pattern in the output firewall blocklist and reload.
    func updateOutputFirewall(pattern: String, action: String) -> String {
        let path = BadAppleOutputFirewall.blocklistPath
        let fm = FileManager.default

        let dir = (path as NSString).deletingLastPathComponent
        if !fm.fileExists(atPath: dir) {
            do {
                try fm.createDirectory(atPath: dir, withIntermediateDirectories: true, attributes: [FileAttributeKey.posixPermissions: 0o770])
            } catch {
                return "Error: cannot create blocklist directory: \(error.localizedDescription)"
            }
        }

        let action = action.lowercased()
        if action == "add" {
            var existing = (try? String(contentsOfFile: path, encoding: .utf8)) ?? ""
            let patterns = existing
                .split(separator: "\n", omittingEmptySubsequences: true)
                .map { String($0).trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty && !$0.hasPrefix("#") }
            if patterns.contains(pattern) {
                return "Pattern '\(pattern)' is already in the blocklist."
            }
            if !existing.isEmpty && !existing.hasSuffix("\n") {
                existing.append("\n")
            }
            existing.append(pattern + "\n")
            do {
                try existing.write(toFile: path, atomically: true, encoding: .utf8)
                outputFirewall?.reload()
                recompileOutputFirewall()
                return "Added pattern '\(pattern)' to the output firewall blocklist."
            } catch {
                return "Error: cannot write blocklist: \(error.localizedDescription)"
            }
        } else if action == "remove" {
            let contents = (try? String(contentsOfFile: path, encoding: .utf8)) ?? ""
            var lines = contents.split(separator: "\n", omittingEmptySubsequences: false).map { String($0) }
            let originalCount = lines.count
            lines.removeAll { line in
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                return !trimmed.hasPrefix("#") && trimmed == pattern
            }
            if lines.count == originalCount {
                return "Pattern '\(pattern)' was not found in the blocklist."
            }
            do {
                try lines.joined(separator: "\n").write(toFile: path, atomically: true, encoding: .utf8)
                outputFirewall?.reload()
                recompileOutputFirewall()
                return "Removed pattern '\(pattern)' from the output firewall blocklist."
            } catch {
                return "Error: cannot write blocklist: \(error.localizedDescription)"
            }
        }

        return "Error: unknown action '\(action)'"
    }

    /// Rebuild the compiled ANE output-firewall automaton after a
    /// blocklist change. Async and best-effort — until the artifact's
    /// fingerprint matches the live pattern set the firewall uses its
    /// software automaton, so a missing binary never opens a gap.
    private func recompileOutputFirewall() {
        DispatchQueue.global(qos: .utility).async {
            let fm = FileManager.default
            let candidates = [
                "/usr/local/bin/badapple",
                "/opt/homebrew/bin/badapple",
                fm.homeDirectoryForCurrentUser
                    .appendingPathComponent("bad_apple/target/release/badapple").path,
            ]
            guard let bin = candidates.first(where: { fm.isExecutableFile(atPath: $0) }) else {
                return
            }
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: bin)
            proc.arguments = ["firewall", "compile"]
            try? proc.run()
        }
    }

    /// Undo the most recent note or image generation.
    func undoLast(kind: String) -> String {
        let kind = kind.lowercased()
        if kind == "image" {
            let dir = "/var/lib/bad_apple/generated_images"
            let fm = FileManager.default
            guard let files = try? fm.contentsOfDirectory(atPath: dir) else {
                return "No generated images to undo."
            }
            let pngs = files
                .filter { $0.hasSuffix(".png") }
                .map { (dir as NSString).appendingPathComponent($0) }
                .compactMap { path -> (String, TimeInterval)? in
                    guard let attrs = try? fm.attributesOfItem(atPath: path),
                          let date = attrs[.modificationDate] as? Date else { return nil }
                    return (path, date.timeIntervalSince1970)
                }
                .sorted { $0.1 > $1.1 }
            guard let last = pngs.first?.0 else { return "No generated images to undo." }
            do {
                try fm.removeItem(atPath: last)
                return "Removed generated image: \(last)"
            } catch {
                return "Error removing image: \(error.localizedDescription)"
            }
        } else {
            let notesDir = NSHomeDirectory() + "/.bad_apple/notes"
            let fm = FileManager.default
            try? fm.createDirectory(atPath: notesDir, withIntermediateDirectories: true)
            guard let files = try? fm.contentsOfDirectory(atPath: notesDir) else {
                return "No notes to undo."
            }
            let candidates = files
                .map { (notesDir as NSString).appendingPathComponent($0) }
                .compactMap { path -> (String, TimeInterval)? in
                    guard let attrs = try? fm.attributesOfItem(atPath: path),
                          let date = attrs[.modificationDate] as? Date else { return nil }
                    return (path, date.timeIntervalSince1970)
                }
                .sorted { $0.1 > $1.1 }
            guard let last = candidates.first?.0 else { return "No notes to undo." }
            do {
                try fm.removeItem(atPath: last)
                return "Removed note: \(last)"
            } catch {
                return "Error removing note: \(error.localizedDescription)"
            }
        }
    }

    /// Derive a ranked list of actionable runtime repairs from the runtime health check.
    /// `safe` means the repair is bounded to user-owned files or user LaunchAgents and can
    /// be attempted automatically in `safe-apply` or `full` autopilot levels.
    private func deriveRuntimeRepairs(runtime: [String: Any], dataDir: String) -> [[String: Any]] {
        var repairs: [[String: Any]] = []
        if let exists = runtime["data_dir_exists"] as? Bool, !exists {
            repairs.append([
                "issue": "data_dir_missing",
                "safe": true,
                "command": "mkdir -p \(dataDir)",
                "why": "The Bad Apple data directory is missing; create it so notes, backups, and proposals have a home.",
            ])
        }
        if let exists = runtime["blocklist_exists"] as? Bool, !exists {
            repairs.append([
                "issue": "blocklist_missing",
                "safe": true,
                "command": "touch /var/lib/bad_apple/blocklist.txt",
                "why": "The output firewall blocklist is missing; create an empty file so the firewall stops reporting it absent.",
            ])
        }
        if let loaded = runtime["identity_agent_loaded"] as? Bool, !loaded {
            repairs.append([
                "issue": "identity_agent_not_loaded",
                "safe": true,
                "command": "launchctl bootstrap gui/\(getuid())/com.badapple.identity_agent \\(NSHomeDirectory())/Library/LaunchAgents/com.badapple.identity_agent.plist",
                "why": "The identity agent is not loaded; bootstrap it so SLICKS v2 hardware-rooted identity is available.",
            ])
        }
        if let loaded = runtime["dashboard_agent_loaded"] as? Bool, !loaded {
            repairs.append([
                "issue": "dashboard_agent_not_loaded",
                "safe": true,
                "command": "launchctl bootstrap gui/\(getuid())/com.badapple.dashboard \\(NSHomeDirectory())/Library/LaunchAgents/com.badapple.dashboard.plist",
                "why": "The dashboard agent is not loaded; bootstrap it so the web Control Center is available.",
            ])
        }
        if let loaded = runtime["tts_agent_loaded"] as? Bool, !loaded {
            repairs.append([
                "issue": "tts_agent_not_loaded",
                "safe": true,
                "command": "launchctl bootstrap gui/\(getuid())/com.badapple.tts \\(NSHomeDirectory())/Library/LaunchAgents/com.badapple.tts.plist",
                "why": "The TTS agent is not loaded; bootstrap it so spoken responses work.",
            ])
        }
        if let loaded = runtime["menubar_agent_loaded"] as? Bool, !loaded {
            repairs.append([
                "issue": "menubar_agent_not_loaded",
                "safe": true,
                "command": "launchctl bootstrap gui/\(getuid())/com.badapple.menubar \\(NSHomeDirectory())/Library/LaunchAgents/com.badapple.menubar.plist",
                "why": "The menu bar agent is not loaded; bootstrap it so the menu bar is available at login.",
            ])
        }
        if let installed = runtime["app_installed"] as? Bool, !installed {
            repairs.append([
                "issue": "app_not_installed",
                "safe": false,
                "command": "",
                "why": "The Bad Apple app bundle is not in /Applications; copy it from the package to /Applications and run the installer before launchd agents can be loaded.",
            ])
        }
        return repairs
    }

    /// Execute a bounded, allowlisted runtime repair. Unknown or unsafe issues are
    /// rejected. Returns the command output or an error message.
    private func repairRuntimeIssue(issue: String, target: String?) -> String {
        let uid = String(getuid())
        let home = NSHomeDirectory()
        let dataDir = ProcessInfo.processInfo.environment["BADAPPLE_DATA_DIR"] ?? home + "/.bad_apple"

        switch issue {
        case "data_dir_missing":
            do {
                try FileManager.default.createDirectory(
                    atPath: dataDir,
                    withIntermediateDirectories: true,
                    attributes: nil
                )
                return "Created \(dataDir)."
            } catch {
                return "Error: could not create \(dataDir): \(error.localizedDescription)" + causalExplanation("data_dir \(error.localizedDescription)")
            }
        case "blocklist_missing":
            let path = "/var/lib/bad_apple/blocklist.txt"
            let parent = (path as NSString).deletingLastPathComponent
            try? FileManager.default.createDirectory(atPath: parent, withIntermediateDirectories: true, attributes: nil)
            if FileManager.default.createFile(atPath: path, contents: Data(), attributes: nil) {
                return "Created \(path)."
            }
            return "Error: could not create \(path)." + causalExplanation("blocklist")
        case "identity_agent_not_loaded":
            let plist = home + "/Library/LaunchAgents/com.badapple.identity_agent.plist"
            let r = runProcess(launchPath: "/bin/launchctl", arguments: ["bootstrap", "gui/\(uid)", plist], timeout: 15)
            return r.exitCode == 0 ? "Loaded identity agent." : "Error: \(r.stdout + r.stderr)" + causalExplanation("identity \(r.stderr)")
        case "dashboard_agent_not_loaded":
            let plist = home + "/Library/LaunchAgents/com.badapple.dashboard.plist"
            let r = runProcess(launchPath: "/bin/launchctl", arguments: ["bootstrap", "gui/\(uid)", plist], timeout: 15)
            return r.exitCode == 0 ? "Loaded dashboard agent." : "Error: \(r.stdout + r.stderr)" + causalExplanation("dashboard \(r.stderr)")
        case "tts_agent_not_loaded":
            let plist = home + "/Library/LaunchAgents/com.badapple.tts.plist"
            let r = runProcess(launchPath: "/bin/launchctl", arguments: ["bootstrap", "gui/\(uid)", plist], timeout: 15)
            return r.exitCode == 0 ? "Loaded TTS agent." : "Error: \(r.stdout + r.stderr)" + causalExplanation("tts \(r.stderr)")
        case "menubar_agent_not_loaded":
            let plist = home + "/Library/LaunchAgents/com.badapple.menubar.plist"
            let r = runProcess(launchPath: "/bin/launchctl", arguments: ["bootstrap", "gui/\(uid)", plist], timeout: 15)
            return r.exitCode == 0 ? "Loaded menu bar agent." : "Error: \(r.stdout + r.stderr)" + causalExplanation("menubar \(r.stderr)")
        case "app_not_installed":
            return "Cannot auto-repair: install /Applications/Bad Apple.app manually (requires administrator privileges)."
        default:
            return "Error: unknown or unsupported runtime issue '\(issue)'." + causalExplanation(issue)
        }
    }

    /// Ask the causal graph why a repair failed, so the model sees the chain,
    /// not just the symptom. Silent when no primitive matches.
    private func causalExplanation(_ text: String) -> String {
        guard let binary = badappleBinaryPath() else { return "" }
        let r = runProcess(launchPath: binary, arguments: ["explain", text], timeout: 10)
        let out = r.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        guard r.exitCode == 0, !out.isEmpty, !out.hasPrefix("No causal primitive") else { return "" }
        return "\n\n" + out
    }

    /// Run the local cert suite and/or doctor diagnostic and return a JSON summary.
    func selfAudit(include: String) -> String {
        guard let binary = badappleBinaryPath() else {
            return "Error: badapple binary not found in an approved location"
        }

        let parts = include
            .lowercased()
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespaces) }
        let includeCert = parts.contains("all") || parts.contains("cert")
        let includeDoctor = parts.contains("all") || parts.contains("doctor")
        let includeRuntime = parts.contains("all") || parts.contains("runtime")

        var result: [String: Any] = [:]

        if includeCert {
            let r = runProcess(launchPath: binary, arguments: ["cert"], timeout: 60)
            // `badapple cert` exits non-zero when any check fails but still
            // prints the full JSON report on stdout — parse it either way so
            // a failed check reports real numbers, not "unknown / 0 checks".
            if let data = r.stdout.data(using: .utf8),
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               json["results"] != nil || json["status"] != nil {
                result["cert"] = json
            } else if r.exitCode != 0 {
                result["cert"] = ["ok": false, "error": r.stderr + r.stdout]
            } else {
                result["cert"] = ["ok": true, "text": r.stdout]
            }
        }

        if includeDoctor {
            let r = runProcess(launchPath: binary, arguments: ["--doctor"], timeout: 60)
            result["doctor"] = [
                "exit_code": r.exitCode,
                "output": (r.stdout + r.stderr).prefix(20_000),
            ]
        }

        if includeRuntime {
            var runtime: [String: Any] = [:]
            let appPath = "/Applications/Bad Apple.app"
            runtime["app_installed"] = FileManager.default.fileExists(atPath: appPath)
            let badappleRunning = runProcess(launchPath: "/bin/ps", arguments: ["-ef"], timeout: 5)
            runtime["badapple_engine_running"] = badappleRunning.stdout.contains("badapple-engine")
            runtime["badapple_dashboard_running"] = badappleRunning.stdout.contains("badapple-dashboard")
            let uid = String(getuid())
            let identityAgentRunning = runProcess(launchPath: "/bin/launchctl", arguments: ["print", "gui/\(uid)/com.badapple.identity_agent"], timeout: 5)
            runtime["identity_agent_loaded"] = identityAgentRunning.exitCode == 0
            let dashboardAgentRunning = runProcess(launchPath: "/bin/launchctl", arguments: ["print", "gui/\(uid)/com.badapple.dashboard"], timeout: 5)
            runtime["dashboard_agent_loaded"] = dashboardAgentRunning.exitCode == 0
            let ttsAgentRunning = runProcess(launchPath: "/bin/launchctl", arguments: ["print", "gui/\(uid)/com.badapple.tts"], timeout: 5)
            runtime["tts_agent_loaded"] = ttsAgentRunning.exitCode == 0
            let menubarAgentRunning = runProcess(launchPath: "/bin/launchctl", arguments: ["print", "gui/\(uid)/com.badapple.menubar"], timeout: 5)
            runtime["menubar_agent_loaded"] = menubarAgentRunning.exitCode == 0
            let dataDir = ProcessInfo.processInfo.environment["BADAPPLE_DATA_DIR"] ?? NSHomeDirectory() + "/.bad_apple"
            runtime["data_dir_exists"] = FileManager.default.fileExists(atPath: dataDir)
            runtime["blocklist_exists"] = FileManager.default.fileExists(atPath: "/var/lib/bad_apple/blocklist.txt")
            result["runtime"] = runtime
            result["repairs"] = deriveRuntimeRepairs(runtime: runtime, dataDir: dataDir)
        }

        // If this audit found real-world runtime repairs and we are not already
        // inside a Curious run, wake the autopilot loop so it acts on the event
        // rather than waiting for the next timer tick.
        if !isRunningCurious,
           let repairs = result["repairs"] as? [[String: Any]],
           !repairs.isEmpty,
           BadAppleEngine.shared.curiousAutopilotLevel() != "off" {
            let issues = repairs.compactMap { $0["issue"] as? String }.joined(separator: ", ")
            BadAppleEngine.shared.triggerCuriousAutopilot(reason: "self_audit repairs: \(issues)")
        }

        guard let data = try? JSONSerialization.data(withJSONObject: result, options: .prettyPrinted),
              let text = String(data: data, encoding: .utf8) else {
            return "Error: could not encode self-audit result"
        }
        return text
    }

    /// Run a bounded Curious self-improvement check and write a proposal note.
    /// This is the tool the Curious autopilot invokes so it can improve Bad Apple
    /// on its own without relying on the 7B model for multi-step planning.
    ///
    /// When `approved` is true (i.e. Autopilot is on), the tool will also apply the
    /// generated patch after backing up the original and verifying the replacement.
    /// Reads the ledger's council_deliberation/council_escalated events plus
    /// IFY findings and summarizes whether high-dissent votes that passed
    /// correlate with downstream anomalies. With sparse data it reports the
    /// sample size honestly instead of inventing a signal.
    private func councilCalibrationSummary() -> String {
        let ledgerPath = "/var/lib/bad_apple/ledger.jsonl"
        guard let text = try? String(contentsOfFile: ledgerPath, encoding: .utf8) else {
            return "council calibration: no ledger readable"
        }
        var deliberations = 0
        var escalations = 0
        var highDissentPassed = 0
        var dissentValues: [Double] = []
        var passedTools: [String: Int] = [:]
        for line in text.split(separator: "\n") {
            guard let raw = line.data(using: .utf8),
                  let e = try? JSONSerialization.jsonObject(with: raw) as? [String: Any],
                  let type = e["type"] as? String,
                  let d = e["data"] as? [String: Any]
            else { continue }
            if type == "council_escalated" { escalations += 1; continue }
            guard type == "council_deliberation",
                  (d["mode"] as? String) == "gate"
            else { continue }
            deliberations += 1
            let dissent = (d["dissent"] as? Double)
                ?? Double(d["dissent"] as? String ?? "")
                ?? 0
            dissentValues.append(dissent)
            if (d["decision"] as? String) == "approve" {
                if dissent > 0.35 { highDissentPassed += 1 }
                if let t = d["tool"] as? String {
                    passedTools[t, default: 0] += 1
                }
            }
        }
        var ifyFindings = 0
        let findingsPath = NSHomeDirectory() + "/.bad_apple/ify/findings.jsonl"
        if let ftext = try? String(contentsOfFile: findingsPath, encoding: .utf8) {
            ifyFindings = ftext.split(separator: "\n").filter { !$0.isEmpty }.count
        }
        let avg = dissentValues.isEmpty ? 0 : dissentValues.reduce(0, +) / Double(dissentValues.count)
        let maxD = dissentValues.max() ?? 0
        let toolList = passedTools.sorted { $0.value > $1.value }
            .map { "\($0.key)x\($0.value)" }.joined(separator: ", ")
        var lines = [
            "gate deliberations: \(deliberations) · escalated: \(escalations) · ify findings on file: \(ifyFindings)",
            "dissent: avg \(String(format: "%.3f", avg)) · max \(String(format: "%.3f", maxD)) · passed with dissent>0.35: \(highDissentPassed)",
        ]
        if !toolList.isEmpty { lines.append("approved tools: \(toolList)") }
        if deliberations < 30 {
            lines.append("sample too thin for dissent→outcome correlation (\(deliberations)/30) — keep collecting; revisit when deliberations accumulate")
        } else {
            lines.append("sample is large enough — correlate high-dissent approvals against ify findings timestamps and propose a threshold adjustment if they cluster")
        }
        return lines.joined(separator: "\n")
    }

    func curiousSelfImprove(include: String, approved: Bool = false) async -> String {
        isRunningCurious = true
        defer { isRunningCurious = false }

        // Try to find the Bad Apple repo by walking up from the running binary.
        let fallbackBase = projectRootFromBinary() ?? NSHomeDirectory()
        let base = workspace ?? fallbackBase

        let proposalsDir = NSHomeDirectory() + "/.bad_apple/notes/proposed_patches"
        let backupsDir = NSHomeDirectory() + "/.bad_apple/backups"
        do {
            try FileManager.default.createDirectory(
                atPath: proposalsDir,
                withIntermediateDirectories: true,
                attributes: nil
            )
            try FileManager.default.createDirectory(
                atPath: backupsDir,
                withIntermediateDirectories: true,
                attributes: nil
            )
        } catch {
            return "Error: could not create Curious directories: \(error.localizedDescription)"
        }

        let audit = selfAudit(include: include)
        let councilCalibration = councilCalibrationSummary()

        // Parse runtime repairs and attempt safe ones when the autopilot level allows.
        let level = loadAutopilotLevel()
        let shouldAttemptRepairs = level == "safe-apply" || level == "full"
        var repairs: [[String: Any]] = []
        var attemptedRepairs: [String] = []
        if let auditData = audit.data(using: .utf8),
           let auditDict = try? JSONSerialization.jsonObject(with: auditData) as? [String: Any],
           let foundRepairs = auditDict["repairs"] as? [[String: Any]] {
            repairs = foundRepairs
            for repair in foundRepairs {
                guard let issue = repair["issue"] as? String,
                      let safe = repair["safe"] as? Bool
                else { continue }
                if shouldAttemptRepairs, safe {
                    let result = repairRuntimeIssue(issue: issue, target: repair["target"] as? String)
                    attemptedRepairs.append("- \(issue): \(result)")
                    if result.hasPrefix("Loaded") || result.hasPrefix("Created") {
                        recordCuriousFeedback(file: issue, why: repair["why"] as? String ?? "", status: "repaired")
                    } else {
                        recordCuriousFeedback(file: issue, why: repair["why"] as? String ?? "", status: "failed", error: result)
                    }
                } else if !safe && level == "full" {
                    let result = repairRuntimeIssue(issue: issue, target: repair["target"] as? String)
                    attemptedRepairs.append("- \(issue): \(result)")
                } else {
                    attemptedRepairs.append("- \(issue): needs approval or autopilot level is '\(level)'")
                }
            }
        }

        let firewall = inspectOutputFirewall(showPatterns: "false")
        let git = gitStatus(path: base)
        let rawCodeSearch = searchContent(pattern: "TODO|FIXME|HACK|XXX", path: base, timeout: 30)
        let codeSearch = rawCodeSearch
            .components(separatedBy: .newlines)
            .filter { !$0.contains("searchContent(pattern:") && !$0.contains("\"TODO|FIXME|HACK|XXX\"") }
            .joined(separator: "\n")
        let sourceContext = fullFileContextForMarkers(codeSearch, window: 5)
        let acceptedExamples = recentAcceptedPatchExamples(limit: 5)
        let feedbackSummary = loadCuriousFeedback()
            .filter { ($0["status"] as? String) != nil }
            .suffix(20)
            .map { entry in
                let status = entry["status"] as? String ?? "unknown"
                let file = entry["file"] as? String ?? "unknown"
                let why = entry["why"] as? String ?? ""
                let error = entry["error"] as? String ?? ""
                return "- \(status): \(file) — \(why) \(error.isEmpty ? "" : "(error: \(error))")"
            }
            .joined(separator: "\n")

        let analysisPrompt = """
        You are the Bad Apple Curious autopilot. Analyze the project at \(base) and propose exactly ONE safe, minimal, concrete patch.

        Rules:
        - Only one patch per response. If nothing safe is obvious, output exactly {"no_patch":true}.
        - The patch must be tiny: prefer a single-line or single-function change. Never refactor more than 20 lines or 1000 characters.
        - For existing files, the "old" string must be an EXACT substring you have seen in the Source context below.
        - For new files, use "old":"" and provide the full content in "new".
        - Do NOT invent code. Do NOT guess the contents of a file you have not seen.
        - Do NOT modify core control files: BadAppleEngine.swift, BadAppleTools.swift, BadAppleEngineDaemon.swift, BadApplePolicyEngine.swift, BadAppleMenuBar.swift, BadAppleMenuBarUIResponder.swift, BadAppleConversation.swift, BadAppleTTS.swift, badapple-dashboard.rs, lib.rs.
        - Patches are applied and then immediately verified with `cargo fmt`, `cargo clippy --release --tests`, `cargo build --release`, and `cargo test --release`. They MUST be valid Rust/Swift.
        - If the patch is to /var/lib/bad_apple/blocklist.txt and the output firewall says `blocklist exists: false`, you MUST create it as an empty file.

        Runtime repairs detected and any attempts made:
        \(repairs.map { entry in
            let issue = entry["issue"] as? String ?? "unknown"
            let why = entry["why"] as? String ?? ""
            let safe = entry["safe"] as? Bool ?? false
            return "- [\(safe ? "safe" : "manual")] \(issue): \(why)"
        }.joined(separator: "\n"))

        \(attemptedRepairs.isEmpty ? "" : "Repairs already attempted:\n" + attemptedRepairs.joined(separator: "\n"))

        Recent accepted patch examples:
        \(acceptedExamples)

        Recent proposal feedback:
        \(feedbackSummary)

        Self-audit:
        \(audit)

        Council calibration:
        \(councilCalibration)

        Output firewall:
        \(firewall)

        Git status:
        \(git)

        Source markers with context:
        \(sourceContext)

        Output ONLY a JSON object in this exact form:
        {"patch":{"file":"/absolute/path/to/file","old":"exact text to replace","new":"exact replacement text","why":"one sentence reason"}}

        Example good patch:
        {"patch":{"file":"/path/to/project/src/Foo.swift","old":"let x = 1","new":"let x = 1\nlet y = 2","why":"Add missing secondary binding."}}

        If no safe patch, output exactly: {"no_patch":true}
        """

        let proposal = await BadAppleEngine.shared.generateForSelfImprovement(
            prompt: analysisPrompt,
            maxTokens: 600
        )

        var parsed = parseProposedPatch(from: proposal)

        // Deterministic fallback: if the model did not propose a patch and the
        // output firewall reports blocklist.txt missing, create it. This keeps
        // the self-improvement loop from being useless when there are obvious
        // environment issues the model may be too conservative to touch.
        let blocklistPath = "/var/lib/bad_apple/blocklist.txt"
        if parsed == nil,
           !FileManager.default.fileExists(atPath: blocklistPath),
           firewall.contains("blocklist exists: false") {
            parsed = (blocklistPath, "", "", "Create the missing output firewall blocklist file.")
        }

        let dateFormatter = ISO8601DateFormatter()
        dateFormatter.formatOptions = [.withInternetDateTime, .withTimeZone]
        let timestamp = dateFormatter.string(from: Date()).replacingOccurrences(of: ":", with: "")
        let proposalPath = (proposalsDir as NSString).appendingPathComponent("\(timestamp)-curious-proposal.md")

        // Dedupe: when the proposal is identical to the previous run's (same
        // model output and same resolved patch target), do not re-file it —
        // autopilot otherwise rewrites the same finding every cycle.
        let sigInput = proposal + "|" + (parsed?.file ?? "")
        let sig = SHA256.hash(data: Data(sigInput.utf8))
            .map { String(format: "%02x", $0) }.joined()
        let sigPath = (proposalsDir as NSString).appendingPathComponent(".last_proposal_sig")
        if let last = try? String(contentsOfFile: sigPath, encoding: .utf8),
           last.trimmingCharacters(in: .whitespacesAndNewlines) == sig {
            return "Curious self-improvement check complete — no new findings (identical to the previous proposal; not re-filed)."
        }
        try? sig.data(using: .utf8)?.write(to: URL(fileURLWithPath: sigPath), options: .atomic)

        var body = "# Curious self-improvement check\n\n"
        body += "**When:** \(dateFormatter.string(from: Date()))\n\n"
        body += "**Workspace:** \(base)\n\n"
        body += "## Self-audit\n\n```json\n"
        body += audit.prefix(2_000)
        body += "\n```\n\n"
        body += "## Council calibration\n\n```\n"
        body += councilCalibration
        body += "\n```\n\n"
        body += "## Runtime repairs\n\n"
        if repairs.isEmpty {
            body += "No runtime repairs detected.\n\n"
        } else {
            for repair in repairs {
                let issue = repair["issue"] as? String ?? "unknown"
                let why = repair["why"] as? String ?? ""
                let safe = repair["safe"] as? Bool ?? false
                body += "- [\(safe ? "safe" : "manual")] \(issue): \(why)\n"
            }
            body += "\n"
            if !attemptedRepairs.isEmpty {
                body += "### Attempted\n\n"
                for entry in attemptedRepairs {
                    body += "\(entry)\n"
                }
                body += "\n"
            }
        }
        body += "## Output firewall\n\n"
        body += firewall
        body += "\n\n"
        body += "## Git status\n\n```\n"
        body += git
        body += "\n```\n\n"
        body += "## Source markers (TODO/FIXME/HACK/XXX)\n\n```\n"
        body += codeSearch
        body += "\n```\n\n"
        body += "## Proposal\n\n"
        body += "```json\n"
        body += proposal
        body += "\n```\n\n"

        let shouldAutoApply = approved && (level == "safe-apply" || level == "full")
        let safeMode = level == "safe-apply"

        var applyResult: String? = nil
        if let patch = parsed, shouldAutoApply {
            if safeMode, isCuriousProtectedFile(patch.file) {
                body += "A patch was proposed but not applied because level is safe-apply and \(patch.file) is a protected control file.\n"
            } else {
                applyResult = applyProposedPatch(patch, backupsDir: backupsDir, base: base)
                body += "## Applied\n\n"
                body += applyResult ?? "No patch was applied."
                body += "\n"
            }
        } else if parsed != nil, !shouldAutoApply {
            body += "A patch was proposed but not applied because Curious autopilot is set to '\(level)'.\n"
        } else {
            body += "No patch proposed.\n"
        }

        if let data = body.data(using: .utf8) {
            do {
                try data.write(to: URL(fileURLWithPath: proposalPath), options: .atomic)
            } catch {
                return "Wrote findings, but could not save proposal: \(error.localizedDescription)\n\nAudit: \(audit.prefix(500))"
            }
        }

        // If the dashboard or CLI just changed the autopilot level, make sure
        // the background loop is in the right state.
        BadAppleEngine.shared.updateCuriousAutopilotLoop()

        var summary = "Curious self-improvement check complete. Proposal written to \(proposalPath)."
        if let applyResult {
            summary += " Apply result: \(applyResult)"
        }
        return summary
    }

    private func isCuriousProtectedFile(_ path: String) -> Bool {
        let protectedNames: Set<String> = [
            "BadAppleEngine.swift",
            "BadAppleTools.swift",
            "BadAppleEngineDaemon.swift",
            "BadApplePolicyEngine.swift",
            "BadAppleMenuBar.swift",
            "BadAppleMenuBarUIResponder.swift",
            "BadAppleConversation.swift",
            "BadAppleTTS.swift",
            "badapple-dashboard.rs",
            "lib.rs",
        ]
        let filename = (path as NSString).lastPathComponent
        return protectedNames.contains(filename)
    }

    /// Load the current Curious autopilot level from disk.
    /// Valid levels: off, suggest, safe-apply, full. Default is suggest.
    private func loadAutopilotLevel() -> String {
        let path = NSHomeDirectory() + "/.bad_apple/autopilot_level"
        guard let text = try? String(contentsOfFile: path, encoding: .utf8),
              !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { return "suggest" }
        return text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    /// Locate the project root by searching for a `.git` directory above the
    /// running `badapple` binary. Falls back to `~/bad_apple` if it exists.
    // MARK: - LoRA fine-tuning (badapple-lora subprocess)

    /// Adapter/dataset roots match the paths the original Python tools used.
    private func loraDataRoot() -> String { "/var/lib/bad_apple/lora_data" }
    private func loraAdapterRoot() -> String { "/var/lib/bad_apple/lora_adapters" }

    private func loraBinaryPath() -> String? {
        let fm = FileManager.default
        if let binary = badappleBinaryPath() {
            let sibling = URL(fileURLWithPath: binary)
                .deletingLastPathComponent().appendingPathComponent("badapple-lora").path
            if fm.isExecutableFile(atPath: sibling) { return sibling }
        }
        for path in [
            "/Applications/Bad Apple.app/Contents/Helpers/badapple-lora",
            NSHomeDirectory() + "/bad_apple/target/release/badapple-lora",
        ] where fm.isExecutableFile(atPath: path) {
            return path
        }
        return nil
    }

    /// Dataset/adapter names are single path components — strict charset
    /// keeps the lora roots clean and traversal-free.
    private func loraSanitizeName(_ name: String) -> String? {
        guard !name.isEmpty, !name.hasPrefix("."),
            name.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" })
        else { return nil }
        return name
    }

    private func loraAddExample(dataset: String, user: String, assistant: String) -> String {
        guard let name = loraSanitizeName(dataset) else {
            return "Error: invalid dataset name (letters, digits, - and _ only)"
        }
        guard !user.isEmpty, !assistant.isEmpty else {
            return "Error: lora_add_example needs user and assistant text"
        }
        let dir = "\(loraDataRoot())/\(name)"
        do {
            try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
            let text = "<|im_start|>user\n\(user)<|im_end|>\n<|im_start|>assistant\n\(assistant)<|im_end|>\n"
            let line = try JSONSerialization.data(withJSONObject: ["text": text])
            let url = URL(fileURLWithPath: "\(dir)/train.jsonl")
            if FileManager.default.fileExists(atPath: url.path) {
                let handle = try FileHandle(forWritingTo: url)
                defer { try? handle.close() }
                try handle.seekToEnd()
                try handle.write(contentsOf: line)
                try handle.write(contentsOf: Data("\n".utf8))
            } else {
                try (String(data: line, encoding: .utf8)! + "\n")
                    .write(to: url, atomically: true, encoding: .utf8)
            }
            let rows = (try? String(contentsOf: url, encoding: .utf8))?
                .components(separatedBy: .newlines).filter { $0.first == "{" }.count ?? 0
            return "Added example to lora_data/\(name) (\(rows) total rows)"
        } catch {
            return "Error writing example: \(error.localizedDescription)"
        }
    }

    /// Bounded subprocess runner: kills the child when the policy timeout
    /// elapses rather than blocking the tool call forever.
    private func loraSubprocess(exe: String, arguments: [String], timeout: Int) -> (status: Int32, timedOut: Bool, output: String) {
        let task = Process()
        task.executableURL = URL(fileURLWithPath: exe)
        task.arguments = arguments
        let pipe = Pipe()
        task.standardOutput = pipe
        task.standardError = pipe
        do {
            try task.run()
        } catch {
            return (-1, false, "launch failed: \(error.localizedDescription)")
        }
        let deadline = Date().addingTimeInterval(TimeInterval(max(timeout, 1)))
        var timedOut = false
        while task.isRunning {
            if Date() > deadline {
                task.terminate()
                timedOut = true
                break
            }
            Thread.sleep(forTimeInterval: 0.25)
        }
        let output = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        return (task.terminationStatus, timedOut, output)
    }

    private func loraTail(_ output: String) -> String {
        output.components(separatedBy: .newlines)
            .filter { !$0.isEmpty }.suffix(12).joined(separator: "\n")
    }

    private func loraTrain(dataset: String, iters: Int, timeout: Int) -> String {
        guard let name = loraSanitizeName(dataset) else {
            return "Error: invalid dataset name (letters, digits, - and _ only)"
        }
        guard let exe = loraBinaryPath() else {
            return "Error: badapple-lora binary not found — rebuild the app bundle"
        }
        let dataDir = "\(loraDataRoot())/\(name)"
        guard FileManager.default.fileExists(atPath: "\(dataDir)/train.jsonl") else {
            return "Error: no dataset at \(dataDir) — add examples with lora_add_example first"
        }
        let outDir = "\(loraAdapterRoot())/\(name)"
        let model = BadAppleEngine.shared.modelId
        let result = loraSubprocess(
            exe: exe,
            arguments: [
                "train", "--model", model, "--data", dataDir, "--out", outDir,
                "--iters", String(iters), "--batch", "1",
                "--steps-per-eval", String(max(1, iters / 2)),
            ],
            timeout: timeout
        )
        let tail = loraTail(result.output)
        if result.timedOut { return "LoRA training timed out after \(timeout)s.\n\(tail)" }
        if result.status != 0 { return "LoRA training failed:\n\(tail)" }
        return "LoRA adapter trained → \(outDir)\n\(tail)"
    }

    private func loraAdapters() -> String {
        let root = loraAdapterRoot()
        let entries = (try? FileManager.default.contentsOfDirectory(atPath: root)) ?? []
        var lines: [String] = []
        for entry in entries.sorted() where !entry.hasPrefix(".") {
            let dir = "\(root)/\(entry)"
            var detail = entry
            if let data = try? Data(contentsOf: URL(fileURLWithPath: "\(dir)/adapter_config.json")),
                let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            {
                let rank = (json["lora_parameters"] as? [String: Any])?["rank"] ?? "?"
                let iters = json["iters"] ?? "?"
                detail += " (rank \(rank), iters \(iters))"
            }
            let hasWeights = FileManager.default.fileExists(atPath: "\(dir)/adapters.safetensors")
            lines.append("• \(detail) — \(hasWeights ? "weights present" : "no weights")")
        }
        return lines.isEmpty
            ? "No adapters yet — add examples with lora_add_example, then lora_train"
            : lines.joined(separator: "\n")
    }

    private func loraGenerate(adapter: String, prompt: String, maxTokens: Int, timeout: Int) -> String {
        guard let name = loraSanitizeName(adapter) else {
            return "Error: invalid adapter name (letters, digits, - and _ only)"
        }
        guard !prompt.isEmpty else { return "Error: no prompt provided" }
        guard let exe = loraBinaryPath() else {
            return "Error: badapple-lora binary not found — rebuild the app bundle"
        }
        let adapterDir = "\(loraAdapterRoot())/\(name)"
        guard FileManager.default.fileExists(atPath: "\(adapterDir)/adapters.safetensors") else {
            return "Error: no adapter at \(adapterDir) — lora_adapters lists what exists"
        }
        let model = BadAppleEngine.shared.modelId
        let result = loraSubprocess(
            exe: exe,
            arguments: [
                "generate", "--model", model, "--adapter", adapterDir,
                "--prompt", prompt, "--max-tokens", String(maxTokens),
            ],
            timeout: timeout
        )
        let tail = loraTail(result.output)
        if result.timedOut { return "LoRA generate timed out after \(timeout)s.\n\(tail)" }
        if result.status != 0 { return "LoRA generate failed:\n\(tail)" }
        return tail.isEmpty ? "(adapter produced no output)" : tail
    }

    private func projectRootFromBinary() -> String? {
        let home = NSHomeDirectory()
        let manualRepo = home + "/bad_apple"
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: manualRepo, isDirectory: &isDir), isDir.boolValue {
            return manualRepo
        }

        guard let binary = badappleBinaryPath() else { return nil }
        var url = URL(fileURLWithPath: binary).deletingLastPathComponent()
        for _ in 0..<6 {
            let gitDir = url.appendingPathComponent(".git").path
            if FileManager.default.fileExists(atPath: gitDir) {
                return url.path
            }
            if url.path == "/" || url.path == "/Applications" { break }
            url = url.deletingLastPathComponent()
        }
        return nil
    }

    /// Parse a patch proposal from the model's JSON output.
    private func parseProposedPatch(from text: String) -> (file: String, old: String, new: String, why: String)? {
        guard let data = text.data(using: .utf8) else { return nil }
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        if json["no_patch"] as? Bool == true { return nil }
        guard let patch = json["patch"] as? [String: Any],
              let file = patch["file"] as? String,
              let old = patch["old"] as? String,
              let new = patch["new"] as? String,
              let why = patch["why"] as? String,
              !file.isEmpty, !why.isEmpty
        else { return nil }
        // For new files, `old` is empty; for edits, `old` must be non-empty and
        // `new` may be empty (deletion is not allowed, but no-op is ok).
        if !old.isEmpty, new.isEmpty {
            // Disallow pure deletions.
            return nil
        }
        return (file, old, new, why)
    }

    /// Load the human feedback record for Curious proposals.
    private func loadCuriousFeedback() -> [[String: Any]] {
        let path = NSHomeDirectory() + "/.bad_apple/curious_feedback.json"
        guard FileManager.default.fileExists(atPath: path),
              let data = FileManager.default.contents(atPath: path),
              let json = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]]
        else { return [] }
        return json
    }

    /// Return a short few-shot string of the last N accepted patches.
    private func recentAcceptedPatchExamples(limit: Int = 5) -> String {
        let feedback = loadCuriousFeedback()
            .filter { ($0["status"] as? String) == "accepted" }
            .suffix(limit)
        guard !feedback.isEmpty else { return "No accepted patches yet." }
        return feedback.enumerated().map { idx, entry in
            let file = entry["file"] as? String ?? "unknown"
            let why = entry["why"] as? String ?? ""
            let status = entry["status"] as? String ?? ""
            return "Example \(idx + 1) (\(status)): file \(file), reason: \(why)"
        }.joined(separator: "\n")
    }

    /// Read a window of lines around each TODO/FIXME/HACK/XXX marker.
    private func fullFileContextForMarkers(_ searchOutput: String, window: Int = 5) -> String {
        let lines = searchOutput.components(separatedBy: .newlines).filter { !$0.isEmpty }
        var contexts: [String] = []
        var seen = Set<String>()
        for line in lines.prefix(20) {
            let parts = line.components(separatedBy: ":")
            guard parts.count >= 2 else { continue }
            let file = parts[0]
            guard let lineNumber = Int(parts[1]) else { continue }
            if seen.contains(file) { continue }
            seen.insert(file)
            guard let content = try? String(contentsOfFile: file, encoding: .utf8) else { continue }
            let all = content.components(separatedBy: .newlines)
            let start = max(0, lineNumber - window - 1)
            let end = min(all.count, lineNumber + window)
            let windowLines = all[start..<end].enumerated().map { offset, l in
                "\(start + offset + 1): \(l)"
            }.joined(separator: "\n")
            contexts.append("File: \(file)\n```\n\(windowLines)\n```")
        }
        return contexts.isEmpty ? "No source contexts." : contexts.joined(separator: "\n\n")
    }

    /// Append a line to the public Curious build log.
    private func appendCuriousBuildLog(file: String, why: String, status: String) {
        let path = NSHomeDirectory() + "/.bad_apple/CURIOUS.md"
        let timestamp = ISO8601DateFormatter().string(from: Date())
        let line = "- **\(timestamp)** `\(file)` — \(why) — status: \(status)\n"
        var text = (try? String(contentsOfFile: path, encoding: .utf8)) ?? "# Curious build log\n\n"
        text += line
        do {
            try text.write(toFile: path, atomically: true, encoding: .utf8)
        } catch {
            NSLog("[BadAppleTools] could not append CURIOUS.md: %@", error.localizedDescription)
        }
    }

    /// Run `cargo fmt`, `cargo clippy`, `cargo build --release`, and `cargo test --release`.
    /// Returns an error string if any step fails, or nil on success.
    private func runCargoVerification(repoRoot: String, targetFile: String) -> String? {
        guard let cargo = resolveCommand("cargo") else {
            return "cargo not found in PATH"
        }

        // Resolve the target file relative to the repo root.
        let rel = targetFile.hasPrefix(repoRoot)
            ? String(targetFile.dropFirst(repoRoot.count).trimmingCharacters(in: CharacterSet(charactersIn: "/")))
            : targetFile

        var steps: [(String, [String])] = [
            (cargo, ["fmt", "--", rel]),
            (cargo, ["fmt", "--check"]),
            (cargo, ["clippy", "--release", "--tests"]),
            (cargo, ["build", "--release"]),
            (cargo, ["test", "--release"]),
        ]
        // In consumer installs the repo may not exist; if so, skip verification.
        if !FileManager.default.fileExists(atPath: repoRoot + "/Cargo.toml") {
            steps = []
        }

        for (launchPath, args) in steps {
            let result = runProcess(launchPath: launchPath, arguments: args, timeout: 600, workingDirectory: repoRoot)
            if result.exitCode != 0 {
                return "\(launchPath) \(args.joined(separator: " ")) failed:\nstdout:\n\(result.stdout)\nstderr:\n\(result.stderr)"
            }
        }
        return nil
    }

    /// Apply a parsed patch after jail-check, backup, and verification.
    /// Returns a human-readable result or error.
    private func applyProposedPatch(
        _ patch: (file: String, old: String, new: String, why: String),
        backupsDir: String,
        base: String
    ) -> String {
        // Allow Bad Apple's own data directory in addition to the normal jail.
        let dataDir = ProcessInfo.processInfo.environment["BADAPPLE_DATA_DIR"] ?? "/var/lib/bad_apple"

        // Reject any file outside the project, home, or allowed temp/data areas.
        guard jailPath(patch.file) != nil || patch.file.hasPrefix(dataDir + "/") || patch.file == dataDir else {
            return "Refused: \(patch.file) is outside allowed roots."
        }
        guard patch.file.hasPrefix(base)
            || patch.file.hasPrefix(NSHomeDirectory())
            || patch.file.hasPrefix("/tmp/")
            || patch.file.hasPrefix("/var/tmp/")
            || patch.file.hasPrefix(dataDir + "/")
            || patch.file == dataDir
        else {
            return "Refused: \(patch.file) is outside the project or allowed directories."
        }

        // The autopilot may propose patches to any file, but it must not
        // self-modify the core control/planner/policy files without a human
        // in the loop. This keeps the self-improvement loop bounded.
        let protectedNames: Set<String> = [
            "BadAppleEngine.swift",
            "BadAppleTools.swift",
            "BadAppleEngineDaemon.swift",
            "BadApplePolicyEngine.swift",
            "BadAppleMenuBar.swift",
            "BadAppleMenuBarUIResponder.swift",
            "BadAppleConversation.swift",
            "BadAppleTTS.swift",
            "badapple-dashboard.rs",
            "lib.rs",
        ]
        let filename = (patch.file as NSString).lastPathComponent
        if protectedNames.contains(filename) {
            return "Refused: autopilot will not apply patches to core control files such as \(filename). The patch was proposed and logged for review."
        }

        let fileExists = FileManager.default.fileExists(atPath: patch.file)
        let isNewFile = patch.old.isEmpty

        if isNewFile, fileExists {
            return "Refused: proposed new file \(patch.file) already exists. Use an edit with a non-empty old string."
        }
        if !isNewFile, !fileExists {
            return "Error: \(patch.file) does not exist; cannot apply an edit to a missing file."
        }

        let original: String
        let originalData: Data?
        if fileExists {
            guard let data = FileManager.default.contents(atPath: patch.file) else {
                return "Error: could not read \(patch.file)."
            }
            guard let text = String(data: data, encoding: .utf8) else {
                return "Error: could not decode \(patch.file) as UTF-8."
            }
            original = text
            originalData = data
        } else {
            original = ""
            originalData = nil
        }

        if !isNewFile, !original.contains(patch.old) {
            return "Error: old string not found in \(patch.file). The proposal may be stale."
        }

        // Backup with a timestamped subdirectory.
        let dateFormatter = ISO8601DateFormatter()
        dateFormatter.formatOptions = [.withInternetDateTime, .withTimeZone]
        let timestamp = dateFormatter.string(from: Date()).replacingOccurrences(of: ":", with: "")
        let backupSubdir = (backupsDir as NSString).appendingPathComponent(timestamp)
        try? FileManager.default.createDirectory(atPath: backupSubdir, withIntermediateDirectories: true, attributes: nil)
        let backupPath = (backupSubdir as NSString).appendingPathComponent((patch.file as NSString).lastPathComponent)
        if let originalData {
            do {
                try originalData.write(to: URL(fileURLWithPath: backupPath), options: .atomic)
            } catch {
                return "Error: could not back up \(patch.file): \(error.localizedDescription)"
            }
        } else {
            // For new files, write an empty placeholder backup for traceability.
            do {
                try Data().write(to: URL(fileURLWithPath: backupPath), options: .atomic)
            } catch {
                NSLog("[BadAppleTools] could not write empty backup placeholder: %@", error.localizedDescription)
            }
        }

        let updated: String
        if isNewFile {
            updated = patch.new
        } else {
            guard let range = original.range(of: patch.old) else {
                return "Error: old string not found during replacement."
            }
            var working = original
            working.replaceSubrange(range, with: patch.new)
            updated = working
        }

        guard updated != original || isNewFile else {
            return "Error: replacement produced no change."
        }

        guard let newData = updated.data(using: .utf8) else {
            return "Error: could not encode updated content."
        }

        // Ensure the parent directory exists when creating a new file.
        let parent = URL(fileURLWithPath: patch.file).deletingLastPathComponent().path
        do {
            try FileManager.default.createDirectory(atPath: parent, withIntermediateDirectories: true, attributes: nil)
        } catch {
            return "Error: could not create parent directory for \(patch.file): \(error.localizedDescription)"
        }

        do {
            try newData.write(to: URL(fileURLWithPath: patch.file), options: .atomic)
        } catch {
            return "Error: could not write \(patch.file): \(error.localizedDescription)"
        }

        // Verify.
        guard let verifyData = FileManager.default.contents(atPath: patch.file) else {
            return "Error: verification failed: could not read \(patch.file) after write."
        }
        let verify = String(data: verifyData, encoding: .utf8) ?? ""
        if patch.new.isEmpty {
            // Creating an empty file; verify it exists and is empty.
            guard verifyData.isEmpty, FileManager.default.fileExists(atPath: patch.file) else {
                return "Error: verification failed: \(patch.file) should be empty."
            }
        } else {
            guard verify.contains(patch.new) else {
                do {
                    try FileManager.default.removeItem(atPath: patch.file)
                } catch {
                    NSLog("[BadAppleTools] could not remove malformed patch: %@", error.localizedDescription)
                }
                if let originalData {
                    do {
                        try originalData.write(to: URL(fileURLWithPath: patch.file), options: .atomic)
                    } catch {
                        return "Error: verification failed after writing \(patch.file); rollback also failed: \(error.localizedDescription)"
                    }
                }
                recordCuriousFeedback(file: patch.file, why: patch.why, status: "failed", error: "verification failed after writing")
                return "Error: verification failed after writing \(patch.file); rolled back."
            }
        }

        // Build/test verification for source files in the project.
        if patch.file.hasPrefix(base) {
            if let error = runCargoVerification(repoRoot: base, targetFile: patch.file) {
                // Roll back.
                do {
                    try FileManager.default.removeItem(atPath: patch.file)
                } catch {
                    NSLog("[BadAppleTools] could not remove unverified patch: %@", error.localizedDescription)
                }
                if let originalData, originalData.count > 0 {
                    do {
                        try originalData.write(to: URL(fileURLWithPath: patch.file), options: .atomic)
                    } catch let writeError {
                        return "Error: verification failed; could not roll back \(patch.file): \(writeError.localizedDescription). Build error: \(error)"
                    }
                }
                recordCuriousFeedback(file: patch.file, why: patch.why, status: "failed", error: error)
                return "Error: verification failed; patch was rolled back. \(error)"
            }
        }

        recordCuriousFeedback(file: patch.file, why: patch.why, status: "accepted")
        appendCuriousBuildLog(file: patch.file, why: patch.why, status: "applied")

        return "Applied and verified patch to \(patch.file). Backup: \(backupPath). Why: \(patch.why)"
    }

    private func recordCuriousFeedback(file: String, why: String, status: String, error: String = "") {
        let path = NSHomeDirectory() + "/.bad_apple/curious_feedback.json"
        var entries = loadCuriousFeedback()
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withTimeZone]
        let entry: [String: Any] = [
            "id": UUID().uuidString,
            "file": file,
            "why": why,
            "status": status,
            "timestamp": formatter.string(from: Date()),
            "error": error,
        ]
        entries.append(entry)
        if entries.count > 100 {
            entries = Array(entries.suffix(100))
        }
        do {
            let data = try JSONSerialization.data(withJSONObject: entries, options: .prettyPrinted)
            try data.write(to: URL(fileURLWithPath: path), options: .atomic)
        } catch {
            NSLog("[BadAppleTools] could not write curious feedback: %@", error.localizedDescription)
        }
    }

    /// Locate the trusted `badapple` helper binary used for self-audit and CLI calls.
    private func badappleBinaryPath() -> String? {
        let fm = FileManager.default
        let candidates: [String] = [
            Bundle.main.bundleURL
                .appendingPathComponent("Contents/Helpers/badapple")
                .path,
            (ProcessInfo.processInfo.arguments.first.map {
                (URL(fileURLWithPath: $0).deletingLastPathComponent().appendingPathComponent("badapple")).path
            } ?? ""),
            "/Applications/Bad Apple.app/Contents/Helpers/badapple",
            "/usr/local/bin/badapple",
            fm.currentDirectoryPath + "/target/release/badapple",
        ]
        return candidates.first { !$0.isEmpty && fm.isExecutableFile(atPath: $0) }
    }

    /// `evolve_organ` — the Darwinian loop as a first-class tool. The organ
    /// target is fixed to the organism's own .cy source (never arbitrary —
    /// this is self-modification, so the surface is pinned). Pop/gens are
    /// clamped; each variant pays an ANE compile + bench, so the run can
    /// take minutes — the executor's policy timeout governs the ceiling.
    private func evolveOrgan(pop: String?, gens: String?, axis: String?) -> String {
        let fm = FileManager.default
        let env = ProcessInfo.processInfo.environment
        let bin = env["BADAPPLE_EVOLVE_BIN"] ?? [
            Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/badapple-evolve").path,
            "/Applications/Bad Apple.app/Contents/Helpers/badapple-evolve",
            "/usr/local/bin/badapple-evolve",
            fm.currentDirectoryPath + "/target/release/badapple-evolve",
        ].first { !$0.isEmpty && fm.isExecutableFile(atPath: $0) }
        guard let binary = bin else {
            return "Error: badapple-evolve binary not found (built with cargo build --release)"
        }
        let organ = env["BADAPPLE_EVOLVE_ORGAN"]
            ?? fm.currentDirectoryPath + "/coyote/badapple_organs.cy"
        guard fm.fileExists(atPath: organ) else {
            return "Error: organ source not found at \(organ)"
        }
        let pop = max(1, min(8, Int(pop ?? "") ?? 4))
        let gens = max(1, min(5, Int(gens ?? "") ?? 2))
        var args = [organ, "--pop", String(pop), "--gens", String(gens)]
        if let axis = axis, !axis.isEmpty {
            args += ["--axis", String(axis.prefix(200))]
        }
        let result = runProcess(
            launchPath: binary,
            arguments: args,
            timeout: 1800,
            workingDirectory: fm.currentDirectoryPath
        )
        let out = (result.stdout + "\n" + result.stderr)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if result.exitCode != 0 {
            return "Error (\(result.exitCode)): \(String(out.suffix(2000)))"
        }
        return out.isEmpty ? "evolution run produced no output" : String(out.suffix(5000))
    }

    // MARK: - Private Helpers

    /// Capture the screen to a PNG file using the `screencapture` command.
    private func screenCapture(path: String?) -> String {
        let outputPath = path ?? (NSTemporaryDirectory() + "badapple_screen.png")

        // Always jail the output path to prevent arbitrary file overwrite.
        if let requested = path {
            guard let jailed = jailPath(requested) else {
                return "Error: output path '\(requested)' is outside allowed roots"
            }
            // screencapture writes to the path we give it; use the jailed path.
            let result = runProcess(launchPath: "/usr/sbin/screencapture", arguments: ["-x", jailed], timeout: 30)
            if result.exitCode == 0 {
                return jailed
            }
            return "Error: screen capture failed: \(result.stderr)"
        }

        let result = runProcess(launchPath: "/usr/sbin/screencapture", arguments: ["-x", outputPath], timeout: 30)
        if result.exitCode == 0 {
            return outputPath
        }
        return "Error: screen capture failed: \(result.stderr)"
    }

    /// Return regular, non-symlink text files whose resolved paths remain jailed.
    private func secureTextFiles(at root: String, maximum: Int) -> [URL] {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: root, isDirectory: &isDirectory) else { return [] }

        if !isDirectory.boolValue {
            let url = URL(fileURLWithPath: root)
            guard textFileExtensions.contains(url.pathExtension.lowercased()),
                  let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey]),
                  values.isRegularFile == true, values.isSymbolicLink != true,
                  jailPath(url.path) != nil else { return [] }
            return [url]
        }

        let keys: [URLResourceKey] = [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey]
        guard let enumerator = FileManager.default.enumerator(
            at: URL(fileURLWithPath: root),
            includingPropertiesForKeys: keys,
            options: [.skipsHiddenFiles, .skipsPackageDescendants],
            errorHandler: { _, _ in true }
        ) else { return [] }

        var files: [URL] = []
        for case let url as URL in enumerator {
            if files.count >= maximum { break }
            guard textFileExtensions.contains(url.pathExtension.lowercased()),
                  let values = try? url.resourceValues(forKeys: Set(keys)),
                  values.isRegularFile == true, values.isSymbolicLink != true,
                  let jailed = jailPath(url.path), jailed == url.resolvingSymlinksInPath().path else { continue }
            files.append(URL(fileURLWithPath: jailed))
        }
        return files.sorted { $0.path < $1.path }
    }

    private func parseLimit(_ value: String?, defaultValue: Int, maximum: Int) -> Int {
        guard let value, let parsed = Int(value) else { return defaultValue }
        return min(max(parsed, 1), maximum)
    }

    private func thermalStateDescription(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    /// Resolve a command name to its full path by checking standard PATH dirs.
    private func resolveCommand(_ name: String) -> String? {
        let searchPaths = [
            "/usr/bin", "/bin", "/usr/local/bin", "/opt/homebrew/bin",
            NSHomeDirectory() + "/.cargo/bin",
            NSHomeDirectory() + "/.local/bin",
        ]
        for dir in searchPaths {
            let candidate = "\(dir)/\(name)"
            if FileManager.default.isExecutableFile(atPath: candidate) {
                return candidate
            }
        }
        return nil
    }

    /// Run a process with stdout/stderr capture and a timeout.
    /// Returns (stdout, stderr, exitCode).
    private func runProcess(
        launchPath: String,
        arguments: [String],
        timeout: TimeInterval,
        standardInput: Data? = nil,
        workingDirectory: String? = nil
    ) -> (stdout: String, stderr: String, exitCode: Int) {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: launchPath)
        process.arguments = arguments
        if let workingDirectory {
            process.currentDirectoryURL = URL(fileURLWithPath: workingDirectory)
        }

        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe
        let stdinPipe = standardInput == nil ? nil : Pipe()
        process.standardInput = stdinPipe

        var stdoutData = Data()
        var stderrData = Data()

        // Read pipes in the background to prevent deadlock when the output
        // exceeds the pipe buffer size.
        let group = DispatchGroup()
        DispatchQueue.global().async(group: group) {
            stdoutData = stdoutPipe.fileHandleForReading.readDataToEndOfFile()
        }
        DispatchQueue.global().async(group: group) {
            stderrData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
        }

        do {
            try process.run()
        } catch {
            stdinPipe?.fileHandleForWriting.closeFile()
            return ("", "Error: \(error.localizedDescription)", -1)
        }
        if let standardInput, let stdinPipe {
            stdinPipe.fileHandleForWriting.write(standardInput)
            stdinPipe.fileHandleForWriting.closeFile()
        }

        // Wait with timeout.
        let deadline = Date().addingTimeInterval(timeout)
        while process.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.05)
        }

        if process.isRunning {
            process.terminate()
            group.wait()
            return ("", "Error: command timed out after \(Int(timeout))s", -1)
        }

        // Wait for the background pipe readers to finish.
        group.wait()

        let stdout = String(data: stdoutData, encoding: .utf8) ?? ""
        let stderr = String(data: stderrData, encoding: .utf8) ?? ""
        return (stdout, stderr, Int(process.terminationStatus))
    }
}

// MARK: - Aqua helper client

private func aquaSocketPath() -> String {
    return ProcessInfo.processInfo.environment["BADAPPLE_AQUA_SOCKET"] ?? "/var/run/badapple/aqua_helper.sock"
}

private func aquaSocketExists(_ path: String) -> Bool {
    var st = stat()
    return stat(path, &st) == 0 && (st.st_mode & S_IFMT) == S_IFSOCK
}

private func loadAquaSlicksSecret() -> Data? {
    let env = ProcessInfo.processInfo.environment
    let raw: String?
    if let secretEnv = env["BADAPPLE_SLICKS_SECRET"], !secretEnv.isEmpty {
        raw = secretEnv
    } else {
        let keyPath = env["BADAPPLE_SLICKS_KEY_PATH"] ?? "/var/lib/bad_apple/slicks.key"
        raw = try? String(contentsOfFile: keyPath, encoding: .utf8)
    }
    guard let raw = raw else { return nil }
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.allSatisfy({ $0.isHexDigit }) && trimmed.count >= 32 {
        return aquaHexToData(trimmed)
    }
    return trimmed.data(using: .utf8)
}

private func aquaHexToData(_ hex: String) -> Data? {
    let lower = hex.lowercased()
    guard lower.count % 2 == 0 else { return nil }
    var data = Data(capacity: lower.count / 2)
    let chars = Array(lower)
    for i in stride(from: 0, to: chars.count, by: 2) {
        guard let high = chars[i].hexDigitValue,
              let low = chars[i + 1].hexDigitValue else { return nil }
        data.append(UInt8(high * 16 + low))
    }
    return data
}

private func aquaHmacSHA256Hex(_ key: Data, _ message: String) -> String? {
    var mac = [UInt8](repeating: 0, count: Int(CC_SHA256_DIGEST_LENGTH))
    let msgData = Data(message.utf8)
    key.withUnsafeBytes { keyPtr in
        msgData.withUnsafeBytes { msgPtr in
            guard let keyBase = keyPtr.baseAddress, let msgBase = msgPtr.baseAddress else { return }
            CCHmac(
                CCHmacAlgorithm(kCCHmacAlgSHA256),
                keyBase,
                key.count,
                msgBase,
                msgData.count,
                &mac
            )
        }
    }
    return mac.map { String(format: "%02x", $0) }.joined()
}

private func aquaCanonicalJSON(_ value: Any) -> String? {
    guard JSONSerialization.isValidJSONObject(value) else { return nil }
    guard let data = try? JSONSerialization.data(
        withJSONObject: value,
        options: [.sortedKeys, .withoutEscapingSlashes]
    ) else { return nil }
    return String(data: data, encoding: .utf8)
}

/// Flatten an Aqua response into a tool reply: error string, or the
/// "result"/"output" payload, or a generic done.
private func aquaReply(_ res: [String: Any]?, missing: String) -> String {
    guard let res else { return missing }
    if let error = res["error"] as? String { return "Error: \(error)" }
    if let result = res["result"] as? String { return result }
    if let output = res["output"] as? String { return output.isEmpty ? "done" : output }
    return "done"
}

/// Appends a tool-run event to `~/.bad_apple/tool_activity.jsonl`, which the
/// chat window tails while a turn streams to render live tool cards. Bounded:
/// when the file passes 48 KB the tail is rewritten to the newest ~100 lines.
private func recordToolActivity(_ tool: String) {
    let path = NSHomeDirectory() + "/.bad_apple/tool_activity.jsonl"
    let ts = Date().timeIntervalSince1970
    guard let data = "{\"ts\":\(ts),\"tool\":\"\(tool)\"}\n".data(using: .utf8) else { return }
    if let fh = FileHandle(forWritingAtPath: path) {
        fh.seekToEndOfFile()
        fh.write(data)
        let size = fh.offsetInFile
        fh.closeFile()
        if size > 48_000,
           let tail = try? String(contentsOfFile: path, encoding: .utf8)
               .components(separatedBy: "\n").filter({ !$0.isEmpty }).suffix(100) {
            try? tail.joined(separator: "\n").appending("\n").write(toFile: path, atomically: true, encoding: .utf8)
        }
    } else {
        try? data.write(to: URL(fileURLWithPath: path))
    }
}

func callAqua(command: String, payload: [String: Any], timeout: TimeInterval) -> [String: Any]? {
    let path = aquaSocketPath()
    guard aquaSocketExists(path) else { return nil }
    guard let secret = loadAquaSlicksSecret(), !secret.isEmpty else { return nil }

    var body = payload
    body["command"] = command
    body["timestamp_ms"] = Int(Date().timeIntervalSince1970 * 1000)
    body["nonce"] = UUID().uuidString

    guard let material = aquaCanonicalJSON(body),
          let proof = aquaHmacSHA256Hex(secret, material) else { return nil }

    var signed = body
    signed["proof"] = proof

    guard let requestText = aquaCanonicalJSON(signed),
          let requestData = (requestText + "\n").data(using: .utf8) else { return nil }

    let fd = socket(AF_UNIX, SOCK_STREAM, 0)
    guard fd >= 0 else { return nil }
    defer { close(fd) }

    var nosigpipe: Int32 = 1
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosigpipe, socklen_t(MemoryLayout<Int32>.size))

    var tv = timeval(tv_sec: __darwin_time_t(timeout), tv_usec: 0)
    var tvRecv = timeval(tv_sec: __darwin_time_t(timeout), tv_usec: 0)
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tvRecv, socklen_t(MemoryLayout<timeval>.size))

    var addr = sockaddr_un()
    memset(&addr, 0, MemoryLayout<sockaddr_un>.size)
    addr.sun_family = sa_family_t(AF_UNIX)
    let pathBytes = Array(path.utf8)
    let maxPath = MemoryLayout.size(ofValue: addr.sun_path) - 1
    guard pathBytes.count < maxPath else { return nil }
    _ = withUnsafeMutablePointer(to: &addr.sun_path) { dst in
        pathBytes.withUnsafeBufferPointer { src in
            memcpy(UnsafeMutableRawPointer(dst), src.baseAddress!, pathBytes.count)
        }
    }
    addr.sun_len = UInt8(2 + pathBytes.count + 1)
    let addrLen = socklen_t(addr.sun_len)

    let connectResult = withUnsafePointer(to: &addr) { ptr in
        ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockaddrPtr in
            connect(fd, sockaddrPtr, addrLen)
        }
    }
    guard connectResult == 0 else { return nil }

    guard writeAll(fd, data: requestData) else { return nil }

    var buffer = Data()
    while true {
        if let newlineIndex = buffer.firstIndex(of: 0x0A) {
            let line = Data(buffer[buffer.startIndex..<newlineIndex])
            guard let json = try? JSONSerialization.jsonObject(with: line) as? [String: Any] else { return nil }
            return json
        }

        var chunk = [UInt8](repeating: 0, count: 4096)
        let n = read(fd, &chunk, 4096)
        if n > 0 {
            buffer.append(chunk, count: n)
        } else if n == 0 {
            return nil
        } else {
            let e = errno
            if e == EINTR { continue }
            return nil
        }
    }
}

private func writeAll(_ fd: Int32, data: Data) -> Bool {
    var total = 0
    return data.withUnsafeBytes { raw -> Bool in
        guard let base = raw.baseAddress else { return false }
        while total < data.count {
            let n = write(fd, base.advanced(by: total), data.count - total)
            if n < 0 {
                let e = errno
                if e == EINTR { continue }
                return false
            }
            if n == 0 { return false }
            total += n
        }
        return true
    }
}
