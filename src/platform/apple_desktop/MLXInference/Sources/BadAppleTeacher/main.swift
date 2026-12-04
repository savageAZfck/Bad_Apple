// BadAppleTeacher — teacher-forced distillation scorer.
//
// Loads a local MLX model snapshot (e.g. Qwen3-14B-4bit) and, for each
// input text, emits per-position top-k next-token log-probabilities as
// a safetensors file for `coyote-apple distill-corpus`.
//
//   BadAppleTeacher score --model <dir> --texts <file.jsonl> \
//       --topk 256 --out scores.safetensors [--max-tokens 1024]
//
// Input JSONL: {"id": <int>, "text": "..."} per line ("id" optional,
// line index used otherwise). One forward pass per text; position i
// predicts token i+1. All tensors F32 so coyote::weights::SafeTensors
// reads them without new dtype support (ids < 2^24 are exact in f32).

import Foundation
import MLX
import MLXLMCommon
import MLXLLM
import Tokenizers

/// Local tokenizer loader — inlined from BadAppleMLX (that library
/// target has unrelated compile issues; the scorer only needs this).
struct LocalTokenizerLoader: Sendable, MLXLMCommon.TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        let upstream = try await Tokenizers.AutoTokenizer.from(modelFolder: directory)
        return HFTokenizer(upstream: upstream)
    }
}

private struct HFTokenizer: MLXLMCommon.Tokenizer {
    private let upstream: any Tokenizers.Tokenizer
    init(upstream: any Tokenizers.Tokenizer) { self.upstream = upstream }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }
    func convertTokenToId(_ token: String) -> Int? { upstream.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { upstream.convertIdToToken(id) }
    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext)
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }
}

struct Args {
    var mode = "score"
    var model = ""
    var texts = ""
    var out = "scores.safetensors"
    var topk = 256
    var maxTokens = 1024
    var addSpecial = false

    static func parse() -> Args {
        var a = Args()
        var it = CommandLine.arguments.dropFirst().makeIterator()
        if let first = it.next(), !first.hasPrefix("-") { a.mode = first }
        while let arg = it.next() {
            let val = { it.next() }
            switch arg {
            case "--model": a.model = val() ?? ""
            case "--texts": a.texts = val() ?? ""
            case "--out": a.out = val() ?? a.out
            case "--topk": a.topk = Int(val() ?? "") ?? a.topk
            case "--max-tokens": a.maxTokens = Int(val() ?? "") ?? a.maxTokens
            case "--add-special": a.addSpecial = true
            case "--help", "-h":
                print("usage: BadAppleTeacher score --model <dir> --texts <jsonl> [--topk K] [--out file] [--max-tokens N] [--add-special]")
                exit(0)
            default: FileHandle.standardError.write("unknown arg \(arg)\n".data(using: .utf8)!)
            }
        }
        return a
    }
}

struct InputText: Sendable {
    let id: Int
    let text: String
}

/// Per-position teacher scores for one text. Sendable: plain value types.
struct ScoredText: Sendable {
    var tokenIds: [Int] = []
    var nextTok: [Int] = []        // teacher id of token i+1
    var nextLogp: [Float] = []     // teacher logprob of that token
    var topkIds: [[Int]] = []      // per position, K ids (desc by logp)
    var topkLogp: [[Float]] = []   // per position, K logprobs
}

func readTexts(path: String) throws -> [InputText] {
    let data = try String(contentsOfFile: path, encoding: .utf8)
    var out: [InputText] = []
    for (i, line) in data.split(separator: "\n", omittingEmptySubsequences: true).enumerated() {
        let s = String(line)
        if s.hasPrefix("{") {
            guard let obj = try? JSONSerialization.jsonObject(with: Data(s.utf8)) as? [String: Any],
                  let text = obj["text"] as? String else {
                FileHandle.standardError.write("line \(i): bad json, skipped\n".data(using: .utf8)!)
                continue
            }
            out.append(InputText(id: (obj["id"] as? Int) ?? i, text: text))
        } else {
            out.append(InputText(id: i, text: s))
        }
    }
    return out
}

/// log-softmax top-k over one vocab row, plus the actual token's logp.
/// row is already log-probabilities.
/// Top-k over a vocab row via bounded min-heap — O(V) scan, keeps
/// the k largest (value, index) pairs. Returns ids/logp sorted desc.
func topk(of row: [Float], k: Int) -> (ids: [Int], logp: [Float]) {
    guard k > 0, row.count > k else {
        let idx = row.indices.sorted { row[$0] > row[$1] }.prefix(max(k, 0))
        return (ids: idx.map { $0 }, logp: idx.map { row[$0] })
    }
    // min-heap of (value, index); heap[0] is the smallest kept value
    var heap: [(Float, Int)] = []
    heap.reserveCapacity(k + 1)
    func siftDown(_ h: inout [(Float, Int)], _ start: Int) {
        let n = h.count
        var i = start
        while true {
            var s = i
            let l = 2 * i + 1, r = 2 * i + 2
            if l < n && h[l].0 < h[s].0 { s = l }
            if r < n && h[r].0 < h[s].0 { s = r }
            if s == i { break }
            h.swapAt(i, s)
            i = s
        }
    }
    for (idx, v) in row.enumerated() {
        if heap.count < k {
            heap.append((v, idx))
            // sift up
            var c = heap.count - 1
            while c > 0 {
                let p = (c - 1) / 2
                if heap[p].0 <= heap[c].0 { break }
                heap.swapAt(p, c)
                c = p
            }
        } else if v > heap[0].0 {
            heap[0] = (v, idx)
            siftDown(&heap, 0)
        }
    }
    heap.sort { $0.0 > $1.0 }
    return (ids: heap.map { $0.1 }, logp: heap.map { $0.0 })
}

@main
struct BadAppleTeacher {
    static func main() async {
        let args = Args.parse()
        guard args.mode == "score" else {
            FileHandle.standardError.write("only 'score' mode implemented\n".data(using: .utf8)!)
            exit(2)
        }
        guard !args.model.isEmpty, !args.texts.isEmpty else {
            FileHandle.standardError.write("--model and --texts required\n".data(using: .utf8)!)
            exit(2)
        }
        let texts = (try? readTexts(path: args.texts)) ?? []
        FileHandle.standardError.write("BadAppleTeacher: \(texts.count) texts, model \(args.model)\n".data(using: .utf8)!)

        let container: ModelContainer
        do {
            container = try await LLMModelFactory.shared.loadContainer(
                from: URL(fileURLWithPath: args.model),
                using: LocalTokenizerLoader()
            )
        } catch {
            FileHandle.standardError.write("model load failed: \(error)\n".data(using: .utf8)!)
            exit(1)
        }
        FileHandle.standardError.write("model loaded\n".data(using: .utf8)!)

        var allIds: [Int] = []       // text_id per scored position
        var allPos: [Int] = []
        var allNext: [Int] = []
        var allNextLogp: [Float] = []
        var allTopkIds: [Int] = []   // flattened [P*K]
        var allTopkLogp: [Float] = []
        var manifest: [[String: Any]] = []
        var totalPos = 0

        for (ti, input) in texts.enumerated() {
            let scored: ScoredText = await container.perform { context in
                var ids = context.tokenizer.encode(text: input.text, addSpecialTokens: args.addSpecial)
                if ids.count > args.maxTokens { ids = Array(ids.prefix(args.maxTokens)) }
                var out = ScoredText()
                out.tokenIds = ids
                guard ids.count >= 2 else { return out }

                let toks = MLXArray(ids).reshaped(1, ids.count)
                let logits = context.model(toks, cache: nil) // [1, L, V]
                // log-probabilities: logits - logsumexp(logits, axis=-1)
                let lse = logits.logSumExp(axis: -1, keepDims: true)
                let logp = logits - lse
                logp.eval()
                // one GPU→CPU transfer for the whole [1,L,V] logp —
                // per-position asArray would sync L times per text.
                let flat = logp.asArray(Float.self)
                let vocab = flat.count / max(ids.count, 1)

                let npos = ids.count - 1
                for i in 0..<npos {
                    let rowArr = Array(flat[i * vocab..<(i + 1) * vocab])
                    let (kIds, kLogp) = topk(of: rowArr, k: args.topk)
                    out.nextTok.append(ids[i + 1])
                    out.nextLogp.append(rowArr[ids[i + 1]])
                    out.topkIds.append(kIds)
                    out.topkLogp.append(kLogp)
                }
                return out
            }

            manifest.append([
                "text_id": input.id,
                "tokens": scored.tokenIds.count,
                "positions": scored.nextTok.count,
            ])
            for p in 0..<scored.nextTok.count {
                allIds.append(input.id)
                allPos.append(p)
                allNext.append(scored.nextTok[p])
                allNextLogp.append(scored.nextLogp[p])
                for j in 0..<scored.topkIds[p].count {
                    allTopkIds.append(scored.topkIds[p][j])
                    allTopkLogp.append(scored.topkLogp[p][j])
                }
            }
            totalPos += scored.nextTok.count
            if (ti + 1) % 10 == 0 {
                FileHandle.standardError.write("scored \(ti + 1)/\(texts.count) texts, \(totalPos) positions\n".data(using: .utf8)!)
            }
        }

        let p = totalPos
        let k = args.topk
        guard p > 0 else {
            FileHandle.standardError.write("no positions scored\n".data(using: .utf8)!)
            exit(1)
        }
        writeSafetensors(
            path: args.out,
            tensors: [
                ("text_id", [Int(p)], allIds.map { Float($0) }),
                ("pos", [Int(p)], allPos.map { Float($0) }),
                ("next_tok", [Int(p)], allNext.map { Float($0) }),
                ("next_logp", [Int(p)], allNextLogp),
                ("topk_ids", [Int(p), Int(k)], allTopkIds.map { Float($0) }),
                ("topk_logp", [Int(p), Int(k)], allTopkLogp),
            ]
        )
        // manifest sidecar
        let manPath = args.out + ".manifest.json"
        if let manData = try? JSONSerialization.data(withJSONObject: manifest, options: .prettyPrinted) {
            try? manData.write(to: URL(fileURLWithPath: manPath))
        }
        FileHandle.standardError.write("wrote \(args.out): \(p) positions x \(k) topk\n".data(using: .utf8)!)
    }
}

// Minimal safetensors writer: 8-byte LE header len + JSON header + raw F32 data.
func writeSafetensors(path: String, tensors: [(String, [Int], [Float])]) {
    var header: [String: Any] = [:]
    var offset = 0
    var blobs: [Data] = []
    for (name, shape, data) in tensors {
        var d = Data(capacity: data.count * 4)
        for v in data { var f = v; withUnsafeBytes(of: &f) { d.append(contentsOf: $0) } }
        blobs.append(d)
        header[name] = [
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [offset, offset + d.count],
        ]
        offset += d.count
    }
    let headerData = try! JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
    var out = Data()
    var hlen = UInt64(headerData.count).littleEndian
    out.append(contentsOf: withUnsafeBytes(of: &hlen) { Array($0) })
    out.append(headerData)
    for b in blobs { out.append(b) }
    try! out.write(to: URL(fileURLWithPath: path))
}
