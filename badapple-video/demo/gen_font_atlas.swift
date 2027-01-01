// ORBIT-REV HQ demo: font atlas generator (CoreText, build-time only).
// Renders ASCII 32..126 glyphs with real macOS system fonts into a compact
// binary atlas that the pure-std Rust renderer samples with bilinear filtering.
//
// Usage: swift demo/gen_font_atlas.swift demo/fonts
import Foundation
import CoreText
import CoreGraphics

let em = 128.0
let cell = 224
let padX = 10.0
let topPad = 18.0
let first: UInt32 = 32
let last: UInt32 = 126
let count = Int(last - first + 1)

struct AtlasSpec {
    let name: String
    let postscript: String
    let out: String
}

let specs = [
    AtlasSpec(name: "display", postscript: "AvenirNext-DemiBold", out: "display.bin"),
    AtlasSpec(name: "medium", postscript: "AvenirNext-Medium", out: "medium.bin"),
    AtlasSpec(name: "mono", postscript: "Menlo-Regular", out: "mono.bin"),
]

let outDir = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "demo/fonts"
try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)

func u32le(_ v: UInt32) -> [UInt8] {
    [UInt8(v & 0xFF), UInt8((v >> 8) & 0xFF), UInt8((v >> 16) & 0xFF), UInt8((v >> 24) & 0xFF)]
}
func f32le(_ v: Float) -> [UInt8] {
    u32le(v.bitPattern)
}

let colorSpace = CGColorSpaceCreateDeviceGray()

for spec in specs {
    let font = CTFontCreateWithName(spec.postscript as CFString, CGFloat(em), nil)
    let ascent = Double(CTFontGetAscent(font))
    let descent = Double(CTFontGetDescent(font))
    let baselineFromTop = topPad + ascent
    guard baselineFromTop + descent + 4.0 < Double(cell) else {
        fatalError("cell too small for \(spec.postscript): ascent \(ascent) descent \(descent)")
    }
    var advances = [Float]()
    var bitmaps = [UInt8]()
    bitmaps.reserveCapacity(count * cell * cell)
    let white = CGColor(gray: 1.0, alpha: 1.0)
    for code in first...last {
        let scalar = UnicodeScalar(code)!
        let s = String(scalar)
        let attrs: [NSAttributedString.Key: Any] = [
            NSAttributedString.Key(kCTFontAttributeName as String): font,
            NSAttributedString.Key(kCTForegroundColorAttributeName as String): white,
        ]
        let attr = NSAttributedString(string: s, attributes: attrs)
        let line = CTLineCreateWithAttributedString(attr)
        let adv = CTLineGetTypographicBounds(line, nil, nil, nil)
        advances.append(Float(adv))
        let buf = UnsafeMutablePointer<UInt8>.allocate(capacity: cell * cell)
        buf.initialize(repeating: 0, count: cell * cell)
        let ctx = CGContext(
            data: buf,
            width: cell,
            height: cell,
            bitsPerComponent: 8,
            bytesPerRow: cell,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        )!
        ctx.setFillColor(gray: 0.0, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: cell, height: cell))
        ctx.setShouldAntialias(true)
        ctx.setAllowsAntialiasing(true)
        ctx.setShouldSmoothFonts(false)
        let baselineCG = Double(cell) - baselineFromTop
        ctx.textPosition = CGPoint(x: padX, y: baselineCG)
        CTLineDraw(line, ctx)
        bitmaps.append(contentsOf: UnsafeBufferPointer(start: buf, count: cell * cell))
        buf.deallocate()
    }
    var data = [UInt8]()
    data.append(contentsOf: Array("ORF1".utf8))
    data.append(contentsOf: u32le(UInt32(cell)))
    data.append(contentsOf: u32le(UInt32(em)))
    data.append(contentsOf: u32le(UInt32(first)))
    data.append(contentsOf: u32le(UInt32(count)))
    data.append(contentsOf: f32le(Float(padX)))
    data.append(contentsOf: f32le(Float(baselineFromTop)))
    data.append(contentsOf: f32le(Float(ascent)))
    data.append(contentsOf: f32le(Float(descent)))
    for a in advances { data.append(contentsOf: f32le(a)) }
    data.append(contentsOf: bitmaps)
    let path = "\(outDir)/\(spec.out)"
    try Data(data).write(to: URL(fileURLWithPath: path))
    print("wrote \(path) postscript=\(CTFontCopyPostScriptName(font)) ascent=\(ascent) descent=\(descent) bytes=\(data.count)")
}
