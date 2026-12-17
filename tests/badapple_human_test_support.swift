import Foundation

// Test-only stand-in for the daemon engine used by BadAppleErasure.
// The real BadAppleEngine links the MLX runtime, which these logic tests
// intentionally do not build.
final class BadAppleEngine {
    static let shared = BadAppleEngine()

    private init() {}

    func auditDaemonEvent(type: String, data: [String: Any]) {}
}
