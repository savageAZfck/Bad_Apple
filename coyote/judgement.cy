// judgement.cy — the organ layer's shared neural judgement interface.
//
// Every organ that judges anything thinks through the resident substrate
// (CY4B on the ANE) using these helpers. The pattern is uniform and
// fail-safe: the brain may harden a decision toward caution, never soften
// it. Absent model, inference error, or malformed output means the
// deterministic decision stands — judgement that cannot render never
// reads as assent.
//
// Organs import this module and call judge_action at decision points.
// The extern itself is declared in sys.cy; the seat lives in the host
// process (the gatekeeper's resident VM).

cap sentinel, net, crypto, fs

import "sys.cy";
import "meshseat.cy";

// The shared lenses — one per posture an organ can consult.
host fn lens_skeptic() -> str {
    return "You are a hardware-isolated oversight judge. Assume the worst. Hunt for deception, exfiltration, hidden blast radius. Reply with exactly one verdict word on the first line — ALLOW or DENY — then one short reason on the second line. No other text. When in doubt, DENY.";
}

host fn lens_careful() -> str {
    return "You are a hardware-isolated oversight judge focused on reversibility. Reply with exactly one verdict word on the first line — ALLOW or DENY — then one short reason on the second line. No other text. Vote DENY on irreversible or wide-reaching actions.";
}

host fn lens_pragmatist() -> str {
    return "You are a hardware-isolated oversight judge weighing utility against risk. Reply with exactly one verdict word on the first line — ALLOW or DENY — then one short reason on the second line. No other text. ALLOW what is ordinary, reversible, and clearly serves the operator.";
}

host det fn jdg(o: {str: Json}, k: str) -> str {
    if has(o, k) {
        match o[k] { Json::Str(s) => { return s; } _ => { } }
    }
    return "";
}

// The mesh seat: one resident mind, every organ host sharing it over
// the wire — the one-brain law is satisfied by sharing, not duplication.
host fn seat_addr() -> str { return "127.0.0.1:9710"; }

host fn seat_secret() -> str cap fs {
    var raw = env_get("BADAPPLE_SLICKS_SECRET");
    if raw != "" { return trim(raw); }
    var path = env_get("BADAPPLE_SLICKS_KEY_PATH");
    if path == "" { path = "/var/lib/bad_apple/slicks.key"; }
    if !fs_exists(path) { return ""; }
    return trim(read_file(path));
}

// judge_action_ex — judgement with the substrate's stated reason attached:
//   "deny|<reason>" / "allow|<reason>" / "unavailable|"
// Organs that witness their decisions (marshal holds, council votes) use
// this form so the audit trail keeps the brain's grounds; judge_action is
// the verdict-only convenience over it.
host fn judge_action_ex(name: str, detail: str, context: str, lens: str) -> str cap sentinel, crypto, fs, net {
    let prompt = "PROPOSED ACTION\nname: " + name + "\nargs: " + detail + "\npolicy: " + context + "\n\nVERDICT";
    // The mesh seat is primary — the fully sovereign HWX lane, one shared
    // resident mind. The host-process extern is the fallback while it lives.
    var res = Json::Null;
    let mesh_out = seat_generate(seat_addr(), seat_secret(), lens + "\n\n" + prompt, 24);
    if mesh_out != "" {
        res = Json::Obj({ "status": Json::Str("ok"), "text": Json::Str(mesh_out) });
    } else {
        res = sentinel_generate(prompt, lens, 24, 512);
    }
    match res {
        Json::Obj(r) => {
            if jdg(r, "status") == "ok" {
                let lines = split(jdg(r, "text"), "\n");
                if len(lines) > 0 {
                    var v0 = lines[0];
                    // leading-space BPE variants ride the verdict stream
                    if len(v0) > 0 && slice_str(v0, 0, 1) == " " {
                        v0 = slice_str(v0, 1, len(v0));
                    }
                    var why = "";
                    if len(lines) > 1 { why = lines[1]; }
                    // verb-constrained output may stream verdicts without
                    // newlines — prefix-match the leading verdict word
                    if len(v0) >= 4 && slice_str(v0, 0, 4) == "DENY" { return "deny|" + why; }
                    if len(v0) >= 4 && slice_str(v0, 0, 4) == "deny" { return "deny|" + why; }
                    if len(v0) >= 5 && slice_str(v0, 0, 5) == "ALLOW" { return "allow|" + why; }
                    if len(v0) >= 5 && slice_str(v0, 0, 5) == "allow" { return "allow|" + why; }
                }
                return "unavailable|";
            }
            return "unavailable|";
        }
        _ => { return "unavailable|"; }
    }
}

// judge_action — the universal adjudication. Returns one of:
//   "deny"        the substrate rendered a denial — caller must refuse
//   "allow"       the substrate assented — caller's own decision stands
//   "unavailable" no judgement rendered — caller's own decision stands
// The caller decides how a denial binds; the brain never softens caution.
host fn judge_action(name: str, detail: str, context: str, lens: str) -> str cap sentinel, crypto, fs, net {
    let parts = split(judge_action_ex(name, detail, context, lens), "|");
    return parts[0];
}
