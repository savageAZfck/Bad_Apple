// meshseat.cy — the organ layer's native client to the resident mind-seat.
//
// The seat is a ranknode-hosted CY4B decode organism (int8, self-emitted
// HWX programs — the fully sovereign lane). This module speaks the mesh
// wire protocol in-language: mutual-HMAC handshake, AES-256-GCM sealed
// packets, length-prefixed frames. No Rust anywhere in the path — the
// organs reach the mind through their own language over their own mesh.
//
// Protocol (wire.rs):
//   handshake: server sends {"op":"auth","text":nonce} plaintext frame;
//     client answers HMAC(secret, "mb-c:"+nonce); server replies auth-ok
//     with HMAC(secret, "mb-s:"+nonce) as counter-proof.
//   packets:   inner = [u32be jsonLen][json][payload], sealed with
//     AES-256-GCM key=sha256(secret), wire = [u32be ctLen][nonce||ct||tag].
//   inference: {"op":"generate","prompt":...,"maxTokens":N} → a stream of
//     {"op":"result","token":id} frames ending with done:true + text.

cap net, crypto

import "sys.cy";
import "strlib.cy";

host det fn ms_jstr(o: {str: Json}, k: str) -> str {
    if has(o, k) {
        match o[k] { Json::Str(s) => { return s; } _ => { } }
    }
    return "";
}

host det fn ms_jbool(o: {str: Json}, k: str) -> bool {
    if has(o, k) {
        match o[k] { Json::Bool(b) => { return b; } _ => { } }
    }
    return false;
}

// exact-byte receive — net_recv may return short counts
host fn ms_recv_exact(h: i64, nbytes: i64) -> str cap net {
    var acc = "";
    var need = nbytes;
    while need > 0 {
        let chunk = net_recv(h, need);
        if chunk == "" { return ""; }
        acc = acc + chunk;
        need = need - len(chunk) / 2;
    }
    return acc;
}

// plaintext frame read — [u32be len][json], handshake phase only
host fn ms_read_frame_plain(h: i64) -> str cap net {
    let lenhex = ms_recv_exact(h, 4);
    if lenhex == "" { return ""; }
    let n = hex_to_i64(lenhex);
    if n <= 0 || n > 65536 { return ""; }
    let jhex = ms_recv_exact(h, n);
    if jhex == "" { return ""; }
    return hex_decode(jhex);
}

// plaintext frame write
host fn ms_write_frame_plain(h: i64, json: str) -> bool cap net {
    let jhex = hex_encode(json);
    return net_send(h, u32be_hex(len(jhex) / 2) + jhex);
}

// mutual-auth handshake — returns true when the counter-proof verifies
host fn ms_handshake(h: i64, secret: str) -> bool cap net {
    let challenge = ms_read_frame_plain(h);
    if challenge == "" { return false; }
    var nonce = "";
    match json_parse(challenge) {
        Json::Obj(o) => {
            if ms_jstr(o, "op") != "auth" { return false; }
            nonce = ms_jstr(o, "text");
        }
        _ => { return false; }
    }
    if nonce == "" { return false; }
    let proof = hmac_sha256(secret, "mb-c:" + nonce);
    let resp = json_emit(Json::Obj({ "op": Json::Str("auth"), "text": Json::Str(proof) }));
    if !ms_write_frame_plain(h, resp) { return false; }
    let reply = ms_read_frame_plain(h);
    match json_parse(reply) {
        Json::Obj(o) => {
            if ms_jstr(o, "op") != "auth-ok" { return false; }
            return ms_jstr(o, "text") == hmac_sha256(secret, "mb-s:" + nonce);
        }
        _ => { return false; }
    }
}

// sealed packet write — inner = [u32be jsonLen][json][payload]
host fn ms_write_sealed(h: i64, keyhex: str, json: str) -> bool cap net, crypto {
    let jhex = hex_encode(json);
    let inner = u32be_hex(len(jhex) / 2) + jhex;
    let ct = aead_seal(keyhex, inner);
    if ct == "" { return false; }
    return net_send(h, u32be_hex(len(ct) / 2) + ct);
}

// sealed packet read — returns frame json text, "" on close/auth-fail
host fn ms_read_sealed(h: i64, keyhex: str) -> str cap net, crypto {
    let lenhex = ms_recv_exact(h, 4);
    if lenhex == "" { return ""; }
    let n = hex_to_i64(lenhex);
    if n <= 0 || n > 134217728 { return ""; }
    let cthex = ms_recv_exact(h, n);
    if cthex == "" { return ""; }
    let inner = aead_open(keyhex, cthex);
    if inner == "" { return ""; }
    let jlen = hex_to_i64(slice_str(inner, 0, 8));
    let jhex = slice_str(inner, 8, 8 + jlen * 2);
    return hex_decode(jhex);
}

// seat_generate — one round-trip inference against the resident mind.
// Returns the decoded text, or "" on any failure (caller degrades —
// judgement that cannot render never reads as assent).
host fn seat_generate(addr: str, secret: str, prompt: str, max_tokens: i64) -> str cap net, crypto {
    let h = net_tcp_connect(addr);
    if h < 0 { return ""; }
    if !ms_handshake(h, secret) {
        net_close(h);
        return "";
    }
    let keyhex = sha256(secret);
    let req = json_emit(Json::Obj({
        "op": Json::Str("generate"),
        "prompt": Json::Str(prompt),
        "maxTokens": Json::Num(f64(max_tokens)),
    }));
    if !ms_write_sealed(h, keyhex, req) {
        net_close(h);
        return "";
    }
    var answer = "";
    var reading = true;
    while reading {
        let frame = ms_read_sealed(h, keyhex);
        if frame == "" {
            reading = false;
        } else {
            match json_parse(frame) {
                Json::Obj(o) => {
                    if ms_jstr(o, "op") == "error" { reading = false; }
                    if ms_jbool(o, "done") {
                        answer = ms_jstr(o, "text");
                        reading = false;
                    }
                }
                _ => { reading = false; }
            }
        }
    }
    net_close(h);
    return answer;
}

// seat_ping — liveness probe, cheap enough for health checks.
host fn seat_ping(addr: str, secret: str) -> bool cap net, crypto {
    let h = net_tcp_connect(addr);
    if h < 0 { return false; }
    if !ms_handshake(h, secret) {
        net_close(h);
        return false;
    }
    let keyhex = sha256(secret);
    let req = json_emit(Json::Obj({ "op": Json::Str("ping") }));
    var ok = false;
    if ms_write_sealed(h, keyhex, req) {
        let frame = ms_read_sealed(h, keyhex);
        match json_parse(frame) {
            Json::Obj(o) => { ok = ms_jstr(o, "text") == "pong"; }
            _ => { }
        }
    }
    net_close(h);
    return ok;
}
