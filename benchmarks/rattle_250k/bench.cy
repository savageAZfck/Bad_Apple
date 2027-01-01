// bench.cy — Coyote (coyote-apple) implementation of the 250,000-line
// key aggregation benchmark.

cap fs

host fn main() -> i64 {
    let text = read_file("input.txt");
    let lines = split(text, "\n");
    var sums: {str: i64} = {};
    var seen = 0;
    var i = 0;
    while i < len(lines) {
        let line = lines[i];
        if len(line) > 0 {
            let parts = split(line, " ");
            if len(parts) >= 2 {
                let k = parts[0];
                let v = i64(parse_num(parts[1]));
                if has(sums, k) {
                    sums[k] = sums[k] + v;
                } else {
                    sums[k] = v;
                }
                seen += 1;
            }
        }
        i += 1;
    }

    var total = 0;
    var checksum = 0;
    var kk = 0;
    while kk < 1024 {
        var s = 0;
        let key = str(kk);
        if has(sums, key) {
            s = sums[key];
        }
        total += s;
        checksum = (checksum * 131 + (kk * 1000003 + s) % 1000000007) % 1000000007;
        kk += 1;
    }
    print("checksum=" + str(checksum) + " total=" + str(total) + " keys=1024 lines=" + str(seen));
    return 0;
}
