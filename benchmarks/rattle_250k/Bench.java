import java.io.BufferedReader;
import java.io.FileReader;

public class Bench {
    public static void main(String[] args) throws Exception {
        long[] sums = new long[1024];
        long lines = 0;
        try (BufferedReader in = new BufferedReader(new FileReader("input.txt"), 1 << 16)) {
            String line;
            while ((line = in.readLine()) != null) {
                int sp = line.indexOf(' ');
                if (sp <= 0) {
                    continue;
                }
                int k = Integer.parseInt(line.substring(0, sp));
                long v = Long.parseLong(line.substring(sp + 1));
                if (k >= 0 && k < 1024) {
                    sums[k] += v;
                    lines++;
                }
            }
        }

        long m = 1000000007L;
        long total = 0;
        long checksum = 0;
        for (int i = 0; i < 1024; i++) {
            long s = sums[i];
            total += s;
            checksum = (checksum * 131 + ((long) i * 1000003L + s) % m) % m;
        }
        System.out.println("checksum=" + checksum + " total=" + total
                + " keys=1024 lines=" + lines);
    }
}
