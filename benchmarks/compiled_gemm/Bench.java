import java.util.Arrays;

public class Bench {
    static final int N = 512;
    static final int REPS = 3;

    public static void main(String[] args) {
        int count = N * N;
        float[] a = new float[count];
        float[] b = new float[count];
        float[] c = new float[count];

        long s = 123456789L;
        for (int i = 0; i < count; i++) {
            s ^= s << 13;
            s ^= s >>> 7;
            s ^= s << 17;
            a[i] = (float) Long.remainderUnsigned(s, 1000L) / 1000.0f;
            s ^= s << 13;
            s ^= s >>> 7;
            s ^= s << 17;
            b[i] = (float) Long.remainderUnsigned(s, 1000L) / 1000.0f;
        }

        double[] times = new double[REPS];
        for (int r = 0; r <= REPS; r++) {
            long t0 = System.nanoTime();
            for (int i = 0; i < N; i++) {
                for (int j = 0; j < N; j++) {
                    float acc = 0.0f;
                    for (int k = 0; k < N; k++) {
                        acc += a[i * N + k] * b[j * N + k];
                    }
                    c[i * N + j] = acc;
                }
            }
            double dt = (System.nanoTime() - t0) / 1e6;
            if (r > 0) {
                times[r - 1] = dt;
            }
        }
        Arrays.sort(times);
        double checksum = 0.0;
        for (int i = 0; i < count; i++) {
            checksum += (double) c[i];
        }
        System.out.printf("median_ms=%.3f min_ms=%.3f checksum=%.3f%n",
                times[REPS / 2], times[0], checksum);
    }
}
