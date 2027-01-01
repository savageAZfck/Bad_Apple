using System;
using System.Diagnostics;

class Program
{
    const int N = 512;
    const int REPS = 3;

    static void Main()
    {
        int count = N * N;
        float[] a = new float[count];
        float[] b = new float[count];
        float[] c = new float[count];

        ulong s = 123456789UL;
        for (int i = 0; i < count; i++)
        {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            a[i] = (float)(s % 1000UL) / 1000.0f;
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            b[i] = (float)(s % 1000UL) / 1000.0f;
        }

        double[] times = new double[REPS];
        for (int r = 0; r <= REPS; r++)
        {
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < N; i++)
            {
                for (int j = 0; j < N; j++)
                {
                    float acc = 0.0f;
                    for (int k = 0; k < N; k++)
                    {
                        acc += a[i * N + k] * b[j * N + k];
                    }
                    c[i * N + j] = acc;
                }
            }
            sw.Stop();
            if (r > 0)
            {
                times[r - 1] = sw.Elapsed.TotalMilliseconds;
            }
        }
        Array.Sort(times);
        double checksum = 0.0;
        for (int i = 0; i < count; i++)
        {
            checksum += (double)c[i];
        }
        Console.WriteLine($"median_ms={times[REPS / 2]:F3} min_ms={times[0]:F3} checksum={checksum:F3}");
    }
}
