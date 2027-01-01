using System;
using System.IO;

class Program
{
    static void Main()
    {
        long[] sums = new long[1024];
        long lines = 0;
        using (var reader = new StreamReader("input.txt"))
        {
            string? line;
            while ((line = reader.ReadLine()) != null)
            {
                int sp = line.IndexOf(' ');
                if (sp <= 0)
                {
                    continue;
                }
                int k = int.Parse(line.AsSpan(0, sp));
                long v = long.Parse(line.AsSpan(sp + 1));
                if (k >= 0 && k < 1024)
                {
                    sums[k] += v;
                    lines++;
                }
            }
        }

        long m = 1000000007L;
        long total = 0;
        long checksum = 0;
        for (int i = 0; i < 1024; i++)
        {
            long s = sums[i];
            total += s;
            checksum = (checksum * 131 + ((long)i * 1000003L + s) % m) % m;
        }
        Console.WriteLine($"checksum={checksum} total={total} keys=1024 lines={lines}");
    }
}
