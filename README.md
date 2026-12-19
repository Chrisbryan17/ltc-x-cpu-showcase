# LTC-X | CPU inference and stability

I built a C++ liquid time-constant network variant using factorized time constants and a semi-implicit update. In an archived pinned-core Intel i5-1335U test, at 1,024 neurons with standard tanh, the measured time per step fell from **479.597 μs to 361.434 μs** (24.6% lower). The rational-tanh variant was slower than its matched rational baseline.

Separate archive checks recorded 90.70% sequential MNIST accuracy for both baseline and LTC-X on 10,000 examples. Four configurations completed 100,000 steps without nonfinite values or guard violations at the tested size and seed. These are historical tests, not a general stability guarantee or a measured ARM speedup. Source and original receipts are not included.
