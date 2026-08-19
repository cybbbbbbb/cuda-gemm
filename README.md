# CUDA SGEMM vs. cuBLAS

一个可直接运行的 CUDA 单精度矩阵乘法（SGEMM）示例，用共享内存 tiled kernel 与 cuBLAS `cublasSgemm` 做性能和数值结果对比。核心实现位于 `sgemm/sgemm.cu`。

## 功能

- 计算 row-major 矩阵乘法：`C[M, N] = A[M, K] * B[K, N]`
- 自定义 `16 x 16` shared-memory tiled kernel
- 使用 CUDA events 进行 warmup 和 GPU 端计时
- 与 cuBLAS SGEMM 对比平均耗时和 GFLOP/s
- 将自定义 kernel 的结果与 cuBLAS 结果进行最大绝对误差和相对误差校验

## 构建

需要安装 CUDA Toolkit、支持 CUDA 的 NVIDIA GPU 和 CMake 3.18+：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
```

也可以直接使用 `nvcc`：

```bash
nvcc -O3 -std=c++17 sgemm/sgemm.cu -lcublas -o sgemm_bench
```

## 运行

默认测试 `2048 x 2048 x 2048`：

```bash
./build/sgemm_bench
```

自定义矩阵尺寸和迭代次数：

```bash
./build/sgemm_bench --m 4096 --n 4096 --k 4096 --warmup 5 --iterations 20
```

Windows 下如果使用 Visual Studio 生成器，执行：

```powershell
cmake --build build --config Release
.\build\Release\sgemm_bench.exe --m 2048 --n 2048 --k 2048
```

## 说明

cuBLAS 默认按 column-major 解释内存。为了保持输入和输出在主机侧都是 row-major，程序将同一块内存视为转置后的 column-major 矩阵，并调用：

```text
C_col = B_col * A_col = (A_row * B_row)^T
```

因此 cuBLAS 输出的线性内存布局与 row-major 的 `C` 完全一致，无需额外转置或拷贝。

自定义 kernel 是教学和基准用途的基础 tiled 实现；cuBLAS 通常会使用更复杂的 kernel、寄存器分块和 Tensor Core 路径，因此在现代 GPU 上通常会更快。
