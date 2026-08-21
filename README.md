# CUDA SGEMM vs. cuBLAS

一个可直接运行的 CUDA 单精度矩阵乘法（SGEMM）示例，用共享内存 tiled kernel 与 cuBLAS 做性能和数值结果对比。核心实现位于 `sgemm/sgemm.cu`。

## 功能

- 计算 row-major 矩阵乘法：`C = op(A) * op(B)`
- 支持 `SGEMM_NN`、`SGEMM_NT`、`SGEMM_TN`、`SGEMM_TT`
- 使用模板生成四个编译期特化 kernel，计算循环内没有动态转置分支
- 支持自定义 `lda`、`ldb`、`ldc` 和带 padding 的矩阵布局
- 支持 strided batched SGEMM，通过 `grid.z` 选择 batch
- 自定义 `16 x 16` shared-memory tiled kernel
- 使用 CUDA events 进行 warmup 和 GPU 端计时
- 与 `cublasSgemmStridedBatched` 对比平均耗时和 GFLOP/s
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

测试单个转置组合：

```bash
./build/sgemm_bench --m 1024 --n 768 --k 512 --trans-a T --trans-b N
```

一次验证 NN、NT、TN、TT 四种组合：

```bash
./build/sgemm_bench --m 513 --n 769 --k 257 --all-transposes
```

测试 batch 和非连续 batch stride：

```bash
./build/sgemm_bench \
  --m 128 --n 96 --k 64 \
  --batch-count 7 \
  --lda 136 --ldb 104 --ldc 112 \
  --stride-a 18000 --stride-b 10240 --stride-c 14400 \
  --all-transposes
```

`lda/ldb/ldc` 和 `stride-a/b/c` 的单位都是元素，不是字节。不传时程序会根据矩阵存储形状生成紧凑布局。使用 `--all-transposes` 时，显式 leading dimension 必须同时满足四种存储形状。

Windows 下如果使用 Visual Studio 生成器，执行：

```powershell
cmake --build build --config Release
.\build\Release\sgemm_bench.exe --m 2048 --n 2048 --k 2048
```

## 说明

cuBLAS 默认按 column-major 解释内存。为了保持输入和输出在主机侧都是 row-major，程序交换 A、B 的传参顺序，计算：

```text
C_col = op(B_col) * op(A_col) = (op(A_row) * op(B_row))^T
```

转置标志仍跟随各自的原始矩阵，因此四种组合都能使用同一块输入内存与 cuBLAS 对照。输出的线性内存布局与 row-major 的 `C` 完全一致，无需额外转置或拷贝。

自定义 kernel 是教学和基准用途的基础 tiled 实现；cuBLAS 通常会使用更复杂的 kernel、寄存器分块和 Tensor Core 路径，因此在现代 GPU 上通常会更快。
