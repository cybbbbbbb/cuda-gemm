# CUDA SGEMM vs. cuBLAS

一个 row-major CUDA SGEMM 基准：自定义 shared-memory tiled kernel，并与 cuBLAS 对比正确性和性能。

## 支持范围

- `SGEMM_NN / NT / TN / TT`：模板生成四个编译期特化 kernel，计算循环内没有动态转置分支
- `lda / ldb / ldc`：支持带 padding 的矩阵
- `batch_count + stride_a/b/c`：支持 strided batched SGEMM
- CUDA events 计时，输出耗时、GFLOP/s 和数值误差
- 使用 `cublasSgemmStridedBatched` 作为参考结果

程序计算 `C[M, N] = op(A) × op(B)`：

| 组合 | 计算 |
| --- | --- |
| `NN` | `A × B` |
| `NT` | `A × Bᵀ` |
| `TN` | `Aᵀ × B` |
| `TT` | `Aᵀ × Bᵀ` |

## 构建

需要 CUDA Toolkit、NVIDIA GPU 和 CMake 3.18+：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
```

也可以直接使用 nvcc：

```bash
nvcc -O3 -std=c++17 sgemm/sgemm.cu -lcublas -o sgemm_bench
```

## 运行

默认运行 `M=N=K=2048`、`batch_count=1`、`SGEMM_NN`：

```bash
./build/sgemm_bench
```

验证四种转置组合：

```bash
./build/sgemm_bench --m 513 --n 769 --k 257 --all-transposes
```

验证 batch、padding 和非紧凑 stride：

```bash
./build/sgemm_bench \
  --m 128 --n 96 --k 64 --batch-count 7 \
  --lda 136 --ldb 104 --ldc 112 \
  --stride-a 18000 --stride-b 10240 --stride-c 14400 \
  --all-transposes
```

`lda/ldb/ldc` 和 `stride-a/b/c` 的单位均为元素；不传时使用紧凑布局。运行 `./build/sgemm_bench --help` 查看全部参数。

每个组合都会输出自定义 kernel 与 cuBLAS 的耗时、GFLOP/s、最大误差和 `PASS/FAIL`。任一结果不匹配时，程序返回非零退出码。

## 实现说明

cuBLAS 使用 column-major 布局。参考实现通过交换 A、B 的传参顺序适配 row-major，不复制数据，也不执行物理转置。

该 kernel 用于学习和基准对比；cuBLAS 使用更复杂的分块、寄存器和硬件加速策略，通常性能更高。
