#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kTile = 16;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        const cudaError_t error__ = (call);                                    \
        if (error__ != cudaSuccess) {                                          \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__     \
                      << ": " << cudaGetErrorString(error__) << '\n';         \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                       \
    } while (false)

#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        const cublasStatus_t status__ = (call);                                \
        if (status__ != CUBLAS_STATUS_SUCCESS) {                               \
            std::cerr << "cuBLAS error at " << __FILE__ << ":" << __LINE__   \
                      << ": status " << static_cast<int>(status__) << '\n';   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                       \
    } while (false)

enum class Transpose {
    kN,
    kT,
};

char transpose_character(Transpose transpose) {
    return transpose == Transpose::kN ? 'N' : 'T';
}

// Row-major strided-batched SGEMM:
// C[batch, M, N] = op(A[batch]) * op(B[batch]).
//
// TransA and TransB are compile-time parameters. The host performs one
// dispatch before launch, so the generated NN/NT/TN/TT kernels contain no
// runtime transpose branch in the tile-loading loop.
template <bool TransA, bool TransB>
__global__ void sgemm_tiled_strided_batched_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k,
    int lda,
    int ldb,
    int ldc,
    std::size_t stride_a,
    std::size_t stride_b,
    std::size_t stride_c,
    float alpha,
    float beta) {
    __shared__ float a_tile[kTile][kTile];
    __shared__ float b_tile[kTile][kTile];

    const std::size_t batch = blockIdx.z;
    const float* batch_a = a + batch * stride_a;
    const float* batch_b = b + batch * stride_b;
    float* batch_c = c + batch * stride_c;

    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.x;

    float accumulator = 0.0f;
    const int tile_count = (k + kTile - 1) / kTile;

    for (int tile = 0; tile < tile_count; ++tile) {
        const int a_k = tile * kTile + threadIdx.x;
        const int b_k = tile * kTile + threadIdx.y;

        float a_value = 0.0f;
        if (row < m && a_k < k) {
            if constexpr (TransA) {
                a_value = batch_a[a_k * lda + row];
            } else {
                a_value = batch_a[row * lda + a_k];
            }
        }

        float b_value = 0.0f;
        if (b_k < k && col < n) {
            if constexpr (TransB) {
                b_value = batch_b[col * ldb + b_k];
            } else {
                b_value = batch_b[b_k * ldb + col];
            }
        }

        a_tile[threadIdx.y][threadIdx.x] = a_value;
        b_tile[threadIdx.y][threadIdx.x] = b_value;
        __syncthreads();

#pragma unroll
        for (int inner = 0; inner < kTile; ++inner) {
            accumulator += a_tile[threadIdx.y][inner] *
                           b_tile[inner][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        const std::size_t index = static_cast<std::size_t>(row) * ldc + col;
        batch_c[index] = alpha * accumulator + beta * batch_c[index];
    }
}

void launch_custom_sgemm(const float* a,
                         const float* b,
                         float* c,
                         int m,
                         int n,
                         int k,
                         int lda,
                         int ldb,
                         int ldc,
                         std::size_t stride_a,
                         std::size_t stride_b,
                         std::size_t stride_c,
                         int batch_count,
                         Transpose trans_a,
                         Transpose trans_b,
                         float alpha,
                         float beta) {
    const dim3 block(kTile, kTile);
    const dim3 grid((n + kTile - 1) / kTile,
                    (m + kTile - 1) / kTile,
                    batch_count);

#define LAUNCH_SGEMM(trans_a_value, trans_b_value)                             \
    sgemm_tiled_strided_batched_kernel<trans_a_value, trans_b_value>           \
        <<<grid, block>>>(a,                                                   \
                          b,                                                   \
                          c,                                                   \
                          m,                                                   \
                          n,                                                   \
                          k,                                                   \
                          lda,                                                 \
                          ldb,                                                 \
                          ldc,                                                 \
                          stride_a,                                            \
                          stride_b,                                            \
                          stride_c,                                            \
                          alpha,                                               \
                          beta)

    if (trans_a == Transpose::kN && trans_b == Transpose::kN) {
        LAUNCH_SGEMM(false, false);
    } else if (trans_a == Transpose::kN && trans_b == Transpose::kT) {
        LAUNCH_SGEMM(false, true);
    } else if (trans_a == Transpose::kT && trans_b == Transpose::kN) {
        LAUNCH_SGEMM(true, false);
    } else {
        LAUNCH_SGEMM(true, true);
    }

#undef LAUNCH_SGEMM
}

void fill_matrix(float* matrix, std::size_t elements, std::mt19937& generator) {
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    for (std::size_t i = 0; i < elements; ++i) {
        matrix[i] = distribution(generator);
    }
}

struct ErrorSummary {
    float max_absolute = 0.0f;
    float max_scaled_relative = 0.0f;
    bool passed = true;
};

ErrorSummary compare_results(const float* custom,
                             const float* reference,
                             int m,
                             int n,
                             int ldc,
                             std::size_t stride_c,
                             int batch_count) {
    constexpr float absolute_tolerance = 2.0e-3f;
    constexpr float relative_tolerance = 2.0e-3f;
    ErrorSummary summary;

    for (int batch = 0; batch < batch_count; ++batch) {
        const std::size_t batch_offset =
            static_cast<std::size_t>(batch) * stride_c;
        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < n; ++col) {
                const std::size_t index =
                    batch_offset + static_cast<std::size_t>(row) * ldc + col;
                const float difference =
                    std::fabs(custom[index] - reference[index]);
                const float scaled_denominator =
                    std::max(std::fabs(reference[index]), 1.0f);
                const float tolerance = absolute_tolerance +
                                        relative_tolerance *
                                            std::fabs(reference[index]);

                summary.max_absolute =
                    std::max(summary.max_absolute, difference);
                summary.max_scaled_relative =
                    std::max(summary.max_scaled_relative,
                             difference / scaled_denominator);
                summary.passed = summary.passed && difference <= tolerance;
            }
        }
    }
    return summary;
}

float benchmark_custom(const float* a,
                       const float* b,
                       float* c,
                       int m,
                       int n,
                       int k,
                       int lda,
                       int ldb,
                       int ldc,
                       std::size_t stride_a,
                       std::size_t stride_b,
                       std::size_t stride_c,
                       int batch_count,
                       Transpose trans_a,
                       Transpose trans_b,
                       int warmup,
                       int iterations) {
    for (int i = 0; i < warmup; ++i) {
        launch_custom_sgemm(a, b, c, m, n, k, lda, ldb, ldc,
                            stride_a, stride_b, stride_c, batch_count,
                            trans_a, trans_b, 1.0f, 0.0f);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        launch_custom_sgemm(a, b, c, m, n, k, lda, ldb, ldc,
                            stride_a, stride_b, stride_c, batch_count,
                            trans_a, trans_b, 1.0f, 0.0f);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return elapsed_ms / static_cast<float>(iterations);
}

// cuBLAS uses column-major matrices. Reversing the row-major operands computes
// C_row^T = op(B_row)^T * op(A_row)^T in the same linear output buffer.
float benchmark_cublas(cublasHandle_t handle,
                       const float* a,
                       const float* b,
                       float* c,
                       int m,
                       int n,
                       int k,
                       int lda,
                       int ldb,
                       int ldc,
                       std::size_t stride_a,
                       std::size_t stride_b,
                       std::size_t stride_c,
                       int batch_count,
                       Transpose trans_a,
                       Transpose trans_b,
                       int warmup,
                       int iterations) {
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;
    const cublasOperation_t cublas_trans_a =
        trans_a == Transpose::kN ? CUBLAS_OP_N : CUBLAS_OP_T;
    const cublasOperation_t cublas_trans_b =
        trans_b == Transpose::kN ? CUBLAS_OP_N : CUBLAS_OP_T;

    for (int i = 0; i < warmup; ++i) {
        CUBLAS_CHECK(cublasSgemmStridedBatched(handle,
                                               cublas_trans_b,
                                               cublas_trans_a,
                                               n, m, k, &alpha,
                                               b, ldb, stride_b,
                                               a, lda, stride_a,
                                               &beta,
                                               c, ldc, stride_c,
                                               batch_count));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        CUBLAS_CHECK(cublasSgemmStridedBatched(handle,
                                               cublas_trans_b,
                                               cublas_trans_a,
                                               n, m, k, &alpha,
                                               b, ldb, stride_b,
                                               a, lda, stride_a,
                                               &beta,
                                               c, ldc, stride_c,
                                               batch_count));
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return elapsed_ms / static_cast<float>(iterations);
}

struct Options {
    int m = 2048;
    int n = 2048;
    int k = 2048;
    int batch_count = 1;
    int lda = 0;
    int ldb = 0;
    int ldc = 0;
    std::size_t stride_a = 0;
    std::size_t stride_b = 0;
    std::size_t stride_c = 0;
    int warmup = 5;
    int iterations = 20;
    Transpose trans_a = Transpose::kN;
    Transpose trans_b = Transpose::kN;
    bool all_transposes = false;
};

struct Layout {
    int lda = 0;
    int ldb = 0;
    int ldc = 0;
    std::size_t matrix_a_elements = 0;
    std::size_t matrix_b_elements = 0;
    std::size_t matrix_c_elements = 0;
    std::size_t stride_a = 0;
    std::size_t stride_b = 0;
    std::size_t stride_c = 0;
    std::size_t total_a_elements = 0;
    std::size_t total_b_elements = 0;
    std::size_t total_c_elements = 0;
};

void print_usage(const char* executable) {
    std::cout
        << "Usage: " << executable << " [options]\n"
        << "  --m <int>             Rows of op(A) and C (default: 2048)\n"
        << "  --n <int>             Columns of op(B) and C (default: 2048)\n"
        << "  --k <int>             Reduction dimension (default: 2048)\n"
        << "  --trans-a <N|T>       Operation applied to A (default: N)\n"
        << "  --trans-b <N|T>       Operation applied to B (default: N)\n"
        << "  --all-transposes      Run NN, NT, TN, and TT\n"
        << "  --batch-count <int>   Number of matrices (default: 1)\n"
        << "  --lda/--ldb/--ldc     Row-major leading dimensions (auto by default)\n"
        << "  --stride-a <int>      Elements between A batches (compact by default)\n"
        << "  --stride-b <int>      Elements between B batches (compact by default)\n"
        << "  --stride-c <int>      Elements between C batches (compact by default)\n"
        << "  --warmup <int>        Warmup launches (default: 5)\n"
        << "  --iterations <int>    Timed launches (default: 20)\n"
        << "  --help                Show this message\n";
}

bool parse_positive_int(const char* value, int& output) {
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || parsed <= 0 ||
        parsed > std::numeric_limits<int>::max()) {
        return false;
    }
    output = static_cast<int>(parsed);
    return true;
}

bool parse_positive_size(const char* value, std::size_t& output) {
    if (value[0] == '-') {
        return false;
    }
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (end == value || *end != '\0' || parsed == 0 ||
        parsed > std::numeric_limits<std::size_t>::max()) {
        return false;
    }
    output = static_cast<std::size_t>(parsed);
    return true;
}

bool parse_transpose(const char* value, Transpose& output) {
    const std::string parsed(value);
    if (parsed == "N" || parsed == "n") {
        output = Transpose::kN;
        return true;
    }
    if (parsed == "T" || parsed == "t") {
        output = Transpose::kT;
        return true;
    }
    return false;
}

bool consume_value(int argc, char** argv, int& index,
                   const std::string& argument, int& destination) {
    if (index + 1 >= argc ||
        !parse_positive_int(argv[++index], destination)) {
        std::cerr << "Invalid value for " << argument << "\n";
        return false;
    }
    return true;
}

bool consume_value(int argc, char** argv, int& index,
                   const std::string& argument, std::size_t& destination) {
    if (index + 1 >= argc ||
        !parse_positive_size(argv[++index], destination)) {
        std::cerr << "Invalid value for " << argument << "\n";
        return false;
    }
    return true;
}

bool parse_options(int argc, char** argv, Options& options, bool& help_requested) {
    for (int i = 1; i < argc; ++i) {
        const std::string argument(argv[i]);
        if (argument == "--help") {
            print_usage(argv[0]);
            help_requested = true;
            return true;
        }
        if (argument == "--all-transposes") {
            options.all_transposes = true;
            continue;
        }
        if (argument == "--trans-a" || argument == "--trans-b") {
            Transpose* destination = argument == "--trans-a"
                                         ? &options.trans_a
                                         : &options.trans_b;
            if (i + 1 >= argc ||
                !parse_transpose(argv[++i], *destination)) {
                std::cerr << "Invalid value for " << argument
                          << "; expected N or T\n";
                return false;
            }
            continue;
        }

        bool valid = false;
        if (argument == "--m") {
            valid = consume_value(argc, argv, i, argument, options.m);
        } else if (argument == "--n") {
            valid = consume_value(argc, argv, i, argument, options.n);
        } else if (argument == "--k") {
            valid = consume_value(argc, argv, i, argument, options.k);
        } else if (argument == "--batch-count") {
            valid = consume_value(argc, argv, i, argument, options.batch_count);
        } else if (argument == "--lda") {
            valid = consume_value(argc, argv, i, argument, options.lda);
        } else if (argument == "--ldb") {
            valid = consume_value(argc, argv, i, argument, options.ldb);
        } else if (argument == "--ldc") {
            valid = consume_value(argc, argv, i, argument, options.ldc);
        } else if (argument == "--stride-a") {
            valid = consume_value(argc, argv, i, argument, options.stride_a);
        } else if (argument == "--stride-b") {
            valid = consume_value(argc, argv, i, argument, options.stride_b);
        } else if (argument == "--stride-c") {
            valid = consume_value(argc, argv, i, argument, options.stride_c);
        } else if (argument == "--warmup") {
            valid = consume_value(argc, argv, i, argument, options.warmup);
        } else if (argument == "--iterations") {
            valid = consume_value(argc, argv, i, argument, options.iterations);
        } else {
            std::cerr << "Unknown option: " << argument << "\n";
            print_usage(argv[0]);
            return false;
        }

        if (!valid) {
            return false;
        }
    }
    return true;
}

bool checked_multiply(std::size_t lhs, std::size_t rhs, std::size_t& result) {
    if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

bool total_elements(std::size_t matrix_elements,
                    std::size_t stride,
                    int batch_count,
                    std::size_t& total) {
    std::size_t prefix = 0;
    if (!checked_multiply(static_cast<std::size_t>(batch_count - 1),
                          stride, prefix) ||
        prefix > std::numeric_limits<std::size_t>::max() - matrix_elements) {
        return false;
    }
    total = prefix + matrix_elements;
    return true;
}

bool make_layout(const Options& options,
                 Transpose trans_a,
                 Transpose trans_b,
                 Layout& layout) {
    const int a_rows = trans_a == Transpose::kN ? options.m : options.k;
    const int a_columns = trans_a == Transpose::kN ? options.k : options.m;
    const int b_rows = trans_b == Transpose::kN ? options.k : options.n;
    const int b_columns = trans_b == Transpose::kN ? options.n : options.k;

    layout.lda = options.lda == 0 ? a_columns : options.lda;
    layout.ldb = options.ldb == 0 ? b_columns : options.ldb;
    layout.ldc = options.ldc == 0 ? options.n : options.ldc;

    if (layout.lda < a_columns || layout.ldb < b_columns ||
        layout.ldc < options.n) {
        std::cerr << "Invalid leading dimension for "
                  << transpose_character(trans_a)
                  << transpose_character(trans_b) << ": require lda >= "
                  << a_columns << ", ldb >= " << b_columns << ", ldc >= "
                  << options.n << "\n";
        return false;
    }

    if (!checked_multiply(static_cast<std::size_t>(a_rows),
                          static_cast<std::size_t>(layout.lda),
                          layout.matrix_a_elements) ||
        !checked_multiply(static_cast<std::size_t>(b_rows),
                          static_cast<std::size_t>(layout.ldb),
                          layout.matrix_b_elements) ||
        !checked_multiply(static_cast<std::size_t>(options.m),
                          static_cast<std::size_t>(layout.ldc),
                          layout.matrix_c_elements)) {
        std::cerr << "Matrix dimensions overflow addressable memory\n";
        return false;
    }

    layout.stride_a = options.stride_a == 0
                          ? layout.matrix_a_elements
                          : options.stride_a;
    layout.stride_b = options.stride_b == 0
                          ? layout.matrix_b_elements
                          : options.stride_b;
    layout.stride_c = options.stride_c == 0
                          ? layout.matrix_c_elements
                          : options.stride_c;

    if (layout.stride_a < layout.matrix_a_elements ||
        layout.stride_b < layout.matrix_b_elements ||
        layout.stride_c < layout.matrix_c_elements) {
        std::cerr << "Batch strides must be at least the stored matrix sizes: "
                  << "stride_a >= " << layout.matrix_a_elements
                  << ", stride_b >= " << layout.matrix_b_elements
                  << ", stride_c >= " << layout.matrix_c_elements << "\n";
        return false;
    }

    if (!total_elements(layout.matrix_a_elements, layout.stride_a,
                        options.batch_count, layout.total_a_elements) ||
        !total_elements(layout.matrix_b_elements, layout.stride_b,
                        options.batch_count, layout.total_b_elements) ||
        !total_elements(layout.matrix_c_elements, layout.stride_c,
                        options.batch_count, layout.total_c_elements)) {
        std::cerr << "Batch dimensions overflow addressable memory\n";
        return false;
    }
    return true;
}

bool run_case(const Options& options,
              Transpose trans_a,
              Transpose trans_b,
              cublasHandle_t handle) {
    Layout layout;
    if (!make_layout(options, trans_a, trans_b, layout)) {
        return false;
    }

    std::vector<float> host_a(layout.total_a_elements);
    std::vector<float> host_b(layout.total_b_elements);
    std::vector<float> host_custom(layout.total_c_elements, 0.0f);
    std::vector<float> host_cublas(layout.total_c_elements, 0.0f);
    std::mt19937 generator(20260819);
    fill_matrix(host_a.data(), host_a.size(), generator);
    fill_matrix(host_b.data(), host_b.size(), generator);

    const std::size_t a_bytes = host_a.size() * sizeof(float);
    const std::size_t b_bytes = host_b.size() * sizeof(float);
    const std::size_t c_bytes = host_custom.size() * sizeof(float);

    float* device_a = nullptr;
    float* device_b = nullptr;
    float* device_custom = nullptr;
    float* device_cublas = nullptr;
    CUDA_CHECK(cudaMalloc(&device_a, a_bytes));
    CUDA_CHECK(cudaMalloc(&device_b, b_bytes));
    CUDA_CHECK(cudaMalloc(&device_custom, c_bytes));
    CUDA_CHECK(cudaMalloc(&device_cublas, c_bytes));
    CUDA_CHECK(cudaMemcpy(device_a, host_a.data(), a_bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_b, host_b.data(), b_bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(device_custom, 0, c_bytes));
    CUDA_CHECK(cudaMemset(device_cublas, 0, c_bytes));

    const float custom_ms = benchmark_custom(
        device_a, device_b, device_custom,
        options.m, options.n, options.k,
        layout.lda, layout.ldb, layout.ldc,
        layout.stride_a, layout.stride_b, layout.stride_c,
        options.batch_count, trans_a, trans_b,
        options.warmup, options.iterations);
    const float cublas_ms = benchmark_cublas(
        handle, device_a, device_b, device_cublas,
        options.m, options.n, options.k,
        layout.lda, layout.ldb, layout.ldc,
        layout.stride_a, layout.stride_b, layout.stride_c,
        options.batch_count, trans_a, trans_b,
        options.warmup, options.iterations);

    CUDA_CHECK(cudaMemcpy(host_custom.data(), device_custom, c_bytes,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(host_cublas.data(), device_cublas, c_bytes,
                          cudaMemcpyDeviceToHost));

    const ErrorSummary error = compare_results(
        host_custom.data(), host_cublas.data(), options.m, options.n,
        layout.ldc, layout.stride_c, options.batch_count);
    const double operations = 2.0 * static_cast<double>(options.m) *
                              options.n * options.k * options.batch_count;
    const double custom_gflops = operations / (custom_ms * 1.0e6);
    const double cublas_gflops = operations / (cublas_ms * 1.0e6);

    std::cout << "\nSGEMM_" << transpose_character(trans_a)
              << transpose_character(trans_b) << "\n";
    std::cout << "Problem: batch=" << options.batch_count << ", M="
              << options.m << ", N=" << options.n << ", K=" << options.k
              << "\n";
    std::cout << "Layout: lda=" << layout.lda << ", ldb=" << layout.ldb
              << ", ldc=" << layout.ldc << ", stride_a=" << layout.stride_a
              << ", stride_b=" << layout.stride_b
              << ", stride_c=" << layout.stride_c << "\n";
    std::cout << "Custom tiled kernel: " << custom_ms << " ms, "
              << custom_gflops << " GFLOP/s\n";
    std::cout << "cuBLAS strided batch: " << cublas_ms << " ms, "
              << cublas_gflops << " GFLOP/s\n";
    std::cout << "cuBLAS/custom speedup: " << (custom_ms / cublas_ms)
              << "x\n";
    std::cout << "Max absolute error: " << error.max_absolute << "\n";
    std::cout << "Max scaled relative error (denom >= 1): "
              << error.max_scaled_relative << "\n";
    std::cout << "Correctness: " << (error.passed ? "PASS" : "FAIL")
              << "\n";

    CUDA_CHECK(cudaFree(device_a));
    CUDA_CHECK(cudaFree(device_b));
    CUDA_CHECK(cudaFree(device_custom));
    CUDA_CHECK(cudaFree(device_cublas));
    return error.passed;
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    bool help_requested = false;
    if (!parse_options(argc, argv, options, help_requested)) {
        return EXIT_FAILURE;
    }
    if (help_requested) {
        return EXIT_SUCCESS;
    }

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    if (options.batch_count > properties.maxGridSize[2]) {
        std::cerr << "batch-count exceeds the device grid.z limit of "
                  << properties.maxGridSize[2] << "\n";
        return EXIT_FAILURE;
    }

    cublasHandle_t handle = nullptr;
    CUBLAS_CHECK(cublasCreate(&handle));

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "GPU: " << properties.name << "\n";

    bool passed = true;
    if (options.all_transposes) {
        constexpr std::array<std::pair<Transpose, Transpose>, 4> cases{{
            {Transpose::kN, Transpose::kN},
            {Transpose::kN, Transpose::kT},
            {Transpose::kT, Transpose::kN},
            {Transpose::kT, Transpose::kT},
        }};
        for (const auto& transpose_case : cases) {
            passed = run_case(options,
                              transpose_case.first,
                              transpose_case.second,
                              handle) &&
                     passed;
        }
    } else {
        passed = run_case(options, options.trans_a, options.trans_b, handle);
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
