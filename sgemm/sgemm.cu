#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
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

// Row-major SGEMM: C[M, N] = A[M, K] * B[K, N].
// Each block computes one TILE x TILE output tile using shared-memory tiling.
__global__ void sgemm_tiled_kernel(const float* __restrict__ a,
                                   const float* __restrict__ b,
                                   float* __restrict__ c,
                                   int m,
                                   int n,
                                   int k,
                                   float alpha,
                                   float beta) {
    __shared__ float a_tile[kTile][kTile];
    __shared__ float b_tile[kTile][kTile];

    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.x;

    float accumulator = 0.0f;
    const int tile_count = (k + kTile - 1) / kTile;

    for (int tile = 0; tile < tile_count; ++tile) {
        const int a_col = tile * kTile + threadIdx.x;
        const int b_row = tile * kTile + threadIdx.y;

        a_tile[threadIdx.y][threadIdx.x] =
            (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
        b_tile[threadIdx.y][threadIdx.x] =
            (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;

        __syncthreads();

#pragma unroll
        for (int inner = 0; inner < kTile; ++inner) {
            accumulator += a_tile[threadIdx.y][inner] * b_tile[inner][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        const int index = row * n + col;
        c[index] = alpha * accumulator + beta * c[index];
    }
}

void fill_matrix(float* matrix, std::size_t elements, std::mt19937& generator) {
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    for (std::size_t i = 0; i < elements; ++i) {
        matrix[i] = distribution(generator);
    }
}

float max_abs_error(const float* lhs, const float* rhs, std::size_t elements) {
    float result = 0.0f;
    for (std::size_t i = 0; i < elements; ++i) {
        result = std::max(result, std::fabs(lhs[i] - rhs[i]));
    }
    return result;
}

float max_relative_error(const float* lhs, const float* rhs, std::size_t elements) {
    float result = 0.0f;
    for (std::size_t i = 0; i < elements; ++i) {
        // A very small reference value makes a conventional relative error
        // look artificially large, so use an absolute-value floor for the
        // human-readable summary.
        const float denominator = std::max(std::fabs(rhs[i]), 1.0f);
        result = std::max(result, std::fabs(lhs[i] - rhs[i]) / denominator);
    }
    return result;
}

bool results_match(const float* lhs, const float* rhs, std::size_t elements) {
    constexpr float absolute_tolerance = 2.0e-3f;
    constexpr float relative_tolerance = 2.0e-3f;
    for (std::size_t i = 0; i < elements; ++i) {
        const float difference = std::fabs(lhs[i] - rhs[i]);
        const float tolerance =
            absolute_tolerance + relative_tolerance * std::fabs(rhs[i]);
        if (difference > tolerance) {
            return false;
        }
    }
    return true;
}

float benchmark_kernel(const float* a,
                       const float* b,
                       float* c,
                       int m,
                       int n,
                       int k,
                       int warmup,
                       int iterations) {
    const dim3 block(kTile, kTile);
    const dim3 grid((n + kTile - 1) / kTile, (m + kTile - 1) / kTile);

    for (int i = 0; i < warmup; ++i) {
        sgemm_tiled_kernel<<<grid, block>>>(a, b, c, m, n, k, 1.0f, 0.0f);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        sgemm_tiled_kernel<<<grid, block>>>(a, b, c, m, n, k, 1.0f, 0.0f);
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

// cuBLAS assumes column-major matrices. The row-major product A*B can be
// computed by viewing the same buffers as column-major and evaluating B^T*A^T.
float benchmark_cublas(cublasHandle_t handle,
                        const float* a,
                        const float* b,
                        float* c,
                        int m,
                        int n,
                        int k,
                        int warmup,
                        int iterations) {
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;

    for (int i = 0; i < warmup; ++i) {
        CUBLAS_CHECK(cublasSgemm(handle,
                                 CUBLAS_OP_N,
                                 CUBLAS_OP_N,
                                 n,
                                 m,
                                 k,
                                 &alpha,
                                 b,
                                 n,
                                 a,
                                 k,
                                 &beta,
                                 c,
                                 n));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        CUBLAS_CHECK(cublasSgemm(handle,
                                 CUBLAS_OP_N,
                                 CUBLAS_OP_N,
                                 n,
                                 m,
                                 k,
                                 &alpha,
                                 b,
                                 n,
                                 a,
                                 k,
                                 &beta,
                                 c,
                                 n));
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
    int warmup = 5;
    int iterations = 20;
};

void print_usage(const char* executable) {
    std::cout << "Usage: " << executable << " [options]\n"
              << "  --m <int>           Rows of A and C (default: 2048)\n"
              << "  --n <int>           Columns of B and C (default: 2048)\n"
              << "  --k <int>           Columns of A / rows of B (default: 2048)\n"
              << "  --warmup <int>      Warmup launches (default: 5)\n"
              << "  --iterations <int>  Timed launches (default: 20)\n"
              << "  --help              Show this message\n";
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

bool parse_options(int argc, char** argv, Options& options) {
    for (int i = 1; i < argc; ++i) {
        const std::string argument(argv[i]);
        if (argument == "--help") {
            print_usage(argv[0]);
            return false;
        }

        int* destination = nullptr;
        if (argument == "--m") {
            destination = &options.m;
        } else if (argument == "--n") {
            destination = &options.n;
        } else if (argument == "--k") {
            destination = &options.k;
        } else if (argument == "--warmup") {
            destination = &options.warmup;
        } else if (argument == "--iterations") {
            destination = &options.iterations;
        } else {
            std::cerr << "Unknown option: " << argument << "\n";
            print_usage(argv[0]);
            return false;
        }

        if (i + 1 >= argc || !parse_positive_int(argv[++i], *destination)) {
            std::cerr << "Invalid value for " << argument << "\n";
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!parse_options(argc, argv, options)) {
        return argc > 1 && std::string(argv[1]) == "--help" ? EXIT_SUCCESS
                                                             : EXIT_FAILURE;
    }

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

    const std::size_t a_elements = static_cast<std::size_t>(options.m) * options.k;
    const std::size_t b_elements = static_cast<std::size_t>(options.k) * options.n;
    const std::size_t c_elements = static_cast<std::size_t>(options.m) * options.n;
    const std::size_t a_bytes = a_elements * sizeof(float);
    const std::size_t b_bytes = b_elements * sizeof(float);
    const std::size_t c_bytes = c_elements * sizeof(float);

    std::vector<float> host_a(a_elements);
    std::vector<float> host_b(b_elements);
    std::vector<float> host_custom(c_elements, 0.0f);
    std::vector<float> host_cublas(c_elements, 0.0f);
    std::mt19937 generator(20260819);
    fill_matrix(host_a.data(), host_a.size(), generator);
    fill_matrix(host_b.data(), host_b.size(), generator);

    float* device_a = nullptr;
    float* device_b = nullptr;
    float* device_custom = nullptr;
    float* device_cublas = nullptr;
    CUDA_CHECK(cudaMalloc(&device_a, a_bytes));
    CUDA_CHECK(cudaMalloc(&device_b, b_bytes));
    CUDA_CHECK(cudaMalloc(&device_custom, c_bytes));
    CUDA_CHECK(cudaMalloc(&device_cublas, c_bytes));
    CUDA_CHECK(cudaMemcpy(device_a, host_a.data(), a_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_b, host_b.data(), b_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(device_custom, 0, c_bytes));
    CUDA_CHECK(cudaMemset(device_cublas, 0, c_bytes));

    cublasHandle_t handle = nullptr;
    CUBLAS_CHECK(cublasCreate(&handle));

    const float custom_ms = benchmark_kernel(device_a,
                                             device_b,
                                             device_custom,
                                             options.m,
                                             options.n,
                                             options.k,
                                             options.warmup,
                                             options.iterations);
    const float cublas_ms = benchmark_cublas(handle,
                                             device_a,
                                             device_b,
                                             device_cublas,
                                             options.m,
                                             options.n,
                                             options.k,
                                             options.warmup,
                                             options.iterations);

    CUDA_CHECK(cudaMemcpy(host_custom.data(), device_custom, c_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(host_cublas.data(), device_cublas, c_bytes, cudaMemcpyDeviceToHost));

    const double operations = 2.0 * static_cast<double>(options.m) * options.n * options.k;
    const double custom_gflops = operations / (custom_ms * 1.0e6);
    const double cublas_gflops = operations / (cublas_ms * 1.0e6);
    const float absolute_error = max_abs_error(host_custom.data(), host_cublas.data(), c_elements);
    const float relative_error =
        max_relative_error(host_custom.data(), host_cublas.data(), c_elements);
    const bool passed = results_match(host_custom.data(), host_cublas.data(), c_elements);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "GPU: " << properties.name << "\n";
    std::cout << "Problem: C[" << options.m << ", " << options.n << "] = A["
              << options.m << ", " << options.k << "] * B[" << options.k << ", "
              << options.n << "]\n";
    std::cout << "Custom tiled kernel: " << custom_ms << " ms, " << custom_gflops
              << " GFLOP/s\n";
    std::cout << "cuBLAS SGEMM:       " << cublas_ms << " ms, " << cublas_gflops
              << " GFLOP/s\n";
    std::cout << "cuBLAS/custom speedup: " << (custom_ms / cublas_ms) << "x\n";
    std::cout << "Max absolute error: " << absolute_error << "\n";
    std::cout << "Max scaled relative error (denom >= 1): " << relative_error << "\n";
    std::cout << "Correctness: " << (passed ? "PASS" : "FAIL") << "\n";

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(device_a));
    CUDA_CHECK(cudaFree(device_b));
    CUDA_CHECK(cudaFree(device_custom));
    CUDA_CHECK(cudaFree(device_cublas));

    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
