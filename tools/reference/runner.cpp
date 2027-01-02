// Separate-process CUDA oracle. Only this test executable links upstream MAGMA.
#include <magma_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <climits>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using Z = magmaDoubleComplex;
static_assert(sizeof(Z) == 2 * sizeof(double));

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

int number(const char* s) {
    int value = 0;
    const char* end = s + std::strlen(s);
    auto parsed = std::from_chars(s, end, value);
    require(parsed.ec == std::errc{} && parsed.ptr == end && value >= 0,
            "expected a non-negative 32-bit integer");
    return value;
}

struct Matrix {
    int rows, cols;
    size_t base = 0, stride = 0;
};

struct Device {
    magma_queue_t queue = nullptr;
    Z* data = nullptr;
    Z** arrays = nullptr;

    ~Device() {
        // Keep every allocation alive until the last queued operation finishes,
        // including on a submission or asynchronous error.
        if (queue) cudaStreamSynchronize(magma_queue_get_cuda_stream(queue));
        if (arrays) cudaFree(arrays);
        if (data) cudaFree(data);
        if (queue) magma_queue_destroy(queue);
        magma_finalize();
    }
};

void execute(bool left, bool adjoint, int m, int n, int k, int batches, int pad, int offset,
             const std::array<Matrix, 5>& roles, std::vector<Z>& fixture) {
    require(magma_init() == MAGMA_SUCCESS, "magma_init failed");
    Device gpu;
    magma_queue_create(0, &gpu.queue);
    require(gpu.queue, "magma_queue_create failed");
    auto stream = magma_queue_get_cuda_stream(gpu.queue);
    int runtime, driver, blas;
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    check(cudaRuntimeGetVersion(&runtime));
    check(cudaDriverGetVersion(&driver));
    require(cublasGetVersion(magma_queue_get_cublas_handle(gpu.queue), &blas) == CUBLAS_STATUS_SUCCESS,
            "cublasGetVersion failed");
    std::cerr << "MAGMA 2.10.0 752e63cfb102e5de7e31cb9f2e35db7ed0842be4 "
              << device.name << " CUDA runtime=" << runtime << " driver_api=" << driver
              << " cuBLAS=" << blas << " sync=cudaStreamSynchronize\n";

    auto packed = fixture;
    size_t bytes = fixture.size() * sizeof(Z);
    check(cudaMalloc(&gpu.data, bytes));
    std::vector<Z*> pointers(roles.size() * batches);
    for (size_t r = 0; r < roles.size(); ++r) {
        auto a = roles[r];
        for (int b = 0; b < batches; ++b) {
            size_t i = a.base + b * a.stride + offset;
            pointers[r * batches + b] = gpu.data + i;
            // MAGMA computes ldw/ldwvt internally, ignoring the scratch ld arguments.
            if (r >= 3) {
                for (int j = 0; j < a.cols; ++j)
                    std::copy_n(&fixture[i + j * (a.rows + pad)], a.rows, &packed[i + j * a.rows]);
            }
        }
    }
    size_t table_bytes = pointers.size() * sizeof(Z*);
    check(cudaMalloc(&gpu.arrays, table_bytes));
    check(cudaMemcpy(gpu.data, packed.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(gpu.arrays, pointers.data(), table_bytes, cudaMemcpyHostToDevice));
    check(cudaStreamSynchronize(nullptr)); // H2D uses the default stream.
    auto table = [&](size_t role) { return gpu.arrays + role * batches; };
    auto info = magma_zlarfb_gemm_internal_batched(
        left ? MagmaLeft : MagmaRight, adjoint ? MagmaConjTrans : MagmaNoTrans,
        MagmaForward, MagmaColumnwise, m, n, k,
        const_cast<const Z**>(table(0)), 0, 0, roles[0].rows + pad,
        const_cast<const Z**>(table(1)), 0, 0, k + pad,
        table(2), 0, 0, m + pad, table(3), roles[3].rows, table(4), roles[4].rows,
        batches, gpu.queue);
    require(info == 0, "MAGMA LARFB failed");
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));

    auto result = packed;
    check(cudaMemcpy(result.data(), gpu.data, bytes, cudaMemcpyDeviceToHost));
    // Preserve untouched input, padding and guard bytes in the wire layout.
    // Check device guards before scattering so a scratch overrun cannot be hidden.
    for (size_t r = 2; r < roles.size(); ++r) {
        auto a = roles[r];
        for (int b = 0; b < batches; ++b) {
            size_t i = a.base + b * a.stride + offset;
            for (int j = 0; j < a.cols; ++j) {
                size_t src = i + j * (a.rows + (r == 2 ? pad : 0));
                std::copy_n(&result[src], a.rows, &fixture[i + j * (a.rows + pad)]);
                std::copy_n(&packed[src], a.rows, &result[src]);
            }
        }
    }
    require(std::memcmp(result.data(), packed.data(), bytes) == 0,
            "MAGMA modified an input or guard region");
}
} // namespace

int main(int argc, char** argv) try {
    require(argc == 11, "usage: runner L|R N|H m n k batch pad offset input.bin output.bin");
    bool left = std::strcmp(argv[1], "L") == 0;
    bool adjoint = std::strcmp(argv[2], "H") == 0;
    require(left || std::strcmp(argv[1], "R") == 0, "invalid side");
    require(adjoint || std::strcmp(argv[2], "N") == 0, "invalid operation");
    int m = number(argv[3]), n = number(argv[4]), k = number(argv[5]);
    int batches = number(argv[6]), pad = number(argv[7]), offset = number(argv[8]);
    std::array<Matrix, 5> roles{{
        {left ? m : n, k}, {k, k}, {m, n}, left ? Matrix{k, n} : Matrix{m, k},
        m <= n ? Matrix{m, k} : Matrix{k, n}
    }};
    size_t total = 0;
    for (auto& a : roles) {
        require(a.rows <= INT_MAX - pad, "leading dimension overflow");
        a.base = total;
        a.stride = size_t(offset) + size_t(a.rows + pad) * a.cols + 8;
        require(a.stride <= INT_MAX && a.stride * batches <= INT_MAX - total,
                "fixture exceeds 32-bit indexing");
        total += a.stride * batches;
    }
    std::ifstream input(argv[9], std::ios::binary | std::ios::ate);
    std::streamsize bytes = total * sizeof(Z);
    require(input && input.tellg() == bytes, "missing or incorrectly sized input");
    std::vector<Z> fixture(total);
    input.seekg(0);
    if (bytes) input.read(reinterpret_cast<char*>(fixture.data()), bytes);
    require(input.good(), "input read failed");
    if (m && n && k && batches)
        execute(left, adjoint, m, n, k, batches, pad, offset, roles, fixture);
    std::ofstream output(argv[10], std::ios::binary);
    if (bytes) output.write(reinterpret_cast<const char*>(fixture.data()), bytes);
    output.close();
    require(output.good(), "output write failed");
    return 0;
} catch (const std::exception& error) {
    std::cerr << "MAGMA reference: " << error.what() << '\n';
    return 1;
}
