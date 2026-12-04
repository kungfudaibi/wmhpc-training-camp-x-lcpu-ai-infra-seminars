#include <stdio.h>
#define CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", \
                cudaGetErrorString(e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

// 计算y = 2x + y
// #!/usr/bin/env bash
// # 问题 2.9（压轴）的评测脚本，自带对拍。
// # 用法：./judge_saxpy.sh [你的源文件，默认 saxpy.cu]
// # 环境变量：ARCH=sm_80 指定目标架构（默认 native，即当前这块卡；编译节点无卡时要指定）
// #           WMHPC_RESULT=1 额外输出一行机器可读的 ##RESULT
// # contract 见 handout：./saxpy <n> 会按固定公式生成 x、y，在 GPU 上算 y = 2x + y，
// # 输出一行 SUM=<所有 y[i] 之和>，退出码 0。
// # 脚本用同样的公式在 CPU 上独立算一遍期望值，和你的 SUM 对照——
// # 公式生成的值都是较小的整数或半整数，float 下

__global__ void saxpy(int n, float a, float *x, float *y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        for ( int i = idx; i < n; i += blockDim.x * gridDim.x)
        {
            y[i] = a * x[i] + y[i];
        }
           
    }
}

int main(int argc, char **argv) {
    int n = 1<<20;
    if (argc > 1) {
        n = atoi(argv[1]);
    }
    if (n <= 0) {
        printf("SUM=0\n");
        return 0;
    }
    size_t bytes = n * sizeof(float);

    float *x, *y;
    CHECK(cudaMallocManaged(&x, bytes));
    CHECK(cudaMallocManaged(&y, bytes));

    for (int i = 0; i < n; i++) {
        x[i] = ((i % 2048) - 1024) * 0.5f;
        y[i] = (i % 1024) - 512;
    }

    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;

    saxpy<<<numBlocks, blockSize>>>(n, 2.0f, x, y);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    double s = 0;
    for (int i = 0; i < n; i++) s += (double)y[i];
    printf("SUM=%.0f\n", s);

    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
}