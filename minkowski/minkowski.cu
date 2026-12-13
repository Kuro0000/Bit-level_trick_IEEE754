#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>


#define BIAS_32 ((int32_t)127 << 23)
#define LP_MIN (-126 * (1 << 23))   // p * log2|d| limitato a -126: sotto, |d|^p e' ~0



// Function to check CUDA errors
#define CHECK(call) \
{ \
    const cudaError_t error = call; \
    if (error != cudaSuccess) \
    { \
        printf("Error: %s:%d, ", __FILE__, __LINE__); \
        printf("code: %d, reason: %s\n", error, cudaGetErrorString(error)); \
        exit(1); \
    } \
}

// Function to measure time in seconds
double cpuSecond() {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ((double)ts.tv_sec + (double)ts.tv_nsec * 1.e-9);
}


static void minkowski_cpu(const float *A, const float *B, float *C, int N, int M, int D, float p) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < M; j++) {
            float acc = 0.0f;
            for (int k = 0; k < D; k++)
                acc += powf(fabsf(A[i * D + k] - B[j * D + k]), p);
            C[i * M + j] = acc;
        }
}

// Check if CPU and GPU results match
void checkResult(float *hostRef, float *gpuRef, const int size) {
    double epsilon = 1e-3;
    bool match = 1;
    for (int i = 0; i < size; i++) {
        if (fabsf(hostRef[i] - gpuRef[i]) / hostRef[i] > epsilon) {
            match = 0;
            printf("Arrays do not match!\n");
            printf("host %5.2f gpu %5.2f at current %d\n", hostRef[i], gpuRef[i], i);
            break;
        }
    }
    if (match) printf("Arrays match.\n\n");
}
__global__ void trasposta(float* const in, float*  out, int righe, int colonne) {
    __shared__ float tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    tile[threadIdx.y][threadIdx.x] = in[y * colonne + x];
    __syncthreads();
    x = blockIdx.y * 32 + threadIdx.x;
    y = blockIdx.x * 32 + threadIdx.y;
    out[y * righe + x] = tile[threadIdx.x][threadIdx.y];
}


__global__ void minkowski_cuda(float *A, float *B, float *C, int N, int M, int D, float p) {
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x; // indice su N (o M)
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y; // indice su M (o N)

    if (ix < N && iy < M) {
        unsigned int idx = ix * M + iy;
        float acc = 0;
        for(int k=0; k<D; k++) {
            acc += __powf(fabsf(A[ix * D + k] - B[iy * D + k]), p);
        }
        C[idx] = acc;
    }
}

__global__ void minkowski_cuda_trasposta(float *A, float *Bt, float *C, int N, int M, int D, float p) {
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x; // indice su N (o M)
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y; // indice su M (o N)

    if (ix < M && iy < N) {
        unsigned int idx = iy * M + ix;
        float acc = 0;
        for(int k=0; k<D; k++) {
            acc += __powf(fabs(A[iy * D +k] - Bt[k * M + ix]), p);
        }
        C[idx] = acc;
    }
}



__device__ __forceinline__ float pow_trucco(float d, float p) {
    int b = __float_as_int(fabsf(d));                          // bit di |d|
    int L = b - BIAS_32;                                       // log2|d| · 2^23: esponente + mantissa
    int r = __float2int_rz(fmaf((float)L, p, (float)BIAS_32)); // p · log2|d|, poi di nuovo bit
    return __int_as_float(max(r, 0));                          // sotto lo zero: 0
}
__global__ void minkowski_cuda_trucco(float *A, float *B, float *C, int N, int M, int D, float p) {
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x; // indice su N (o M)
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y; // indice su M (o N)

    if (ix < N && iy < M) {
        unsigned int idx = ix * M + iy;
        float acc = 0;
        for(int k=0; k<D; k++) {
            acc += pow_trucco(A[ix * D + k] - B[iy * D + k], p);
        }
        C[idx] = acc;
    }
}


__global__ void minkowski_cuda_trasposta_trucco(float *A, float *Bt, float *C, int N, int M, int D, float p) {
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x; // indice su N (o M)
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y; // indice su M (o N)

    if (ix < M && iy < N) {
        unsigned int idx = iy * M + ix;
        float acc = 0;
        for(int k=0; k<D; k++) {
            acc += pow_trucco(A[iy * D +k] - Bt[k * M + ix], p);
        }
        C[idx] = acc;
    }
}

__global__ void minkowski_cuda_trasposta_misto(float* A,  float*  Bt, float* C, int N, int M, int D, float p) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < M && iy < N) {
        const float* a = A + iy * D;
        const float* b = Bt + ix;
        float acc_sfu = 0.0f, acc_tr = 0.0f;
        int k = 0;
        for (; k + 1 < D; k += 2) {
            const float d0 = a[k]     - b[k * M];
            const float d1 = a[k + 1] - b[(k + 1) * M];
            acc_sfu += __powf(fabsf(d0), p);          // termine k: SFU
            acc_tr  += pow_trucco(d1, p);      // termine k + 1: unità intere
        }

    if (k < D)                                    // ultimo termine se D è dispari
        acc_sfu += __powf(fabsf(a[k] - b[k * M]), p);
        C[iy * M + ix] = acc_sfu +  acc_tr;
    }
}


int main(int argc, char **argv) {
    printf("%s Starting...\n", argv[0]);

    // Set CUDA device
    int dev = 0;
    cudaDeviceProp deviceProp;
    CHECK(cudaGetDeviceProperties(&deviceProp, dev));
    printf("Using Device %d: %s\n", dev, deviceProp.name);
    CHECK(cudaSetDevice(dev));

    int block_dim_x = 16;
    int block_dim_y = 16;

    int N = 1024;
    int M = 1024;
    int D = 256;
    float p = 0.5f;
    int reps = 5;


    // Check command line arguments
    /*if (argc != 7) {
        printf("Usage: %s <block_dim_x> <block_dim_y> <N> <M> <D>\n", argv[0]);
        printf("Kernel types: CPU, 2D, 1D2D, 1D, 2D1D\n");
        return 1;
    }

    // Parse command line arguments
    int block_dim_x = (argc > 1) ?atoi(argv[2]);
    int block_dim_y = (argc > 2) ?atoi(argv[3]);

    int N = (argc > 4) ? atoi(argv[4]) : 1024;
    int M = (argc > 5) ? atoi(argv[5]) : 1024;
    int D = (argc > 6) ? atoi(argv[6]) : 256;
    float p = (argc > 4) ? (float)atof(argv[4]) : 0.5f;
    int reps = (argc > 5) ? atoi(argv[5]) : 3;
    double termini = (double)N * M * D;

    if (N <= 0 || M <= 0 || D <= 0) {
        printf("N, M e D devono essere positivi.\n");
        return 1;
    }
    if (D % SSE_DATA_LANE != 0) {
        printf("D deve essere multiplo di %d.\n", SSE_DATA_LANE);
        return 1;
    }
    if ((double)N * M > INT_MAX || (double)N * D > INT_MAX || (double)M * D > INT_MAX) {
        printf("Matrici troppo grandi per indici a 32 bit.\n");
        return 1;
    }
    if (reps < 1 || reps > REPS_MAX) reps = 3;

    init_tabelle();*/

    // Allocate host memory
    size_t nA = (size_t)N * D, nB = (size_t)M * D, nC = (size_t)N * M;
    float *h_A = (float *)malloc(nA * sizeof(float));
    float *h_B = (float *)malloc(nB * sizeof(float));
    float *h_C_cpu = (float *)malloc(nC * sizeof(float));
    float *h_C_cuda = (float *)malloc(nC * sizeof(float));
    //float *h_C_cuda_trucco = (float *)malloc(nC * sizeof(float));

    if (!h_A || !h_B || !h_C_cpu || !h_C_cuda /*|| !h_C_cuda_trucco*/ ) {
        printf("Memoria host insufficiente.\n");
        return 1;
    }

    srand(7);

    for (size_t x = 0; x < nA; x++) h_A[x] = (float)rand() / ((float)RAND_MAX + 1.0f);   // feature in [0, 1]
    for (size_t x = 0; x < nB; x++) h_B[x] = (float)rand() / ((float)RAND_MAX + 1.0f);


    /*double t0, t_cpu, t_cuda_pow, t_cuda_trucco;
    double avg_t_cpu = 0, avg_t_cuda = 0, avg_t_cuda_trucco = 0;
    double e_cuda_pow = 0, e_cuda_trucco = 0;
    double avg_e_cuda_pow = 0, avg_e_cuda_trucco = 0;*/


    // Add matrix on CPU
    double iStart = cpuSecond();
    minkowski_cpu(h_A, h_B, h_C_cpu, N, M, D, p);
    double iElaps = cpuSecond() - iStart;
    printf("minkowski_cpu elapsed %f s\n", iElaps);


    // Allocate device memory
    float *d_A, *d_B, *d_C, *d_Bt;
    CHECK(cudaMalloc((void **)&d_A, nA * sizeof(float)));
    CHECK(cudaMalloc((void **)&d_B, nB * sizeof(float)));
    CHECK(cudaMalloc((void **)&d_Bt, nB * sizeof(float)));
    CHECK(cudaMalloc((void **)&d_C, nC * sizeof(float)));
    CHECK(cudaMemcpy(d_A, h_A, nA * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, h_B, nB * sizeof(float), cudaMemcpyHostToDevice));


    // Define grid and block dimensions
    dim3 block, grid;
    block = dim3(block_dim_x, block_dim_y);
    grid = dim3((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

   // Launch kernel

    iStart = cpuSecond();
    minkowski_cuda<<<grid, block>>>(d_A, d_B, d_C, N, M, D, p);

    CHECK(cudaDeviceSynchronize());
    iElaps = cpuSecond() - iStart;
    printf("minkowski_cuda <<<(%d,%d), (%d,%d)>>> elapsed %f sec\n", grid.x, grid.y, block.x, block.y, iElaps);

    // Copy kernel result from device to host
    CHECK(cudaMemcpy(h_C_cuda, d_C, nC * sizeof(float), cudaMemcpyDeviceToHost));

    // Check result
    checkResult(h_C_cpu, h_C_cuda, nC);

  //---versione con trucco

    iStart = cpuSecond();
    minkowski_cuda_trucco<<<grid, block>>>(d_A, d_B, d_C, N, M, D, p);

    CHECK(cudaDeviceSynchronize());
    iElaps = cpuSecond() - iStart;
    printf("minkowski_cuda <<<(%d,%d), (%d,%d)>>> elapsed %f sec\n", grid.x, grid.y, block.x, block.y, iElaps);

    // Copy kernel result from device to host
    CHECK(cudaMemcpy(h_C_cuda, d_C, nC * sizeof(float), cudaMemcpyDeviceToHost));

    // Check result
    checkResult(h_C_cpu, h_C_cuda, nC);

    //----- Versione memoria

    dim3 blockT(32, 32);
    dim3 gridT(D/32, M/32);

    dim3 block1(32, 8);
    dim3 grid1(M/32, N/8);

    iStart = cpuSecond();
    trasposta<<<gridT, blockT>>>(d_B, d_Bt, M, D);
    minkowski_cuda_trasposta<<<grid1, block1>>>(d_A, d_Bt, d_C, N,M, D, p);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    iElaps = cpuSecond() - iStart;
    printf("trasposta + minkowski_cuda_trasposta <<<(%d,%d), (%d,%d)>>> elapsed %f ms\n",
           grid1.x, grid1.y, block1.x, block1.y, iElaps * 1000.0);

    // Copy kernel result from device to host
    CHECK(cudaMemcpy(h_C_cuda, d_C, nC * sizeof(float), cudaMemcpyDeviceToHost));
    checkResult(h_C_cpu, h_C_cuda, nC);

    //----- Versione memoria con trucco



    iStart = cpuSecond();
    trasposta<<<gridT, blockT>>>(d_B, d_Bt, M, D);
    minkowski_cuda_trasposta_trucco<<<grid1, block1>>>(d_A, d_Bt, d_C, N,M, D, p);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    iElaps = cpuSecond() - iStart;
    printf("trasposta + minkowski_cuda_trasposta_trucco <<<(%d,%d), (%d,%d)>>> elapsed %f ms\n",
           grid1.x, grid1.y, block1.x, block1.y, iElaps * 1000.0);
    // Copy kernel result from device to host
    CHECK(cudaMemcpy(h_C_cuda, d_C, nC * sizeof(float), cudaMemcpyDeviceToHost));
    checkResult(h_C_cpu, h_C_cuda, nC);

    // ----versione misto

    iStart = cpuSecond();
    trasposta<<<gridT, blockT>>>(d_B, d_Bt, M, D);
    minkowski_cuda_trasposta_misto<<<grid1, block1>>>(d_A, d_Bt, d_C, N, M, D, p);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    iElaps = cpuSecond() - iStart;
    printf("trasposta + minkowski_cuda_trasposta_misto <<<(%d,%d), (%d,%d)>>> elapsed %f ms\n",
           grid1.x, grid1.y, block1.x, block1.y, iElaps * 1000.0);

    CHECK(cudaMemcpy(h_C_cuda, d_C, nC * sizeof(float), cudaMemcpyDeviceToHost));
    checkResult(h_C_cpu, h_C_cuda, nC);
    // Free device memory
    CHECK(cudaFree(d_A));
    CHECK(cudaFree(d_B));
    CHECK(cudaFree(d_C));
    CHECK(cudaFree(d_Bt));

    // Free host memory
    free(h_A);
    free(h_B);
    free(h_C_cpu);
    free(h_C_cuda);

    // Reset CUDA device
    CHECK(cudaDeviceReset());

    return 0;
}
