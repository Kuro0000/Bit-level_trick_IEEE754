#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <limits.h>


#define BIAS_32 ((int32_t)127 << 23)
#define LP_MIN (-126 * (1 << 23))   // p * log2|d| limitato a -126: sotto, |d|^p e' ~0

#define REPS_MAX 32

#define TILE 32

// log2(1.5+f) ~ L0 + f(L1 + f(L2 + f L3)),  f in [-0.5,0.5]   (err. max assoluto 6.4e-4)
#define L0  0.585576082f
#define L1  0.960437824f
#define L2 -0.339755860f
#define L3  0.158248703f
// 2^f ~ E0 + f(E1 + f(E2 + f E3)),           f in [-0.5,0.5]   (err. max relativo 7.5e-5)
#define E0  0.999928074f
#define E1  0.693260985f
#define E2  0.242611122f
#define E3  0.0551716691f
#define MAGIC 12582912.0f                      // 1.5 * 2^23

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

// versione sequenziale
static void minkowski_cpu(const float *A, const float *B, float *C, int N, int M, int D, float p) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < M; j++) {
            float acc = 0.0f;
            for (int k = 0; k < D; k++)
                acc += powf(fabsf(A[i * D + k] - B[j * D + k]), p);
            C[i * M + j] = acc;
        }
}

// kernel CUDA per la trasposizione di una matrice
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

// versione CUDA naive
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

// versione CUDA con trasposta
__global__ void minkowski_cuda_trasposta(float *A, float *Bt, float *C, int N, int M, int D, float p) {
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x; // indice su N (o M)
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y; // indice su M (o N)

    if (ix < M && iy < N) {
        unsigned int idx = iy * M + ix;
        float acc = 0;
        for(int k=0; k<D; k++) {
            acc += __powf(fabsf(A[iy * D + k] - Bt[k * M + ix]), p);
        }
        C[idx] = acc;
    }
}

// versione CUDA con tiling
__global__ void minkowski_cuda_tiled(const float *A, const float *B, float *C, int N, int M, int D, float p) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE + 1];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row  = blockIdx.y * TILE + ty;     // riga di A (n) per il calcolo
    int col  = blockIdx.x * TILE + tx;     // riga di B (m) per il calcolo
    int brow = blockIdx.x * TILE + ty;     // riga di B caricata da questo thread

    float acc = 0.f;
    for (int k0 = 0; k0 < D; k0 += TILE) {
        As[ty][tx] = A[row * D + k0 + tx];          // = A[row][k0+tx]
        Bs[ty][tx] = B[brow * D + k0 + tx];         // = B[brow][k0+tx]
        __syncthreads();

        for (int k = 0; k < TILE; k++)
            acc += __powf(fabsf(As[ty][k] - Bs[tx][k]), p);
        __syncthreads();
    }
    C[row * M + col] = acc;
}



__device__ __forceinline__ float pow_trucco(float d, float p) {
    int b = __float_as_int(fabsf(d));
    int L = b - BIAS_32;
    int r = __float2int_rz(fmaf((float)L, p, (float)BIAS_32));
    return __int_as_float(max(r, 0));
}

// versione CUDA con trucco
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

// versione CUDA con trucco e trasposta
__global__ void minkowski_cuda_trasposta_trucco(float *A, float *Bt, float *C, int N, int M, int D, float p) {
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x; // indice su N (o M)
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y; // indice su M (o N)

    if (ix < M && iy < N) {
        unsigned int idx = iy * M + ix;
        float acc = 0;
        for(int k=0; k<D; k++) {
            acc += pow_trucco(A[iy * D + k] - Bt[k * M + ix], p);
        }
        C[idx] = acc;
    }
}

// versione CUDA con trucco e tiling
__global__ void minkowski_cuda_tiled_trucco(const float *A, const float *B, float *C, int N, int M, int D, float p) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE + 1];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row  = blockIdx.y * TILE + ty;     // riga di A (n) per il calcolo
    int col  = blockIdx.x * TILE + tx;     // riga di B (m) per il calcolo
    int brow = blockIdx.x * TILE + ty;     // riga di B caricata da questo thread

    float acc = 0.f;
    for (int k0 = 0; k0 < D; k0 += TILE) {
        As[ty][tx] = A[row * D + k0 + tx];          // = A[row][k0+tx]
        Bs[ty][tx] = B[brow * D + k0 + tx];         // = B[brow][k0+tx]
        __syncthreads();

        for (int k = 0; k < TILE; k++)
            acc += pow_trucco(As[ty][k] - Bs[tx][k], p);
        __syncthreads();
    }
    C[row * M + col] = acc;
}

// versione CUDA mista: un termine con la SFU
__global__ void minkowski_cuda_trasposta_misto(float *A, float *Bt, float *C, int N, int M, int D, float p) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < M && iy < N) {
        const float *a = A + iy * D;
        const float *b = Bt + ix;
        float acc_sfu = 0.0f, acc_tr = 0.0f;
        int k = 0;
        for (; k + 1 < D; k += 2) {
            const float d0 = a[k]     - b[k * M];
            const float d1 = a[k + 1] - b[(k + 1) * M];
            acc_sfu += __powf(fabsf(d0), p);     // termine k: SFU
            acc_tr  += pow_trucco(d1, p);        // termine k + 1: trucco
        }
        if (k < D)                               // ultimo termine se D e' dispari
            acc_sfu += __powf(fabsf(a[k] - b[k * M]), p);
        C[iy * M + ix] = acc_sfu + acc_tr;
    }
}

__device__ __forceinline__ float pow_trucco_fx(float d, float p) {
    int b = __float_as_int(fabsf(d));
    int L = b - BIAS_32;
    int r = (__mulhi(L, __float2int_rn(p * 1073741824.0f)) << 2) + BIAS_32;
    return __int_as_float(max(r, 0));
}

// versione CUDA con trucco in virgola fissa e trasposta
__global__ void minkowski_cuda_trasposta_fx(float *A, float *Bt, float *C, int N, int M, int D, float p) {
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x; // indice su N (o M)
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y; // indice su M (o N)

    if (ix < M && iy < N) {
        unsigned int idx = iy * M + ix;
        float acc = 0;
        for(int k=0; k<D; k++) {
            acc += pow_trucco_fx(A[iy * D + k] - Bt[k * M + ix], p);
        }
        C[idx] = acc;
    }
}

// versione CUDA con trucco in virgola fissa e tiling
__global__ void minkowski_cuda_tiled_fx(const float *A, const float *B, float *C, int N, int M, int D, float p) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE + 1];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row  = blockIdx.y * TILE + ty;     // riga di A (n) per il calcolo
    int col  = blockIdx.x * TILE + tx;     // riga di B (m) per il calcolo
    int brow = blockIdx.x * TILE + ty;     // riga di B caricata da questo thread

    float acc = 0.f;
    for (int k0 = 0; k0 < D; k0 += TILE) {
        As[ty][tx] = A[row * D + k0 + tx];          // = A[row][k0+tx]
        Bs[ty][tx] = B[brow * D + k0 + tx];         // = B[brow][k0+tx]
        __syncthreads();

        for (int k = 0; k < TILE; k++)
            acc += pow_trucco_fx(As[ty][k] - Bs[tx][k], p);
        __syncthreads();
    }
    C[row * M + col] = acc;
}

// versione CUDA mista con trucco in virgola fissa: un termine con la SFU
__global__ void minkowski_cuda_trasposta_misto_fx(float *A, float *Bt, float *C, int N, int M, int D, float p) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < M && iy < N) {
        const float *a = A + iy * D;
        const float *b = Bt + ix;
        float acc_sfu = 0.0f, acc_tr = 0.0f;
        int k = 0;
        for (; k + 1 < D; k += 2) {
            const float d0 = a[k]     - b[k * M];
            const float d1 = a[k + 1] - b[(k + 1) * M];
            acc_sfu += __powf(fabsf(d0), p);     // termine k: SFU
            acc_tr  += pow_trucco_fx(d1, p);     // termine k + 1: trucco
        }
        if (k < D)                               // ultimo termine se D e' dispari
            acc_sfu += __powf(fabsf(a[k] - b[k * M]), p);
        C[iy * M + ix] = acc_sfu + acc_tr;
    }
}

// cpu con polinomio, senza powf e fabsf
__device__ __forceinline__ float pow_trucco_poly(float d, float p) {
    unsigned b = __float_as_uint(fabsf(d));
    int      e  = (int)(b >> 23) - 127;                      // parte intera
    unsigned mb = (b & 0x007fffffu) | 0x3f800000u;           // 1+m in [1,2)
    //0x3f800000u fissa l'esponente a 127, al calcolo del bias 127-127=0
    float m = __uint_as_float(mb);
    float f = m - 1.5f; //valore tra -0.5 e 0-5 per i coefficienti
    float q = fmaf(fmaf(fmaf(L3, f, L2), f, L1), f, L0);     // 3 fma ??

    float x = ((float)e + q) * p; // ((e − 127)+log2⁡(1+m)) * p
    x = fmaxf(x, -125.0f);

    float t = x + MAGIC;  // arrotonda x a n facendo 1.5<<23, prima per trovare i coefficienti sottraevamo, ora lo sommiamo scalandolo
    f = x - (t - MAGIC); // f in [-0.5,0.5], troviamo il margine creato con la somma di 1.5<<23

    q = fmaf(fmaf(fmaf(E3, f, E2), f, E1), f, E0);     // 3 FMA ??
    unsigned qb = __float_as_uint(q) + (__float_as_uint(t) << 23);   // somma n all'esponente

    return __uint_as_float(qb);
}

__global__ void minkowski_cuda_trasposta_poly(float *A, float *Bt, float *C, int N, int M, int D, float p) {
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x; // indice su N (o M)
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y; // indice su M (o N)

    if (ix < M && iy < N) {
        unsigned int idx = iy * M + ix;
        float acc = 0;
        for(int k=0; k<D; k++) {
            acc += pow_trucco_poly(A[iy * D + k] - Bt[k * M + ix], p);
        }
        C[idx] = acc;
    }
}

// versione CUDA con trucco in virgola fissa e tiling
__global__ void minkowski_cuda_tiled_poly(const float *A, const float *B, float *C, int N, int M, int D, float p) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE + 1];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row  = blockIdx.y * TILE + ty;     // riga di A (n) per il calcolo
    int col  = blockIdx.x * TILE + tx;     // riga di B (m) per il calcolo
    int brow = blockIdx.x * TILE + ty;     // riga di B caricata da questo thread

    float acc = 0.f;
    for (int k0 = 0; k0 < D; k0 += TILE) {
        As[ty][tx] = A[row * D + k0 + tx];          // = A[row][k0+tx]
        Bs[ty][tx] = B[brow * D + k0 + tx];         // = B[brow][k0+tx]
        __syncthreads();

        for (int k = 0; k < TILE; k++)
            acc += pow_trucco_poly(As[ty][k] - Bs[tx][k], p);
        __syncthreads();
    }
    C[row * M + col] = acc;
}

// versione CUDA mista con trucco in virgola fissa: un termine con la SFU
__global__ void minkowski_cuda_trasposta_misto_poly(float *A, float *Bt, float *C, int N, int M, int D, float p) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < M && iy < N) {
        const float *a = A + iy * D;
        const float *b = Bt + ix;
        float acc_sfu = 0.0f, acc_tr = 0.0f;
        int k = 0;
        for (; k + 1 < D; k += 2) {
            const float d0 = a[k]     - b[k * M];
            const float d1 = a[k + 1] - b[(k + 1) * M];
            acc_sfu += __powf(fabsf(d0), p);     // termine k: SFU
            acc_tr  += pow_trucco_poly(d1, p);     // termine k + 1: trucco
        }
        if (k < D)                               // ultimo termine se D e' dispari
            acc_sfu += __powf(fabsf(a[k] - b[k * M]), p);
        C[iy * M + ix] = acc_sfu + acc_tr;
    }
}

// ---------------------------------------------------------------------------
// Misura e accuratezza
// ---------------------------------------------------------------------------

// Errore relativo massimo rispetto al riferimento e percentuale di query con lo stesso vicino
static void accuratezza(const float *C, const float *ref, int N, int M, double *emax) {
    double e = 0;
    for (size_t x = 0; x < (size_t)N * M; x++) {
        if (isnan(C[x]) || isinf(C[x])) { *emax = INFINITY; return; }
        double diff = fabs((double)C[x] - ref[x]);
        double r = (ref[x] != 0.0f) ? diff / ref[x] : diff;   // punti identici: distanza 0
        if (r > e) e = r;
    }
    *emax = e;
}


typedef struct {
    float dist;
    int idx;
} Neighbor;

static int cmp_neighbor(const void *a, const void *b) {
    float da = ((const Neighbor *)a)->dist;
    float db = ((const Neighbor *)b)->dist;
    return (da > db) - (da < db);
}

// Estrae gli indici dei k vicini più prossimi per ognuna delle N query
static void find_knn(const float *C, int N, int M, int k, int *knn_idx) {
    if (k > M) k = M;
    Neighbor *row = (Neighbor *)malloc((size_t)M * sizeof(Neighbor));
    if (!row) {
        fprintf(stderr, "Errore allocazione memoria in find_knn\n");
        exit(1);
    }

    for (int i = 0; i < N; i++) {
        const float *dist_row = C + (size_t)i * M;
        for (int j = 0; j < M; j++) {
            row[j].dist = dist_row[j];
            row[j].idx = j;
        }
        qsort(row, (size_t)M, sizeof(Neighbor), cmp_neighbor);
        for (int r = 0; r < k; r++) {
            knn_idx[(size_t)i * k + r] = row[r].idx;
        }
    }
    free(row);
}

// Calcola la Recall@k in percentuale (0.0 - 100.0) confrontando test_knn contro ref_knn
static double calcola_recall(const int *ref_knn, const int *test_knn, int N, int k_stride, int k_eval) {
    if (k_eval > k_stride) k_eval = k_stride;
    size_t hits = 0;

    for (int i = 0; i < N; i++) {
        const int *ref_row = ref_knn + (size_t)i * k_stride;
        const int *test_row = test_knn + (size_t)i * k_stride;

        for (int a = 0; a < k_eval; a++) {
            int target = ref_row[a];
            for (int b = 0; b < k_eval; b++) {
                if (test_row[b] == target) {
                    hits++;
                    break;
                }
            }
        }
    }
    return 100.0 * (double)hits / ((size_t)N * k_eval);
}



typedef enum { V_CPU, V_CUDA, V_CUDA_TRUCCO, V_CUDA_TRASP, V_CUDA_TRASP_TRUCCO, V_CUDA_TILED, V_CUDA_TILED_TRUCCO, V_CUDA_TRASP_MISTO, V_CUDA_TRASP_FX, V_CUDA_TILED_FX, V_CUDA_TRASP_MISTO_FX, V_CUDA_TRASP_POLY, V_CUDA_TILED_POLY, V_CUDA_TRASP_MISTO_POLY  } TipoV;

typedef struct { const char *nome; TipoV tipo; } VersioneCuda;

static const VersioneCuda versioni[] = {
    {"cpu",                V_CPU},
    {"cuda",               V_CUDA},
    {"cuda_trucco",        V_CUDA_TRUCCO},
    {"cuda_trasposta",     V_CUDA_TRASP},
    {"cuda_trasp_trucco",  V_CUDA_TRASP_TRUCCO},
    {"cuda_tiled",         V_CUDA_TILED},
    {"cuda_tiled_trucco",  V_CUDA_TILED_TRUCCO},
    {"cuda_trasp_misto",   V_CUDA_TRASP_MISTO},
    {"cuda_trasp_fx",      V_CUDA_TRASP_FX},
    {"cuda_tiled_fx",      V_CUDA_TILED_FX},
    {"cuda_misto_fx",      V_CUDA_TRASP_MISTO_FX},
    {"cuda_trasp_poly",      V_CUDA_TRASP_POLY},
    {"cuda_tiled_poly",      V_CUDA_TILED_POLY},
    {"cuda_misto_poly",      V_CUDA_TRASP_MISTO_POLY},
};
#define NV ((int)(sizeof(versioni) / sizeof(versioni[0])))

// Lancia la versione richiesta (sincronizza e controlla errori)
static void lancia(TipoV t, float *d_A, float *d_B, float *d_Bt, float *d_C,
                   int N, int M, int D, float p, dim3 grid, dim3 block,
                   dim3 gridT, dim3 blockT, dim3 grid1, dim3 block1, dim3 grid2, dim3 block2) {
    switch (t) {
        case V_CUDA:
            minkowski_cuda<<<grid, block>>>(d_A, d_B, d_C, N, M, D, p);
            break;
        case V_CUDA_TRUCCO:
            minkowski_cuda_trucco<<<grid, block>>>(d_A, d_B, d_C, N, M, D, p);
            break;
        case V_CUDA_TRASP:
            trasposta<<<gridT, blockT>>>(d_B, d_Bt, M, D);
            minkowski_cuda_trasposta<<<grid1, block1>>>(d_A, d_Bt, d_C, N, M, D, p);
            break;
        case V_CUDA_TRASP_TRUCCO:
            trasposta<<<gridT, blockT>>>(d_B, d_Bt, M, D);
            minkowski_cuda_trasposta_trucco<<<grid1, block1>>>(d_A, d_Bt, d_C, N, M, D, p);
            break;
        case V_CUDA_TILED:
            minkowski_cuda_tiled<<<grid2, block2>>>(d_A, d_B, d_C, N, M, D, p);
            break;
        case V_CUDA_TILED_TRUCCO:
            minkowski_cuda_tiled_trucco<<<grid2, block2>>>(d_A, d_B, d_C, N, M, D, p);
            break;
        case V_CUDA_TRASP_MISTO:
            trasposta<<<gridT, blockT>>>(d_B, d_Bt, M, D);
            minkowski_cuda_trasposta_misto<<<grid1, block1>>>(d_A, d_Bt, d_C, N, M, D, p);
            break;
        case V_CUDA_TRASP_FX:
            trasposta<<<gridT, blockT>>>(d_B, d_Bt, M, D);
            minkowski_cuda_trasposta_fx<<<grid1, block1>>>(d_A, d_Bt, d_C, N, M, D, p);
            break;
        case V_CUDA_TILED_FX:
            minkowski_cuda_tiled_fx<<<grid2, block2>>>(d_A, d_B, d_C, N, M, D, p);
            break;
        case V_CUDA_TRASP_MISTO_FX:
            trasposta<<<gridT, blockT>>>(d_B, d_Bt, M, D);
            minkowski_cuda_trasposta_misto_fx<<<grid1, block1>>>(d_A, d_Bt, d_C, N, M, D, p);
            break;
        case V_CUDA_TRASP_POLY:
            trasposta<<<gridT, blockT>>>(d_B, d_Bt, M, D);
            minkowski_cuda_trasposta_poly<<<grid1, block1>>>(d_A, d_Bt, d_C, N, M, D, p);
            break;
        case V_CUDA_TILED_POLY:
            minkowski_cuda_tiled_poly<<<grid2, block2>>>(d_A, d_B, d_C, N, M, D, p);
            break;
        case V_CUDA_TRASP_MISTO_POLY:
            trasposta<<<gridT, blockT>>>(d_B, d_Bt, M, D);
            minkowski_cuda_trasposta_misto_poly<<<grid1, block1>>>(d_A, d_Bt, d_C, N, M, D, p);
            break;
        default: break;
    }
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
}

int main(int argc, char **argv) {

    int N = (argc > 1) ? atoi(argv[1]) : 1024;
    int M = (argc > 2) ? atoi(argv[2]) : 1024;
    int D = (argc > 3) ? atoi(argv[3]) : 256;
    float p = (argc > 4) ? (float)atof(argv[4]) : 0.5f;
    int reps = (argc > 5) ? atoi(argv[5]) : 1;
    int block_dim_x = (argc > 6) ? atoi(argv[6]) : 16;
    int block_dim_y = (argc > 7) ? atoi(argv[7]) : 16;
    double termini = (double)N * M * D;

    if (N <= 0 || M <= 0 || D <= 0) {
        printf("N, M e D devono essere positivi.\n");
        return 1;
    }
    if (block_dim_x <= 0 || block_dim_y <= 0 || block_dim_x * block_dim_y > 1024) {
        printf("Dimensioni del blocco non valide (x*y <= 1024).\n");
        return 1;
    }
    // Vincoli delle versioni con trasposta e tiling (blocchi 32x32 e 32x8)
    if (D % 32 != 0 || M % 32 != 0 || N % 32 != 0) {
        printf("Servono D%%32==0, M%%32==0, N%%32==0 per le versioni con trasposta e tiling.\n");
        return 1;
    }
    if ((double)N * M > INT_MAX || (double)N * D > INT_MAX || (double)M * D > INT_MAX) {
        printf("Matrici troppo grandi per indici a 32 bit.\n");
        return 1;
    }
    if (reps < 1 || reps > REPS_MAX) reps = 3;

    // Dispositivo CUDA
    int dev = 0;
    cudaDeviceProp deviceProp;
    CHECK(cudaGetDeviceProperties(&deviceProp, dev));
    CHECK(cudaSetDevice(dev));
    printf("Device %d: %s\n\n", dev, deviceProp.name);

    size_t nA = (size_t)N * D, nB = (size_t)M * D, nC = (size_t)N * M;
    float *A = (float *)malloc(nA * sizeof(float));
    float *B = (float *)malloc(nB * sizeof(float));
    float *C_cpu = (float *)malloc(nC * sizeof(float));
    float *C_variante = (float *)malloc(nC * sizeof(float));

    if (!A || !B || !C_cpu || !C_variante) {
        printf("Memoria host insufficiente.\n");
        return 1;
    }

    int K_MAX = 10;
    int *knn_cpu = (int *)malloc((size_t)N * K_MAX * sizeof(int));
    int *knn_variante = (int *)malloc((size_t)N * K_MAX * sizeof(int));

    float *d_A, *d_B, *d_Bt, *d_C;
    CHECK(cudaMalloc((void **)&d_A, nA * sizeof(float)));
    CHECK(cudaMalloc((void **)&d_B, nB * sizeof(float)));
    CHECK(cudaMalloc((void **)&d_Bt, nB * sizeof(float)));
    CHECK(cudaMalloc((void **)&d_C, nC * sizeof(float)));

    dim3 block(block_dim_x, block_dim_y);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    dim3 blockT(32, 32), gridT(D / 32, M / 32);
    dim3 block1(32, 8),  grid1(M / 32, N / 8);
    dim3 block2(32, 32), grid2(M / 32, N / 32);

    double avg_t[NV] = {0}, avg_e[NV] = {0}, avg_r[NV] = {0};
    double t0, t1, t_base = 0, err, rec10;

    srand(5);

    // Warm-up (inizializzazione contesto CUDA, esclusa dalle misure)
    CHECK(cudaMemset(d_A, 0, nA * sizeof(float)));
    CHECK(cudaMemset(d_B, 0, nB * sizeof(float)));
    lancia(V_CUDA, d_A, d_B, d_Bt, d_C, N, M, D, p, grid, block, gridT, blockT, grid1, block1, grid2, block2);

    printf("%-18s %11s %9s %12s %14s %10s\n", "versione", "tempo [s]", "speedup", "Gtermini/s", "err. rel. max", "recall 10");
    printf("-------------------------------------------------------------------------------\n");

    for (int i = 0; i < reps; i++) {
        for (size_t x = 0; x < nA; x++) A[x] = (float)rand() / ((float)RAND_MAX + 1.0f);   // feature in [0, 1]
        for (size_t x = 0; x < nB; x++) B[x] = (float)rand() / ((float)RAND_MAX + 1.0f);

        CHECK(cudaMemcpy(d_A, A, nA * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_B, B, nB * sizeof(float), cudaMemcpyHostToDevice));

        for (int v = 0; v < NV; v++) {
            int baseline = (v == 0);
            float *C_out = baseline ? C_cpu : C_variante;
            int *knn_out = baseline ? knn_cpu : knn_variante;

            if (versioni[v].tipo == V_CPU) {
                t0 = cpuSecond();
                minkowski_cpu(A, B, C_out, N, M, D, p);
                t1 = cpuSecond() - t0;
            } else {
                t0 = cpuSecond();
                lancia(versioni[v].tipo, d_A, d_B, d_Bt, d_C, N, M, D, p,
                       grid, block, gridT, blockT, grid1, block1, grid2, block2);
                t1 = cpuSecond() - t0;
                CHECK(cudaMemcpy(C_out, d_C, nC * sizeof(float), cudaMemcpyDeviceToHost));
            }

            if (baseline) {
                t_base = t1;
                err = 0.0;
                rec10 = 100.0;
                find_knn(C_out, N, M, K_MAX, knn_out);
            } else {
                accuratezza(C_out, C_cpu, N, M, &err);
                find_knn(C_out, N, M, K_MAX, knn_out);
                rec10 = calcola_recall(knn_cpu, knn_out, N, K_MAX, 10);
            }

            avg_t[v] += t1;
            avg_e[v] += err;
            avg_r[v] += rec10;
            printf("%-18s %11.3f %8.2fx %12.3f %14.2e %10.3f\n",
                   versioni[v].nome, t1, t_base / t1, termini / t1 / 1e9, err, rec10);
        }
    }

    for (int v = 0; v < NV; v++) {
        avg_t[v] /= reps;
        avg_e[v] /= reps;
        avg_r[v] /= reps;
    }

    printf("\nMEDIA su %d ripetizioni\n", reps);
    printf("%-18s %11s %9s %12s %14s %10s\n", "versione", "tempo [s]", "speedup", "Gtermini/s", "err. rel. max", "recall 10");
    printf("-------------------------------------------------------------------------------\n");

    for (int v = 0; v < NV; v++)
        printf("%-18s %11.3f %8.2fx %12.3f %14.2e %10.3f\n", versioni[v].nome, avg_t[v], avg_t[0] / avg_t[v], termini / avg_t[v] / 1e9, avg_e[v], avg_r[v]);

    CHECK(cudaFree(d_A)); CHECK(cudaFree(d_B)); CHECK(cudaFree(d_Bt)); CHECK(cudaFree(d_C));
    free(A); free(B); free(C_cpu); free(C_variante); free(knn_cpu); free(knn_variante);
    CHECK(cudaDeviceReset());
    return 0;
}
