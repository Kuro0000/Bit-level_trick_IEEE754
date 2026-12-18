// Matrice delle distanze di Minkowski su GPU (CUDA), con e senza il trucco dei bit IEEE 754
//
// C[i][j] = somma_k |A[i][k] - B[j][k]|^p        A: N x D, B: M x D     (p > 0)
//
// nvcc -arch=sm_75 minkowski.cu -o minkowski_cuda
// ./minkowski_cuda [N] [M] [D] [p] [reps] [block_x] [block_y]     default: 1024 1024 256 0.5 5 16 16


#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <limits.h>


// ***************************************************************************
// Costanti
// ***************************************************************************
#define BIAS_32 ((int32_t)127 << 23)

#define REPS_MAX 32
#define K_MAX 10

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

// Controllo degli errori CUDA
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

static double cpuSecond(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ((double)ts.tv_sec + (double)ts.tv_nsec * 1.e-9);
}


// ***************************************************************************
// Tipi: una versione e' una coppia (layout, metodo)
// ***************************************************************************
typedef enum { L_CPU, L_NAIVE, L_TRASP, L_TILED, L_MISTO } Layout;  // organizzazione di dati e thread
typedef enum { M_STD, M_TRUCCO, M_FX, M_POLY } Metodo;              // calcolo |d|^p


// CPU standard, con powf e fabsf
static void minkowski_cpu(const float *A, const float *B, float *C, int N, int M, int D, float p) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < M; j++) {
            float acc = 0.0f;
            for (int k = 0; k < D; k++)
                acc += powf(fabsf(A[i * D + k] - B[j * D + k]), p);
            C[i * M + j] = acc;
        }
}


// ***************************************************************************
// Funzioni pow (device)
// ***************************************************************************

// Standard, con powf e fabsf
__device__ __forceinline__ float pow_std(float d, float p) {
    return powf(fabsf(d), p);
}

// log2 ed exp2 approssimati
__device__ __forceinline__ float pow_log(float d, float p) {
    int b = __float_as_int(fabsf(d));
    int L = b - BIAS_32;
    int r = __float2int_rz(fmaf((float)L, p, (float)BIAS_32));
    return __int_as_float(max(r, 0));
}

// log2 ed exp2 approssimati in virgola fissa
// L * p si calcola con un prodotto intero: __mulhi(L, P) restituisce i 32 bit alti di L * P.
// P e' p in virgola fissa, P = p * 2^q, con q scelto in base a p cosi' che P entri sempre in int32:
//   p in [2^e, 2^(e+1))  ->  q = min(30 - e, 32)   (2^30 <= P < 2^31 per p >= 0.25)
//   __mulhi(L, P) = L * p / 2^sh, con sh = 32 - q >= 0   ->   L * p = __mulhi(L, P) << sh
// Per p < 2 (e <= 0) e' la stessa scala di prima (q = 30). Per p >= 2 q scende e lo shift cresce.
// Il valore prima dello shift viene limitato a -BIAS >> sh: sotto, |d|^p e' ~0 e senza il limite
// lo shift andrebbe in overflow. Richiede solo p > 0.
__device__ __forceinline__ float pow_log_fx(float d, float p) {
    /*int b = __float_as_int(fabsf(d));
    int L = b - BIAS_32;
    int e  = (__float_as_int(p) >> 23) - 127;                          // esponente di p
    int q  = min(30 - e, 32);
    int sh = 32 - q;
    int P  = __float2int_rn(p * __int_as_float((127 + q) << 23));      // p * 2^q
    int m  = max(__mulhi(L, P), -(BIAS_32 >> sh));
    int r  = (m << sh) + BIAS_32;
    return __int_as_float(max(r, 0));*/
    int b = __float_as_int(fabsf(d));
    int L = b - BIAS_32;
    int r = (__mulhi(L, __float2int_rn(p * 1073741824.0f)) << 2) + BIAS_32;
    return __int_as_float(max(r, 0));
}

// pow con polinomi minimax
__device__ __forceinline__ float pow_poly(float d, float p) {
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


// ***************************************************************************
// Kernel
// ***************************************************************************

typedef float  (*Pow)(float, float);

// Kernel trasposta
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
__device__ __forceinline__ void minkowski_naive(float *A, float *B, float *C, int N, int M, int D, float p, Pow pow_func) {
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x; // indice su N (o M)
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y; // indice su M (o N)

    if (ix < N && iy < M) {
        unsigned int idx = ix * M + iy;
        float acc = 0;
        for(int k=0; k<D; k++) {
            acc += pow_func(A[ix * D + k] - B[iy * D + k], p);
        }
        C[idx] = acc;
    }
}

// versione CUDA con trasposta
__device__ __forceinline__ void minkowski_trasposta(float *A, float *Bt, float *C, int N, int M, int D, float p, Pow pow_func) {
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x; // indice su N (o M)
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y; // indice su M (o N)

    if (ix < M && iy < N) {
        unsigned int idx = iy * M + ix;
        float acc = 0;
        for(int k=0; k<D; k++) {
            acc += pow_func(A[iy * D + k] - Bt[k * M + ix], p);
        }
        C[idx] = acc;
    }
}

// versione CUDA con tiling
__device__ __forceinline__ void minkowski_tiled(const float *A, const float *B, float *C, int N, int M, int D, float p, Pow pow_func) {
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
            acc += pow_func(As[ty][k] - Bs[tx][k], p);
        __syncthreads();
    }
    C[row * M + col] = acc;
}

// versione CUDA mista: un termine con la SFU (__powf), il successivo con il metodo scelto
__device__ __forceinline__ void minkowski_misto(float *A, float *Bt, float *C, int N, int M, int D, float p, Pow pow_func) {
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
            acc_tr  += pow_func(d1, p);   // termine k + 1: metodo scelto
        }
        if (k < D)                               // ultimo termine se D e' dispari
            acc_sfu += __powf(fabsf(a[k] - b[k * M]), p);
        C[iy * M + ix] = acc_sfu + acc_tr;
    }
}


// ***************************************************************************
// Versioni e lancio
// ***************************************************************************

typedef struct {
    const char *nome;
    Layout layout;
    Metodo metodo;
} Versione;

static const Versione versioni[] = {
    {"CPU standard",                L_CPU,   M_STD},      // baseline: deve restare in posizione 0

    {"CUDA naive",                  L_NAIVE, M_STD},
    {"CUDA trasposta",              L_TRASP, M_STD},
    {"CUDA tiled",                  L_TILED, M_STD},

    {"CUDA log naive",              L_NAIVE, M_TRUCCO},
    {"CUDA log trasposta",          L_TRASP, M_TRUCCO},
    {"CUDA log tiled",              L_TILED, M_TRUCCO},
    {"CUDA log misto",              L_MISTO, M_TRUCCO},

    {"CUDA log fx naive",           L_NAIVE, M_FX},
    {"CUDA log fx trasposta",       L_TRASP, M_FX},
    {"CUDA log fx tiled",           L_TILED, M_FX},
    {"CUDA log fx misto",           L_MISTO, M_FX},

    {"CUDA polinomiale naive",      L_NAIVE, M_POLY},
    {"CUDA polinomiale trasposta",  L_TRASP, M_POLY},
    {"CUDA polinomiale tiled",      L_TILED, M_POLY},
    {"CUDA polinomiale misto",      L_MISTO, M_POLY},
};
#define NV ((int)(sizeof(versioni) / sizeof(versioni[0])))

typedef struct { dim3 grid, block; } Lancio;

// Dimensioni per gruppi di kernel
typedef struct {
    Lancio naive;       // kernel naive: dimensioni scelte da riga di comando
    Lancio trasposta;   // kernel trasposta: blocchi 32x32
    Lancio su_bt;       // kernel che usano Bt (trasposta e misto): blocchi 32x8
    Lancio tiled;       // kernel con tiling: blocchi 32x32
} Geometria;

// Naive
__global__ void naive_std (float *A, float *B, float *C, int N, int M, int D, float p) { minkowski_naive(A, B, C, N, M, D, p, pow_std); }
__global__ void naive_log (float *A, float *B, float *C, int N, int M, int D, float p) { minkowski_naive(A, B, C, N, M, D, p, pow_log); }
__global__ void naive_fx  (float *A, float *B, float *C, int N, int M, int D, float p) { minkowski_naive(A, B, C, N, M, D, p, pow_log_fx); }
__global__ void naive_poly(float *A, float *B, float *C, int N, int M, int D, float p) { minkowski_naive(A, B, C, N, M, D, p, pow_poly); }

// Trasposta
__global__ void trasp_std (float *A, float *Bt, float *C, int N, int M, int D, float p) { minkowski_trasposta(A, Bt, C, N, M, D, p, pow_std); }
__global__ void trasp_log (float *A, float *Bt, float *C, int N, int M, int D, float p) { minkowski_trasposta(A, Bt, C, N, M, D, p, pow_log); }
__global__ void trasp_fx  (float *A, float *Bt, float *C, int N, int M, int D, float p) { minkowski_trasposta(A, Bt, C, N, M, D, p, pow_log_fx); }
__global__ void trasp_poly(float *A, float *Bt, float *C, int N, int M, int D, float p) { minkowski_trasposta(A, Bt, C, N, M, D, p, pow_poly); }

// Tiled
__global__ void tiled_std (const float *A, const float *B, float *C, int N, int M, int D, float p) { minkowski_tiled(A, B, C, N, M, D, p, pow_std); }
__global__ void tiled_log (const float *A, const float *B, float *C, int N, int M, int D, float p) { minkowski_tiled(A, B, C, N, M, D, p, pow_log); }
__global__ void tiled_fx  (const float *A, const float *B, float *C, int N, int M, int D, float p) { minkowski_tiled(A, B, C, N, M, D, p, pow_log_fx); }
__global__ void tiled_poly(const float *A, const float *B, float *C, int N, int M, int D, float p) { minkowski_tiled(A, B, C, N, M, D, p, pow_poly); }

// Misto
__global__ void misto_log (float *A, float *Bt, float *C, int N, int M, int D, float p) { minkowski_misto(A, Bt, C, N, M, D, p, pow_log); }
__global__ void misto_fx  (float *A, float *Bt, float *C, int N, int M, int D, float p) { minkowski_misto(A, Bt, C, N, M, D, p, pow_log_fx); }
__global__ void misto_poly(float *A, float *Bt, float *C, int N, int M, int D, float p) { minkowski_misto(A, Bt, C, N, M, D, p, pow_poly); }


// Lancia il kernel del layout richiesto, istanziato per il metodo MET
// Lancia la versione richiesta (sincronizza e controlla errori)
static void lancia(Layout l, Metodo m, float *A, float *B, float *Bt, float *C, int N, int M, int D, float p, const Geometria *g) {
    switch (l) {
        case L_NAIVE:
            switch (m) {
                case M_STD:    naive_std <<<g->naive.grid, g->naive.block>>>(A, B, C, N, M, D, p); break;
                case M_TRUCCO: naive_log <<<g->naive.grid, g->naive.block>>>(A, B, C, N, M, D, p); break;
                case M_FX:     naive_fx  <<<g->naive.grid, g->naive.block>>>(A, B, C, N, M, D, p); break;
                case M_POLY:   naive_poly<<<g->naive.grid, g->naive.block>>>(A, B, C, N, M, D, p); break;
            }
            break;

        case L_TRASP:
            trasposta<<<g->trasposta.grid, g->trasposta.block>>>(B, Bt, M, D);
            switch (m) {
                case M_STD:     trasp_std <<<g->su_bt.grid, g->su_bt.block>>>(A, Bt, C, N, M, D, p); break;
                case M_TRUCCO:  trasp_log <<<g->su_bt.grid, g->su_bt.block>>>(A, Bt, C, N, M, D, p); break;
                case M_FX:      trasp_fx  <<<g->su_bt.grid, g->su_bt.block>>>(A, Bt, C, N, M, D, p); break;
                case M_POLY:    trasp_poly<<<g->su_bt.grid, g->su_bt.block>>>(A, Bt, C, N, M, D, p); break;
                default: printf("Combinazione non supportata\n"); exit(1);
            }
            break;

        case L_TILED:
            switch (m) {
                case M_STD:     tiled_std <<<g->tiled.grid, g->tiled.block>>>(A, B, C, N, M, D, p); break;
                case M_TRUCCO:  tiled_log <<<g->tiled.grid, g->tiled.block>>>(A, B, C, N, M, D, p); break;
                case M_FX:      tiled_fx  <<<g->tiled.grid, g->tiled.block>>>(A, B, C, N, M, D, p); break;
                case M_POLY:    tiled_poly<<<g->tiled.grid, g->tiled.block>>>(A, B, C, N, M, D, p); break;
                default: printf("Combinazione non supportata\n"); exit(1);
            }
            break;

        case L_MISTO:
            trasposta<<<g->trasposta.grid, g->trasposta.block>>>(B, Bt, M, D);
            switch (m) {
                case M_TRUCCO:  misto_log <<<g->su_bt.grid, g->su_bt.block>>>(A, Bt, C, N, M, D, p); break;
                case M_FX:      misto_fx  <<<g->su_bt.grid, g->su_bt.block>>>(A, Bt, C, N, M, D, p); break;
                case M_POLY:    misto_poly<<<g->su_bt.grid, g->su_bt.block>>>(A, Bt, C, N, M, D, p); break;
                default: printf("Combinazione non supportata\n"); exit(1);
            }
            break;

        case L_CPU:
            break;
    }
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
}


// ***************************************************************************
// Accuratezza, kNN, recall
// ***************************************************************************

// Errore relativo massimo rispetto al riferimento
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

// Estrae gli indici dei k vicini piu' prossimi per ognuna delle N query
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
        for (int r = 0; r < k; r++)
            knn_idx[(size_t)i * k + r] = row[r].idx;
    }
    free(row);
}

// Recall@k in percentuale tra test_knn e ref_knn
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


// ***************************************************************************
// main
// ***************************************************************************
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
    if (M <= K_MAX) {
        printf("M deve essere maggiore di %d.\n", K_MAX);
        return 1;
    }
    if (p <= 0.0f) {
        printf("p deve essere positivo.\n");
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

    int *knn_cpu = (int *)malloc((size_t)N * K_MAX * sizeof(int));
    int *knn_variante = (int *)malloc((size_t)N * K_MAX * sizeof(int));

    if (!A || !B || !C_cpu || !C_variante || !knn_cpu || !knn_variante) {
        printf("Memoria host insufficiente.\n");
        return 1;
    }

    // Evita eventuali page fault nella prima scrittura
    memset(A, 0, nA * sizeof(float));
    memset(B, 0, nB * sizeof(float));
    memset(C_cpu, 0, nC * sizeof(float));
    memset(C_variante, 0, nC * sizeof(float));

    float *d_A, *d_B, *d_Bt, *d_C;
    CHECK(cudaMalloc((void **)&d_A, nA * sizeof(float)));
    CHECK(cudaMalloc((void **)&d_B, nB * sizeof(float)));
    CHECK(cudaMalloc((void **)&d_Bt, nB * sizeof(float)));
    CHECK(cudaMalloc((void **)&d_C, nC * sizeof(float)));

    Geometria g;
    g.naive.block     = dim3(block_dim_x, block_dim_y);
    g.naive.grid      = dim3((N + block_dim_x - 1) / block_dim_x, (M + block_dim_y - 1) / block_dim_y);
    g.trasposta.block = dim3(32, 32);
    g.trasposta.grid  = dim3(D / 32, M / 32);
    g.su_bt.block     = dim3(32, 8);
    g.su_bt.grid      = dim3(M / 32, N / 8);
    g.tiled.block     = dim3(32, 32);
    g.tiled.grid      = dim3(M / 32, N / 32);

    double avg_t[NV] = {0}, avg_k[NV] = {0}, avg_e[NV] = {0}, avg_r[NV] = {0};
    double t0, tk0, t1, tk, t_base = 0, err, rec10;

    srand(5);

    // Warm-up
    for (int v = 0; v < NV; v++) {
        if (versioni[v].layout == L_CPU) continue;
        CHECK(cudaMemcpy(d_A, A, nA * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_B, B, nB * sizeof(float), cudaMemcpyHostToDevice));
        lancia(versioni[v].layout, versioni[v].metodo, d_A, d_B, d_Bt, d_C, N, M, D, p, &g);
        CHECK(cudaMemcpy(C_variante, d_C, nC * sizeof(float), cudaMemcpyDeviceToHost));
    }

    printf("%-28s %11s %11s %9s %12s %14s %10s\n", "versione", "tempo [s]", "kernel [s]", "speedup", "Gtermini/s", "err. rel. max", "recall 10");
    printf("-----------------------------------------------------------------------------------------------------\n");

    for (int i = 0; i < reps; i++) {
        for (size_t x = 0; x < nA; x++) A[x] = (float)rand() / ((float)RAND_MAX + 1.0f);   // in [0, 1]
        for (size_t x = 0; x < nB; x++) B[x] = (float)rand() / ((float)RAND_MAX + 1.0f);

        for (int v = 0; v < NV; v++) {
            int baseline = (v == 0);
            float *C_out = baseline ? C_cpu : C_variante;
            int *knn_out = baseline ? knn_cpu : knn_variante;

            if (versioni[v].layout == L_CPU) {
                t0 = cpuSecond();
                minkowski_cpu(A, B, C_out, N, M, D, p);
                t1 = cpuSecond() - t0;
                tk = t1;
            } else {
                t0 = cpuSecond();
                CHECK(cudaMemcpy(d_A, A, nA * sizeof(float), cudaMemcpyHostToDevice));
                CHECK(cudaMemcpy(d_B, B, nB * sizeof(float), cudaMemcpyHostToDevice));
                tk0 = cpuSecond();
                lancia(versioni[v].layout, versioni[v].metodo, d_A, d_B, d_Bt, d_C, N, M, D, p, &g);
                tk = cpuSecond() - tk0;
                CHECK(cudaMemcpy(C_out, d_C, nC * sizeof(float), cudaMemcpyDeviceToHost));
                t1 = cpuSecond() - t0;
            }

            find_knn(C_out, N, M, K_MAX, knn_out);
            if (baseline) {
                t_base = t1;
                err = 0.0;
                rec10 = 100.0;
            } else {
                accuratezza(C_out, C_cpu, N, M, &err);
                rec10 = calcola_recall(knn_cpu, knn_out, N, K_MAX, 10);
            }

            avg_t[v] += t1;
            avg_k[v] += tk;
            avg_e[v] += err;
            avg_r[v] += rec10;
            printf("%-28s %11.3f %11.3f %8.2fx %12.3f %14.2e %10.3f\n", versioni[v].nome, t1, tk, t_base / t1, termini / t1 / 1e9, err, rec10);
        }
        printf("--------------------------------------------------------------------------------------------------\n");
    }

    for (int v = 0; v < NV; v++) {
        avg_t[v] /= reps;
        avg_k[v] /= reps;
        avg_e[v] /= reps;
        avg_r[v] /= reps;
    }

    printf("\nMEDIA su %d ripetizioni\n", reps);
    printf("%-28s %11s %11s %9s %12s %14s %10s\n", "versione", "tempo [s]", "kernel [s]", "speedup", "Gtermini/s", "err. rel. max", "recall 10");
    printf("-----------------------------------------------------------------------------------------------------\n");

    for (int v = 0; v < NV; v++)
        printf("%-28s %11.3f %11.3f %8.2fx %12.3f %14.2e %10.3f\n", versioni[v].nome, avg_t[v], avg_k[v], avg_t[0] / avg_t[v], termini / avg_t[v] / 1e9, avg_e[v], avg_r[v]);

    CHECK(cudaFree(d_A)); CHECK(cudaFree(d_B)); CHECK(cudaFree(d_Bt)); CHECK(cudaFree(d_C));
    free(A); free(B); free(C_cpu); free(C_variante); free(knn_cpu); free(knn_variante);
    CHECK(cudaDeviceReset());
    return 0;
}