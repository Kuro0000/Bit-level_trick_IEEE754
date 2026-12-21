// Moltiplicazione di matrici float, double, fp128: standard, trucco dei bit, tabelle, minimax
//
// gcc -O3 -mavx2 -mfma matmul_bench.c -o matmul_bench -lm
// ./matmul_bench [N] [reps]        default: 256 5

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define K 7                 // 2^K = 128 voci per tabella
#define NT (1 << K)
#define MIN 1.0             // elementi positivi in [MIN, MAX]
#define MAX 1000.0
#define NV 4

static const char *nomi[NV] = {"standard", "trucco", "trucco + tabelle", "trucco + minimax"};

// Polinomi minimax di minkowski.c, riportati alla correzione su x in [0, 1)
static inline double poly_log(double x) {          // log2(1+x) - x
    double f = x - 0.5;
    return 0.585576082 + f * (0.960437824 + f * (-0.339755860 + f * 0.158248703)) - x;
}

static inline double poly_exp(double x) {          // 2^x - 1 - x
    double f = x - 0.5;
    return M_SQRT2 * (0.999928074 + f * (0.693260985 + f * (0.242611122 + f * 0.0551716691))) - 1.0 - x;
}

static double secondi(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void intestazione(void) {
    printf("%-18s %10s %9s %11s %14s %14s\n",
           "versione", "tempo [s]", "speedup", "Gtermini/s", "err. rel. max", "err. rel. med");
}

static void riga(int v, double t, double t_std, double termini, double emax, double emed) {
    printf("%-18s %10.4f %8.2fx %11.3f %14.2e %+14.2e\n",
           nomi[v], t, t_std / t, termini / t / 1e9, emax, emed);
}

// ============================================================================
// FLOAT (mantissa: 23 bit, bias: 127)
// ============================================================================

static const int32_t BIAS_32 = (int32_t)127 << 23;
static int32_t Elog_32[NT], Eexp_32[NT];

static void init_tables_32(void) {
    for (int i = 0; i < NT; i++) {
        double x = (i + 0.5) / NT;
        Elog_32[i] = (int32_t)lround((log2(1.0 + x) - x) * (1 << 23));
        Eexp_32[i] = (int32_t)lround((exp2(x) - 1.0 - x) * (1 << 23));
    }
}

static inline int32_t fast_log2_32(float x) {
    int32_t i;
    memcpy(&i, &x, sizeof i);
    return (i - BIAS_32) + Elog_32[(i >> (23 - K)) & (NT - 1)];
}

static inline float fast_exp2_32(int32_t L) {
    int32_t i = L + BIAS_32 + Eexp_32[(L >> (23 - K)) & (NT - 1)];
    float y;
    memcpy(&y, &i, sizeof y);
    return y;
}

static inline int32_t poly_log2_32(float x) {
    int32_t i;
    memcpy(&i, &x, sizeof i);
    double f = (i & 0x7FFFFF) * 0x1p-23;
    return (i - BIAS_32) + (int32_t)(poly_log(f) * 0x1p23);
}

static inline float poly_exp2_32(int32_t L) {
    double f = (L & 0x7FFFFF) * 0x1p-23;
    int32_t i = L + BIAS_32 + (int32_t)(poly_exp(f) * 0x1p23);
    float y;
    memcpy(&y, &i, sizeof y);
    return y;
}

static __attribute__((noinline))
void float_matmul(int v, const float *A, const float *B, float *C, int n) {
    if (v == 0) {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < n; k++) {
                float a = A[i * n + k];
                for (int j = 0; j < n; j++)
                    C[i * n + j] += a * B[k * n + j];
            }
    } else if (v == 1) {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < n; k++) {
                int32_t ia;
                memcpy(&ia, &A[i * n + k], sizeof ia);
                int32_t la = ia - BIAS_32;
                for (int j = 0; j < n; j++) {
                    int32_t ib;
                    memcpy(&ib, &B[k * n + j], sizeof ib);
                    int32_t ic = la + ib;
                    float y;
                    memcpy(&y, &ic, sizeof y);
                    C[i * n + j] += y;
                }
            }
    } else if (v == 2) {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < n; k++) {
                int32_t la = fast_log2_32(A[i * n + k]);
                for (int j = 0; j < n; j++)
                    C[i * n + j] += fast_exp2_32(la + fast_log2_32(B[k * n + j]));
            }
    } else {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < n; k++) {
                int32_t la = poly_log2_32(A[i * n + k]);
                for (int j = 0; j < n; j++)
                    C[i * n + j] += poly_exp2_32(la + poly_log2_32(B[k * n + j]));
            }
    }
}

static void float_bench(int n, int reps) {
    init_tables_32();
    size_t nn = (size_t)n * n;
    double termini = (double)nn * n;
    double tot[NV] = {0}, tmax[NV] = {0}, tmed[NV] = {0};

    float *A = malloc(nn * sizeof(float));
    float *B = malloc(nn * sizeof(float));
    float *Cstd = malloc(nn * sizeof(float));
    float *Cv = malloc(nn * sizeof(float));
    if (!A || !B || !Cstd || !Cv) { printf("Memoria insufficiente.\n"); exit(1); }

    srand(5);
    for (int r = 0; r < reps; r++) {
        for (size_t x = 0; x < nn; x++) {
            A[x] = (float)(MIN + (MAX - MIN) * rand() / RAND_MAX);
            B[x] = (float)(MIN + (MAX - MIN) * rand() / RAND_MAX);
        }
        for (int v = 0; v < NV; v++) {
            float *C = (v == 0) ? Cstd : Cv;
            memset(C, 0, nn * sizeof(float));

            double t = secondi();
            float_matmul(v, A, B, C, n);
            tot[v] += secondi() - t;

            double emax = 0, emed = 0;
            for (size_t x = 0; x < nn; x++) {
                double e = (double)((C[x] - Cstd[x]) / Cstd[x]);
                emed += e / nn;
                if (fabs(e) > emax) emax = fabs(e);
            }
            tmax[v] += emax;
            tmed[v] += emed;
        }
    }

    printf("\n===== MEDIA float, N = %d (%d ripetizioni) =====\n", n, reps);
    intestazione();
    for (int v = 0; v < NV; v++)
        riga(v, tot[v] / reps, tot[0] / reps, termini, tmax[v] / reps, tmed[v] / reps);

    free(A); free(B); free(Cstd); free(Cv);
}

// ============================================================================
// DOUBLE (mantissa: 52 bit, bias: 1023)
// ============================================================================

static const int64_t BIAS_64 = (int64_t)1023 << 52;
static int64_t Elog_64[NT], Eexp_64[NT];

static void init_tables_64(void) {
    for (int i = 0; i < NT; i++) {
        double x = (i + 0.5) / NT;
        Elog_64[i] = (int64_t)llround(ldexp(log2(1.0 + x) - x, 52));
        Eexp_64[i] = (int64_t)llround(ldexp(exp2(x) - 1.0 - x, 52));
    }
}

static inline int64_t fast_log2_64(double x) {
    int64_t i;
    memcpy(&i, &x, sizeof i);
    return (i - BIAS_64) + Elog_64[((uint64_t)i >> (52 - K)) & (NT - 1)];
}

static inline double fast_exp2_64(int64_t L) {
    int64_t i = L + BIAS_64 + Eexp_64[((uint64_t)L >> (52 - K)) & (NT - 1)];
    double y;
    memcpy(&y, &i, sizeof y);
    return y;
}

static inline int64_t poly_log2_64(double x) {
    int64_t i;
    memcpy(&i, &x, sizeof i);
    double f = ((uint32_t)((uint64_t)i >> (52 - 23)) & 0x7FFFFF) * 0x1p-23;
    return (i - BIAS_64) + ((int64_t)(int32_t)(poly_log(f) * 0x1p23) << (52 - 23));
}

static inline double poly_exp2_64(int64_t L) {
    double f = ((uint32_t)((uint64_t)L >> (52 - 23)) & 0x7FFFFF) * 0x1p-23;
    int64_t i = L + BIAS_64 + ((int64_t)(int32_t)(poly_exp(f) * 0x1p23) << (52 - 23));
    double y;
    memcpy(&y, &i, sizeof y);
    return y;
}

static __attribute__((noinline))
void double_matmul(int v, const double *A, const double *B, double *C, int n) {
    if (v == 0) {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < n; k++) {
                double a = A[i * n + k];
                for (int j = 0; j < n; j++)
                    C[i * n + j] += a * B[k * n + j];
            }
    } else if (v == 1) {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < n; k++) {
                int64_t ia;
                memcpy(&ia, &A[i * n + k], sizeof ia);
                int64_t la = ia - BIAS_64;
                for (int j = 0; j < n; j++) {
                    int64_t ib;
                    memcpy(&ib, &B[k * n + j], sizeof ib);
                    int64_t ic = la + ib;
                    double y;
                    memcpy(&y, &ic, sizeof y);
                    C[i * n + j] += y;
                }
            }
    } else if (v == 2) {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < n; k++) {
                int64_t la = fast_log2_64(A[i * n + k]);
                for (int j = 0; j < n; j++)
                    C[i * n + j] += fast_exp2_64(la + fast_log2_64(B[k * n + j]));
            }
    } else {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < n; k++) {
                int64_t la = poly_log2_64(A[i * n + k]);
                for (int j = 0; j < n; j++)
                    C[i * n + j] += poly_exp2_64(la + poly_log2_64(B[k * n + j]));
            }
    }
}

static void double_bench(int n, int reps) {
    init_tables_64();
    size_t nn = (size_t)n * n;
    double termini = (double)nn * n;
    double tot[NV] = {0}, tmax[NV] = {0}, tmed[NV] = {0};

    double *A = malloc(nn * sizeof(double));
    double *B = malloc(nn * sizeof(double));
    double *Cstd = malloc(nn * sizeof(double));
    double *Cv = malloc(nn * sizeof(double));
    if (!A || !B || !Cstd || !Cv) { printf("Memoria insufficiente.\n"); exit(1); }

    srand(5);
    for (int r = 0; r < reps; r++) {
        for (size_t x = 0; x < nn; x++) {
            A[x] = MIN + (MAX - MIN) * rand() / RAND_MAX;
            B[x] = MIN + (MAX - MIN) * rand() / RAND_MAX;
        }
        for (int v = 0; v < NV; v++) {
            double *C = (v == 0) ? Cstd : Cv;
            memset(C, 0, nn * sizeof(double));

            double t = secondi();
            double_matmul(v, A, B, C, n);
            tot[v] += secondi() - t;

            double emax = 0, emed = 0;
            for (size_t x = 0; x < nn; x++) {
                double e = (C[x] - Cstd[x]) / Cstd[x];
                emed += e / nn;
                if (fabs(e) > emax) emax = fabs(e);
            }
            tmax[v] += emax;
            tmed[v] += emed;
        }
    }

    printf("\n===== MEDIA double, N = %d (%d ripetizioni) =====\n", n, reps);
    intestazione();
    for (int v = 0; v < NV; v++)
        riga(v, tot[v] / reps, tot[0] / reps, termini, tmax[v] / reps, tmed[v] / reps);

    free(A); free(B); free(Cstd); free(Cv);
}

// ============================================================================
// FP128 (__float128, mantissa: 112 bit, bias: 16383)
// ============================================================================

static const __int128 BIAS_128 = (__int128)16383 << 112;
static __int128 Elog_128[NT], Eexp_128[NT];

static void init_tables_128(void) {
    for (int i = 0; i < NT; i++) {
        double x = (i + 0.5) / NT;
        Elog_128[i] = (__int128)round(ldexp(log2(1.0 + x) - x, 112));
        Eexp_128[i] = (__int128)round(ldexp(exp2(x) - 1.0 - x, 112));
    }
}

static inline __int128 fast_log2_128(__float128 x) {
    __int128 i;
    memcpy(&i, &x, sizeof i);
    return (i - BIAS_128) + Elog_128[((unsigned __int128)i >> (112 - K)) & (NT - 1)];
}

static inline __float128 fast_exp2_128(__int128 L) {
    __int128 i = L + BIAS_128 + Eexp_128[((unsigned __int128)L >> (112 - K)) & (NT - 1)];
    __float128 y;
    memcpy(&y, &i, sizeof y);
    return y;
}

static inline __int128 poly_log2_128(__float128 x) {
    __int128 i;
    memcpy(&i, &x, sizeof i);
    double f = ((uint32_t)((unsigned __int128)i >> (112 - 23)) & 0x7FFFFF) * 0x1p-23;
    return (i - BIAS_128) + ((__int128)(int32_t)(poly_log(f) * 0x1p23) << (112 - 23));
}

static inline __float128 poly_exp2_128(__int128 L) {
    double f = ((uint32_t)((unsigned __int128)L >> (112 - 23)) & 0x7FFFFF) * 0x1p-23;
    __int128 i = L + BIAS_128 + ((__int128)(int32_t)(poly_exp(f) * 0x1p23) << (112 - 23));
    __float128 y;
    memcpy(&y, &i, sizeof y);
    return y;
}

static __attribute__((noinline))
void fp128_matmul(int v, const __float128 *A, const __float128 *B, __float128 *C, int n) {
    if (v == 0) {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < n; k++) {
                __float128 a = A[i * n + k];
                for (int j = 0; j < n; j++)
                    C[i * n + j] += a * B[k * n + j];
            }
    } else if (v == 1) {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < n; k++) {
                __int128 ia;
                memcpy(&ia, &A[i * n + k], sizeof ia);
                __int128 la = ia - BIAS_128;
                for (int j = 0; j < n; j++) {
                    __int128 ib;
                    memcpy(&ib, &B[k * n + j], sizeof ib);
                    __int128 ic = la + ib;
                    __float128 y;
                    memcpy(&y, &ic, sizeof y);
                    C[i * n + j] += y;
                }
            }
    } else if (v == 2) {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < n; k++) {
                __int128 la = fast_log2_128(A[i * n + k]);
                for (int j = 0; j < n; j++)
                    C[i * n + j] += fast_exp2_128(la + fast_log2_128(B[k * n + j]));
            }
    } else {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < n; k++) {
                __int128 la = poly_log2_128(A[i * n + k]);
                for (int j = 0; j < n; j++)
                    C[i * n + j] += poly_exp2_128(la + poly_log2_128(B[k * n + j]));
            }
    }
}

static void fp128_bench(int n, int reps) {
    init_tables_128();
    size_t nn = (size_t)n * n;
    double termini = (double)nn * n;
    double tot[NV] = {0}, tmax[NV] = {0}, tmed[NV] = {0};

    __float128 *A = malloc(nn * sizeof(__float128));
    __float128 *B = malloc(nn * sizeof(__float128));
    __float128 *Cstd = malloc(nn * sizeof(__float128));
    __float128 *Cv = malloc(nn * sizeof(__float128));
    if (!A || !B || !Cstd || !Cv) { printf("Memoria insufficiente.\n"); exit(1); }

    srand(5);
    for (int r = 0; r < reps; r++) {
        for (size_t x = 0; x < nn; x++) {
            A[x] = (__float128)(MIN + (MAX - MIN) * rand() / RAND_MAX);
            B[x] = (__float128)(MIN + (MAX - MIN) * rand() / RAND_MAX);
        }
        for (int v = 0; v < NV; v++) {
            __float128 *C = (v == 0) ? Cstd : Cv;
            memset(C, 0, nn * sizeof(__float128));

            double t = secondi();
            fp128_matmul(v, A, B, C, n);
            tot[v] += secondi() - t;

            double emax = 0, emed = 0;
            for (size_t x = 0; x < nn; x++) {
                double e = (double)((C[x] - Cstd[x]) / Cstd[x]);
                emed += e / nn;
                if (fabs(e) > emax) emax = fabs(e);
            }
            tmax[v] += emax;
            tmed[v] += emed;
        }
    }

    printf("\n===== MEDIA fp128, N = %d (%d ripetizioni) =====\n", n, reps);
    intestazione();
    for (int v = 0; v < NV; v++)
        riga(v, tot[v] / reps, tot[0] / reps, termini, tmax[v] / reps, tmed[v] / reps);

    free(A); free(B); free(Cstd); free(Cv);
}

// ============================================================================
// MAIN
// ============================================================================

int main(int argc, char **argv) {
    int n    = argc > 1 ? atoi(argv[1]) : 256;
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    if (n <= 0 || reps <= 0) {
        printf("N e reps devono essere positivi.\n");
        return 1;
    }

    float_bench(n, reps);
    double_bench(n, reps);
    fp128_bench(n, reps);
    return 0;
}