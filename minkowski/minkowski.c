// Matrice delle distanze di Minkowski su CPU, con e senza il trucco dei bit IEEE 754
//
// C[i][j] = somma_k |A[i][k] - B[j][k]|^p        A: N x D, B: M x D     (p > 0)
//
// gcc -O3 -mavx2 -mfma minkowski.c -o minkowski -lm -lsleef
// ./minkowski [N] [M] [D] [p] [reps] [BJ]     default: 1024 1024 256 0.5 5 16


#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <immintrin.h>
#include <time.h>
#include <sleef.h>


// ***************************************************************************
// Costanti, versioni, tabelle
// ***************************************************************************
#define AVX_LANES 8                 // float per registro AVX

#define K 7                         // bit delle tabelle di correzione: 2^K = 128 voci
#define NT (1 << K)
#define BIAS_32 ((int32_t)127 << 23)
#define LP_MIN (-126 * (1 << 23))   // p * log2|d| limitato a -126: sotto, |d|^p e' ~0
#define REPS_MAX 32
#define BJ_DEFAULT 16               // colonne di B per tile
#define K_MAX 10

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


static double cpuSecond(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ((double)ts.tv_sec + (double)ts.tv_nsec * 1.e-9);
}

// Tabelle di correzione, con il BIAS gia' incluso
static int32_t h_log[NT], h_exp[NT];

static void init_tabelle(void) {
    for (int i = 0; i < NT; i++) {
        double x = (i + 0.5) / NT;
        h_log[i] = (int32_t)lround((log2(1 + x) - x) * (1 << 23)) - BIAS_32;
        h_exp[i] = (int32_t)lround((exp2(x) - 1 - x) * (1 << 23)) + BIAS_32;
    }
}

// Cella della tabella: i K bit piu' alti della mantissa (o della parte frazionaria del log)
#define RIGA(x) (((x) >> (23 - K)) & (NT - 1))


// ***************************************************************************
// pow scalare
// ***************************************************************************

// Standard, con powf e fabsf
static inline float pow_cpu_std(float d, float p) {
    return powf(fabsf(d), p);
}

// log2 ed exp2 approssimati, senza powf e fabsf, variante con gestione dei subnormali
static inline float pow_cpu_log_sub(float d, float p) {
    int32_t b;
    memcpy(&b, &d, sizeof b);
    b &= 0x7FFFFFFF;      // bit di |d|
    if (b < 0x00800000) {
        if (b == 0)
            return 0.0f;
        float temp = (float)b;
        memcpy(&b, &temp, sizeof b);
        b -= 149 << 23;
    }
    int32_t L = b - BIAS_32;
    int32_t Lp = (int32_t)((float)L * p);
    int32_t scale_bits = BIAS_32;
    if (Lp < LP_MIN) {
        if (Lp < (-149 * (1 << 23)))   // sotto 2^-149 non e' rappresentabile neanche come subnormale
            return 0.0f;
        Lp += 64 << 23;
        scale_bits -= 64 << 23;
    }

    int32_t r = Lp + BIAS_32;
    float y, scale;
    memcpy(&y, &r, sizeof y);
    memcpy(&scale, &scale_bits, sizeof scale);
    return y * scale;
}

// log2 ed exp2 approssimati, senza powf e fabsf
static inline float pow_cpu_log(float d, float p) {
    int32_t b;
    memcpy(&b, &d, sizeof b);
    b &= 0x7FFFFFFF;
    if (b == 0) return 0.0f;
    int32_t L = b - BIAS_32;
    int32_t r = (int32_t)fmaf((float)L, p, (float)BIAS_32);     // r = L * p + BIAS_32
    if (r < 0) r = 0;                                           // underflow

    float y;
    memcpy(&y, &r, sizeof y);
    return y;
}

// Con tabelle di correzione
static inline float pow_cpu_tab(float d, float p) {
    int32_t b;
    memcpy(&b, &d, sizeof b);
    b &= 0x7FFFFFFF;
    if (b == 0) return 0.0f;
    int32_t L = b + h_log[RIGA(b)];
    int32_t Lp = (int32_t)((float)L * p);

    int32_t r = Lp + h_exp[RIGA(Lp)];
    if (r < 0) r = 0;                       // underflow

    float y;
    memcpy(&y, &r, sizeof y);
    return y;
}

// Con polinomi minimax
static inline float pow_cpu_poly(float d, float p) {
    uint32_t b;
    memcpy(&b, &d, sizeof b);
    b &= 0x7FFFFFFFu;
    if (b == 0) return 0.0f;
    int32_t  e  = (int32_t)(b >> 23) - 127;                  // parte intera
    uint32_t mb = (b & 0x007FFFFFu) | 0x3F800000u;           // 1+M in [1,2), fissa prima l'esponente a 0 e poi a 127
    float m;
    memcpy(&m, &mb, sizeof m);
    float f = m - 1.5f;                                      // f in [-0.5, 0.5]
    float q = fmaf(fmaf(fmaf(L3, f, L2), f, L1), f, L0);     // log2(1+M)

    float x = ((float)e + q) * p;                            // p * log2|d|
    if (x < -125.0f) x = -125.0f;
    if (x >  126.0f) x =  126.0f;

    float t = x + MAGIC;                                     // arrotonda x all'intero n piu' vicino
    f = x - (t - MAGIC);                                     // f = x - n, in [-0.5, 0.5]

    q = fmaf(fmaf(fmaf(E3, f, E2), f, E1), f, E0);           // 2^f
    uint32_t tb, qb;
    memcpy(&tb, &t, sizeof tb);
    memcpy(&qb, &q, sizeof qb);
    qb += tb << 23;                                          // somma n all'esponente per fare 2^f*2^n
    memcpy(&q, &qb, sizeof q);
    return q;
}


// ***************************************************************************
// pow SIMD
// ***************************************************************************

static inline __m256 pow_simd(__m256 val, __m256 p) {
    __m256 absd = _mm256_andnot_ps(_mm256_set1_ps(-0.f), val);   // |d|
    return Sleef_powf8_u10avx2(absd, p);
}

// log2 ed exp2 approssimati, senza powf e fabsf
static inline __m256 pow_simd_log(__m256 val, __m256 p) {
    __m256 zero = _mm256_cmp_ps(val, _mm256_setzero_ps(), _CMP_EQ_OQ);
    __m256i mask = _mm256_set1_epi32(0x7FFFFFFF);
    __m256i bias = _mm256_set1_epi32(BIAS_32);
    __m256 bias_f = _mm256_set1_ps((float)BIAS_32);

    __m256i val_i = _mm256_and_si256(_mm256_castps_si256(val), mask);
    __m256 L = _mm256_cvtepi32_ps(_mm256_sub_epi32(val_i, bias));
    __m256i r = _mm256_cvttps_epi32(_mm256_fmadd_ps(L, p, bias_f));
    r = _mm256_max_epi32(r, _mm256_setzero_si256());        // underflow
    return _mm256_andnot_ps(zero, _mm256_castsi256_ps(r));
}

// Con tabelle di correzione
static inline __m256 pow_simd_tab(__m256 val, __m256 p) {
    __m256 zero = _mm256_cmp_ps(val, _mm256_setzero_ps(), _CMP_EQ_OQ);
    __m256i mask = _mm256_set1_epi32(0x7FFFFFFF);
    __m256i mriga = _mm256_set1_epi32(NT - 1);

    __m256i val_i = _mm256_and_si256(_mm256_castps_si256(val), mask);
    __m256i idx = _mm256_and_si256(_mm256_srli_epi32(val_i, 23 - K), mriga);
    __m256i L = _mm256_add_epi32(val_i, _mm256_i32gather_epi32(h_log, idx, 4));
    __m256i Lp = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(L), p));
    idx = _mm256_and_si256(_mm256_srli_epi32(Lp, 23 - K), mriga);
    __m256i r = _mm256_add_epi32(Lp, _mm256_i32gather_epi32(h_exp, idx, 4));
    r = _mm256_max_epi32(r, _mm256_setzero_si256());        // underflow
    return _mm256_andnot_ps(zero, _mm256_castsi256_ps(r));
}

// Con polinomi minimax
static inline __m256 pow_simd_poly(__m256 val, __m256 p) {
    __m256 zero = _mm256_cmp_ps(val, _mm256_setzero_ps(), _CMP_EQ_OQ);
    __m256 magic_reg = _mm256_set1_ps(MAGIC);
    __m256i val_i = _mm256_castps_si256(val);
    __m256 costante = _mm256_set1_ps(1.5f);
    __m256 limite_inferiore = _mm256_set1_ps(-125.0f);
    __m256 limite_superiore = _mm256_set1_ps(126.0f);
    __m256i mask = _mm256_set1_epi32(0x7FFFFFFF);
    __m256i mask_mantissa = _mm256_set1_epi32(0x007FFFFF);
    __m256i mask_esponente_127 = _mm256_set1_epi32(0x3F800000);
    __m256i bias = _mm256_set1_epi32(127);
    __m256 l0 = _mm256_set1_ps(L0);
    __m256 l1 = _mm256_set1_ps(L1);
    __m256 l2 = _mm256_set1_ps(L2);
    __m256 l3 = _mm256_set1_ps(L3);
    __m256 e0 = _mm256_set1_ps(E0);
    __m256 e1 = _mm256_set1_ps(E1);
    __m256 e2 = _mm256_set1_ps(E2);
    __m256 e3 = _mm256_set1_ps(E3);

    val_i = _mm256_and_si256(val_i, mask);
    __m256i e = _mm256_sub_epi32(_mm256_srli_epi32(val_i, 23), bias);
    __m256i mb = _mm256_or_si256(_mm256_and_si256(val_i, mask_mantissa), mask_esponente_127);
    __m256 f = _mm256_sub_ps(_mm256_castsi256_ps(mb), costante);
    __m256 q = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(l3, f, l2), f, l1), f, l0);

    __m256 x = _mm256_add_ps(_mm256_cvtepi32_ps(e), q);
    x = _mm256_mul_ps(x, p);
    x = _mm256_min_ps(_mm256_max_ps(x, limite_inferiore), limite_superiore);

    __m256 t = _mm256_add_ps(x, magic_reg);
    f = _mm256_sub_ps(x, _mm256_sub_ps(t, magic_reg));
    q = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(e3, f, e2), f, e1), f, e0);

    __m256i tb = _mm256_slli_epi32(_mm256_castps_si256(t), 23);
    __m256i qb = _mm256_add_epi32(_mm256_castps_si256(q), tb);
    return _mm256_andnot_ps(zero, _mm256_castsi256_ps(qb));
}


// ***************************************************************************
// Corpi delle diverse funzioni
// ***************************************************************************

#define INLINE static inline __attribute__((always_inline))

// Argomenti comuni a tutti i kernel
#define KERNEL_ARGS const float *A, const float *B, float *C, int N, int M, int D, float p

typedef float  (*PowScalare)(float, float);
typedef __m256 (*PowSIMD)(__m256, __m256);

// Somma degli 8 float di un registro AVX
INLINE float hsum_avx(__m256 v) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));  // 8 -> 4
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));                                   // 4 -> 2
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, _MM_SHUFFLE(1, 1, 1, 1)));         // 2 -> 1
    return _mm_cvtss_f32(sum);
}

// Distanza tra due vettori di D elementi
INLINE float distanza_simd(const float *a, const float *b, int D, float p, PowSIMD pow_v, PowScalare pow_s) {
    __m256 p_reg = _mm256_set1_ps(p);
    __m256 accV = _mm256_setzero_ps();
    int k;

    for (k = 0; k + AVX_LANES <= D; k += AVX_LANES) {
        __m256 d = _mm256_sub_ps(_mm256_load_ps(a + k), _mm256_load_ps(b + k));
        accV = _mm256_add_ps(accV, pow_v(d, p_reg));
    }

    return hsum_avx(accV);
}


// Funzione sequenziale
INLINE void minkowski_seq(KERNEL_ARGS, PowScalare pow_s) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < M; j++) {
            float acc = 0.0f;
            for (int k = 0; k < D; k++)
                acc += pow_s(A[i * D + k] - B[j * D + k], p);
            C[i * M + j] = acc;
        }
}

// Funzione SIMD
INLINE void minkowski_simd(KERNEL_ARGS, PowSIMD pow_v, PowScalare pow_s) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < M; j++)
            C[i * M + j] = distanza_simd(A + i * D, B + j * D, D, p, pow_v, pow_s);
}

// Funzione SIMD con tiling
INLINE void minkowski_simd_tiled(KERNEL_ARGS, int BJ, PowSIMD pow_v, PowScalare pow_s) {
    for (int jb = 0; jb < M; jb += BJ) {
        int jend = (jb + BJ < M) ? jb + BJ : M;
        for (int i = 0; i < N; i++)
            for (int j = jb; j < jend; j++)
                C[i * M + j] = distanza_simd(A + i * D, B + j * D, D, p, pow_v, pow_s);
    }
}


// ***************************************************************************
// Versioni e lancio
// ***************************************************************************

typedef enum { M_STD, M_LOG_SUB, M_LOG, M_TAB, M_POLY } Metodo;
typedef enum { E_SEQ, E_SIMD, E_SIMD_TILED } Esecuzione;

typedef struct {
    const char *nome;
    Esecuzione esecuzione;
    Metodo metodo;
} Versione;

static const Versione versioni[] = {
    {"CPU standard",            E_SEQ,        M_STD},   // baseline
    {"CPU log subnormali",      E_SEQ,        M_LOG_SUB},
    {"CPU log",                 E_SEQ,        M_LOG},
    {"CPU tabelle",             E_SEQ,        M_TAB},
    {"CPU polinomiale",         E_SEQ,        M_POLY},
    {"SIMD sleef",              E_SIMD,       M_STD},
    {"SIMD log",                E_SIMD,       M_LOG},
    {"SIMD tabella",            E_SIMD,       M_TAB},
    {"SIMD polinomiale",        E_SIMD,       M_POLY},
    {"SIMD sleef tiled",        E_SIMD_TILED, M_STD},
    {"SIMD log tiled",          E_SIMD_TILED, M_LOG},
    {"SIMD tabella tiled",      E_SIMD_TILED, M_TAB},
    {"SIMD polinomiale tiled",  E_SIMD_TILED, M_POLY},
};
#define NV (int)(sizeof(versioni) / sizeof(versioni[0]))

static void lancia(Esecuzione e, Metodo m, KERNEL_ARGS, int BJ) {
    switch (e) {
        case E_SEQ:
            switch (m) {
                case M_STD:     minkowski_seq(A, B, C, N, M, D, p, pow_cpu_std);     break;
                case M_LOG_SUB: minkowski_seq(A, B, C, N, M, D, p, pow_cpu_log_sub); break;
                case M_LOG:     minkowski_seq(A, B, C, N, M, D, p, pow_cpu_log);     break;
                case M_TAB:     minkowski_seq(A, B, C, N, M, D, p, pow_cpu_tab);     break;
                case M_POLY:    minkowski_seq(A, B, C, N, M, D, p, pow_cpu_poly);    break;
                default: printf("Combinazione non supportata\n"); exit(1);
            }
            break;

        case E_SIMD:
            switch (m) {
                case M_STD:     minkowski_simd(A, B, C, N, M, D, p, pow_simd, pow_cpu_std);     break;
                case M_LOG:     minkowski_simd(A, B, C, N, M, D, p, pow_simd_log, pow_cpu_log);     break;
                case M_TAB:     minkowski_simd(A, B, C, N, M, D, p, pow_simd_tab, pow_cpu_tab);     break;
                case M_POLY:    minkowski_simd(A, B, C, N, M, D, p, pow_simd_poly, pow_cpu_poly);   break;
                default: printf("Combinazione non supportata\n"); exit(1);
            }
            break;

        case E_SIMD_TILED:
            switch (m) {
                case M_STD:     minkowski_simd_tiled(A, B, C, N, M, D, p, BJ, pow_simd, pow_cpu_std);   break;
                case M_LOG:     minkowski_simd_tiled(A, B, C, N, M, D, p, BJ, pow_simd_log, pow_cpu_log);   break;
                case M_TAB:     minkowski_simd_tiled(A, B, C, N, M, D, p, BJ, pow_simd_tab, pow_cpu_tab);   break;
                case M_POLY:    minkowski_simd_tiled(A, B, C, N, M, D, p, BJ, pow_simd_poly, pow_cpu_poly); break;
                default: printf("Combinazione non supportata\n"); exit(1);
            }
            break;
    }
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
    int reps = (argc > 5) ? atoi(argv[5]) : 5;
    int BJ = (argc > 6) ? atoi(argv[6]) : BJ_DEFAULT;
    double termini = (double)N * M * D;

    if (N <= 0 || M <= 0 || D <= 0) {
        printf("N, M e D devono essere positivi.\n");
        return 1;
    }
    if (M <= K_MAX) {
        printf("M deve essere maggiore di %d.\n", K_MAX);
        return 1;
    }
    if (D%8 != 0) {
        printf("D deve essere multiplo di 8.\n");
        return 1;
    }
    if (p <= 0.0f) {
        printf("p deve essere positivo.\n");
        return 1;
    }
    if ((double)N * M > INT_MAX || (double)N * D > INT_MAX || (double)M * D > INT_MAX) {
        printf("Matrici troppo grandi per indici a 32 bit.\n");
        return 1;
    }
    if (reps < 1 || reps > REPS_MAX) reps = 3;
    if (BJ < 1) BJ = BJ_DEFAULT;

    init_tabelle();

    size_t nA = (size_t)N * D, nB = (size_t)M * D, nC = (size_t)N * M;
    float *A = (float *)_mm_malloc(nA * sizeof(float), 32);
    float *B = (float *)_mm_malloc(nB * sizeof(float), 32);
    float *C_cpu = (float *)malloc(nC * sizeof(float));
    float *C_variante = (float *)malloc(nC * sizeof(float));

    int *knn_cpu = (int *)malloc((size_t)N * K_MAX * sizeof(int));
    int *knn_variante = (int *)malloc((size_t)N * K_MAX * sizeof(int));

    if (!A || !B || !C_cpu || !C_variante || !knn_cpu || !knn_variante) {
        printf("Memoria host insufficiente.\n");
        return 1;
    }

    // Evita eventuali page fault nella prima scrittura
    memset(C_cpu, 0, nC * sizeof(float));
    memset(C_variante, 0, nC * sizeof(float));

    double avg_t[NV] = {0}, avg_e[NV] = {0}, avg_r[NV] = {0};
    double t0, t1, t_base = 0, err, rec10;

    srand(5);

    printf("%-22s %11s %9s %12s %14s %10s\n", "versione", "tempo [ms]", "speedup", "Gtermini/s", "err. rel. max", "recall 10");
    printf("-----------------------------------------------------------------------------------\n");

    for (int i = 0; i < reps; i++) {
        for (size_t x = 0; x < nA; x++) A[x] = (float)rand() / ((float)RAND_MAX + 1.0f);   // in [0, 1]
        for (size_t x = 0; x < nB; x++) B[x] = (float)rand() / ((float)RAND_MAX + 1.0f);

        for (int v = 0; v < NV; v++) {
            int baseline = (v == 0);
            float *C_out = baseline ? C_cpu : C_variante;
            int *knn_out = baseline ? knn_cpu : knn_variante;

            t0 = cpuSecond();
            lancia(versioni[v].esecuzione, versioni[v].metodo, A, B, C_out, N, M, D, p, BJ);
            t1 = cpuSecond() - t0;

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
            avg_e[v] += err;
            avg_r[v] += rec10;
            printf("%-22s %11.3f %8.2fx %12.3f %14.2e %10.3f\n", versioni[v].nome, t1 * 1e3, t_base / t1, termini / t1 / 1e9, err, rec10);
        }
        printf("-----------------------------------------------------------------------------------\n");
    }

    for (int v = 0; v < NV; v++) {
        avg_t[v] /= reps;
        avg_e[v] /= reps;
        avg_r[v] /= reps;
    }

    printf("\nMEDIA su %d ripetizioni\n", reps);
    printf("%-22s %11s %9s %12s %14s %10s\n", "versione", "tempo [ms]", "speedup", "Gtermini/s", "err. rel. max", "recall 10");
    printf("-----------------------------------------------------------------------------------\n");

    for (int v = 0; v < NV; v++)
        printf("%-22s %11.3f %8.2fx %12.3f %14.2e %10.3f\n", versioni[v].nome, avg_t[v] * 1e3, avg_t[0] / avg_t[v], termini / avg_t[v] / 1e9, avg_e[v], avg_r[v]);

    _mm_free(A); _mm_free(B); free(C_cpu); free(C_variante); free(knn_cpu); free(knn_variante);
    return 0;
}