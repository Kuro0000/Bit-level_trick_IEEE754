// Matrice delle distanze di Minkowski su CPU, con e senza il trucco dei bit IEEE 754
//
//     C[i][j] = somma_k |A[i][k] - B[j][k]|^p        A: N query x D feature, B: M punti x D feature
//
// E' la distanza L_p elevata alla p, usata per k-NN e clustering con p frazionario (per il k-NN
// la radice 1/p finale non serve, perche' non cambia l'ordine dei vicini).
// La struttura e' quella della moltiplicazione tra matrici C = A * B^T, in cui il prodotto
// diventa |a - b|^p.
//
// Uso:           ./minkowski [N] [M] [D] [p] [reps]     default: 1024 1024 256 0.5 3
//                N, M, D multipli di 32

#include <emmintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <immintrin.h>
#include <x86intrin.h>
#include <time.h>
#include <unistd.h>


#define FORCE_INLINE static inline __attribute__((always_inline))


#define SSE_DATA_LANE 8

#define K 7                         // bit delle tabelle di correzione: 2^K = 128 voci
#define NT (1 << K)
#define BIAS_32 ((int32_t)127 << 23)
#define LP_MIN (-126 * (1 << 23))   // p * log2|d| limitato a -126: sotto, |d|^p e' ~0
#define REPS_MAX 32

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


typedef enum { M_STD, M_LOG, M_TAB, M_POLY } Metodo;

typedef struct {
    const char *nome;
    int simd;       // 0 = sequenziale, 1 = SIMD
    Metodo metodo;
} Versione;

static const Versione versioni[] = {
    {"CPU standard",     0, M_STD},   // baseline: deve restare in posizione 0
    {"CPU log",          0, M_LOG},
    {"CPU tabelle",      0, M_TAB},
    {"CPU polinomiale",  0, M_POLY},
    {"SIMD log",         1, M_LOG},
    {"SIMD tabella",     1, M_TAB},
    {"SIMD polinomiale", 1, M_POLY},
};
#define NV (int)(sizeof(versioni) / sizeof(versioni[0]))


double cpuSecond() {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ((double)ts.tv_sec + (double)ts.tv_nsec * 1.e-9);
}

// ---------------------------------------------------------------------------
// Tabelle di correzione (centro della cella, come nei vostri file), con il BIAS gia' incluso:
//   log2:  L = bit(|d|) + tab_log[r] = (bit(|d|) - BIAS) + Elog[r]     -> log2|d| * 2^23
//   exp2:  bit(risultato) = Lp + tab_exp[r] = Lp + BIAS + Eexp[r]
// ---------------------------------------------------------------------------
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


// ---------------------------------------------------------------------------
// CPU sequenziale
// ---------------------------------------------------------------------------

// CPU con log2 e exp2, senza powf e fabsf
static inline float pow_cpu_log(float d, float p) {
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
    int32_t scale_bits = BIAS_32;               // 1.0f in bit IEEE 754 (E = 127)
    if (Lp < LP_MIN) {
        Lp += 64 << 23;
        scale_bits -= 64 << 23;
    }

    int32_t r = Lp + BIAS_32;
    float y, scale;
    memcpy(&y, &r, sizeof y);
    memcpy(&scale, &scale_bits, sizeof scale);
    return y * scale;
}

// CPU con tabelle di correzione, senza powf e fabsf
static inline float pow_cpu_tab(float d, float p) {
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
    int32_t L = b + h_log[RIGA(b)];
    int32_t Lp = (int32_t)((float)L * p);
    int32_t scale_bits = BIAS_32;               // 1.0f in bit IEEE 754 (E = 127)
    if (Lp < LP_MIN) {
        Lp += 64 << 23;
        scale_bits -= 64 << 23;
    }

    int32_t r = Lp + h_exp[RIGA(Lp)];
    float y, scale;
    memcpy(&y, &r, sizeof y);
    memcpy(&scale, &scale_bits, sizeof scale);
    return y * scale;
}

// CPU con polinomio, senza powf e fabsf
static inline float pow_cpu_poly(float d, float p) {
    uint32_t b;
    memcpy(&b, &d, sizeof b);
    b &= 0x7FFFFFFFu;
    if (b < 0x00800000) {
        if (b == 0)
            return 0.0f;
        float temp = (float)b;
        memcpy(&b, &temp, sizeof b);
        b -= 149 << 23;
    }
    int32_t  e  = (int32_t)(b >> 23) - 127;                  // parte intera
    uint32_t mb = (b & 0x007FFFFFu) | 0x3F800000u;           // 1+M in [1,2)
    //0x3F800000u fissa l'esponente a 127, al calcolo del bias 127-127=0
    float m;
    memcpy(&m, &mb, sizeof m);
    float f = m - 1.5f; //valore tra -0.5 e 0-5 per i coefficienti
    float q = fmaf(fmaf(fmaf(L3, f, L2), f, L1), f, L0);     // 3 FMA ??

    float x = ((float)e + q) * p; // ((E − 127)+log2⁡(1+M)) * p

    float scale = 1.0f;
    if (x < -125.0f) {
        x += 64.0f;
        // 0x1F800000u è il float 2^-64 (esponente: 127 - 64 = 63)
        uint32_t sc_bits = 0x1F800000u;
        memcpy(&scale, &sc_bits, sizeof scale);
    }
    if (x >  126.0f) x =  126.0f;

    float t = x + MAGIC;  // arrotonda x a n facendo 1.5<<23, prima per trovare i coefficienti sottraevamo, ora lo sommiamo scalandolo
    f = x - (t - MAGIC); // f in [-0.5,0.5], troviamo il margine creato con la somma di 1.5<<23

    q = fmaf(fmaf(fmaf(E3, f, E2), f, E1), f, E0);     // 3 FMA ??
    uint32_t tb, qb;
    memcpy(&tb, &t, sizeof tb);
    memcpy(&qb, &q, sizeof qb);
    qb += tb << 23;                                          // somma n all'esponente
    memcpy(&q, &qb, sizeof q);

    return q *scale;
}

static void minkowski_sequenziale(const float *A, const float *B, float *C, int N, int M, int D, float p, Metodo metodo, int BJ) {
    for (int jb = 0; jb < M; jb += BJ) {
        int jend = (jb + BJ < M) ? jb + BJ : M;
        for (int i = 0; i < N; i++) {
            for (int j = jb; j < jend; j++) {
                float acc = 0.0f;
                for (int k = 0; k < D; k++) {
                    switch(metodo) {
                        case M_STD:
                            acc += powf(fabsf(A[i * D + k] - B[j * D + k]), p);
                            break;
                        case M_LOG:
                            acc += pow_cpu_log(A[i * D + k] - B[j * D + k], p);
                            break;
                        case M_TAB:
                            acc += pow_cpu_tab(A[i * D + k] - B[j * D + k], p);
                            break;
                        case M_POLY:
                            acc += pow_cpu_poly(A[i * D + k] - B[j * D + k], p);
                            break;
                    }
                }
                    
                C[i * M + j] = acc;
            }
        }
    }
}


// ---------------------------------------------------------------------------
// SIMD
// ---------------------------------------------------------------------------

// SIMD con log2 e exp2
static inline __m256 pow_SIMD(__m256 val, __m256 p){
    __m256i val_i = _mm256_castps_si256(val);
    __m256i mask = _mm256_set1_epi32(0x7FFFFFFF);
    __m256i bias = _mm256_set1_epi32(BIAS_32);
    __m256i lp_min = _mm256_set1_epi32(LP_MIN);

    val_i = _mm256_and_si256(val_i, mask);
    val_i = _mm256_sub_epi32(val_i, bias);
    val = _mm256_cvtepi32_ps(val_i);
    val = _mm256_mul_ps(val, p);
    val_i = _mm256_cvtps_epi32(val);
    val_i = _mm256_max_epi32(val_i, lp_min);
    val_i = _mm256_add_epi32(val_i, bias);
    return _mm256_castsi256_ps(val_i);
}

// SIMD con tabelle di correzione
static inline __m256 pow_SIMD_tab(__m256 val, __m256 p){
    __m256i val_i = _mm256_castps_si256(val);
    __m256i mask = _mm256_set1_epi32(0x7FFFFFFF);
    __m256i mriga = _mm256_set1_epi32(NT - 1);
    __m256i idx;
    __m256i lp_min = _mm256_set1_epi32(LP_MIN);

    val_i = _mm256_and_si256(val_i, mask);
    idx = _mm256_and_si256(_mm256_srli_epi32(val_i, 23 - K), mriga);
    val_i = _mm256_add_epi32(val_i, _mm256_i32gather_epi32(h_log, idx, 4));
    val = _mm256_cvtepi32_ps(val_i);
    val = _mm256_mul_ps(val, p);
    val_i = _mm256_cvtps_epi32(val);
    val_i = _mm256_max_epi32(val_i, lp_min);
    idx = _mm256_and_si256(_mm256_srli_epi32(val_i, 23 - K), mriga);
    val_i = _mm256_add_epi32(val_i, _mm256_i32gather_epi32(h_exp, idx, 4));
    return _mm256_castsi256_ps(val_i);
}

// SIMD con polinomio
static inline __m256 pow_SIMD_poly(__m256 val, __m256 p) {
    __m256 magic_reg = _mm256_set1_ps(MAGIC);
    __m256i val_i = _mm256_castps_si256(val);
    __m256 costante = _mm256_set1_ps(1.5f);
    __m256 limite_inferiore = _mm256_set1_ps(-125.0f);
    __m256 limite_superiore = _mm256_set1_ps(126.0f);
    __m256i mask = _mm256_set1_epi32(0x7FFFFFFF);
    __m256i mask_mantissa =_mm256_set1_epi32( 0x007FFFFF);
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
    __m256i mb = _mm256_or_si256(_mm256_and_si256(val_i, mask_mantissa),  mask_esponente_127);
    __m256 f = _mm256_sub_ps(_mm256_castsi256_ps(mb), costante);
    __m256 q = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(l3, f, l2), f,  l1), f, l0);

    __m256 x = _mm256_add_ps(_mm256_cvtepi32_ps(e), q);
    x = _mm256_mul_ps(x, p);

    x = _mm256_max_ps(x, limite_inferiore);
    x = _mm256_min_ps(x, limite_superiore);

    __m256 t = _mm256_add_ps(x, magic_reg);
    f = _mm256_sub_ps(x, _mm256_sub_ps(t,magic_reg));
    q = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(e3, f, e2), f,  e1), f, e0);
    __m256i tb, qb;
    tb = _mm256_castps_si256(t);
    tb = _mm256_slli_epi32(tb, 23);
    qb = _mm256_castps_si256(q);
    qb = _mm256_add_epi32(qb, tb);

    return _mm256_castsi256_ps(qb);
}

static inline void minkowski_simd(const float *A, const float *B, float *C, int N, int M, int D, float p, Metodo metodo, int BJ) {
    __m256 tempA;
    __m256 tempB;
    __m256 tempD;
    __m256 accV;
    __m256 p_reg =_mm256_set1_ps(p);
    float acc;

    for (int jb = 0; jb < M; jb += BJ) {
        int jend = (jb + BJ < M) ? jb + BJ : M;
        for (int i = 0; i < N; i++) {
            for (int j = jb; j < jend; j++) {
                accV = _mm256_setzero_ps();
                for (int k = 0;k<D; k += SSE_DATA_LANE){
                    tempA =_mm256_loadu_ps(A + D * i  + k);
                    tempB = _mm256_loadu_ps(B + j * D + k);
                    tempD = _mm256_sub_ps(tempA, tempB);

                    switch(metodo) {
                        case M_LOG:
                            tempD = pow_SIMD(tempD, p_reg);
                            break;
                        case M_TAB:
                            tempD = pow_SIMD_tab(tempD, p_reg);
                            break;
                        case M_POLY:
                            tempD = pow_SIMD_poly(tempD, p_reg);
                            break;
                    }

                    accV = _mm256_add_ps(accV, tempD);
                }

                // 1. Estrae i 128 bit alti (4 float) e li somma ai 128 bit bassi (4 float)
                __m128 vlow  = _mm256_castps256_ps128(accV);
                __m128 vhigh = _mm256_extractf128_ps(accV, 1); // 1 indica la metà superiore
                vlow = _mm_add_ps(vlow, vhigh);             // Ora abbiamo 4 somme parziali

                // 2. Riduce da 4 float a 2 float
                // _mm_movehl_ps sposta i 2 float alti nei 2 bassi
                __m128 shuf = _mm_movehl_ps(vlow, vlow);
                __m128 sums = _mm_add_ps(vlow, shuf);       // Ora abbiamo 2 somme parziali

                // 3. Riduce da 2 float a 1 float
                // Sposta il secondo elemento nella prima posizione e somma
                shuf = _mm_shuffle_ps(sums, sums, _MM_SHUFFLE(1, 1, 1, 1));
                sums = _mm_add_ss(sums, shuf);              // Somma solo il primo elemento (scalare)

                // 4. Estrae il float finale dal registro XMM
                C[i * M + j] =  _mm_cvtss_f32(sums);
            }
        }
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



static int calcola_BJ(int D) {
    long l1 = 0;
#ifdef _SC_LEVEL1_DCACHE_SIZE
    l1 = sysconf(_SC_LEVEL1_DCACHE_SIZE);
#endif
    if (l1 <= 0) l1 = 32 * 1024;               // fallback se sysconf non è disponibile
    long bj = (l1 / 2) / (4L * D);             // metà L1 per il blocco di B
    return bj < 1 ? 1 : (int)bj;
}


int main(int argc, char **argv) {

    int N = (argc > 1) ? atoi(argv[1]) : 1024;
    int M = (argc > 2) ? atoi(argv[2]) : 1024;
    int D = (argc > 3) ? atoi(argv[3]) : 256;
    float p = (argc > 4) ? (float)atof(argv[4]) : 0.5f;
    int reps = (argc > 5) ? atoi(argv[5]) : 5;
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

    init_tabelle();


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

    double avg_t[NV] = {0}, avg_e[NV] = {0}, avg_r[NV] = {0};
    double t0, t1, t_base = 0, err, rec10;

    int BJ = calcola_BJ(D);

    srand(5);

    printf("%-18s %11s %9s %12s %14s %10s\n", "versione", "tempo [s]", "speedup", "Gtermini/s", "err. rel. max", "recall 10");
    printf("-------------------------------------------------------------------------------\n");

    for (int i = 0; i < reps; i++) {
        for (size_t x = 0; x < nA; x++) A[x] = (float)rand() / ((float)RAND_MAX + 1.0f);   // feature in [0, 1]
        for (size_t x = 0; x < nB; x++) B[x] = (float)rand() / ((float)RAND_MAX + 1.0f);

        for (int v = 0; v < NV; v++) {
            int baseline = (v == 0);
            float *C_out = baseline ? C_cpu : C_variante;
            int *knn_out = baseline ? knn_cpu : knn_variante;

            t0 = cpuSecond();
            if (versioni[v].simd)
                minkowski_simd(A, B, C_out, N, M, D, p, versioni[v].metodo, BJ);
            else
                minkowski_sequenziale(A, B, C_out, N, M, D, p, versioni[v].metodo, BJ);
            t1 = cpuSecond() - t0;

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


    free(A); free(B); free(C_cpu); free(C_variante); free(knn_cpu); free(knn_variante);
    return 0;
}
