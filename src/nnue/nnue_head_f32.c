#include "nnue/nnue_head_f32.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

/* FP32 head. Compared to the int16 head (nnue_vnni.c), it needs no int64
 * widening and no input quantization: each FMA does 8 multiply-adds.
 * The first layer is dense: skipping inputs zeroed by ReLU was measured
 * slower (branch mispredictions). It is limited by FMA latency, so it keeps
 * 4 independent sums (2 per perspective, even/odd inputs). */

static const char HEAD_F32_MAGIC[8] = {'N','N','U','E','H','F','0','1'};

static int read_exact(FILE *f, void *dst, size_t size)
{
    return fread(dst, 1, size, f) == size;
}

void nnue_head_f32_free(NnueHeadF32 *head)
{
    if (!head) return;
    free(head->storage);
    memset(head, 0, sizeof(*head));
}

int nnue_head_f32_load(const char *filename, NnueHeadF32 *head)
{
    memset(head, 0, sizeof(*head));
    FILE *f = fopen(filename, "rb");
    if (!f)
    {
        fprintf(stderr, "[NNUE] cannot open '%s': %s\n", filename, strerror(errno));
        return 0;
    }
    const char *reason = "truncated header";
    char magic[8];
    uint32_t dims[4];
    if (!read_exact(f, magic, sizeof(magic)) || !read_exact(f, dims, sizeof(dims)))
        goto fail;
    reason = "wrong magic: expected NNUEHF01 (export_head_fp32 in nn/nnue_src/nnue.py)";
    if (memcmp(magic, HEAD_F32_MAGIC, sizeof(magic)) != 0)
        goto fail;
    reason = "unsupported dimensions (expected 512 -> 32 -> 32 -> 1)";
    if (dims[0] != NNUE_HEAD_F32_IN || dims[1] != NNUE_HEAD_F32_H1 ||
        dims[2] != NNUE_HEAD_F32_H2 || dims[3] != 1)
        goto fail;

    // Every offset below is a multiple of 16 floats, so each array is 64-byte aligned.
    const size_t n_w1 = NNUE_HEAD_F32_IN * NNUE_HEAD_F32_H1;
    const size_t n_w2 = NNUE_HEAD_F32_H1 * NNUE_HEAD_F32_H2;
    const size_t total = n_w1 + NNUE_HEAD_F32_H1 + n_w2 + NNUE_HEAD_F32_H2 + NNUE_HEAD_F32_H2;
    const size_t bytes = (total * sizeof(float) + 63) & ~(size_t)63;
    reason = "memory allocation failed";
    float *p = aligned_alloc(64, bytes);
    if (!p)
        goto fail;
    head->storage = p;
    head->w1 = p;
    head->b1 = head->w1 + n_w1;
    head->w2 = head->b1 + NNUE_HEAD_F32_H1;
    head->b2 = head->w2 + n_w2;
    head->w3 = head->b2 + NNUE_HEAD_F32_H2;

    reason = "truncated weights";
    if (!read_exact(f, head->w1, n_w1 * sizeof(float)) ||
        !read_exact(f, head->b1, NNUE_HEAD_F32_H1 * sizeof(float)) ||
        !read_exact(f, head->w2, n_w2 * sizeof(float)) ||
        !read_exact(f, head->b2, NNUE_HEAD_F32_H2 * sizeof(float)) ||
        !read_exact(f, head->w3, NNUE_HEAD_F32_H2 * sizeof(float)) ||
        !read_exact(f, &head->b3, sizeof(float)))
        goto fail;
    reason = "nonfinite weight";
    for (size_t i = 0; i < total; ++i)
        if (!isfinite(p[i]))
            goto fail;
    if (!isfinite(head->b3))
        goto fail;
    reason = "trailing bytes or file read error";
    if (fgetc(f) != EOF || ferror(f))
        goto fail;
    fclose(f);
    return 1;
fail:
    fprintf(stderr, "[NNUE] cannot load '%s': %s\n", filename, reason);
    nnue_head_f32_free(head);
    fclose(f);
    return 0;
}

#if defined(__AVX2__) && defined(__FMA__)
typedef struct
{
    __m256 v[4]; // 32 float lanes
} Sum32;

static inline __attribute__((always_inline)) void add_row(Sum32 *s, float x, const float *row)
{
    const __m256 vx = _mm256_set1_ps(x);
    s->v[0] = _mm256_fmadd_ps(vx, _mm256_load_ps(row), s->v[0]);
    s->v[1] = _mm256_fmadd_ps(vx, _mm256_load_ps(row + 8), s->v[1]);
    s->v[2] = _mm256_fmadd_ps(vx, _mm256_load_ps(row + 16), s->v[2]);
    s->v[3] = _mm256_fmadd_ps(vx, _mm256_load_ps(row + 24), s->v[3]);
}

// s_even/s_odd += relu(acc) * w for one 256-wide perspective.
// Two sums break the FMA dependency chain in half.
static inline __attribute__((always_inline)) void add_perspective(Sum32 *s_even, Sum32 *s_odd,
                                                                  const float *acc, const float *w)
{
    for (int j = 0; j < 256; j += 2)
    {
        add_row(s_even, acc[j] > 0.0f ? acc[j] : 0.0f, w + (size_t)j * NNUE_HEAD_F32_H1);
        add_row(s_odd, acc[j + 1] > 0.0f ? acc[j + 1] : 0.0f, w + (size_t)(j + 1) * NNUE_HEAD_F32_H1);
    }
}

static inline float hsum(__m256 v)
{
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_movehdup_ps(x));
    return _mm_cvtss_f32(x);
}

float nnue_head_f32_eval(const NnueHeadF32 *head, const float acc_stm[256], const float acc_nstm[256])
{
    const __m256 zero = _mm256_setzero_ps();

    // Layer 1: 512 -> 32, four independent sums.
    Sum32 a = {{_mm256_load_ps(head->b1), _mm256_load_ps(head->b1 + 8),
                _mm256_load_ps(head->b1 + 16), _mm256_load_ps(head->b1 + 24)}};
    Sum32 b = {{zero, zero, zero, zero}}, c = b, d = b;
    add_perspective(&a, &b, acc_stm, head->w1);
    add_perspective(&c, &d, acc_nstm, head->w1 + 256 * NNUE_HEAD_F32_H1);
    _Alignas(32) float h1[NNUE_HEAD_F32_H1];
    for (int k = 0; k < 4; ++k)
    {
        const __m256 sum = _mm256_add_ps(_mm256_add_ps(a.v[k], b.v[k]), _mm256_add_ps(c.v[k], d.v[k]));
        _mm256_store_ps(h1 + 8 * k, _mm256_max_ps(sum, zero));
    }

    // Layer 2: dense 32 -> 32.
    Sum32 h2 = {{_mm256_load_ps(head->b2), _mm256_load_ps(head->b2 + 8),
                 _mm256_load_ps(head->b2 + 16), _mm256_load_ps(head->b2 + 24)}};
    for (int i = 0; i < NNUE_HEAD_F32_H1; ++i)
        add_row(&h2, h1[i], head->w2 + i * NNUE_HEAD_F32_H2);

    // Layer 3: ReLU then dot product with the 32 output weights.
    __m256 out = _mm256_mul_ps(_mm256_max_ps(h2.v[0], zero), _mm256_load_ps(head->w3));
    for (int k = 1; k < 4; ++k)
        out = _mm256_fmadd_ps(_mm256_max_ps(h2.v[k], zero), _mm256_load_ps(head->w3 + 8 * k), out);
    const float score = hsum(out) + head->b3;
    if (!isfinite(score))
    {
        fprintf(stderr, "[NNUE] fatal: nonfinite final score\n");
        abort();
    }
    return score;
}
#else
/* Portable reference path; compile with -mavx2 -mfma (or -march=native) for the optimized kernel. */
float nnue_head_f32_eval(const NnueHeadF32 *head, const float acc_stm[256], const float acc_nstm[256])
{
    float h1[NNUE_HEAD_F32_H1], h2[NNUE_HEAD_F32_H2];
    memcpy(h1, head->b1, sizeof(h1));
    for (int i = 0; i < NNUE_HEAD_F32_IN; ++i)
    {
        const float x = i < 256 ? acc_stm[i] : acc_nstm[i - 256];
        if (x > 0.0f)
            for (int o = 0; o < NNUE_HEAD_F32_H1; ++o)
                h1[o] += x * head->w1[i * NNUE_HEAD_F32_H1 + o];
    }
    memcpy(h2, head->b2, sizeof(h2));
    for (int i = 0; i < NNUE_HEAD_F32_H1; ++i)
    {
        const float x = h1[i] > 0.0f ? h1[i] : 0.0f;
        for (int o = 0; o < NNUE_HEAD_F32_H2; ++o)
            h2[o] += x * head->w2[i * NNUE_HEAD_F32_H2 + o];
    }
    float score = head->b3;
    for (int i = 0; i < NNUE_HEAD_F32_H2; ++i)
        score += (h2[i] > 0.0f ? h2[i] : 0.0f) * head->w3[i];
    if (!isfinite(score))
    {
        fprintf(stderr, "[NNUE] fatal: nonfinite final score\n");
        abort();
    }
    return score;
}
#endif
