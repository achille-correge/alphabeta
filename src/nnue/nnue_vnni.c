#include "nnue/nnue_vnni.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

/* Version 2: uint16 activations, int16 weights, int64 corrected biases.
 * API names are kept for compatibility; byte-oriented VNNI is no longer used.
 * The binary is little-endian, matching the existing x86 engine. */
static const char VNNI_MAGIC[8] = {'N','N','U','E','V','N','N','2'};

static int read_exact(FILE *f, void *dst, size_t size) {
    return fread(dst, 1, size, f) == size;
}

void nnue_vnni_free(NnueVnniHead *head) {
    if (!head) return;
    for (uint32_t i = 0; i < NNUE_VNNI_MAX_LAYERS; ++i) {
        free(head->layers[i].bias);
        free(head->layers[i].weights);
    }
    memset(head, 0, sizeof(*head));
}

int nnue_vnni_load(const char *filename, NnueVnniHead *head) {
    if (!filename || !head) {
        fprintf(stderr, "[NNUE] load failed: null filename or head\n");
        return 0;
    }
    memset(head, 0, sizeof(*head));
    /* Direct reads below require little-endian integer and IEEE FP32 storage. */
    const uint16_t endian = 1;
    if (*(const unsigned char *)&endian != 1 || sizeof(float) != 4) {
        fprintf(stderr, "[NNUE] load failed: unsupported integer/float format\n");
        return 0;
    }
    FILE *f = fopen(filename, "rb");
    if (!f) {
        fprintf(stderr, "[NNUE] cannot open '%s': %s\n", filename, strerror(errno));
        return 0;
    }
    const char *reason = "truncated file header";
    int failed_layer = -1;
    char magic[8];
    uint32_t version;
    if (!read_exact(f, magic, sizeof(magic))) goto fail;
    reason = "wrong magic: expected NNUEVNN2; regenerate the head from the int16 ONNX model";
    if (memcmp(magic, VNNI_MAGIC, sizeof(magic)) != 0) goto fail;
    reason = "truncated version field";
    if (!read_exact(f, &version, sizeof(version))) goto fail;
    reason = "unsupported binary version (expected 2)";
    if (version != 2) goto fail;
    reason = "truncated layer count";
    if (!read_exact(f, &head->num_layers, sizeof(head->num_layers))) goto fail;
    reason = "unsupported layer count (expected 3)";
    if (head->num_layers != 3 || head->num_layers > NNUE_VNNI_MAX_LAYERS)
        goto fail;

    static const uint32_t in_dims[3] = {512, 32, 32};
    static const uint32_t out_dims[3] = {32, 32, 1};
    for (uint32_t n = 0; n < head->num_layers; ++n) {
        failed_layer = (int)n;
        NnueVnniLayer *l = &head->layers[n];
        reason = "truncated dimensions/flags";
        if (!read_exact(f, &l->in_dim, sizeof(uint32_t)) ||
            !read_exact(f, &l->out_dim, sizeof(uint32_t)) ||
            !read_exact(f, &l->out_padded, sizeof(uint32_t)) ||
            !read_exact(f, &l->flags, sizeof(uint32_t)))
            goto fail;
        /* Eval uses fixed-sized buffers for this 512 -> 32 -> 32 -> 1 head. */
        reason = "unsupported dimensions/flags (expected 512 -> 32 -> 32 -> 1)";
        if (l->in_dim != in_dims[n] || l->out_dim != out_dims[n] ||
            l->out_padded != ((l->out_dim + 7u) / 8u) * 8u ||
            l->flags != (n == 2 ? 2u : 1u))
            goto fail;
        float *fields[] = {&l->input_scale, &l->weight_scale, &l->pre_scale,
                           &l->next_scale, &l->acc_to_pre, &l->pre_to_next};
        for (int i = 0; i < 6; ++i) {
            reason = "truncated scales";
            if (!read_exact(f, fields[i], sizeof(float))) goto fail;
            reason = "nonfinite or nonpositive scale";
            if (!isfinite(*fields[i]) || *fields[i] <= 0.0f)
                goto fail;
        }
        reason = "truncated zero points";
        if (!read_exact(f, &l->input_zp, sizeof(uint16_t)) ||
            !read_exact(f, &l->weight_zp, sizeof(int16_t)) ||
            !read_exact(f, &l->pre_zp, sizeof(uint16_t)) ||
            !read_exact(f, &l->next_zp, sizeof(uint16_t)))
            goto fail;
        reason = "weights must have zero point 0";
        if (l->weight_zp != 0) goto fail;
        const size_t bias_bytes = (size_t)l->out_padded * sizeof(int64_t);
        const size_t weight_bytes = (size_t)l->in_dim * l->out_padded * sizeof(int16_t);
        l->bias = malloc(bias_bytes);
        l->weights = malloc(weight_bytes);
        reason = "memory allocation failed";
        if (!l->bias || !l->weights) goto fail;
        reason = "truncated biases";
        if (!read_exact(f, l->bias, bias_bytes)) goto fail;
        reason = "truncated weights";
        if (!read_exact(f, l->weights, weight_bytes)) goto fail;
        /* Conservative bound for all partial sums, including corrected bias. */
        const int64_t bound = (int64_t)l->in_dim * INT64_C(1073741824);
        reason = "bias leaves insufficient int64 accumulation range";
        for (uint32_t i = 0; i < l->out_padded; ++i)
            if (l->bias[i] > INT64_MAX - bound || l->bias[i] < -INT64_MAX + bound)
                goto fail;
        reason = "adjacent layers have inconsistent activation scales/zero points";
        if (n > 0 && (head->layers[n - 1].next_zp != l->input_zp ||
            head->layers[n - 1].next_scale != l->input_scale))
            goto fail;
    }
    failed_layer = -1;
    reason = "trailing bytes or file read error";
    if (fgetc(f) != EOF || ferror(f)) goto fail;
    fclose(f);
    return 1;
fail:
    if (failed_layer >= 0)
        fprintf(stderr, "[NNUE] cannot load '%s', layer %d: %s\n", filename, failed_layer, reason);
    else
        fprintf(stderr, "[NNUE] cannot load '%s': %s\n", filename, reason);
    nnue_vnni_free(head);
    fclose(f);
    return 0;
}

#ifdef __AVX2__
static inline __m256i widen_pair_sums(__m128i sums) {
    __m256i wide = _mm256_cvtepi32_epi64(sums);
    /* PMADDWD wraps only for (-32768*-32768) twice: true sum=2**31.
     * No legitimate pair sum equals INT32_MIN. Restore that exceptional sum. */
    __m128i overflow = _mm_cmpeq_epi32(sums, _mm_set1_epi32(INT32_MIN));
    __m256i correction = _mm256_and_si256(_mm256_cvtepi32_epi64(overflow),
                                         _mm256_set1_epi64x(INT64_C(4294967296)));
    return _mm256_add_epi64(wide, correction);
}

static inline void add_dot_pair(__m256i vx, const int16_t *weights,
                                __m256i *lo, __m256i *hi) {
    __m256i vw = _mm256_loadu_si256((const __m256i *)weights);
    __m256i pairs = _mm256_madd_epi16(vx, vw);
    *lo = _mm256_add_epi64(*lo, widen_pair_sums(_mm256_castsi256_si128(pairs)));
    *hi = _mm256_add_epi64(*hi, widen_pair_sums(_mm256_extracti128_si256(pairs, 1)));
}

/* Fixed 32-output hidden layers: broadcast each input pair once, retaining
 * all eight int64 accumulator vectors in registers across the input loop. */
static void dot_32(const NnueVnniLayer *layer, const uint16_t *input, int64_t *output) {
    __m256i a0 = _mm256_loadu_si256((const __m256i *)(layer->bias));
    __m256i a1 = _mm256_loadu_si256((const __m256i *)(layer->bias + 4));
    __m256i a2 = _mm256_loadu_si256((const __m256i *)(layer->bias + 8));
    __m256i a3 = _mm256_loadu_si256((const __m256i *)(layer->bias + 12));
    __m256i a4 = _mm256_loadu_si256((const __m256i *)(layer->bias + 16));
    __m256i a5 = _mm256_loadu_si256((const __m256i *)(layer->bias + 20));
    __m256i a6 = _mm256_loadu_si256((const __m256i *)(layer->bias + 24));
    __m256i a7 = _mm256_loadu_si256((const __m256i *)(layer->bias + 28));
    for (uint32_t g = 0; g < layer->in_dim / 2; ++g) {
        uint32_t bits;
        memcpy(&bits, input + g * 2, sizeof(bits));
        bits ^= UINT32_C(0x80008000);
        int32_t signed_bits;
        memcpy(&signed_bits, &bits, sizeof(signed_bits));
        __m256i vx = _mm256_set1_epi32(signed_bits);
        const int16_t *wp = layer->weights + (size_t)g * 64;
        add_dot_pair(vx, wp,      &a0, &a1);
        add_dot_pair(vx, wp + 16, &a2, &a3);
        add_dot_pair(vx, wp + 32, &a4, &a5);
        add_dot_pair(vx, wp + 48, &a6, &a7);
    }
    _mm256_storeu_si256((__m256i *)(output),      a0);
    _mm256_storeu_si256((__m256i *)(output + 4),  a1);
    _mm256_storeu_si256((__m256i *)(output + 8),  a2);
    _mm256_storeu_si256((__m256i *)(output + 12), a3);
    _mm256_storeu_si256((__m256i *)(output + 16), a4);
    _mm256_storeu_si256((__m256i *)(output + 20), a5);
    _mm256_storeu_si256((__m256i *)(output + 24), a6);
    _mm256_storeu_si256((__m256i *)(output + 28), a7);
}
#endif

static void vnni_dot(const NnueVnniLayer *layer, const uint16_t *input, int64_t *output) {
    const uint32_t groups = layer->in_dim / 2;
#ifdef __AVX2__
    if (layer->out_padded == 32) {
        dot_32(layer, input, output);
        return;
    }
    for (uint32_t ob = 0; ob < layer->out_padded; ob += 8) {
        __m256i lo = _mm256_loadu_si256((const __m256i *)(layer->bias + ob));
        __m256i hi = _mm256_loadu_si256((const __m256i *)(layer->bias + ob + 4));
        for (uint32_t g = 0; g < groups; ++g) {
            /* XOR converts qx to signed (qx - 32768), without losing bits. */
            uint32_t x2;
            memcpy(&x2, input + g * 2, sizeof(x2));
            x2 ^= UINT32_C(0x80008000);
            int32_t signed_bits;
            memcpy(&signed_bits, &x2, sizeof(signed_bits));
            __m256i vx = _mm256_set1_epi32(signed_bits);
            const int16_t *wp = layer->weights + ((size_t)g * layer->out_padded + ob) * 2;
            __m256i vw = _mm256_loadu_si256((const __m256i *)wp);
            __m256i pairs = _mm256_madd_epi16(vx, vw);
            /* Widen every pair immediately, before the next addition. */
            lo = _mm256_add_epi64(lo, widen_pair_sums(_mm256_castsi256_si128(pairs)));
            hi = _mm256_add_epi64(hi, widen_pair_sums(_mm256_extracti128_si256(pairs, 1)));
        }
        _mm256_storeu_si256((__m256i *)(output + ob), lo);
        _mm256_storeu_si256((__m256i *)(output + ob + 4), hi);
    }
#else
    /* Portable reference path; compile with -mavx2 for the optimized kernel. */
    memcpy(output, layer->bias, layer->out_padded * sizeof(int64_t));
    for (uint32_t g = 0; g < groups; ++g) {
        int32_t x0 = (int32_t)input[g * 2] - 32768;
        int32_t x1 = (int32_t)input[g * 2 + 1] - 32768;
        for (uint32_t o = 0; o < layer->out_padded; ++o) {
            const int16_t *wp = layer->weights + ((size_t)g * layer->out_padded + o) * 2;
            output[o] += (int64_t)x0 * wp[0] + (int64_t)x1 * wp[1];
        }
    }
#endif
}

static inline uint16_t quantize_u16(float units, uint16_t zero_point) {
    /* QLinear rounds before adding zero_point (ties-to-even in default mode).
     * Clamp before integer conversion, so even extreme values cannot overflow. */
    float q = nearbyintf(units) + (float)zero_point;
    if (!(q > 0.0f)) return 0;
    if (q >= 65535.0f) return UINT16_MAX;
    return (uint16_t)q;
}

static inline uint16_t requant_relu_next(int64_t acc, const NnueVnniLayer *layer) {
    uint16_t q = quantize_u16((float)acc * layer->acc_to_pre, layer->pre_zp);
    if (q < layer->pre_zp) q = layer->pre_zp;
    int32_t centered = (int32_t)q - (int32_t)layer->pre_zp;
    return quantize_u16((float)centered * layer->pre_to_next, layer->next_zp);
}

static void forward_relu_layer(const NnueVnniLayer *layer,
                               const uint16_t *input, uint16_t *output) {
    int64_t accum[32];
    vnni_dot(layer, input, accum);
    for (uint32_t i = 0; i < layer->out_dim; ++i)
        output[i] = requant_relu_next(accum[i], layer);
}

static float forward_final_layer(const NnueVnniLayer *layer, const uint16_t *input) {
    int64_t accum[8];
    vnni_dot(layer, input, accum);
    return (float)accum[0] * layer->acc_to_pre;
}

static void prepare_input(const NnueVnniLayer *layer, const float *acc,
                          uint16_t *input) {
#ifdef __AVX2__
    const __m256 zero = _mm256_setzero_ps();
    const __m256 scale = _mm256_set1_ps(layer->input_scale);
    const __m256 zp = _mm256_set1_ps((float)layer->input_zp);
    const __m256 max_q = _mm256_set1_ps(65535.0f);
    const __m256 max_finite = _mm256_set1_ps(FLT_MAX);
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < 256; i += 8) {
        __m256 x = _mm256_loadu_ps(acc + i);
        __m256 absolute = _mm256_andnot_ps(sign, x);
        if (_mm256_movemask_ps(_mm256_cmp_ps(absolute, max_finite, _CMP_LE_OQ)) != 255) {
            fprintf(stderr, "[NNUE] fatal: nonfinite FT accumulator in lanes %d..%d\n", i, i + 7);
            abort();
        }
        x = _mm256_max_ps(x, zero);
        // Keep division and the active rounding mode, exactly as nearbyintf.
        x = _mm256_div_ps(x, scale);
        x = _mm256_round_ps(x, _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC);
        x = _mm256_add_ps(x, zp);
        x = _mm256_min_ps(_mm256_max_ps(x, zero), max_q);
        __m256i q = _mm256_cvttps_epi32(x);
        __m128i packed = _mm_packus_epi32(_mm256_castsi256_si128(q),
                                          _mm256_extracti128_si256(q, 1));
        _mm_storeu_si128((__m128i *)(input + i), packed);
    }
#else
    for (int i = 0; i < 256; ++i) {
        float x = acc[i];
        if (!isfinite(x)) {
            fprintf(stderr, "[NNUE] fatal: nonfinite FT accumulator at lane %d\n", i);
            abort();
        }
        input[i] = quantize_u16((x > 0.0f ? x : 0.0f) / layer->input_scale,
                                layer->input_zp);
    }
#endif
}

float nnue_vnni_eval(const NnueVnniHead *head,
                     const float acc_stm[256], const float acc_nstm[256]) {
    /* Returning NaN here poisoned alpha/beta comparisons in callers which
     * ignored a failed load. A missing model must stop evaluation explicitly. */
    if (!head || head->num_layers != 3 || !acc_stm || !acc_nstm) {
        fprintf(stderr, "[NNUE] fatal: evaluation without a loaded int16 head; "
                        "check nnue_vnni_load() and the binary filename\n");
        abort();
    }
    static const uint32_t in_dims[3] = {512, 32, 32};
    static const uint32_t out_dims[3] = {32, 32, 1};
    for (uint32_t n = 0; n < 3; ++n) {
        const NnueVnniLayer *l = &head->layers[n];
        if (!l->bias || !l->weights || l->in_dim != in_dims[n] ||
            l->out_dim != out_dims[n] ||
            l->out_padded != ((l->out_dim + 7u) / 8u) * 8u) {
            fprintf(stderr, "[NNUE] fatal: invalid head state at layer %u; "
                            "rebuild all objects with the new header\n", n);
            abort();
        }
    }
    const NnueVnniLayer *hl2 = &head->layers[0];
    const NnueVnniLayer *hl3 = &head->layers[1];
    const NnueVnniLayer *fc = &head->layers[2];
    uint16_t input[512], hidden1[32], hidden2[32];
    prepare_input(hl2, acc_stm, input);
    prepare_input(hl2, acc_nstm, input + 256);
    forward_relu_layer(hl2, input, hidden1);
    forward_relu_layer(hl3, hidden1, hidden2);
    float score = forward_final_layer(fc, hidden2);
    if (!isfinite(score)) {
        fprintf(stderr, "[NNUE] fatal: nonfinite final score\n");
        abort();
    }
    return score;
}
