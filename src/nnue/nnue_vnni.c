#include "nnue/nnue_vnni.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>


static const char VNNI_MAGIC[8] = {
    'N', 'N', 'U', 'E',
    'V', 'N', 'N', '1'
};


static int read_exact(
    FILE *f,
    void *dst,
    size_t size
) {
    return fread(dst, 1, size, f) == size;
}


int nnue_vnni_load(
    const char *filename,
    NnueVnniHead *head
) {
    memset(head, 0, sizeof(*head));
    FILE *f = fopen(filename, "rb");
    if (!f)
        return 0;

    char magic[8];
    if (!read_exact( f, magic, sizeof(magic) )) {
        fclose(f);
        return 0;
    }
    if (memcmp(magic, VNNI_MAGIC, 8) != 0) {
        fclose(f);
        return 0;
    }

    uint32_t version;
    if (!read_exact(f, &version, sizeof(version))) {
        fclose(f);
        return 0;
    }
    if (version != 1) {
        fclose(f);
        return 0;
    }
    if ( !read_exact(f, &head->num_layers, sizeof(head->num_layers)) ) {
        fclose(f);
        return 0;
    }
    if ( head->num_layers != 3 || head->num_layers > NNUE_VNNI_MAX_LAYERS ) {
        fclose(f);
        return 0;
    }

    for ( uint32_t n = 0; n < head->num_layers; ++n ) {
        NnueVnniLayer *l =
            &head->layers[n];

        if (   !read_exact( f, &l->in_dim, sizeof(uint32_t) )
            || !read_exact( f, &l->out_dim, sizeof(uint32_t) )
            || !read_exact( f, &l->out_padded, sizeof(uint32_t) )
            || !read_exact( f, &l->flags, sizeof(uint32_t) )
        ) {
            nnue_vnni_free(head);
            fclose(f);
            return 0;
        }

        float *float_fields[] = {
            &l->input_scale,
            &l->weight_scale,
            &l->pre_scale,
            &l->next_scale,
            &l->acc_to_pre,
            &l->pre_to_next,
        };

        for (int i = 0; i < 6; ++i) {
            if (!read_exact(
                f,
                float_fields[i],
                sizeof(float)
            )) {
                nnue_vnni_free(head);
                fclose(f);
                return 0;
            }
        }


        if (   !read_exact( f, &l->input_zp, 1 )
            || !read_exact( f, &l->weight_zp, 1 )
            || !read_exact( f, &l->pre_zp, 1 )
            || !read_exact( f, &l->next_zp, 1 )
        ) {
            nnue_vnni_free(head);
            fclose(f);
            return 0;
        }

        size_t bias_bytes = (size_t)l->out_padded * sizeof(int32_t);
        size_t weight_bytes = (size_t)l->in_dim * (size_t)l->out_padded;
        l->bias = malloc( bias_bytes );
        l->weights = malloc( weight_bytes );
        if ( !l->bias || !l->weights ) {
            nnue_vnni_free(head);
            fclose(f);
            return 0;
        }

        if (   !read_exact( f, l->bias, bias_bytes )
            || !read_exact( f, l->weights, weight_bytes )
        ) {
            nnue_vnni_free(head);
            fclose(f);
            return 0;
        }
    }
    fclose(f);
    return 1;
}


void nnue_vnni_free( NnueVnniHead *head ) {
    for ( uint32_t i = 0; i < NNUE_VNNI_MAX_LAYERS; ++i ) {
        free( head->layers[i].bias );
        free( head->layers[i].weights );
        head->layers[i].bias = NULL;
        head->layers[i].weights = NULL;
    }
    head->num_layers = 0;
}

static void vnni_dot( const NnueVnniLayer *layer, const uint8_t *input, int32_t *output )
{
    const uint32_t groups = layer->in_dim / 4;

    for ( uint32_t ob = 0; ob < layer->out_padded; ob += 8 )
    {
        /*
         * 8 accumulateurs int32
         */
        __m256i acc = _mm256_loadu_si256( (const __m256i *) (layer->bias + ob) );

        for ( uint32_t g = 0; g < groups; ++g )
        {
            /*
             * 4 activations uint8
             */
            uint32_t x4;

            memcpy( &x4, input + g * 4, sizeof(x4) );

            /*
             * Même paquet de 4 inputs
             * broadcasté dans les 8 lanes.
             */
            __m256i vx = _mm256_set1_epi32( (int32_t)x4 );

            /*
             * Layout :
             *
             * output0 : 4 weights
             * output1 : 4 weights
             * ...
             * output7 : 4 weights
             *
             * = 32 octets
             */
            const int8_t *wp = layer->weights + ( (size_t)g * layer->out_padded + ob ) * 4;

            __m256i vw = _mm256_loadu_si256( (const __m256i *)wp );

            /*
             * uint8 × int8
             *     ↓
             * accumulation int32
             */
            acc = _mm256_dpbusd_epi32( acc, vx, vw );
        }
        _mm256_storeu_si256( (__m256i *)(output + ob), acc );
    }
}

static inline uint8_t clamp_u8( int32_t x )
{
    if (x < 0)
        return 0;
    if (x > 255)
        return 255;
    return (uint8_t)x;
}

static inline uint8_t requant_pre( int32_t acc, const NnueVnniLayer *layer)
{
    /*
     * Reproduit QuantizeLinear
     * placé après le Linear.
     */
    long q = lrintf( (float)acc * layer->acc_to_pre );
    q += layer->pre_zp;
    return clamp_u8( (int32_t)q );
}

static inline uint8_t requant_relu_next( int32_t acc, const NnueVnniLayer *layer )
{
    /*
     * Linear -> QDQ
     */
    uint8_t q = requant_pre( acc, layer );

    /*
     * ReLU.
     *
     * La valeur réelle zéro correspond
     * exactement au zero point.
     */
    if (q < layer->pre_zp)
        q = layer->pre_zp;

    /*
     * Quantification pour l'entrée
     * de la couche suivante.
     */
    int32_t centered = (int32_t)q - (int32_t)layer->pre_zp;
    long q_next = lrintf( (float)centered * layer->pre_to_next );
    q_next += layer->next_zp;

    return clamp_u8( (int32_t)q_next );
}

static void forward_relu_layer( const NnueVnniLayer *layer, const uint8_t *input, uint8_t *output )
{
    /*
     * L'architecture n'a jamais
     * plus de 32 outputs.
     */
    int32_t accum[32];

    vnni_dot( layer, input, accum );

    for ( uint32_t i = 0; i < layer->out_dim; ++i )
    {
        output[i] = requant_relu_next( accum[i], layer );
    }
}

static float forward_final_layer( const NnueVnniLayer *layer, const uint8_t *input ) {
    int32_t accum[8];

    vnni_dot(layer, input, accum);

    /*
     * acc_to_pre vaut maintenant :
     *
     *     input_scale * weight_scale
     *
     * donc accum[0] * acc_to_pre est directement
     * la sortie réelle de la FC.
     */
    return (float)accum[0] * layer->acc_to_pre;
}

static inline uint8_t quantize_first_input( float x, const NnueVnniLayer *first )
{
    if (x < 0.0f)
        x = 0.0f;
    long q = lrintf(  x / first->input_scale );
    q += first->input_zp;

    return clamp_u8( (int32_t)q );
}

float nnue_vnni_eval( const NnueVnniHead *head, const float acc_w[256], const float acc_b[256] )
{
    const NnueVnniLayer *hl2 = &head->layers[0];
    const NnueVnniLayer *hl3 = &head->layers[1];
    const NnueVnniLayer *fc = &head->layers[2];

    uint8_t input[512];
    uint8_t hidden1[32];
    uint8_t hidden2[32];

    /*
     * torch.cat((acc_w, acc_b))
     * + ReLU
     * + QuantizeLinear
     */
    for (int i = 0; i < 256; ++i) {
        input[i] = quantize_first_input( acc_w[i], hl2 );
        input[256 + i] = quantize_first_input( acc_b[i], hl2 );
    }

    // 512 -> 32
    forward_relu_layer( hl2, input, hidden1 );
    // 32 -> 32
    forward_relu_layer( hl3, hidden1, hidden2 );
    // 32 -> 1
    return forward_final_layer( fc, hidden2 );
}