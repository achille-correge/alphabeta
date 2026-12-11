#include "nnue/nnue_ft.h"

/* FT_MAGIC NNUEFT01 stores FP32 embeddings and biases, not int8.
 * Keep the incremental accumulators in FP32; nnue_vnni_eval quantizes
 * their ReLU outputs to uint16 using the calibrated input scale. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>


static const unsigned char FT_MAGIC[8] = {
    'N', 'N', 'U', 'E',
    'F', 'T', '0', '1'
};


static int read_exact(
    FILE *f,
    void *dst,
    size_t size
) {
    return fread(dst, 1, size, f) == size;
}


static int read_u32_le(
    FILE *f,
    uint32_t *value
) {
    unsigned char b[4];

    if (!read_exact(f, b, 4))
        return 0;

    *value =
        ((uint32_t)b[0]) |
        ((uint32_t)b[1] << 8) |
        ((uint32_t)b[2] << 16) |
        ((uint32_t)b[3] << 24);

    return 1;
}


int nnue_ft_load(
    const char *filename,
    NnueFeatureTransformer *ft
) {
    memset(
        ft,
        0,
        sizeof(*ft)
    );


    FILE *f = fopen(
        filename,
        "rb"
    );

    if (!f) {
        fprintf(
            stderr,
            "Could not open FT file: %s\n",
            filename
        );

        return 0;
    }


    /*
     * ----------------
     * Magic
     * ----------------
     */

    unsigned char magic[8];

    if (!read_exact(
        f,
        magic,
        sizeof(magic)
    )) {
        fprintf(
            stderr,
            "Invalid FT file: truncated magic\n"
        );

        fclose(f);
        return 0;
    }


    if (memcmp(
        magic,
        FT_MAGIC,
        sizeof(FT_MAGIC)
    ) != 0) {
        fprintf(
            stderr,
            "Invalid FT file: bad magic\n"
        );

        fclose(f);
        return 0;
    }


    /*
     * ----------------
     * Dimensions
     * ----------------
     */

    if (
        !read_u32_le(
            f,
            &ft->num_features
        )
        ||
        !read_u32_le(
            f,
            &ft->hidden_size
        )
    ) {
        fprintf(
            stderr,
            "Invalid FT file: truncated header\n"
        );

        fclose(f);
        return 0;
    }


    if (
        ft->num_features == 0
        ||
        ft->hidden_size == 0
    ) {
        fprintf(
            stderr,
            "Invalid FT dimensions\n"
        );

        fclose(f);
        return 0;
    }


    /*
     * Attention overflow size_t.
     */
    if (
        (size_t)ft->num_features
        >
        SIZE_MAX / sizeof(float) / (size_t)ft->hidden_size
    ) {
        fprintf(
            stderr,
            "FT dimensions overflow\n"
        );

        fclose(f);
        return 0;
    }


    const size_t num_weights =
        (size_t)ft->num_features
        *
        (size_t)ft->hidden_size;


    /*
     * ----------------
     * Allocations
     * ----------------
     */

    ft->weights = malloc(
        num_weights
        * sizeof(float)
    );

    ft->bias = malloc(
        (size_t)ft->hidden_size
        * sizeof(float)
    );


    if (
        !ft->weights
        ||
        !ft->bias
    ) {
        fprintf(
            stderr,
            "Could not allocate FT memory\n"
        );

        nnue_ft_free(ft);
        fclose(f);

        return 0;
    }


    /*
     * ----------------
     * Weights
     * ----------------
     */

    if (
        fread(
            ft->weights,
            sizeof(float),
            num_weights,
            f
        )
        != num_weights
    ) {
        fprintf(
            stderr,
            "Invalid FT file: truncated weights\n"
        );

        nnue_ft_free(ft);
        fclose(f);

        return 0;
    }


    /*
     * ----------------
     * Bias
     * ----------------
     */

    if (
        fread(
            ft->bias,
            sizeof(float),
            ft->hidden_size,
            f
        )
        != ft->hidden_size
    ) {
        fprintf(
            stderr,
            "Invalid FT file: truncated bias\n"
        );

        nnue_ft_free(ft);
        fclose(f);

        return 0;
    }


    /*
     * Fichier terminé ?
     */
    if (fgetc(f) != EOF) {
        fprintf(
            stderr,
            "Warning: trailing data in FT file\n"
        );
    }


    fclose(f);

    return 1;
}


void nnue_ft_free(
    NnueFeatureTransformer *ft
) {
    free(ft->weights);
    free(ft->bias);

    ft->weights = NULL;
    ft->bias = NULL;

    ft->num_features = 0;
    ft->hidden_size = 0;
}


const float *nnue_ft_feature(
    const NnueFeatureTransformer *ft,
    uint32_t feature
) {
    if (feature >= ft->num_features)
        return NULL;


    return (
        ft->weights
        +
        (size_t)feature
        * ft->hidden_size
    );
}


void nnue_ft_init_accumulator(
    const NnueFeatureTransformer *ft,
    float *acc
) {
    memcpy(
        acc,
        ft->bias,
        (size_t)ft->hidden_size
        * sizeof(float)
    );
}


void nnue_ft_add_feature(
    const NnueFeatureTransformer *ft,
    float *acc,
    uint32_t feature
) {
    const float *w =
        nnue_ft_feature(
            ft,
            feature
        );


    if (!w)
        return;


    for (
        uint32_t i = 0;
        i < ft->hidden_size;
        ++i
    ) {
        acc[i] += w[i];
    }
}


void nnue_ft_remove_feature(
    const NnueFeatureTransformer *ft,
    float *acc,
    uint32_t feature
) {
    const float *w =
        nnue_ft_feature(
            ft,
            feature
        );


    if (!w)
        return;


    for (
        uint32_t i = 0;
        i < ft->hidden_size;
        ++i
    ) {
        acc[i] -= w[i];
    }
}


void nnue_ft_compute_accumulator(
    const NnueFeatureTransformer *ft,
    const uint32_t *features,
    size_t num_features,
    float *acc
) {
    /*
     * PyTorch :
     *
     * self.ft(indices).sum(dim=1)
     * + self.bias
     */

    nnue_ft_init_accumulator(
        ft,
        acc
    );


    for (
        size_t k = 0;
        k < num_features;
        ++k
    ) {
        nnue_ft_add_feature(
            ft,
            acc,
            features[k]
        );
    }
}