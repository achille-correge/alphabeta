#ifndef NNUE_FT_H
#define NNUE_FT_H

#include <stdint.h>
#include <stddef.h>


typedef struct {
    uint32_t num_features;
    uint32_t hidden_size;

    /*
     * Layout :
     *
     * weights[feature][neuron]
     *
     * physiquement :
     *
     * weights[
     *     feature * hidden_size + neuron
     * ]
     */
    float *weights;

    /*
     * bias[hidden_size]
     */
    float *bias;

} NnueFeatureTransformer;


/*
 * Charge feature_transformer.bin.
 *
 * Retour :
 *   1 = succès
 *   0 = erreur
 */
int nnue_ft_load(
    const char *filename,
    NnueFeatureTransformer *ft
);


/*
 * Libère la mémoire.
 */
void nnue_ft_free(
    NnueFeatureTransformer *ft
);


/*
 * Retourne le vecteur de 256 poids
 * correspondant à une feature.
 *
 * NULL si index invalide.
 */
const float *nnue_ft_feature(
    const NnueFeatureTransformer *ft,
    uint32_t feature
);


/*
 * Initialise :
 *
 * acc = bias
 */
void nnue_ft_init_accumulator(
    const NnueFeatureTransformer *ft,
    float *acc
);


/*
 * acc += weights[feature]
 */
void nnue_ft_add_feature(
    const NnueFeatureTransformer *ft,
    float *acc,
    uint32_t feature
);


/*
 * acc -= weights[feature]
 */
void nnue_ft_remove_feature(
    const NnueFeatureTransformer *ft,
    float *acc,
    uint32_t feature
);


/*
 * Reconstruit complètement un accumulateur :
 *
 * acc = bias
 * for feature:
 *     acc += weights[feature]
 */
void nnue_ft_compute_accumulator(
    const NnueFeatureTransformer *ft,
    const uint32_t *features,
    size_t num_features,
    float *acc
);


#endif