/**
 *  @file src/encoder/vram_products_nvidia.cu
 *  @author Ash Vardanian
 *  @date December 18, 2026
 *  @brief The @c uform_products_nvidia bundle of a build whose @c UFORM_ENCODER_DTYPES leaves E4M3
 *      out: the BFloat16 fused products training runs, and no E4M3 device code.
 */
#include "encoder/vram_products_nvidia.cuh" // the products every build shares
