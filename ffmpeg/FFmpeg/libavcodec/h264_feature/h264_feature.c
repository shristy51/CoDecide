#include "h264_feature.h"
#include <stdlib.h>
#include <string.h>

void ff_h264_feature_init(H264FeatureContext *fc, int mb_count)
{
    memset(fc, 0, sizeof(*fc));

    fc->mb_type = calloc(mb_count, sizeof(int));
    fc->cbp     = calloc(mb_count, sizeof(int));
    fc->res_energy = calloc(mb_count, sizeof(int));

    fc->mv[0] = calloc(mb_count, sizeof(int[2]));
    fc->mv[1] = calloc(mb_count, sizeof(int[2]));
}

void ff_h264_feature_free(H264FeatureContext *fc)
{
    free(fc->mb_type);
    free(fc->cbp);
    free(fc->res_energy);
    free(fc->mv[0]);
    free(fc->mv[1]);
}