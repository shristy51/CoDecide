#ifndef AVCODEC_H264_FEATURE_H
#define AVCODEC_H264_FEATURE_H

#include <stdint.h>

typedef struct H264FeatureContext {
    int *mb_type;
    int (*mv[2])[2];     // [list][mb][x/y]
    int *cbp;
    int *res_energy;
} H264FeatureContext;

void ff_h264_feature_init(H264FeatureContext *fc, int mb_count);
void ff_h264_feature_free(H264FeatureContext *fc);

#endif