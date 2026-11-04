/*
 * H.26L/H.264/AVC/JVT/14496-10/... decoder
 * Copyright (c) 2003 Michael Niedermayer <michaelni@gmx.at>
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

/**
 * @file
 * H.264 / AVC / MPEG-4 part10 codec.
 * @author Michael Niedermayer <michaelni@gmx.at>
 */

#include <string.h>
#include <stdio.h>

#include "libavutil/avassert.h"
#include "libavutil/dict.h"
#include "libavutil/mem.h"
#include "libavutil/emms.h"
#include "error_resilience.h"
#include "avcodec.h"
#include "h264dec.h"
#include "h274.h"
#include "hwaccel_internal.h"
#include "mpegutils.h"
#include "libavutil/refstruct.h"
#include "threadframe.h"

void ff_h264_unref_picture(H264Picture *pic)
{
    int off = offsetof(H264Picture, f_grain) + sizeof(pic->f_grain);
    int i;

    if (!pic->f || !pic->f->buf[0])
        return;

    ff_thread_release_ext_buffer(&pic->tf);
    av_frame_unref(pic->f_grain);
    av_refstruct_unref(&pic->hwaccel_picture_private);

    av_refstruct_unref(&pic->qscale_table_base);
    av_refstruct_unref(&pic->mb_type_base);
    av_refstruct_unref(&pic->pps);
    for (i = 0; i < 2; i++) {
        av_refstruct_unref(&pic->motion_val_base[i]);
        av_refstruct_unref(&pic->ref_index[i]);
    }
    av_refstruct_unref(&pic->decode_error_flags);

    memset((uint8_t*)pic + off, 0, sizeof(*pic) - off);
}

static void h264_copy_picture_params(H264Picture *dst, const H264Picture *src)
{
    av_refstruct_replace(&dst->qscale_table_base, src->qscale_table_base);
    av_refstruct_replace(&dst->mb_type_base,      src->mb_type_base);
    av_refstruct_replace(&dst->pps, src->pps);

    for (int i = 0; i < 2; i++) {
        av_refstruct_replace(&dst->motion_val_base[i], src->motion_val_base[i]);
        av_refstruct_replace(&dst->ref_index[i],       src->ref_index[i]);
    }

    av_refstruct_replace(&dst->hwaccel_picture_private,
                          src->hwaccel_picture_private);

    av_refstruct_replace(&dst->decode_error_flags, src->decode_error_flags);

    dst->qscale_table = src->qscale_table;
    dst->mb_type      = src->mb_type;

    for (int i = 0; i < 2; i++)
        dst->motion_val[i] = src->motion_val[i];

    for (int i = 0; i < 2; i++)
        dst->field_poc[i] = src->field_poc[i];

    memcpy(dst->ref_poc,   src->ref_poc,   sizeof(src->ref_poc));
    memcpy(dst->ref_count, src->ref_count, sizeof(src->ref_count));

    dst->poc           = src->poc;
    dst->frame_num     = src->frame_num;
    dst->mmco_reset    = src->mmco_reset;
    dst->long_ref      = src->long_ref;
    dst->mbaff         = src->mbaff;
    dst->field_picture = src->field_picture;
    dst->reference     = src->reference;
    dst->recovered     = src->recovered;
    dst->gray          = src->gray;
    dst->invalid_gap   = src->invalid_gap;
    dst->sei_recovery_frame_cnt = src->sei_recovery_frame_cnt;
    dst->mb_width      = src->mb_width;
    dst->mb_height     = src->mb_height;
    dst->mb_stride     = src->mb_stride;
    dst->needs_fg      = src->needs_fg;
}

int ff_h264_ref_picture(H264Picture *dst, const H264Picture *src)
{
    int ret;

    av_assert0(!dst->f->buf[0]);
    av_assert0(src->f->buf[0]);
    av_assert0(src->tf.f == src->f);

    dst->tf.f = dst->f;
    ret = ff_thread_ref_frame(&dst->tf, &src->tf);
    if (ret < 0)
        goto fail;

    if (src->needs_fg) {
        ret = av_frame_ref(dst->f_grain, src->f_grain);
        if (ret < 0)
            goto fail;
    }

    h264_copy_picture_params(dst, src);

    return 0;
fail:
    ff_h264_unref_picture(dst);
    return ret;
}

int ff_h264_replace_picture(H264Picture *dst, const H264Picture *src)
{
    int ret;

    if (!src->f || !src->f->buf[0]) {
        ff_h264_unref_picture(dst);
        return 0;
    }

    av_assert0(src->tf.f == src->f);

    dst->tf.f = dst->f;
    ret = ff_thread_replace_frame(&dst->tf, &src->tf);
    if (ret < 0)
        goto fail;

    if (src->needs_fg) {
        av_frame_unref(dst->f_grain);
        ret = av_frame_ref(dst->f_grain, src->f_grain);
        if (ret < 0)
            goto fail;
    }

    h264_copy_picture_params(dst, src);

    return 0;
fail:
    ff_h264_unref_picture(dst);
    return ret;
}

void ff_h264_set_erpic(ERPicture *dst, const H264Picture *src)
{
#if CONFIG_ERROR_RESILIENCE
    int i;

    memset(dst, 0, sizeof(*dst));

    if (!src)
        return;

    dst->f = src->f;
    dst->tf = &src->tf;

    for (i = 0; i < 2; i++) {
        dst->motion_val[i] = src->motion_val[i];
        dst->ref_index[i] = src->ref_index[i];
    }

    dst->mb_type = src->mb_type;
    dst->field_picture = src->field_picture;
#endif /* CONFIG_ERROR_RESILIENCE */
}

int ff_h264_field_end(H264Context *h, H264SliceContext *sl, int in_setup)
{
    AVCodecContext *const avctx = h->avctx;
    H264Picture *cur = h->cur_pic_ptr;
    int err = 0;
    h->mb_y = 0;

    if (in_setup || !(avctx->active_thread_type & FF_THREAD_FRAME)) {
        if (!h->droppable) {
            err = ff_h264_execute_ref_pic_marking(h);
            h->poc.prev_poc_msb = h->poc.poc_msb;
            h->poc.prev_poc_lsb = h->poc.poc_lsb;
        }
        h->poc.prev_frame_num_offset = h->poc.frame_num_offset;
        h->poc.prev_frame_num        = h->poc.frame_num;
    }

    if (avctx->hwaccel) {
        err = FF_HW_SIMPLE_CALL(avctx, end_frame);
        if (err < 0)
            av_log(avctx, AV_LOG_ERROR,
                   "hardware accelerator failed to decode picture\n");
    } else if (!in_setup && cur->needs_fg && (!FIELD_PICTURE(h) || !h->first_field)) {
        const AVFrameSideData *sd = av_frame_get_side_data(cur->f, AV_FRAME_DATA_FILM_GRAIN_PARAMS);

        err = AVERROR_INVALIDDATA;
        if (sd) // a decoding error may have happened before the side data could be allocated
            err = ff_h274_apply_film_grain(cur->f_grain, cur->f,
                                           (AVFilmGrainParams *) sd->data);
        if (err < 0) {
            av_log(h->avctx, AV_LOG_WARNING, "Failed synthesizing film "
                   "grain, ignoring: %s\n", av_err2str(err));
            cur->needs_fg = 0;
            err = 0;
        }
    }

    /* Export compressed-domain signals as frame side data.
     * Must be done before ff_thread_report_progress so that frame-threading
     * consumers see the side data as soon as the frame is marked complete. */
    if (!in_setup && !avctx->hwaccel && cur &&
        !FIELD_PICTURE(h) &&
        (avctx->export_side_data & AV_CODEC_EXPORT_DATA_H264_CD) &&
        h->mb_width && h->mb_height) {
        const int mb_w  = h->mb_width;
        const int mb_h  = h->mb_height;
        const int mb_st = h->mb_stride;
        const int mb_n  = mb_w * mb_h;

        if (h->extract_stats_only) {
            int intra_mbs = 0, inter_mbs = 0, skip_mbs = 0;
            long long total_nzc = 0;
            long long qp_sum = 0;
            int qp_count = 0;
            int qp_min = -1;
            int qp_max = -1;
            char tmp[64];
            uint8_t *hm_rle = NULL;
            int hm_rle_len = 0;

            if (cur->mb_type) {
                for (int y = 0; y < mb_h; y++)
                    for (int x = 0; x < mb_w; x++) {
                        const uint32_t t = cur->mb_type[x + y * mb_st];
                        if (IS_INTRA(t))
                            intra_mbs++;
                        else if (IS_SKIP(t) || IS_DIRECT(t))
                            skip_mbs++;
                        else
                            inter_mbs++;
                    }
            }

            if (h->non_zero_count) {
                for (int y = 0; y < mb_h; y++)
                    for (int x = 0; x < mb_w; x++) {
                        const uint8_t *nz = h->non_zero_count[x + y * mb_st];
                        for (int k = 0; k < 48; k++)
                            total_nzc += nz[k];
                    }
            }

            if (h->extract_heatmap && h->non_zero_count && mb_n > 0) {
                uint8_t *tmp_rle = av_malloc((size_t)mb_n * 2);
                if (tmp_rle) {
                    int run_val = -1;
                    int run_len = 0;

                    for (int y = 0; y < mb_h; y++) {
                        for (int x = 0; x < mb_w; x++) {
                            const uint8_t *nz = h->non_zero_count[x + y * mb_st];
                            int nzc_sum = 0;
                            for (int k = 0; k < 48; k++)
                                nzc_sum += nz[k];
                            if (nzc_sum > 255)
                                nzc_sum = 255;

                            if (run_val < 0) {
                                run_val = nzc_sum;
                                run_len = 1;
                            } else if (nzc_sum == run_val && run_len < 255) {
                                run_len++;
                            } else {
                                tmp_rle[hm_rle_len++] = (uint8_t)run_val;
                                tmp_rle[hm_rle_len++] = (uint8_t)run_len;
                                run_val = nzc_sum;
                                run_len = 1;
                            }
                        }
                    }

                    if (run_val >= 0) {
                        tmp_rle[hm_rle_len++] = (uint8_t)run_val;
                        tmp_rle[hm_rle_len++] = (uint8_t)run_len;
                    }
                    hm_rle = tmp_rle;
                }
            }

            if (cur->qscale_table) {
                for (int y = 0; y < mb_h; y++)
                    for (int x = 0; x < mb_w; x++) {
                        const int qp = cur->qscale_table[x + y * mb_st];
                        if (qp_min < 0 || qp < qp_min)
                            qp_min = qp;
                        if (qp_max < 0 || qp > qp_max)
                            qp_max = qp;
                        qp_sum += qp;
                        qp_count++;
                    }
            }

            if (cur->f) {
                snprintf(tmp, sizeof(tmp), "%d", intra_mbs);
                av_dict_set(&cur->f->metadata, "lavc.h264.cd.intra_mbs", tmp, 0);
                snprintf(tmp, sizeof(tmp), "%d", inter_mbs);
                av_dict_set(&cur->f->metadata, "lavc.h264.cd.inter_mbs", tmp, 0);
                snprintf(tmp, sizeof(tmp), "%d", skip_mbs);
                av_dict_set(&cur->f->metadata, "lavc.h264.cd.skip_mbs", tmp, 0);
                snprintf(tmp, sizeof(tmp), "%lld", total_nzc);
                av_dict_set(&cur->f->metadata, "lavc.h264.cd.total_nzc", tmp, 0);
                if (qp_count > 0) {
                    snprintf(tmp, sizeof(tmp), "%.3f", (double)qp_sum / qp_count);
                    av_dict_set(&cur->f->metadata, "lavc.h264.cd.qp_mean", tmp, 0);
                    snprintf(tmp, sizeof(tmp), "%d", qp_min);
                    av_dict_set(&cur->f->metadata, "lavc.h264.cd.qp_min", tmp, 0);
                    snprintf(tmp, sizeof(tmp), "%d", qp_max);
                    av_dict_set(&cur->f->metadata, "lavc.h264.cd.qp_max", tmp, 0);
                }

                if (hm_rle && hm_rle_len > 0) {
                    static const char hex[] = "0123456789abcdef";
                    char *hexbuf = av_malloc((size_t)hm_rle_len * 2 + 1);
                    if (hexbuf) {
                        for (int i = 0; i < hm_rle_len; i++) {
                            const uint8_t b = hm_rle[i];
                            hexbuf[2 * i]     = hex[(b >> 4) & 0xF];
                            hexbuf[2 * i + 1] = hex[b & 0xF];
                        }
                        hexbuf[2 * hm_rle_len] = '\0';
                        av_dict_set(&cur->f->metadata, "lavc.h264.cd.hm_rle_hex", hexbuf, 0);
                        av_free(hexbuf);
                    }
                }
            }

            av_free(hm_rle);
        } else {

        /* Allocate all side-data buffers up front */
        AVFrameSideData *sd_mbt  = NULL;
        AVFrameSideData *sd_cbp  = NULL;
        AVFrameSideData *sd_nzc  = NULL;
        AVFrameSideData *sd_sums = NULL;
        AVFrameSideData *sd_reng = NULL;

        if (cur->mb_type) {
            av_frame_remove_side_data(cur->f, AV_FRAME_DATA_H264_MB_TYPE);
            sd_mbt = av_frame_new_side_data(cur->f, AV_FRAME_DATA_H264_MB_TYPE,
                                            mb_n * sizeof(uint32_t));
        }
        if (h->cbp_table && h->export_cbp) {
            av_frame_remove_side_data(cur->f, AV_FRAME_DATA_H264_CBP);
            sd_cbp = av_frame_new_side_data(cur->f, AV_FRAME_DATA_H264_CBP,
                                            mb_n * sizeof(uint16_t));
        }
        if (h->non_zero_count) {
            const int export_raw_nzc = !h->extract_only;
            av_frame_remove_side_data(cur->f, AV_FRAME_DATA_H264_NZC);
            if (export_raw_nzc) {
                sd_nzc = av_frame_new_side_data(cur->f, AV_FRAME_DATA_H264_NZC,
                                                (size_t)mb_n * 48);
            }
            av_frame_remove_side_data(cur->f, AV_FRAME_DATA_H264_NZC_SUMS);
            sd_sums = av_frame_new_side_data(cur->f, AV_FRAME_DATA_H264_NZC_SUMS,
                                             (size_t)mb_n * sizeof(uint16_t));
        }

        if (h->mb_residual_energy && h->export_residual_energy) {
            av_frame_remove_side_data(cur->f, AV_FRAME_DATA_H264_RESIDUAL_ENERGY);
            sd_reng = av_frame_new_side_data(cur->f, AV_FRAME_DATA_H264_RESIDUAL_ENERGY,
                                             (size_t)mb_n * sizeof(uint32_t));
        }

        /* Single pass over MB grid: MB type (row memcpy), NZC (row memcpy),
         * NZC sums (per-MB inner loop), and CBP (row memcpy) together.
         * Reduces to mb_h iterations instead of 3 × mb_h. */
        for (int y = 0; y < mb_h; y++) {
            const int row_off = y * mb_st;
            const int dst_row = y * mb_w;

            if (sd_mbt)
                memcpy((uint32_t *)sd_mbt->data + dst_row,
                       cur->mb_type + row_off,
                       mb_w * sizeof(uint32_t));

            if (sd_cbp)
                memcpy((uint16_t *)sd_cbp->data + dst_row,
                       h->cbp_table + row_off,
                       mb_w * sizeof(uint16_t));

            if (sd_nzc)
                memcpy(sd_nzc->data + (size_t)dst_row * 48,
                       h->non_zero_count[row_off],
                       (size_t)mb_w * 48);

            if (sd_sums) {
                uint16_t *sums = (uint16_t *)sd_sums->data + dst_row;
                for (int x = 0; x < mb_w; x++) {
                    const uint8_t *nz = h->non_zero_count[row_off + x];
                    uint16_t s = 0;
                    for (int k = 0; k < 48; k++)
                        s += nz[k];
                    sums[x] = s;
                }
            }

            if (sd_reng)
                memcpy((uint32_t *)sd_reng->data + dst_row,
                       h->mb_residual_energy + row_off,
                       (size_t)mb_w * sizeof(uint32_t));
        }
        }
    }

    if (!in_setup && !h->droppable)
        ff_thread_report_progress(&cur->tf, INT_MAX,
                                  h->picture_structure == PICT_BOTTOM_FIELD);
    emms_c();

    h->current_slice = 0;

    return err;
}
