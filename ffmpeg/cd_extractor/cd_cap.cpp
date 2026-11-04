#include "cd_cap.hpp"

#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>

/* Macroblock type flag constants (mirror libavcodec/mpegutils.h). */
#define CD_MB_INTRA4x4   0x0001
#define CD_MB_INTRA16x16 0x0002
#define CD_MB_INTRA_PCM  0x0004
#define CD_MB_SKIP       (1 << 17)  // MB_TYPE_SKIP in libavcodec/mpegutils.h
#define CD_MB_DIRECT2    (1 <<  8)  // MB_TYPE_DIRECT2 in libavcodec/mpegutils.h

#define CD_IS_INTRA(t)  ((t) & (CD_MB_INTRA4x4 | CD_MB_INTRA16x16 | CD_MB_INTRA_PCM))
#define CD_IS_SKIP(t)   ((t) & (CD_MB_SKIP | CD_MB_DIRECT2))

/* ------------------------------------------------------------------ */

CDCap::CDCap()
    : packet_size(0)
    , packet_pts(0)
    , decode_frames_(true)
    , selective_decode_(false)
    , decision_pipe_("")
    , wait_for_masks_(false)
    , mask_wait_timeout_ms_(0)
    , gop_size_(30)
    , strict_temporal_stop_(false)
    , unified_singlepass_mock_full_(false)
    , frame_threads_(false)
    , fmt_ctx_(nullptr)
    , dec_ctx_(nullptr)
    , video_stream_(nullptr)
    , video_stream_idx_(-1)
    , pkt_(nullptr)
    , frame_(nullptr)
    , bgr_frame_(nullptr)
    , sws_ctx_(nullptr)
{}

CDCap::~CDCap()
{
    release();
}

void CDCap::set_decode_frames(bool enable)
{
    decode_frames_ = enable;
}

bool CDCap::get_decode_frames() const
{
    return decode_frames_;
}

void CDCap::set_selective_decode(bool enable)
{
    selective_decode_ = enable;
}

bool CDCap::get_selective_decode() const
{
    return selective_decode_;
}

void CDCap::set_decision_pipe(const char *path)
{
    decision_pipe_ = path ? path : "";
}

const char *CDCap::get_decision_pipe() const
{
    return decision_pipe_.c_str();
}

void CDCap::set_wait_for_masks(bool enable)
{
    wait_for_masks_ = enable;
}

bool CDCap::get_wait_for_masks() const
{
    return wait_for_masks_;
}

void CDCap::set_mask_wait_timeout_ms(int timeout_ms)
{
    mask_wait_timeout_ms_ = timeout_ms;
}

int CDCap::get_mask_wait_timeout_ms() const
{
    return mask_wait_timeout_ms_;
}

void CDCap::set_strict_temporal_stop(bool enable)
{
    strict_temporal_stop_ = enable;
}

bool CDCap::get_strict_temporal_stop() const
{
    return strict_temporal_stop_;
}

void CDCap::set_gop_size(int gop_size)
{
    gop_size_ = gop_size;
}

int CDCap::get_gop_size() const
{
    return gop_size_;
}

void CDCap::set_unified_singlepass_mock_full(bool enable)
{
    unified_singlepass_mock_full_ = enable;
}

bool CDCap::get_unified_singlepass_mock_full() const
{
    return unified_singlepass_mock_full_;
}

void CDCap::set_frame_threads(bool enable)
{
    frame_threads_ = enable;
}

bool CDCap::get_frame_threads() const
{
    return frame_threads_;
}

/* ------------------------------------------------------------------ */

bool CDCap::open(const char *path)
{
    release();

    if (avformat_open_input(&fmt_ctx_, path, nullptr, nullptr) < 0)
        return false;

    if (avformat_find_stream_info(fmt_ctx_, nullptr) < 0) {
        avformat_close_input(&fmt_ctx_);
        return false;
    }

    const AVCodec *dec = nullptr;
    video_stream_idx_ = av_find_best_stream(fmt_ctx_, AVMEDIA_TYPE_VIDEO,
                                            -1, -1, &dec, 0);
    if (video_stream_idx_ < 0 || !dec || dec->id != AV_CODEC_ID_H264) {
        avformat_close_input(&fmt_ctx_);
        return false;
    }

    video_stream_ = fmt_ctx_->streams[video_stream_idx_];

    dec_ctx_ = avcodec_alloc_context3(dec);
    if (!dec_ctx_) {
        avformat_close_input(&fmt_ctx_);
        return false;
    }

    if (avcodec_parameters_to_context(dec_ctx_,
                                      video_stream_->codecpar) < 0) {
        avcodec_free_context(&dec_ctx_);
        avformat_close_input(&fmt_ctx_);
        return false;
    }

    /*
     * Always export all CD side data we care about.
     * (MB type/CBP/NZC, motion vectors, per-block QP)
     */
    dec_ctx_->export_side_data |= AV_CODEC_EXPORT_DATA_H264_CD;
    dec_ctx_->export_side_data |= AV_CODEC_EXPORT_DATA_MVS;
    dec_ctx_->export_side_data |= AV_CODEC_EXPORT_DATA_VIDEO_ENC_PARAMS;

    /*
     * Slice threading ONLY. Frame threading (FF_THREAD_FRAME) is NOT safe for
     * the per-MB CD side data (MB type / NZC / residual energy): those tables
     * live in the per-frame H264Context and are attached at field_end, but
     * frame threading spins up multiple H264Context instances, so the exported
     * frame can read a context whose mb_residual_energy is stale/partial
     * (verified: nzc matched but residual_energy diverged from the slice-only
     * reference). Slice threading keeps a single context and exports correctly.
     */
    const unsigned int hw_threads = std::thread::hardware_concurrency();
    int thread_count = static_cast<int>(std::max(1u, std::min(hw_threads, 16u)));
    const char *threads_env = std::getenv("CDCAP_THREADS");
    if (threads_env && threads_env[0] != '\0') {
        const int parsed = std::atoi(threads_env);
        if (parsed > 0)
            thread_count = parsed;
    }
    dec_ctx_->thread_count = thread_count;
    /*
     * Frame threading is only correct for the CD side data maintained per
     * thread-context (nzc, mb_type, MVs) and parallelises across frames — the
     * one signal that diverges (residual_energy) is disabled below. Slice
     * threading is a no-op on single-slice streams, so it defaults to that
     * unless frame_threads is requested and selective decode is off.
     */
    if (frame_threads_ && !selective_decode_) {
        dec_ctx_->thread_type = FF_THREAD_FRAME;
        av_opt_set_int(dec_ctx_, "export_residual_energy", 0, AV_OPT_SEARCH_CHILDREN);
    } else {
        dec_ctx_->thread_type = FF_THREAD_SLICE;
    }

    /*
     * When pixel data is not needed, tell the decoder to stop after
     * entropy decoding + syntax parsing (no IDCT, no pixel reconstruction).
     * sws_scale is also skipped on our side.
     */
    if (!decode_frames_) {
        if (av_opt_set_int(dec_ctx_, "extract_only", 1,
                           AV_OPT_SEARCH_CHILDREN) < 0) {
            /* Non-fatal: extract_only is a custom option in the patched
             * decoder.  Fall back gracefully — we'll still skip sws_scale. */
        }
    }

    /* CBP (coded block pattern) is not used by CDCap — skip its export. */
    av_opt_set_int(dec_ctx_, "export_cbp", 0, AV_OPT_SEARCH_CHILDREN);

    if (selective_decode_) {
        // Single thread only: frame-threading creates multiple H264Context instances
        // that all race to read from the same decision FIFO, corrupting the stream.
        dec_ctx_->thread_count = 1;
        // The feature pass already collected residual energy. Pixel-only selective
        // decode does not consume it, so avoid recomputing it for every macroblock.
        av_opt_set_int(dec_ctx_, "export_residual_energy", 0, AV_OPT_SEARCH_CHILDREN);
        av_opt_set_int(dec_ctx_, "selective_decode", 1, AV_OPT_SEARCH_CHILDREN);
        av_opt_set_int(dec_ctx_, "unified_singlepass_mock_full", unified_singlepass_mock_full_ ? 1 : 0, AV_OPT_SEARCH_CHILDREN);
        av_opt_set_int(dec_ctx_, "wait_for_masks", wait_for_masks_ ? 1 : 0, AV_OPT_SEARCH_CHILDREN);
        av_opt_set_int(dec_ctx_, "mask_wait_timeout_ms", mask_wait_timeout_ms_, AV_OPT_SEARCH_CHILDREN);
        av_opt_set_int(dec_ctx_, "gop_size", gop_size_, AV_OPT_SEARCH_CHILDREN);
        av_opt_set_int(dec_ctx_, "strict_temporal_stop", strict_temporal_stop_ ? 1 : 0, AV_OPT_SEARCH_CHILDREN);
        if (!decision_pipe_.empty()) {
            std::string pipe_spec = "pipe:" + decision_pipe_;
            av_opt_set(dec_ctx_, "masks_dir", pipe_spec.c_str(), AV_OPT_SEARCH_CHILDREN);
        }
    }

    if (avcodec_open2(dec_ctx_, dec, nullptr) < 0) {
        avcodec_free_context(&dec_ctx_);
        avformat_close_input(&fmt_ctx_);
        return false;
    }

    pkt_   = av_packet_alloc();
    frame_ = av_frame_alloc();
    if (!pkt_ || !frame_) {
        release();
        return false;
    }

    return true;
}

/* ------------------------------------------------------------------ */

void CDCap::release()
{
    if (sws_ctx_) {
        sws_freeContext(sws_ctx_);
        sws_ctx_ = nullptr;
    }
    if (bgr_frame_) {
        av_frame_free(&bgr_frame_);
        bgr_frame_ = nullptr;
    }
    if (frame_) {
        av_frame_free(&frame_);
        frame_ = nullptr;
    }
    if (pkt_) {
        av_packet_free(&pkt_);
        pkt_ = nullptr;
    }
    if (dec_ctx_) {
        avcodec_free_context(&dec_ctx_);
        dec_ctx_ = nullptr;
    }
    if (fmt_ctx_) {
        avformat_close_input(&fmt_ctx_);
        fmt_ctx_ = nullptr;
    }
    video_stream_     = nullptr;
    video_stream_idx_ = -1;
    packet_size       = 0;
    packet_pts        = 0;
}

/* ------------------------------------------------------------------ */

bool CDCap::receive_frame_()
{
    int rc = avcodec_receive_frame(dec_ctx_, frame_);
    return (rc == 0);
}

bool CDCap::grab()
{
    if (!fmt_ctx_ || !dec_ctx_)
        return false;

    /*
     * Read packets until we find one belonging to the video stream,
     * send it to the decoder, then try to receive a frame.
     * At EOF flush the decoder.
     */
    while (true) {
        int ret = av_read_frame(fmt_ctx_, pkt_);
        if (ret < 0) {
            /* EOF or error — flush the decoder */
            avcodec_send_packet(dec_ctx_, nullptr);
            return receive_frame_();
        }

        if (pkt_->stream_index != video_stream_idx_) {
            av_packet_unref(pkt_);
            continue;
        }

        packet_size = pkt_->size;
        packet_pts  = pkt_->pts;

        ret = avcodec_send_packet(dec_ctx_, pkt_);
        av_packet_unref(pkt_);
        if (ret < 0)
            return false;

        if (receive_frame_())
            return true;
        /* Decoder is buffering — keep reading */
    }
}

/* ------------------------------------------------------------------ */

void CDCap::build_mb_arrays_(uint8_t  **heatmap_out,
                              uint16_t **nzc_map_out,
                              int        mb_n,
                              CDFrameMeta *meta)
{
    uint8_t  *hm  = static_cast<uint8_t  *>(malloc(mb_n * sizeof(uint8_t)));
    uint16_t *nzc = static_cast<uint16_t *>(malloc(mb_n * sizeof(uint16_t)));
    if (!hm || !nzc) {
        free(hm);
        free(nzc);
        *heatmap_out = nullptr;
        *nzc_map_out = nullptr;
        return;
    }

    build_mb_arrays_into_(hm, nzc, mb_n, meta);

    *heatmap_out = hm;
    *nzc_map_out = nzc;
}

void CDCap::build_mb_arrays_into_(uint8_t   *hm,
                                   uint16_t  *nzc,
                                   int        mb_n,
                                   CDFrameMeta *meta)
{
    const AVFrameSideData *sd_mbt =
        av_frame_get_side_data(frame_, AV_FRAME_DATA_H264_MB_TYPE);
    /* Prefer compact NZC sums (1 uint16/MB) over raw NZC (48 uint8/MB) */
    const AVFrameSideData *sd_nzc_sums =
        av_frame_get_side_data(frame_, AV_FRAME_DATA_H264_NZC_SUMS);
    const AVFrameSideData *sd_nzc =
        sd_nzc_sums ? nullptr :
        av_frame_get_side_data(frame_, AV_FRAME_DATA_H264_NZC);

    const uint32_t *mb_type   = nullptr;
    const uint16_t *nzc_sums  = nullptr;
    const uint8_t  *nzc_raw   = nullptr;

    if (sd_mbt && (int)sd_mbt->size >= mb_n * (int)sizeof(uint32_t))
        mb_type = reinterpret_cast<const uint32_t *>(sd_mbt->data);
    if (sd_nzc_sums && (int)sd_nzc_sums->size >= mb_n * (int)sizeof(uint16_t))
        nzc_sums = reinterpret_cast<const uint16_t *>(sd_nzc_sums->data);
    if (sd_nzc && (int)sd_nzc->size >= mb_n * 48)
        nzc_raw = sd_nzc->data;

    int intra_mbs = 0, inter_mbs = 0, skip_mbs = 0;
    long long total_nzc = 0;

    for (int i = 0; i < mb_n; i++) {
        /* Heatmap from MB type */
        if (mb_type) {
            uint32_t t = mb_type[i];
            if (CD_IS_INTRA(t)) {
                hm[i] = 1;
                intra_mbs++;
            } else if (CD_IS_SKIP(t)) {
                hm[i] = 0;
                skip_mbs++;
            } else {
                hm[i] = 2;
                inter_mbs++;
            }
        } else {
            hm[i] = 0;
        }

        /* NZC sum: use compact sums side data when available */
        uint16_t nzc_sum = 0;
        if (nzc_sums) {
            nzc_sum = nzc_sums[i];
        } else if (nzc_raw) {
            const uint8_t *row = nzc_raw + i * 48;
            for (int k = 0; k < 48; k++)
                nzc_sum += row[k];
        }
        nzc[i] = nzc_sum;
        total_nzc += nzc_sum;
    }

    meta->intra_mbs = intra_mbs;
    meta->inter_mbs = inter_mbs;
    meta->skip_mbs  = skip_mbs;
    meta->total_nzc = total_nzc;
}

void CDCap::extract_mvs_(int32_t **mvs_out, int32_t *num_mvs)
{
    *mvs_out = nullptr;
    *num_mvs = 0;

    const AVFrameSideData *sd =
        av_frame_get_side_data(frame_, AV_FRAME_DATA_MOTION_VECTORS);
    if (!sd || sd->size < (int)sizeof(AVMotionVector))
        return;

    int n = (int)(sd->size / sizeof(AVMotionVector));
    const AVMotionVector *mvs =
        reinterpret_cast<const AVMotionVector *>(sd->data);

    /* 10 int32 values per MV — same column layout as mv-extractor */
    int32_t *buf = static_cast<int32_t *>(malloc(n * 10 * sizeof(int32_t)));
    if (!buf)
        return;

    for (int i = 0; i < n; i++) {
        buf[i*10 + 0] = static_cast<int32_t>(mvs[i].source);
        buf[i*10 + 1] = static_cast<int32_t>(mvs[i].w);
        buf[i*10 + 2] = static_cast<int32_t>(mvs[i].h);
        buf[i*10 + 3] = static_cast<int32_t>(mvs[i].src_x);
        buf[i*10 + 4] = static_cast<int32_t>(mvs[i].src_y);
        buf[i*10 + 5] = static_cast<int32_t>(mvs[i].dst_x);
        buf[i*10 + 6] = static_cast<int32_t>(mvs[i].dst_y);
        buf[i*10 + 7] = static_cast<int32_t>(mvs[i].motion_x);
        buf[i*10 + 8] = static_cast<int32_t>(mvs[i].motion_y);
        buf[i*10 + 9] = static_cast<int32_t>(mvs[i].motion_scale);
    }

    *mvs_out = buf;
    *num_mvs = static_cast<int32_t>(n);
}

void CDCap::extract_qp_(CDFrameMeta *meta)
{
    meta->qp_mean = -1.0;
    meta->qp_min  = -1;
    meta->qp_max  = -1;

    const AVFrameSideData *sd =
        av_frame_get_side_data(frame_, AV_FRAME_DATA_VIDEO_ENC_PARAMS);
    if (!sd || sd->size < (int)sizeof(AVVideoEncParams))
        return;

    const AVVideoEncParams *par =
        reinterpret_cast<const AVVideoEncParams *>(sd->data);
    if (par->type != AV_VIDEO_ENC_PARAMS_H264 || par->nb_blocks == 0)
        return;

    long long qp_sum = 0;
    for (unsigned int i = 0; i < par->nb_blocks; i++) {
        const AVVideoBlockParams *b =
            av_video_enc_params_block(
                const_cast<AVVideoEncParams *>(par), i);
        int qp = par->qp + b->delta_qp;
        if (meta->qp_min < 0 || qp < meta->qp_min) meta->qp_min = qp;
        if (meta->qp_max < 0 || qp > meta->qp_max) meta->qp_max = qp;
        qp_sum += qp;
    }
    meta->qp_mean = static_cast<double>(qp_sum) / par->nb_blocks;
}

/* ------------------------------------------------------------------ */

bool CDCap::retrieve(uint8_t   **frame_data,
                     int        *frame_step,
                     int32_t   **mvs_out,
                     int32_t    *num_mvs,
                     uint8_t   **heatmap_out,
                     uint16_t  **nzc_map_out,
                     uint32_t  **residual_map_out,
                     CDFrameMeta *meta)
{
    if (!frame_ || !frame_->data[0])
        return false;

    const int w    = frame_->width;
    const int h    = frame_->height;
    const int mb_w = (w + 15) >> 4;
    const int mb_h = (h + 15) >> 4;
    const int mb_n = mb_w * mb_h;

    /* Scalar metadata */
    meta->frame_type = av_get_picture_type_char(frame_->pict_type);
    meta->width      = w;
    meta->height     = h;
    meta->pkt_size   = packet_size;
    meta->mb_w       = mb_w;
    meta->mb_h       = mb_h;

    /* --- Pixel decode (optional) --- */
    if (decode_frames_) {
        /* Allocate / reallocate BGR frame when dimensions change */
        if (!bgr_frame_ ||
            bgr_frame_->width  != w ||
            bgr_frame_->height != h) {

            if (bgr_frame_)
                av_frame_free(&bgr_frame_);
            bgr_frame_ = av_frame_alloc();
            if (!bgr_frame_)
                return false;
            bgr_frame_->format = AV_PIX_FMT_BGR24;
            bgr_frame_->width  = w;
            bgr_frame_->height = h;
            if (av_frame_get_buffer(bgr_frame_, 32) < 0)
                return false;

            sws_ctx_ = sws_getCachedContext(
                sws_ctx_,
                w, h, dec_ctx_->pix_fmt,
                w, h, AV_PIX_FMT_BGR24,
                SWS_BICUBIC, nullptr, nullptr, nullptr);
            if (!sws_ctx_)
                return false;
        }

        sws_scale(sws_ctx_,
                  frame_->data,     frame_->linesize,     0, h,
                  bgr_frame_->data, bgr_frame_->linesize);

        *frame_data = bgr_frame_->data[0];
        *frame_step = bgr_frame_->linesize[0];
    } else {
        *frame_data = nullptr;
        *frame_step = 0;
    }

    /* --- CD side data --- */
    build_mb_arrays_(heatmap_out, nzc_map_out, mb_n, meta);
    extract_mvs_(mvs_out, num_mvs);
    extract_residual_map_(residual_map_out, mb_n);
    extract_qp_(meta);

    return true;
}

/* ------------------------------------------------------------------ */

bool CDCap::read(uint8_t   **frame_data,
                 int        *frame_step,
                 int32_t   **mvs_out,
                 int32_t    *num_mvs,
                 uint8_t   **heatmap_out,
                 uint16_t  **nzc_map_out,
                 uint32_t  **residual_map_out,
                 CDFrameMeta *meta)
{
    if (!grab())
        return false;
    return retrieve(frame_data, frame_step,
                    mvs_out, num_mvs,
                    heatmap_out, nzc_map_out,
                    residual_map_out,
                    meta);
}

/* ------------------------------------------------------------------ */

void CDCap::extract_residual_map_(uint32_t **residual_out, int mb_n)
{
    uint32_t *reng = static_cast<uint32_t *>(malloc(mb_n * sizeof(uint32_t)));
    if (!reng) {
        *residual_out = nullptr;
        return;
    }

    const AVFrameSideData *sd =
        av_frame_get_side_data(frame_, AV_FRAME_DATA_H264_RESIDUAL_ENERGY);
    if (sd && (int)sd->size >= mb_n * (int)sizeof(uint32_t))
        memcpy(reng, sd->data, mb_n * sizeof(uint32_t));
    else
        memset(reng, 0, mb_n * sizeof(uint32_t));

    *residual_out = reng;
}

void CDCap::rasterize_mvs_(float *mv_sum_x, float *mv_sum_y, float *mv_count,
                            int mb_w, int mb_h)
{
    const AVFrameSideData *sd =
        av_frame_get_side_data(frame_, AV_FRAME_DATA_MOTION_VECTORS);
    if (!sd || sd->size < (int)sizeof(AVMotionVector))
        return;

    int n = (int)(sd->size / sizeof(AVMotionVector));
    const AVMotionVector *mvs =
        reinterpret_cast<const AVMotionVector *>(sd->data);

    for (int i = 0; i < n; i++) {
        /* src_x, src_y → macroblock cell */
        int mb_xi = mvs[i].src_x / 16;
        int mb_yi = mvs[i].src_y / 16;

        /* Clamp to grid bounds */
        if (mb_xi < 0) mb_xi = 0;
        else if (mb_xi >= mb_w) mb_xi = mb_w - 1;
        if (mb_yi < 0) mb_yi = 0;
        else if (mb_yi >= mb_h) mb_yi = mb_h - 1;

        int idx = mb_yi * mb_w + mb_xi;
        mv_sum_x[idx] += static_cast<float>(mvs[i].motion_x);
        mv_sum_y[idx] += static_cast<float>(mvs[i].motion_y);
        mv_count[idx] += 1.0f;
    }
}

bool CDCap::retrieve_grid(uint8_t   **frame_data,
                           int        *frame_step,
                           float     **mv_sum_x_out,
                           float     **mv_sum_y_out,
                           float     **mv_count_out,
                           uint8_t   **heatmap_out,
                           uint16_t  **nzc_map_out,
                           CDFrameMeta *meta)
{
    if (!frame_ || !frame_->data[0])
        return false;

    const int w    = frame_->width;
    const int h    = frame_->height;
    const int mb_w = (w + 15) >> 4;
    const int mb_h = (h + 15) >> 4;
    const int mb_n = mb_w * mb_h;

    /* Scalar metadata */
    meta->frame_type = av_get_picture_type_char(frame_->pict_type);
    meta->width      = w;
    meta->height     = h;
    meta->pkt_size   = packet_size;
    meta->mb_w       = mb_w;
    meta->mb_h       = mb_h;

    /* --- Pixel decode (optional) --- */
    if (decode_frames_) {
        if (!bgr_frame_ ||
            bgr_frame_->width  != w ||
            bgr_frame_->height != h) {
            if (bgr_frame_) av_frame_free(&bgr_frame_);
            bgr_frame_ = av_frame_alloc();
            if (!bgr_frame_) return false;
            bgr_frame_->format = AV_PIX_FMT_BGR24;
            bgr_frame_->width  = w;
            bgr_frame_->height = h;
            if (av_frame_get_buffer(bgr_frame_, 32) < 0) return false;
            sws_ctx_ = sws_getCachedContext(
                sws_ctx_, w, h, dec_ctx_->pix_fmt,
                w, h, AV_PIX_FMT_BGR24,
                SWS_BICUBIC, nullptr, nullptr, nullptr);
            if (!sws_ctx_) return false;
        }
        sws_scale(sws_ctx_,
                  frame_->data, frame_->linesize, 0, h,
                  bgr_frame_->data, bgr_frame_->linesize);
        *frame_data = bgr_frame_->data[0];
        *frame_step = bgr_frame_->linesize[0];
    } else {
        *frame_data = nullptr;
        *frame_step = 0;
    }

    /* --- CD side data --- */
    build_mb_arrays_(heatmap_out, nzc_map_out, mb_n, meta);

    /* --- MV grids (zero-initialised, rasterize in-place) --- */
    float *sx = static_cast<float *>(calloc(mb_n, sizeof(float)));
    float *sy = static_cast<float *>(calloc(mb_n, sizeof(float)));
    float *sc = static_cast<float *>(calloc(mb_n, sizeof(float)));
    if (!sx || !sy || !sc) { free(sx); free(sy); free(sc); return false; }
    rasterize_mvs_(sx, sy, sc, mb_w, mb_h);
    *mv_sum_x_out = sx;
    *mv_sum_y_out = sy;
    *mv_count_out = sc;

    extract_qp_(meta);
    return true;
}

bool CDCap::retrieve_grid_into(uint8_t   **frame_data,
                                int        *frame_step,
                                float      *mv_sum_x_out,
                                float      *mv_sum_y_out,
                                float      *mv_count_out,
                                uint8_t    *heatmap_out,
                                uint16_t   *nzc_map_out,
                                CDFrameMeta *meta)
{
    if (!frame_ || !frame_->data[0])
        return false;
    if (!mv_sum_x_out || !mv_sum_y_out || !mv_count_out ||
        !heatmap_out || !nzc_map_out)
        return false;

    const int w    = frame_->width;
    const int h    = frame_->height;
    const int mb_w = (w + 15) >> 4;
    const int mb_h = (h + 15) >> 4;
    const int mb_n = mb_w * mb_h;

    meta->frame_type = av_get_picture_type_char(frame_->pict_type);
    meta->width      = w;
    meta->height     = h;
    meta->pkt_size   = packet_size;
    meta->mb_w       = mb_w;
    meta->mb_h       = mb_h;

    if (decode_frames_) {
        if (!bgr_frame_ ||
            bgr_frame_->width  != w ||
            bgr_frame_->height != h) {
            if (bgr_frame_) av_frame_free(&bgr_frame_);
            bgr_frame_ = av_frame_alloc();
            if (!bgr_frame_) return false;
            bgr_frame_->format = AV_PIX_FMT_BGR24;
            bgr_frame_->width  = w;
            bgr_frame_->height = h;
            if (av_frame_get_buffer(bgr_frame_, 32) < 0) return false;
            sws_ctx_ = sws_getCachedContext(
                sws_ctx_, w, h, dec_ctx_->pix_fmt,
                w, h, AV_PIX_FMT_BGR24,
                SWS_BICUBIC, nullptr, nullptr, nullptr);
            if (!sws_ctx_) return false;
        }
        sws_scale(sws_ctx_,
                  frame_->data, frame_->linesize, 0, h,
                  bgr_frame_->data, bgr_frame_->linesize);
        *frame_data = bgr_frame_->data[0];
        *frame_step = bgr_frame_->linesize[0];
    } else {
        *frame_data = nullptr;
        *frame_step = 0;
    }

    build_mb_arrays_into_(heatmap_out, nzc_map_out, mb_n, meta);

    memset(mv_sum_x_out, 0, (size_t)mb_n * sizeof(float));
    memset(mv_sum_y_out, 0, (size_t)mb_n * sizeof(float));
    memset(mv_count_out, 0, (size_t)mb_n * sizeof(float));
    rasterize_mvs_(mv_sum_x_out, mv_sum_y_out, mv_count_out, mb_w, mb_h);

    extract_qp_(meta);
    return true;
}

bool CDCap::read_grid(uint8_t   **frame_data,
                       int        *frame_step,
                       float     **mv_sum_x_out,
                       float     **mv_sum_y_out,
                       float     **mv_count_out,
                       uint8_t   **heatmap_out,
                       uint16_t  **nzc_map_out,
                       CDFrameMeta *meta)
{
    if (!grab())
        return false;
    return retrieve_grid(frame_data, frame_step,
                         mv_sum_x_out, mv_sum_y_out, mv_count_out,
                         heatmap_out, nzc_map_out, meta);
}

bool CDCap::read_grid_into(uint8_t   **frame_data,
                            int        *frame_step,
                            float      *mv_sum_x_out,
                            float      *mv_sum_y_out,
                            float      *mv_count_out,
                            uint8_t    *heatmap_out,
                            uint16_t   *nzc_map_out,
                            CDFrameMeta *meta)
{
    if (!grab())
        return false;
    return retrieve_grid_into(frame_data, frame_step,
                              mv_sum_x_out, mv_sum_y_out, mv_count_out,
                              heatmap_out, nzc_map_out, meta);
}
