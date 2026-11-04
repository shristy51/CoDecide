#pragma once

#include <cstdint>
#include <string>
#include <thread>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/frame.h>
#include <libavutil/motion_vector.h>
#include <libavutil/opt.h>
#include <libavutil/video_enc_params.h>
#include <libswscale/swscale.h>
}

/*
 * Per-frame compressed-domain metadata returned to Python.
 * All counts/values are filled by retrieve() every call.
 */
struct CDFrameMeta {
    char     frame_type;   /* 'I', 'P', 'B', '?' */
    int      width;
    int      height;
    int      pkt_size;
    int      intra_mbs;
    int      inter_mbs;
    int      skip_mbs;
    long long total_nzc;
    double   qp_mean;
    int      qp_min;
    int      qp_max;
    int      mb_w;         /* macroblock grid width  */
    int      mb_h;         /* macroblock grid height */
};

/*
 * CDCap — single-pass H.264 compressed-domain extractor.
 *
 * On each read() call returns:
 *   - decoded BGR frame (or NULL when decode_frames == false)
 *   - motion vectors as a flat int32 array of shape (N, 10)
 *   - heatmap as a flat uint8  array of shape (mb_h * mb_w):
 *       0 = skip/direct, 1 = intra, 2 = inter
 *   - nzc_map as a flat uint16 array of shape (mb_h * mb_w):
 *       sum of 48 NZC coefficients per macroblock
 *   - CDFrameMeta struct with scalar frame statistics
 *
 * Memory ownership:
 *   - frame buffer: owned by CDCap, reused across calls; caller must copy
 *     if it needs to outlive the next read().
 *   - mvs, heatmap, nzc_map: malloc()'d fresh each call by retrieve();
 *     caller takes ownership and must free() them (or wrap in numpy with
 *     NPY_ARRAY_OWNDATA so numpy frees them).
 */
class CDCap {
public:
    CDCap();
    ~CDCap();

    /*
     * Open a video file.  Must be called before read()/grab()/retrieve().
     * Returns true on success.
     */
    bool open(const char *path);

    /*
     * Control whether pixel data (BGR frame) is decoded and returned.
     * When false the FFmpeg decoder skips pixel reconstruction
     * (extract_only=1) and sws_scale is not called.  All CD side data
     * (MVs, MB types, NZC, QP) is still extracted.
     * Must be called before open() to take effect on decoder initialisation.
     */
    void set_decode_frames(bool enable);
    bool get_decode_frames() const;

    /*
     * Optional selective-decode controls for single-pass shared decoder mode.
     * Must be configured before open().
     */
    void set_selective_decode(bool enable);
    bool get_selective_decode() const;
    void set_decision_pipe(const char *path);
    const char *get_decision_pipe() const;
    void set_wait_for_masks(bool enable);
    bool get_wait_for_masks() const;
    void set_mask_wait_timeout_ms(int timeout_ms);
    int get_mask_wait_timeout_ms() const;
    void set_gop_size(int gop_size);
    int get_gop_size() const;
    void set_strict_temporal_stop(bool enable);
    bool get_strict_temporal_stop() const;
    void set_unified_singlepass_mock_full(bool enable);
    bool get_unified_singlepass_mock_full() const;

    /*
     * Enable frame-level threading for the non-selective extract/decode path.
     * Frame threading parallelises across frames (unlike slice threading, which
     * is a no-op on single-slice streams) but is only correct for the CD side
     * data that is maintained per-thread-context; residual_energy diverges under
     * frame threading and is disabled when this is on. Ignored when selective
     * decode is enabled (the decision FIFO requires a single context).
     * Must be set before open().
     */
    void set_frame_threads(bool enable);
    bool get_frame_threads() const;

    /*
     * Grab the next decodable packet from the stream and send it to the
     * decoder.  Returns false at EOF or on unrecoverable error.
     */
    bool grab();

    /*
     * Retrieve the frame that was grabbed.  Fills all output pointers.
     *
     * frame_data  — pointer to BGR24 pixel buffer (NULL when !decode_frames)
     * frame_step  — row stride in bytes
     * mvs_out     — malloc'd int32 array, shape (num_mvs, 10); caller owns
     * num_mvs     — number of motion vectors
     * heatmap_out — malloc'd uint8  array, shape (mb_h * mb_w); caller owns
     * nzc_map_out — malloc'd uint16 array, shape (mb_h * mb_w); caller owns
     * meta        — filled in-place
     *
     * Returns false if no decoded frame is available yet (decoder is
     * buffering) or on error.
     */
    bool retrieve(uint8_t       **frame_data,
                  int            *frame_step,
                  int32_t       **mvs_out,
                  int32_t        *num_mvs,
                  uint8_t       **heatmap_out,
                  uint16_t      **nzc_map_out,
                  uint32_t      **residual_map_out,
                  CDFrameMeta    *meta);

    /* Convenience: grab() then retrieve(). */
    bool read(uint8_t       **frame_data,
              int            *frame_step,
              int32_t       **mvs_out,
              int32_t        *num_mvs,
              uint8_t       **heatmap_out,
              uint16_t      **nzc_map_out,
              uint32_t      **residual_map_out,
              CDFrameMeta    *meta);

    /*
     * retrieve_grid() — like retrieve() but rasterizes MVs into 2D grids
     * in C++ instead of returning raw MV vectors.
     *
     * mv_sum_x_out — malloc'd float32 array, shape (mb_h * mb_w); caller owns
     *                sum of motion_x values per MB cell
     * mv_sum_y_out — malloc'd float32 array, shape (mb_h * mb_w); caller owns
     *                sum of motion_y values per MB cell
     * mv_count_out — malloc'd float32 array, shape (mb_h * mb_w); caller owns
     *                number of MVs accumulated per MB cell
     *
     * No raw MV buffer is allocated — saves ~60KB/frame of malloc+copy.
     */
    bool retrieve_grid(uint8_t       **frame_data,
                       int            *frame_step,
                       float         **mv_sum_x_out,
                       float         **mv_sum_y_out,
                       float         **mv_count_out,
                       uint8_t       **heatmap_out,
                       uint16_t      **nzc_map_out,
                       CDFrameMeta    *meta);

    /*
     * retrieve_grid_into() — like retrieve_grid() but writes into caller
     * buffers instead of allocating per-frame arrays.
     *
     * All grid buffers must be pre-allocated with size mb_h * mb_w.
     */
    bool retrieve_grid_into(uint8_t       **frame_data,
                            int            *frame_step,
                            float          *mv_sum_x_out,
                            float          *mv_sum_y_out,
                            float          *mv_count_out,
                            uint8_t        *heatmap_out,
                            uint16_t       *nzc_map_out,
                            CDFrameMeta    *meta);

    /* Convenience: grab() then retrieve_grid(). */
    bool read_grid(uint8_t       **frame_data,
                   int            *frame_step,
                   float         **mv_sum_x_out,
                   float         **mv_sum_y_out,
                   float         **mv_count_out,
                   uint8_t       **heatmap_out,
                   uint16_t      **nzc_map_out,
                   CDFrameMeta    *meta);

    /* Convenience: grab() then retrieve_grid_into(). */
    bool read_grid_into(uint8_t       **frame_data,
                        int            *frame_step,
                        float          *mv_sum_x_out,
                        float          *mv_sum_y_out,
                        float          *mv_count_out,
                        uint8_t        *heatmap_out,
                        uint16_t       *nzc_map_out,
                        CDFrameMeta    *meta);

    /* Release all FFmpeg resources.  Safe to call multiple times. */
    void release();

    /* Packet-level metadata, valid after grab(). */
    int      packet_size;
    int64_t  packet_pts;

private:
    bool            decode_frames_;
    bool            selective_decode_;
    std::string     decision_pipe_;
    bool            wait_for_masks_;
    int             mask_wait_timeout_ms_;
    int             gop_size_;
    bool            strict_temporal_stop_;
    bool            unified_singlepass_mock_full_;
    bool            frame_threads_;
    bool            is_hevc_;

    AVFormatContext *fmt_ctx_;
    AVCodecContext  *dec_ctx_;
    AVStream        *video_stream_;
    int              video_stream_idx_;

    AVPacket        *pkt_;
    AVFrame         *frame_;

    /* BGR output buffer — reused across retrieve() calls. */
    AVFrame         *bgr_frame_;
    SwsContext      *sws_ctx_;

    /* Drain the decoder for one decoded frame.  Returns true when a frame
     * was received and stored in frame_. */
    bool receive_frame_();

    /* Build heatmap and nzc_map from side data in frame_. */
    void build_mb_arrays_(uint8_t  **heatmap_out,
                          uint16_t **nzc_map_out,
                          int        mb_n,
                          CDFrameMeta *meta);

    /* Fill caller-provided heatmap/nzc arrays from frame_ side data. */
    void build_mb_arrays_into_(uint8_t   *heatmap_out,
                               uint16_t  *nzc_map_out,
                               int        mb_n,
                               CDFrameMeta *meta);

    /* Extract MVs from side data in frame_. */
    void extract_mvs_(int32_t **mvs_out, int32_t *num_mvs);

    /* Extract per-MB residual energy (AV_FRAME_DATA_H264_RESIDUAL_ENERGY) into
     * a malloc'd uint32 array of mb_n elements (zero-filled when absent). */
    void extract_residual_map_(uint32_t **residual_out, int mb_n);

    /* Rasterize MVs directly into pre-allocated float grids (mb_h*mb_w each).
     * Avoids per-frame malloc and 60KB copy. */
    void rasterize_mvs_(float *mv_sum_x, float *mv_sum_y, float *mv_count,
                        int mb_w, int mb_h);

    /* Extract QP statistics from VIDEO_ENC_PARAMS side data. */
    void extract_qp_(CDFrameMeta *meta);
};
