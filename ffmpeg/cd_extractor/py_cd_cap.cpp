#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <numpy/arrayobject.h>

#include <cstring>
#include <cstdlib>
#include <new>

#include "cd_cap.hpp"

/* ------------------------------------------------------------------ *
 *  Python type wrapper
 * ------------------------------------------------------------------ */

typedef struct {
    PyObject_HEAD
    CDCap cap;
} CDCapObject;

static int
CDCap_init(CDCapObject *self, PyObject *args, PyObject *kwds)
{
    new (&self->cap) CDCap();
    return 0;
}

static void
CDCap_dealloc(CDCapObject *self)
{
    self->cap.release();
    self->cap.~CDCap();
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject *>(self));
}

/* ------------------------------------------------------------------ *
 *  open(path)  →  True / False
 * ------------------------------------------------------------------ */
static PyObject *
CDCap_open(CDCapObject *self, PyObject *args)
{
    const char *path;
    if (!PyArg_ParseTuple(args, "s", &path))
        Py_RETURN_FALSE;
    bool opened;
    Py_BEGIN_ALLOW_THREADS
    opened = self->cap.open(path);
    Py_END_ALLOW_THREADS
    if (opened)
        Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

/* ------------------------------------------------------------------ *
 *  set_decode_frames(bool)
 * ------------------------------------------------------------------ */
static PyObject *
CDCap_set_decode_frames(CDCapObject *self, PyObject *args)
{
    int enable = 1;
    if (!PyArg_ParseTuple(args, "p", &enable))
        Py_RETURN_NONE;
    self->cap.set_decode_frames(enable != 0);
    Py_RETURN_NONE;
}

static PyObject *
CDCap_set_selective_decode(CDCapObject *self, PyObject *args)
{
    int enable = 0;
    if (!PyArg_ParseTuple(args, "p", &enable))
        Py_RETURN_NONE;
    self->cap.set_selective_decode(enable != 0);
    Py_RETURN_NONE;
}

static PyObject *
CDCap_set_decision_pipe(CDCapObject *self, PyObject *args)
{
    const char *path = "";
    if (!PyArg_ParseTuple(args, "s", &path))
        Py_RETURN_NONE;
    self->cap.set_decision_pipe(path);
    Py_RETURN_NONE;
}

static PyObject *
CDCap_set_wait_for_masks(CDCapObject *self, PyObject *args)
{
    int enable = 0;
    if (!PyArg_ParseTuple(args, "p", &enable))
        Py_RETURN_NONE;
    self->cap.set_wait_for_masks(enable != 0);
    Py_RETURN_NONE;
}

static PyObject *
CDCap_set_mask_wait_timeout_ms(CDCapObject *self, PyObject *args)
{
    int timeout_ms = 0;
    if (!PyArg_ParseTuple(args, "i", &timeout_ms))
        Py_RETURN_NONE;
    self->cap.set_mask_wait_timeout_ms(timeout_ms);
    Py_RETURN_NONE;
}

static PyObject *
CDCap_set_gop_size(CDCapObject *self, PyObject *args)
{
    int gop_size = 30;
    if (!PyArg_ParseTuple(args, "i", &gop_size))
        Py_RETURN_NONE;
    self->cap.set_gop_size(gop_size);
    Py_RETURN_NONE;
}

static PyObject *
CDCap_set_strict_temporal_stop(CDCapObject *self, PyObject *args)
{
    int enable = 0;
    if (!PyArg_ParseTuple(args, "p", &enable))
        Py_RETURN_NONE;
    self->cap.set_strict_temporal_stop(enable != 0);
    Py_RETURN_NONE;
}

static PyObject *
CDCap_set_unified_singlepass_mock_full(CDCapObject *self, PyObject *args)
{
    int enable = 0;
    if (!PyArg_ParseTuple(args, "p", &enable))
        Py_RETURN_NONE;
    self->cap.set_unified_singlepass_mock_full(enable != 0);
    Py_RETURN_NONE;
}

static PyObject *
CDCap_set_frame_threads(CDCapObject *self, PyObject *args)
{
    int enable = 0;
    if (!PyArg_ParseTuple(args, "p", &enable))
        Py_RETURN_NONE;
    self->cap.set_frame_threads(enable != 0);
    Py_RETURN_NONE;
}

static PyObject *
CDCap_get_decode_frames(CDCapObject *self, PyObject * /*ignored*/)
{
    if (self->cap.get_decode_frames())
        Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

/* ------------------------------------------------------------------ *
 *  release()
 * ------------------------------------------------------------------ */
static PyObject *
CDCap_release(CDCapObject *self, PyObject * /*ignored*/)
{
    self->cap.release();
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------------ *
 *  read()  →  (ret, frame|None, mvs, heatmap, nzc_map, meta)
 *
 *  frame   : ndarray uint8  (H, W, 3)  BGR  —  None when decode_frames=False
 *  mvs     : ndarray int32  (N, 10)         —  empty (0,10) on I-frames
 *  heatmap : ndarray uint8  (mb_h, mb_w)    —  0=skip 1=intra 2=inter
 *  nzc_map : ndarray uint16 (mb_h, mb_w)    —  NZC coefficient sum per MB
 *  meta    : tuple (frame_type:str, width, height, pkt_size,
 *                   intra_mbs, inter_mbs, skip_mbs, total_nzc,
 *                   qp_mean, qp_min, qp_max)
 * ------------------------------------------------------------------ */
static PyObject *
CDCap_read(CDCapObject *self, PyObject * /*ignored*/)
{
    uint8_t     *frame_data  = nullptr;
    int          frame_step  = 0;
    int32_t     *mvs_buf     = nullptr;
    int32_t      num_mvs     = 0;
    uint8_t     *heatmap_buf = nullptr;
    uint16_t    *nzc_buf     = nullptr;
    uint32_t    *residual_buf = nullptr;
    CDFrameMeta  meta        = {};

    bool ok;
    Py_BEGIN_ALLOW_THREADS
    ok = self->cap.read(&frame_data, &frame_step,
                        &mvs_buf,    &num_mvs,
                        &heatmap_buf, &nzc_buf,
                        &residual_buf,
                        &meta);
    Py_END_ALLOW_THREADS

    /* --- frame ndarray --- */
    PyObject *frame_nd;
    if (ok && frame_data && self->cap.get_decode_frames()) {
        /*
         * Copy the pixel buffer into a new numpy array.
         * The decoder reuses its internal buffer on the next read(),
         * so we must copy here.
         */
        npy_intp dims[3] = { meta.height, meta.width, 3 };
        frame_nd = PyArray_SimpleNew(3, dims, NPY_UINT8);
        if (!frame_nd) {
            free(mvs_buf); free(heatmap_buf); free(nzc_buf); free(residual_buf);
            return nullptr;
        }
        /* Copy row by row to handle any stride padding */
        uint8_t *dst = static_cast<uint8_t *>(
            PyArray_DATA(reinterpret_cast<PyArrayObject *>(frame_nd)));
        for (int y = 0; y < meta.height; y++)
            memcpy(dst + y * meta.width * 3,
                   frame_data + y * frame_step,
                   meta.width * 3);
    } else {
        frame_nd = Py_None;
        Py_INCREF(Py_None);
    }

    /* --- mvs ndarray (N, 10) int32 — zero-copy, numpy owns the buffer --- */
    npy_intp dims_mvs[2] = { (npy_intp)num_mvs, 10 };
    PyObject *mvs_nd;
    if (mvs_buf) {
        mvs_nd = PyArray_SimpleNewFromData(2, dims_mvs, NPY_INT32, mvs_buf);
        if (!mvs_nd) {
            free(mvs_buf); free(heatmap_buf); free(nzc_buf); free(residual_buf);
            Py_DECREF(frame_nd);
            return nullptr;
        }
        PyArray_ENABLEFLAGS(reinterpret_cast<PyArrayObject *>(mvs_nd),
                            NPY_ARRAY_OWNDATA);
    } else {
        /* Empty (0,10) array */
        npy_intp empty[2] = { 0, 10 };
        mvs_nd = PyArray_ZEROS(2, empty, NPY_INT32, 0);
        if (!mvs_nd) {
            free(heatmap_buf); free(nzc_buf); free(residual_buf);
            Py_DECREF(frame_nd);
            return nullptr;
        }
    }

    /* --- heatmap ndarray (mb_h, mb_w) uint8 --- */
    npy_intp dims_hm[2] = { meta.mb_h, meta.mb_w };
    PyObject *heatmap_nd;
    if (heatmap_buf) {
        heatmap_nd = PyArray_SimpleNewFromData(2, dims_hm, NPY_UINT8,
                                               heatmap_buf);
        if (!heatmap_nd) {
            free(heatmap_buf); free(nzc_buf); free(residual_buf);
            Py_DECREF(mvs_nd); Py_DECREF(frame_nd);
            return nullptr;
        }
        PyArray_ENABLEFLAGS(reinterpret_cast<PyArrayObject *>(heatmap_nd),
                            NPY_ARRAY_OWNDATA);
    } else {
        npy_intp empty[2] = { 0, 0 };
        heatmap_nd = PyArray_ZEROS(2, empty, NPY_UINT8, 0);
        if (!heatmap_nd) {
            free(nzc_buf); free(residual_buf);
            Py_DECREF(mvs_nd); Py_DECREF(frame_nd);
            return nullptr;
        }
    }

    /* --- nzc_map ndarray (mb_h, mb_w) uint16 --- */
    PyObject *nzc_nd;
    if (nzc_buf) {
        nzc_nd = PyArray_SimpleNewFromData(2, dims_hm, NPY_UINT16, nzc_buf);
        if (!nzc_nd) {
            free(nzc_buf); free(residual_buf);
            Py_DECREF(heatmap_nd); Py_DECREF(mvs_nd); Py_DECREF(frame_nd);
            return nullptr;
        }
        PyArray_ENABLEFLAGS(reinterpret_cast<PyArrayObject *>(nzc_nd),
                            NPY_ARRAY_OWNDATA);
    } else {
        npy_intp empty[2] = { 0, 0 };
        nzc_nd = PyArray_ZEROS(2, empty, NPY_UINT16, 0);
        if (!nzc_nd) {
            free(residual_buf);
            Py_DECREF(heatmap_nd); Py_DECREF(mvs_nd); Py_DECREF(frame_nd);
            return nullptr;
        }
    }

    /* --- residual_map ndarray (mb_h, mb_w) uint32 — per-MB L1 of dequantized
     *     luma residual coefficients (AV_FRAME_DATA_H264_RESIDUAL_ENERGY) --- */
    PyObject *residual_nd;
    if (residual_buf) {
        residual_nd = PyArray_SimpleNewFromData(2, dims_hm, NPY_UINT32, residual_buf);
        if (!residual_nd) {
            free(residual_buf);
            Py_DECREF(nzc_nd); Py_DECREF(heatmap_nd); Py_DECREF(mvs_nd); Py_DECREF(frame_nd);
            return nullptr;
        }
        PyArray_ENABLEFLAGS(reinterpret_cast<PyArrayObject *>(residual_nd),
                            NPY_ARRAY_OWNDATA);
    } else {
        npy_intp empty[2] = { 0, 0 };
        residual_nd = PyArray_ZEROS(2, empty, NPY_UINT32, 0);
        if (!residual_nd) {
            Py_DECREF(nzc_nd); Py_DECREF(heatmap_nd); Py_DECREF(mvs_nd); Py_DECREF(frame_nd);
            return nullptr;
        }
    }

    /* --- meta tuple --- */
    char ft[2] = { meta.frame_type, '\0' };
    PyObject *meta_tuple = Py_BuildValue(
        "(siiiliiidii)",
        ft,
        meta.width,
        meta.height,
        meta.pkt_size,
        meta.intra_mbs,
        meta.inter_mbs,
        meta.skip_mbs,
        (long long)meta.total_nzc,
        meta.qp_mean,
        meta.qp_min,
        meta.qp_max
    );
    if (!meta_tuple) {
        Py_DECREF(residual_nd);
        Py_DECREF(nzc_nd); Py_DECREF(heatmap_nd);
        Py_DECREF(mvs_nd); Py_DECREF(frame_nd);
        return nullptr;
    }

    /* --- final tuple --- */
    PyObject *result = Py_BuildValue(
        "(OOOOOOO)",
        ok ? Py_True : Py_False,
        frame_nd,
        mvs_nd,
        heatmap_nd,
        nzc_nd,
        residual_nd,
        meta_tuple
    );

    Py_DECREF(frame_nd);
    Py_DECREF(mvs_nd);
    Py_DECREF(heatmap_nd);
    Py_DECREF(nzc_nd);
    Py_DECREF(residual_nd);
    Py_DECREF(meta_tuple);

    return result;
}

/* ------------------------------------------------------------------ *
 *  grab()  →  True / False
 * ------------------------------------------------------------------ */
static PyObject *
CDCap_grab(CDCapObject *self, PyObject * /*ignored*/)
{
    if (self->cap.grab())
        Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

/* ------------------------------------------------------------------ *
 *  read_grid()  →  (ret, frame|None, mv_sum_x, mv_sum_y, mv_count,
 *                   heatmap, nzc_map, meta)
 * ------------------------------------------------------------------ */
static PyObject *
CDCap_read_grid(CDCapObject *self, PyObject * /*ignored*/)
{
        uint8_t     *frame_data  = nullptr;
        int          frame_step  = 0;
        float       *mv_sum_x    = nullptr;
        float       *mv_sum_y    = nullptr;
        float       *mv_count    = nullptr;
        uint8_t     *heatmap_buf = nullptr;
        uint16_t    *nzc_buf     = nullptr;
        CDFrameMeta  meta        = {};

        const bool ok = self->cap.read_grid(
                &frame_data, &frame_step,
                &mv_sum_x, &mv_sum_y, &mv_count,
                &heatmap_buf, &nzc_buf, &meta);

        PyObject *frame_nd;
        if (ok && frame_data && self->cap.get_decode_frames()) {
                npy_intp dims[3] = { meta.height, meta.width, 3 };
                frame_nd = PyArray_SimpleNew(3, dims, NPY_UINT8);
                if (!frame_nd) {
                        free(mv_sum_x); free(mv_sum_y); free(mv_count);
                        free(heatmap_buf); free(nzc_buf);
                        return nullptr;
                }
                uint8_t *dst = static_cast<uint8_t *>(
                        PyArray_DATA(reinterpret_cast<PyArrayObject *>(frame_nd)));
                for (int y = 0; y < meta.height; y++)
                        memcpy(dst + y * meta.width * 3,
                                     frame_data + y * frame_step, meta.width * 3);
        } else {
                frame_nd = Py_None;
                Py_INCREF(Py_None);
        }

        npy_intp dims_grid[2] = { meta.mb_h, meta.mb_w };

#define MAKE_FLOAT_GRID(ptr, out_var)                                         \
        PyObject *out_var;                                                        \
        if (ptr) {                                                                \
                out_var = PyArray_SimpleNewFromData(2, dims_grid, NPY_FLOAT, ptr);   \
                if (!out_var) { free(ptr); free(heatmap_buf); free(nzc_buf);         \
                                                Py_DECREF(frame_nd); return nullptr; }               \
                PyArray_ENABLEFLAGS(reinterpret_cast<PyArrayObject *>(out_var),      \
                                                        NPY_ARRAY_OWNDATA);                              \
        } else {                                                                  \
                out_var = PyArray_ZEROS(2, dims_grid, NPY_FLOAT, 0);                \
        }

        MAKE_FLOAT_GRID(mv_sum_x, sx_nd)
        MAKE_FLOAT_GRID(mv_sum_y, sy_nd)
        MAKE_FLOAT_GRID(mv_count, sc_nd)
#undef MAKE_FLOAT_GRID

        PyObject *heatmap_nd;
        if (heatmap_buf) {
                heatmap_nd = PyArray_SimpleNewFromData(2, dims_grid, NPY_UINT8, heatmap_buf);
                if (!heatmap_nd) { free(heatmap_buf); free(nzc_buf);
                                                     Py_DECREF(sc_nd); Py_DECREF(sy_nd); Py_DECREF(sx_nd); Py_DECREF(frame_nd); return nullptr; }
                PyArray_ENABLEFLAGS(reinterpret_cast<PyArrayObject *>(heatmap_nd), NPY_ARRAY_OWNDATA);
        } else {
                heatmap_nd = PyArray_ZEROS(2, dims_grid, NPY_UINT8, 0);
        }

        PyObject *nzc_nd;
        if (nzc_buf) {
                nzc_nd = PyArray_SimpleNewFromData(2, dims_grid, NPY_UINT16, nzc_buf);
                if (!nzc_nd) { free(nzc_buf);
                                             Py_DECREF(heatmap_nd); Py_DECREF(sc_nd); Py_DECREF(sy_nd); Py_DECREF(sx_nd); Py_DECREF(frame_nd); return nullptr; }
                PyArray_ENABLEFLAGS(reinterpret_cast<PyArrayObject *>(nzc_nd), NPY_ARRAY_OWNDATA);
        } else {
                nzc_nd = PyArray_ZEROS(2, dims_grid, NPY_UINT16, 0);
        }

        char ft[2] = { meta.frame_type, '\0' };
        PyObject *meta_tuple = Py_BuildValue(
                "(siiiliiidii)", ft,
                meta.width, meta.height, meta.pkt_size,
                meta.intra_mbs, meta.inter_mbs, meta.skip_mbs,
                (long long)meta.total_nzc, meta.qp_mean, meta.qp_min, meta.qp_max);
        if (!meta_tuple) {
                Py_DECREF(nzc_nd); Py_DECREF(heatmap_nd); Py_DECREF(sc_nd);
                Py_DECREF(sy_nd); Py_DECREF(sx_nd); Py_DECREF(frame_nd);
                return nullptr;
        }

        PyObject *result = Py_BuildValue("(OOOOOOOO)",
                ok ? Py_True : Py_False,
                frame_nd, sx_nd, sy_nd, sc_nd, heatmap_nd, nzc_nd, meta_tuple);

        Py_DECREF(frame_nd); Py_DECREF(sx_nd); Py_DECREF(sy_nd); Py_DECREF(sc_nd);
        Py_DECREF(heatmap_nd); Py_DECREF(nzc_nd); Py_DECREF(meta_tuple);
        return result;
}

    /* ------------------------------------------------------------------ *
     *  read_grid_into(sx, sy, sc, heatmap, nzc_map) -> (ret, frame|None, meta)
     *
     *  All arrays must be writable C-contiguous and shaped (mb_h, mb_w).
     * ------------------------------------------------------------------ */
    static PyObject *
    CDCap_read_grid_into(CDCapObject *self, PyObject *args)
    {
        PyObject *sx_obj = nullptr;
        PyObject *sy_obj = nullptr;
        PyObject *sc_obj = nullptr;
        PyObject *hm_obj = nullptr;
        PyObject *nzc_obj = nullptr;
        if (!PyArg_ParseTuple(args, "OOOOO", &sx_obj, &sy_obj, &sc_obj, &hm_obj, &nzc_obj))
            return nullptr;

        if (!PyArray_Check(sx_obj) || !PyArray_Check(sy_obj) || !PyArray_Check(sc_obj) ||
            !PyArray_Check(hm_obj) || !PyArray_Check(nzc_obj)) {
            PyErr_SetString(PyExc_TypeError, "read_grid_into expects numpy arrays");
            return nullptr;
        }

        auto *sx_arr = reinterpret_cast<PyArrayObject *>(sx_obj);
        auto *sy_arr = reinterpret_cast<PyArrayObject *>(sy_obj);
        auto *sc_arr = reinterpret_cast<PyArrayObject *>(sc_obj);
        auto *hm_arr = reinterpret_cast<PyArrayObject *>(hm_obj);
        auto *nzc_arr = reinterpret_cast<PyArrayObject *>(nzc_obj);

        auto check_arr = [](PyArrayObject *arr, int typenum, const char *name) -> bool {
            if (PyArray_TYPE(arr) != typenum) {
                PyErr_Format(PyExc_TypeError, "%s has wrong dtype", name);
                return false;
            }
            if (PyArray_NDIM(arr) != 2) {
                PyErr_Format(PyExc_ValueError, "%s must be 2D", name);
                return false;
            }
            if (!PyArray_ISCARRAY(arr)) {
                PyErr_Format(PyExc_ValueError, "%s must be C-contiguous and writable", name);
                return false;
            }
            return true;
        };

        if (!check_arr(sx_arr, NPY_FLOAT, "sx") ||
            !check_arr(sy_arr, NPY_FLOAT, "sy") ||
            !check_arr(sc_arr, NPY_FLOAT, "sc") ||
            !check_arr(hm_arr, NPY_UINT8, "heatmap") ||
            !check_arr(nzc_arr, NPY_UINT16, "nzc_map")) {
            return nullptr;
        }

        const npy_intp h = PyArray_DIMS(sx_arr)[0];
        const npy_intp w = PyArray_DIMS(sx_arr)[1];
        auto same_shape = [h, w](PyArrayObject *arr) {
            return PyArray_DIMS(arr)[0] == h && PyArray_DIMS(arr)[1] == w;
        };
        if (!same_shape(sy_arr) || !same_shape(sc_arr) ||
            !same_shape(hm_arr) || !same_shape(nzc_arr)) {
            PyErr_SetString(PyExc_ValueError, "all arrays must have same shape");
            return nullptr;
        }

        uint8_t     *frame_data  = nullptr;
        int          frame_step  = 0;
        CDFrameMeta  meta        = {};

        const bool ok = self->cap.read_grid_into(
            &frame_data, &frame_step,
            static_cast<float *>(PyArray_DATA(sx_arr)),
            static_cast<float *>(PyArray_DATA(sy_arr)),
            static_cast<float *>(PyArray_DATA(sc_arr)),
            static_cast<uint8_t *>(PyArray_DATA(hm_arr)),
            static_cast<uint16_t *>(PyArray_DATA(nzc_arr)),
            &meta);

        if (ok && (meta.mb_h != (int)h || meta.mb_w != (int)w)) {
            PyErr_Format(PyExc_ValueError,
                     "array shape (%ld,%ld) does not match frame grid (%d,%d)",
                     (long)h, (long)w, meta.mb_h, meta.mb_w);
            return nullptr;
        }

        PyObject *frame_nd;
        if (ok && frame_data && self->cap.get_decode_frames()) {
            npy_intp dims[3] = { meta.height, meta.width, 3 };
            frame_nd = PyArray_SimpleNew(3, dims, NPY_UINT8);
            if (!frame_nd)
                return nullptr;
            uint8_t *dst = static_cast<uint8_t *>(
                PyArray_DATA(reinterpret_cast<PyArrayObject *>(frame_nd)));
            for (int y = 0; y < meta.height; y++)
                memcpy(dst + y * meta.width * 3,
                         frame_data + y * frame_step, meta.width * 3);
        } else {
            frame_nd = Py_None;
            Py_INCREF(Py_None);
        }

        char ft[2] = { meta.frame_type, '\0' };
        PyObject *meta_tuple = Py_BuildValue(
            "(siiiliiidii)", ft,
            meta.width, meta.height, meta.pkt_size,
            meta.intra_mbs, meta.inter_mbs, meta.skip_mbs,
            (long long)meta.total_nzc, meta.qp_mean, meta.qp_min, meta.qp_max);
        if (!meta_tuple) {
            Py_DECREF(frame_nd);
            return nullptr;
        }

        PyObject *result = Py_BuildValue("(OOO)", ok ? Py_True : Py_False, frame_nd, meta_tuple);
        Py_DECREF(frame_nd);
        Py_DECREF(meta_tuple);
        return result;
    }

/* ------------------------------------------------------------------ *
 *  Method table
 * ------------------------------------------------------------------ */
static PyMethodDef CDCap_methods[] = {
        { "open",              (PyCFunction)CDCap_open,              METH_VARARGS,
            "open(path) -> bool" },
        { "read",              (PyCFunction)CDCap_read,              METH_NOARGS,
            "read() -> (ret, frame, mvs, heatmap, nzc_map, meta)" },
        { "read_grid",         (PyCFunction)CDCap_read_grid,         METH_NOARGS,
            "read_grid() -> (ret, frame, mv_sum_x, mv_sum_y, mv_count, heatmap, nzc_map, meta)" },
        { "read_grid_into",    (PyCFunction)CDCap_read_grid_into,    METH_VARARGS,
            "read_grid_into(sx,sy,sc,heatmap,nzc_map) -> (ret, frame, meta)" },
        { "grab",              (PyCFunction)CDCap_grab,              METH_NOARGS,
            "grab() -> bool" },
        { "release",           (PyCFunction)CDCap_release,           METH_NOARGS,
            "release()" },
        { "set_decode_frames", (PyCFunction)CDCap_set_decode_frames, METH_VARARGS,
            "set_decode_frames(bool)" },
        { "set_selective_decode", (PyCFunction)CDCap_set_selective_decode, METH_VARARGS,
            "set_selective_decode(bool)" },
        { "set_decision_pipe", (PyCFunction)CDCap_set_decision_pipe, METH_VARARGS,
            "set_decision_pipe(path)" },
        { "set_wait_for_masks", (PyCFunction)CDCap_set_wait_for_masks, METH_VARARGS,
            "set_wait_for_masks(bool)" },
        { "set_mask_wait_timeout_ms", (PyCFunction)CDCap_set_mask_wait_timeout_ms, METH_VARARGS,
            "set_mask_wait_timeout_ms(int)" },
        { "set_gop_size", (PyCFunction)CDCap_set_gop_size, METH_VARARGS,
            "set_gop_size(int)" },
        { "set_strict_temporal_stop", (PyCFunction)CDCap_set_strict_temporal_stop, METH_VARARGS,
            "set_strict_temporal_stop(bool)" },
        { "set_unified_singlepass_mock_full", (PyCFunction)CDCap_set_unified_singlepass_mock_full, METH_VARARGS,
            "set_unified_singlepass_mock_full(bool)" },
        { "set_frame_threads", (PyCFunction)CDCap_set_frame_threads, METH_VARARGS,
            "set_frame_threads(bool)" },
        { nullptr }
};

static PyGetSetDef CDCap_getset[] = {
    { "decode_frames",
      (getter)CDCap_get_decode_frames, nullptr,
      "True if BGR frames are decoded; False for CD-signals-only.", nullptr },
    { nullptr }
};

/* ------------------------------------------------------------------ *
 *  Type object
 * ------------------------------------------------------------------ */
static PyTypeObject CDCapType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name      = "cdcap.CDCap",
    .tp_basicsize = sizeof(CDCapObject),
    .tp_dealloc   = (destructor)CDCap_dealloc,
    .tp_flags     = Py_TPFLAGS_DEFAULT,
    .tp_doc       = "H.264 compressed-domain video capture.",
    .tp_methods   = CDCap_methods,
    .tp_getset    = CDCap_getset,
    .tp_init      = (initproc)CDCap_init,
    .tp_new       = PyType_GenericNew,
};

/* ------------------------------------------------------------------ *
 *  Module
 * ------------------------------------------------------------------ */
static PyModuleDef cdcapmodule = {
    PyModuleDef_HEAD_INIT,
    .m_name = "cdcap",
    .m_doc  = "H.264 compressed-domain extractor — in-process, no subprocess.",
    .m_size = -1,
};

PyMODINIT_FUNC
PyInit_cdcap(void)
{
    import_array();   /* initialise numpy C-API */

    if (PyType_Ready(&CDCapType) < 0)
        return nullptr;

    PyObject *m = PyModule_Create(&cdcapmodule);
    if (!m)
        return nullptr;

    Py_INCREF(&CDCapType);
    if (PyModule_AddObject(m, "CDCap",
                           reinterpret_cast<PyObject *>(&CDCapType)) < 0) {
        Py_DECREF(&CDCapType);
        Py_DECREF(m);
        return nullptr;
    }
    return m;
}
