// Fixed-size X4 patch voting and non-quantized bilinear sampling.
// Use the Python buffer protocol so the extension needs no NumPy build headers.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { WIDTH = 30, HEIGHT = 540, PATCH = 8, STRIDE = 3,
       COLS = 1 + (WIDTH - PATCH) / STRIDE, ROWS = 1 + (HEIGHT - PATCH) / STRIDE };

static int get_array(PyObject *obj, Py_buffer *buf, const char *format, int ndim) {
    if (PyObject_GetBuffer(obj, buf, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) return 0;
    if (buf->ndim != ndim || strcmp(buf->format, format) ||
        (*format == 'f' && ((uintptr_t)buf->buf % sizeof(float) || buf->itemsize != sizeof(float)))) {
        PyErr_SetString(PyExc_ValueError, "invalid DIS array type or rank");
        return 0;
    }
    return 1;
}

static inline float clip(float x, float limit) {
    return !(x > 0) ? 0 : x < limit ? x : limit;
}

static void vote(const unsigned char *a, const unsigned char *b, const float *sx,
                 const float *sy, float *out) {
    for (int y = 0; y < HEIGHT; y++) {
        int r0 = y < PATCH ? 0 : (y - PATCH) / STRIDE + 1;
        int r1 = y / STRIDE < ROWS ? y / STRIDE : ROWS - 1;
        if (r0 > r1) r0 = r1;
        for (int x = 0; x < WIDTH; x++) {
            int c0 = x < PATCH ? 0 : (x - PATCH) / STRIDE + 1;
            int c1 = x / STRIDE < COLS ? x / STRIDE : COLS - 1;
            if (c0 > c1) c0 = c1;
            float sum = 0, dx = 0, dy = 0;
            for (int r = r0; r <= r1; r++) {
                for (int i = r * COLS + c0; i <= r * COLS + c1; i++) {
                    float u = clip(x + sx[i], WIDTH - 1.001f);
                    float v = clip(y + sy[i], HEIGHT - 1.001f);
                    int k = (int)v * WIDTH + (int)u;
                    float f = u - (int)u, g = v - (int)v;
                    float lum = b[k+WIDTH]*(g*(1-f)) + b[k+WIDTH+1]*(f*g)
                              + b[k+1]*(f*(1-g)) + b[k]*((1-f)*(1-g));
                    float delta = fabsf(lum - a[y*WIDTH + x]);
                    float weight = delta > 1 ? 1/delta : 1;
                    sum += weight;
                    dx += weight * sx[i];
                    dy += weight * sy[i];
                }
            }
            *out++ = dx / sum;
            *out++ = dy / sum;
        }
    }
}

static PyObject *dense(PyObject *self, PyObject *args) {
    PyObject *obj[4], *result = NULL;
    Py_buffer v[4] = {0};
    if (!PyArg_ParseTuple(args, "OOOO", obj, obj+1, obj+2, obj+3)) return NULL;
    for (int i = 0; i < 4; i++) {
        if (!get_array(obj[i], &v[i], i < 2 ? "B" : "f", 2)) goto done;
        if (v[i].shape[0] != (i < 2 ? HEIGHT : ROWS) || v[i].shape[1] != (i < 2 ? WIDTH : COLS)) {
            PyErr_SetString(PyExc_ValueError, "unexpected DIS belt or patch grid dimensions");
            goto done;
        }
    }
    result = PyBytes_FromStringAndSize(NULL, 2 * WIDTH * HEIGHT * sizeof(float));
    if (result) {
        float *out = (float *)PyBytes_AS_STRING(result);
        Py_BEGIN_ALLOW_THREADS
        vote(v[0].buf, v[1].buf, v[2].buf, v[3].buf, out);
        Py_END_ALLOW_THREADS
    }
done:
    for (int i = 0; i < 4; i++) PyBuffer_Release(&v[i]);
    return result;
}

static PyObject *sample(PyObject *self, PyObject *args) {
    PyObject *src, *points, *result = NULL;
    Py_buffer s = {0}, p = {0};
    int check;
    if (!PyArg_ParseTuple(args, "OOp", &src, &points, &check)) return NULL;
    if (!get_array(src, &s, "f", 3) || !get_array(points, &p, "f", 2)) goto done;
    Py_ssize_t h = s.shape[0], w = s.shape[1], ch = s.shape[2], n = p.shape[0];
    if (w < 1 || h < 1 || w > 100000 || h > 100000 || (ch != 1 && ch != 2) || p.shape[1] != 2) {
        PyErr_SetString(PyExc_ValueError, "unexpected DIS map dimensions");
        goto done;
    }
    result = PyBytes_FromStringAndSize(NULL, n * ch * sizeof(float));
    if (result) {
        const float *xy = p.buf, *base = s.buf;
        float *out = (float *)PyBytes_AS_STRING(result);
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t i = 0; i < n; i++, xy += 2) {
            float u = clip(xy[0], w-1), v = clip(xy[1], h-1);
            Py_ssize_t x = (int)u, y = (int)v;
            float f = u-x, g = v-y;
            const float *a = base + (y*w+x)*ch;
            const float *b = a + (x+1 < w ? ch : 0);
            const float *c = a + (y+1 < h ? w*ch : 0);
            const float *d = c + (b-a);
            int bad = check && (*a < 1e-8f || *b < 1e-8f || *c < 1e-8f || *d < 1e-8f);
            for (int k = 0; k < ch; k++)
                *out++ = bad ? 0 : (1-g)*((1-f)*a[k] + f*b[k]) + g*((1-f)*c[k] + f*d[k]);
        }
        Py_END_ALLOW_THREADS
    }
done:
    PyBuffer_Release(&p);
    PyBuffer_Release(&s);
    return result;
}

static PyMethodDef methods[] = {
    {"dense", dense, METH_VARARGS, "Densify a half-resolution X4 grid."},
    {"sample", sample, METH_VARARGS, "Bilinear samples, optionally rejecting invalid support."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_dis_native", NULL, -1, methods};
PyMODINIT_FUNC PyInit__dis_native(void) { return PyModule_Create(&module); }
