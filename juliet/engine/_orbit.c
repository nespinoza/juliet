/*
 * The orbits, in C: the same formulas as in _numpy.py, which is the version to read first. It has the conventions, the
 * references and the meaning of every quantity.
 *
 * _c.py is what calls this. It checks the parameters and prepares the arrays, so here they are taken as valid: only the
 * sizes of the arrays are checked, so that nothing is read or written outside of them.
 *
 * How it is written:
 *
 * - Times are handled in blocks of BLOCK, and every loop of a block has always BLOCK steps, no branches and no calls to
 *   the mathematical library. That is what lets compilers use the vector instructions of any processor. The last block is
 *   filled up with zeros. So each time goes through the same instructions whatever other times are with it, and gives the
 *   same number, down to the last bit.
 * - Because of that, there are a sine, a cosine, a cube root and a rounding of our own.
 * - Divisions are slow, so constants multiply: x * (1. / 6.) and not x / 6.
 * - It has no state and uses no threads.
 * - Arrays come through Python's buffer protocol, so this doesn't need the headers of NumPy.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef __FAST_MATH__
#error "The rounding and the handling of NaN need the standard arithmetic: don't compile this with -ffast-math."
#endif

#define BLOCK 32
#define EACH(i) for (int i = 0; i < BLOCK; i++)

static const double PI = 3.14159265358979323846, TWO_PI = 6.28318530717958647693;

/* What separations gives where the planet doesn't cover the star nor is covered by it. */
static const double FAR_AWAY = 100.;

/* ------------------------------------------------ Mathematical functions ------------------------------------------------ */

/* The closest whole number, or x itself if it isn't finite. */
static inline double nearest(double x)
{
    /* Numbers from 2^52 on have no decimals. So adding it rounds to a whole number, and the processor does it exactly: */
    const double limit = 4503599627370496.;
    double size = fabs(x), whole = copysign((size + limit) - limit, x);
    return size < limit ? whole : x;
}

/* An angle without its whole turns: between -pi and pi, or a rounding error away. Infinity gives NaN. */
static inline double without_turns(double x)
{
    return x - TWO_PI * nearest(x / TWO_PI);
}

/* sin(x) and cos(x), for x between 0 and pi, or a rounding error away. */
static inline void sine_and_cosine(double x, double *s, double *c)
{
    /* The closest multiple of pi/2 is subtracted (0, 1 or 2 times it). pi/2 is split in two so that this has no rounding
       error: the first part has few enough digits. What is left, y, is between -pi/4 and pi/4: */
    double once = x > 0.25 * PI ? 1. : 0., twice = x > 0.75 * PI ? 1. : 0., quarters = once + twice;
    double y = (x - quarters * 1.57079632673412561417) - quarters * 6.07710050650619224932e-11, z = y * y;
    /* Taylor series. The first terms left out are below 1e-17: */
    double p = z * (-1. / 6. + z * (1. / 120. + z * (-1. / 5040. + z * (1. / 362880. + z * (-1. / 39916800.
               + z * (1. / 6227020800. + z * (-1. / 1307674368000. + z * (1. / 355687428096000.))))))));
    double q = z * (-1. / 2. + z * (1. / 24. + z * (-1. / 720. + z * (1. / 40320. + z * (-1. / 3628800.
               + z * (1. / 479001600. + z * (-1. / 87178291200. + z * (1. / 20922789888000.))))))));
    double siny = y + y * p, cosy = 1. + q;
    /* sin(y + pi/2) = cos(y), and so on: */
    double s_once = quarters == 1. ? cosy : siny, c_once = quarters == 1. ? -siny : cosy;
    *s = quarters == 2. ? -siny : s_once;
    *c = quarters == 2. ? -cosy : c_once;
}

/* The cube root of a positive number, between about 1e-37 and 1e38. */
static inline double cube_root(double x)
{
    /* The bits of a float are roughly its logarithm. A third of them, plus a constant, is a number within 4% of the cube
       root. Each of Halley's steps then triples the number of digits: */
    float start = (float)x;
    int32_t bits;
    memcpy(&bits, &start, sizeof bits);
    bits = (int32_t)((float)bits * (1.f / 3.f)) + 709921077;
    memcpy(&start, &bits, sizeof bits);
    double y = start, cube = y * y * y;
    y = y * (cube + 2. * x) / (2. * cube + x);
    cube = y * y * y;
    return y * (cube + 2. * x) / (2. * cube + x);
}

/* ---------------------------------------------------- Kepler's equation ---------------------------------------------------- */

/* sin(E) and cos(E) for mean anomalies M between -pi and pi, or a rounding error away from them. */
static void solve(const double *restrict M, double ecc, double *restrict sinE, double *restrict cosE)
{
    if (ecc == 0.) {
        EACH(i) {
            double s, c;
            sine_and_cosine(fabs(M[i]), &s, &c);
            sinE[i] = copysign(s, M[i]);
            cosE[i] = c;
        }
        return;
    }
    const double rest = 1. - ecc, A = 3. * PI / (PI - 6. / PI), B = 1.6 / ((PI - 6. / PI) * (1. + ecc));
    EACH(i) {
        /* The starting point of Markley (1995), with his names: */
        double m = fabs(M[i]), alpha = A + B * (PI - m), d = 3. * rest + alpha * ecc;
        double r = (3. * alpha * d * (d - rest) + m * m) * m, q = 2. * alpha * d * rest - m * m;
        double w = cube_root(r + sqrt(q * q * q + r * r));
        w = w * w;
        double E = (2. * r * w / (w * w + w * q + q * q) + m) / d;
        /* One Householder step of third order: */
        double s, c;
        sine_and_cosine(E, &s, &c);
        double f = ecc * (E - s) + rest * E - m, f1 = 1. - ecc * c, f2 = ecc * s, f3 = ecc * c;
        double step = -f * (f1 * f1 - 0.5 * f * f2) / (f1 * (f1 * f1 - f * f2) + f * f * f3 * (1. / 6.));
        /* sin(E + step) and cos(E + step). The step is below 0.001, so its series are short: */
        double z = step * step;
        double sin_step = step * (1. + z * (-1. / 6. + z * (1. / 120.)));
        double cos_step_1 = z * (-0.5 + z * (1. / 24. + z * (-1. / 720.)));
        sinE[i] = copysign(s + (s * cos_step_1 + c * sin_step), M[i]);
        cosE[i] = c + (c * cos_step_1 - s * sin_step);
    }
}

/* The mean anomaly at a true anomaly f, on its same orbit: if f grows by 2 pi, so does it. */
static double mean_anomaly(double f, double ecc)
{
    double E = atan2(sqrt(1. - ecc * ecc) * sin(f), ecc + cos(f));
    return E - ecc * sin(E) + TWO_PI * rint((f - E) / TWO_PI);
}

/* -------------------------------------------------------- The orbit -------------------------------------------------------- */

typedef struct {
    double P, t0, ecc, omega, inc, a;
    double K;                               /* Only for the radial velocity */
    double M0;                              /* Mean anomaly at t0 */
    double q, cosw, sinw, cosi, sini;       /* sqrt(1 - ecc^2), and the cosines and sines of omega and inc */
} Orbit;

static Orbit prepare(double P, double t0, double ecc, double omega, double inc, double a)
{
    Orbit o = {.P = P, .t0 = t0, .ecc = ecc, .omega = omega, .inc = inc, .a = a};
    o.M0 = mean_anomaly(PI / 2. - omega, ecc);
    o.q = sqrt(1. - ecc * ecc);
    o.cosw = cos(omega);
    o.sinw = sin(omega);
    o.cosi = cos(inc);
    o.sini = sin(inc);
    return o;
}

/* r cos(f + omega) and r sin(f + omega), in units of a. */
static inline double along_nodes(const Orbit *o, double s, double c)
{
    return (c - o->ecc) * o->cosw - o->q * s * o->sinw;
}

static inline double along_transit(const Orbit *o, double s, double c)
{
    return (c - o->ecc) * o->sinw + o->q * s * o->cosw;
}

/* What each function gives, from sin(E) and cos(E). The components go one after the other in out. */
typedef void (*Quantity)(const Orbit *restrict o, const double *restrict s, const double *restrict c,
                         double out[restrict][BLOCK]);
#define QUANTITY(name) \
    static void name(const Orbit *restrict orbit, const double *restrict s, const double *restrict c, \
                     double out[restrict][BLOCK])

QUANTITY(in_plane)
{
    const Orbit o = *orbit;
    EACH(i) {
        out[0][i] = c[i] - o.ecc;
        out[1][i] = o.q * s[i];
    }
}

QUANTITY(positions)
{
    const Orbit o = *orbit;
    EACH(i) {
        double transit = along_transit(&o, s[i], c[i]);
        out[0][i] = -o.a * along_nodes(&o, s[i], c[i]);
        out[1][i] = -o.a * o.cosi * transit;
        out[2][i] = o.a * o.sini * transit;
    }
}

/* This one and the next call the mathematical library, because of the arctangent. */
QUANTITY(direction_of_motion)
{
    const Orbit o = *orbit;
    double x[BLOCK], y[BLOCK];
    EACH(i) {
        double r = 1. - o.ecc * c[i];
        x[i] = along_transit(&o, s[i], c[i]) / r + o.ecc * o.sinw;
        y[i] = -o.cosi * (along_nodes(&o, s[i], c[i]) / r + o.ecc * o.cosw);
    }
    EACH(i) out[0][i] = atan2(y[i], x[i]);
}

QUANTITY(phase_angle)
{
    double xyz[3][BLOCK], on_sky[BLOCK];
    positions(orbit, s, c, xyz);
    EACH(i) {
        double sky = xyz[0][i] * xyz[0][i] + xyz[1][i] * xyz[1][i];
        on_sky[i] = sqrt(sky);
        out[1][i] = sqrt(sky + xyz[2][i] * xyz[2][i]);
    }
    EACH(i) out[0][i] = atan2(on_sky[i], -xyz[2][i]);
}

QUANTITY(radial_velocity)
{
    const Orbit o = *orbit;
    EACH(i) out[0][i] = o.K * (along_nodes(&o, s[i], c[i]) / (1. - o.ecc * c[i]) + o.ecc * o.cosw);
}

/* side is 1 for a transit and -1 for an eclipse. */
static inline double separation(const Orbit *o, double s, double c, double side)
{
    double nodes = along_nodes(o, s, c), transit = along_transit(o, s, c), projected = transit * o->cosi;
    double d = o->a * sqrt(nodes * nodes + projected * projected);
    return side * transit <= 0. ? FAR_AWAY : d;
}

QUANTITY(separation_in_transit)
{
    const Orbit o = *orbit;
    EACH(i) out[0][i] = separation(&o, s[i], c[i], 1.);
}

QUANTITY(separation_in_eclipse)
{
    const Orbit o = *orbit;
    EACH(i) out[0][i] = separation(&o, s[i], c[i], -1.);
}

/* ------------------------------------------------------- All the times ------------------------------------------------------- */

/* The next block of an array, filled up with zeros. Returns how many numbers it has. The arrays are read and written with
   memcpy because they could be anywhere in memory, even not aligned. */
static int next_block(const char *array, Py_ssize_t start, Py_ssize_t n, double *block)
{
    int size = n - start < BLOCK ? (int)(n - start) : BLOCK;
    memset(block, 0, BLOCK * sizeof(double));
    memcpy(block, array + start * sizeof(double), size * sizeof(double));
    return size;
}

/* The subtraction t - t0 goes first, because it has no rounding error. */
static void cycles_since_transit(const Orbit *o, const double *restrict t, double *restrict cycles)
{
    const double P = o->P, t0 = o->t0;
    EACH(i) {
        double x = (t[i] - t0) / P;
        cycles[i] = x - nearest(x);
    }
}

/* A quantity at the times that are so many cycles after the one with mean anomaly M0. */
static void evaluate(const Orbit *o, Quantity quantity, const double *restrict cycles, double M0, double out[restrict][BLOCK])
{
    double M[BLOCK], s[BLOCK], c[BLOCK];
    EACH(i) M[i] = without_turns(TWO_PI * cycles[i] + M0);
    solve(M, o->ecc, s, c);
    quantity(o, s, c, out);
}

static void at_all_times(const Orbit *o, Quantity quantity, int components, const char *t, Py_ssize_t n, char *out)
{
    double block[BLOCK], cycles[BLOCK], results[3][BLOCK];
    for (Py_ssize_t start = 0; start < n; start += BLOCK) {
        int size = next_block(t, start, n, block);
        cycles_since_transit(o, block, cycles);
        evaluate(o, quantity, cycles, o->M0, results);
        for (int k = 0; k < components; k++)
            memcpy(out + (k * n + start) * sizeof(double), results[k], size * sizeof(double));
    }
}

/* Only the times when the separation can be below dmax, which is a range of mean anomalies: see separations in _numpy.py. */
static void where_it_matters(const Orbit *o, Quantity quantity, double f_middle, double reach, const char *t, Py_ssize_t n,
                             char *out)
{
    const double first = mean_anomaly(f_middle - asin(reach), o->ecc), last = mean_anomaly(f_middle + asin(reach), o->ecc);
    /* Count the cycles from the middle of that range, so that it is never split in two: */
    const double middle = (first + last) / 2., shift = (o->M0 - middle) / TWO_PI;
    /* The margin is for the rounding errors: */
    const double half = (last - first) / 2. / TWO_PI * (1. + 1e-9) + 1e-12;

    double block[BLOCK], cycles[BLOCK], results[3][BLOCK];
    /* The times that wait to be solved, which are at most BLOCK - 1 when a new block comes: */
    double waiting[2 * BLOCK];
    Py_ssize_t where[2 * BLOCK];
    int count = 0;
    for (Py_ssize_t start = 0; start < n; start += BLOCK) {
        int size = next_block(t, start, n, block);
        cycles_since_transit(o, block, cycles);
        EACH(i) {
            double x = cycles[i] + shift;
            cycles[i] = x - nearest(x);
        }
        EACH(i) block[i] = FAR_AWAY;
        memcpy(out + start * sizeof(double), block, size * sizeof(double));
        for (int i = 0; i < size; i++) {
            waiting[count] = cycles[i];
            where[count] = start + i;
            /* Written so that NaN is solved too, and gives NaN: */
            count += !(fabs(cycles[i]) >= half);
        }
        int is_last = n - start <= BLOCK;
        while (count >= BLOCK || (is_last && count > 0)) {
            int solved = count < BLOCK ? count : BLOCK;
            for (int i = solved; i < BLOCK; i++)
                waiting[i] = 0.;
            evaluate(o, quantity, waiting, middle, results);
            for (int i = 0; i < solved; i++)
                memcpy(out + where[i] * sizeof(double), &results[0][i], sizeof(double));
            count -= solved;
            memmove(waiting, waiting + solved, count * sizeof waiting[0]);
            memmove(where, where + solved, count * sizeof where[0]);
        }
    }
}

/* ---------------------------------------------------------- Python ---------------------------------------------------------- */

/* The arrays of a call: the times, and the results, with the components one after the other. */
typedef struct {
    Py_buffer t, out;
    Py_ssize_t n;
} Arrays;

static void release(Arrays *arrays)
{
    PyBuffer_Release(&arrays->t);
    PyBuffer_Release(&arrays->out);
}

static int check_sizes(Arrays *arrays, int components)
{
    arrays->n = arrays->t.len / (Py_ssize_t)sizeof(double);
    if (arrays->t.len % (Py_ssize_t)sizeof(double) == 0 && arrays->out.len % components == 0
        && arrays->out.len / components == arrays->t.len)
        return 1;
    release(arrays);
    PyErr_SetString(PyExc_ValueError, "The arrays of the engine don't have the right sizes.");
    return 0;
}

/* All the functions have the same arguments: times, results and the parameters of the orbit. The ones that a function
   doesn't need are left out by _c.py at the end, and are 0 here. */
static PyObject *call(PyObject *args, Quantity quantity, int components)
{
    Arrays arrays;
    double P, t0, ecc, omega, inc = 0., a = 0.;
    if (!PyArg_ParseTuple(args, "y*w*dddd|dd", &arrays.t, &arrays.out, &P, &t0, &ecc, &omega, &inc, &a)
        || !check_sizes(&arrays, components))
        return NULL;
    Orbit o = prepare(P, t0, ecc, omega, inc, a);
    at_all_times(&o, quantity, components, arrays.t.buf, arrays.n, arrays.out.buf);
    release(&arrays);
    Py_RETURN_NONE;
}

static PyObject *py_in_plane(PyObject *self, PyObject *args)
{
    (void)self;
    return call(args, in_plane, 2);
}

static PyObject *py_positions(PyObject *self, PyObject *args)
{
    (void)self;
    return call(args, positions, 3);
}

static PyObject *py_direction_of_motion(PyObject *self, PyObject *args)
{
    (void)self;
    return call(args, direction_of_motion, 1);
}

static PyObject *py_phase_angle(PyObject *self, PyObject *args)
{
    (void)self;
    return call(args, phase_angle, 2);
}

static PyObject *py_radial_velocity(PyObject *self, PyObject *args)
{
    Arrays arrays;
    double P, t0, ecc, omega, K;
    (void)self;
    if (!PyArg_ParseTuple(args, "y*w*ddddd", &arrays.t, &arrays.out, &P, &t0, &ecc, &omega, &K) || !check_sizes(&arrays, 1))
        return NULL;
    Orbit o = prepare(P, t0, ecc, omega, 0., 0.);
    o.K = K;
    at_all_times(&o, radial_velocity, 1, arrays.t.buf, arrays.n, arrays.out.buf);
    release(&arrays);
    Py_RETURN_NONE;
}

static PyObject *py_separations(PyObject *self, PyObject *args)
{
    Arrays arrays;
    double P, t0, ecc, omega, inc, a, dmax;
    int eclipse;
    (void)self;
    if (!PyArg_ParseTuple(args, "y*w*ddddddpd", &arrays.t, &arrays.out, &P, &t0, &ecc, &omega, &inc, &a, &eclipse, &dmax)
        || !check_sizes(&arrays, 1))
        return NULL;
    Orbit o = prepare(P, t0, ecc, omega, inc, a);
    Quantity quantity = eclipse ? separation_in_eclipse : separation_in_transit;
    double reach = dmax / (a * (1. - ecc));
    if (reach < 1.)
        where_it_matters(&o, quantity, (eclipse ? -PI / 2. : PI / 2.) - omega, reach, arrays.t.buf, arrays.n, arrays.out.buf);
    else
        at_all_times(&o, quantity, 1, arrays.t.buf, arrays.n, arrays.out.buf);
    release(&arrays);
    Py_RETURN_NONE;
}

static PyObject *py_kepler(PyObject *self, PyObject *args)
{
    Arrays arrays;
    double ecc, M[BLOCK], s[BLOCK], c[BLOCK];
    (void)self;
    if (!PyArg_ParseTuple(args, "y*w*d", &arrays.t, &arrays.out, &ecc) || !check_sizes(&arrays, 2))
        return NULL;
    const Py_ssize_t n = arrays.n;
    char *out = arrays.out.buf;
    for (Py_ssize_t start = 0; start < n; start += BLOCK) {
        int size = next_block(arrays.t.buf, start, n, M);
        EACH(i) M[i] = without_turns(M[i]);
        solve(M, ecc, s, c);
        memcpy(out + start * sizeof(double), s, size * sizeof(double));
        memcpy(out + (n + start) * sizeof(double), c, size * sizeof(double));
    }
    release(&arrays);
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"kepler", py_kepler, METH_VARARGS, "kepler(M, out, ecc)"},
    {"in_plane", py_in_plane, METH_VARARGS, "in_plane(t, out, P, t0, ecc, omega)"},
    {"positions", py_positions, METH_VARARGS, "positions(t, out, P, t0, ecc, omega, inc, a)"},
    {"direction_of_motion", py_direction_of_motion, METH_VARARGS, "direction_of_motion(t, out, P, t0, ecc, omega, inc)"},
    {"separations", py_separations, METH_VARARGS, "separations(t, out, P, t0, ecc, omega, inc, a, eclipse, dmax)"},
    {"phase_angle", py_phase_angle, METH_VARARGS, "phase_angle(t, out, P, t0, ecc, omega, inc, a)"},
    {"radial_velocity", py_radial_velocity, METH_VARARGS, "radial_velocity(t, out, P, t0, ecc, omega, K)"},
    {NULL, NULL, 0, NULL},
};

/* How this file was compiled, for the records of the tests with --save-timing. */
#if defined(__clang__)
#define COMPILER __VERSION__
#elif defined(__GNUC__)
#define COMPILER "GCC " __VERSION__
#else
#define COMPILER "unknown"
#endif
#ifndef ORBIT_OPTIONS  /* setup.py defines it */
#define ORBIT_OPTIONS "unknown"
#endif
#if defined(__AVX512F__)
#define VECTORS "AVX-512"
#elif defined(__AVX2__)
#define VECTORS "AVX2"
#elif defined(__AVX__)
#define VECTORS "AVX"
#elif defined(__SSE2__)
#define VECTORS "SSE2"
#elif defined(__ARM_NEON)
#define VECTORS "NEON"
#else
#define VECTORS "unknown"
#endif

static int add_how_it_was_compiled(PyObject *self)
{
    return PyModule_AddStringConstant(self, "compiler", COMPILER) < 0
        || PyModule_AddStringConstant(self, "options", ORBIT_OPTIONS) < 0
        || PyModule_AddStringConstant(self, "vectors", VECTORS) < 0 ? -1 : 0;
}

static PyModuleDef_Slot slots[] = {{Py_mod_exec, add_how_it_was_compiled}, {0, NULL}};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, .m_name = "_orbit", .m_doc = "The orbits, in C. Use them through juliet.engine.", .m_size = 0,
    .m_methods = methods, .m_slots = slots,
};

PyMODINIT_FUNC PyInit__orbit(void)
{
    return PyModuleDef_Init(&module);
}
