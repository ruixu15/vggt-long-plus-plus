using Key = unsigned long long;
constexpr int LEAF = 16;
__device__ Key spread(Key a) {
    a = (a | a << 32) & 0x1f00000000ffffULL;
    a = (a | a << 16) & 0x1f0000ff0000ffULL;
    a = (a | a << 8) & 0x100f00f00f00f00fULL;
    a = (a | a << 4) & 0x10c30c30c30c30c3ULL;
    return (a | a << 2) & 0x1249249249249249ULL;
}

extern "C" __global__ void morton(const float *xyz, const double *lo, const double *scale,
                                  Key *codes, int n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    Key code = 0;
    for (int d = 0; d < 3; ++d) {
        double scaled = (double(xyz[3LL * i + d]) - lo[d]) * scale[d];
        unsigned cell = (unsigned)fmin(2097151., fmax(0., scaled));
        code |= spread(cell) << (2 - d);
    }
    codes[i] = code;
}
extern "C" __global__ void leaves(const float *xyz, int n, int cap, float *boxes) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cap)
        return;
    float *box = boxes + 6LL * (cap + i);
    for (int d = 0; d < 3; ++d) {
        float lo = __int_as_float(0x7f800000), hi = -__int_as_float(0x7f800000);
        for (long long j = LEAF * (long long)i; j < n && j < LEAF * ((long long)i + 1); ++j) {
            float v = xyz[3 * j + d];
            lo = fminf(lo, v);
            hi = fmaxf(hi, v);
        }
        box[d] = lo;
        box[3 + d] = hi;
    }
}
extern "C" __global__ void parents(float *boxes, int first) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= first)
        return;
    int node = first + i;
    float *box = boxes + 6LL * node;
    const float *left = boxes + 12LL * node, *right = left + 6;
    for (int d = 0; d < 3; ++d) {
        box[d] = fminf(left[d], right[d]);
        box[3 + d] = fmaxf(left[3 + d], right[3 + d]);
    }
}
__device__ double bound(const float *box, const double *q) {
    if (box[0] > box[3])
        return __int_as_float(0x7f800000);
    double sum = 0;
    for (int d = 0; d < 3; ++d) {
        double v = fmax(0., fmax(double(box[d]) - q[d], q[d] - double(box[d + 3])));
        sum += v * v;
    }
    return sum;
}
extern "C" __global__ void nearest(const float *pts, int n, int cap, const float *boxes,
                                   const double *queries, int nq, double limit, double *dist,
                                   int *match) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nq)
        return;
    const double *q = queries + 3LL * i;
    double best = limit;
    int winner = -1, stack[32], top = 0, node = 1;
    while (true) {
        if (node >= cap) {
            long long first = (long long)(node - cap) * LEAF;
            for (long long j = first; j < n && j < first + LEAF; ++j) {
                double a = q[0] - pts[3 * j], b = q[1] - pts[3 * j + 1], c = q[2] - pts[3 * j + 2];
                double ds = a * a + b * b + c * c;
                if (ds < best) {
                    best = ds;
                    winner = j;
                }
            }
            if (best == 0)
                break;
        } else {
            int near = 2 * node, far = near + 1;
            double dn = bound(boxes + 6LL * near, q), df = bound(boxes + 6LL * far, q);
            if (dn > df) {
                int t = near;
                near = far;
                far = t;
                double v = dn;
                dn = df;
                df = v;
            }
            if (df < best)
                stack[top++] = far;
            if (dn < best) {
                node = near;
                continue;
            }
        }
        while (top && bound(boxes + 6LL * stack[top - 1], q) >= best)
            --top;
        if (!top)
            break;
        node = stack[--top];
    }
    dist[i] = winner < 0 ? __int_as_float(0x7f800000) : sqrt(best);
    match[i] = winner;
}

// One block per visible scan segment. The key selects the nearest positive
// depth and breaks equal-depth ties by original scan point ID on both backends.
extern "C" __global__ void project(const float *xyz, const int *ids, const int *starts,
                                   const int *counts, const double *m, const double *K, int w,
                                   int h, double far, Key *out) {
    int block = blockIdx.x, lane = threadIdx.x;
    if (lane >= counts[block])
        return;
    int i = starts[block] + lane;
    double x = xyz[3LL * i], y = xyz[3LL * i + 1], z = xyz[3LL * i + 2];
    double zc = m[8] * x + m[9] * y + m[10] * z + m[11];
    if (!(zc > 0.0 && zc <= far))
        return;
    double xc = m[0] * x + m[1] * y + m[2] * z + m[3];
    double yc = m[4] * x + m[5] * y + m[6] * z + m[7];
    double u = floor(K[0] * xc / zc + K[2] + 0.5), v = floor(K[1] * yc / zc + K[3] + 0.5);
    if (u >= 0 && u < w && v >= 0 && v < h) {
        Key packed = (Key(__float_as_uint(float(zc))) << 32) | (unsigned)ids[i];
        atomicMin(out + (int)v * w + (int)u, packed);
    }
}
