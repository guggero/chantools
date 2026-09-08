// secp256k1 field arithmetic modulo p = 2^256 - 2^32 - 977.
//
// Values are held as eight little-endian 32-bit limbs. Consumer NVIDIA cards
// have no fast 64-bit integer multiply, so everything is built from 32x32
// products.
//
// Representation: the device code is *lazily reduced*. A field element is any
// value below 2^256, so there can be two representations of the small values
// [0, 2^32 + 977). Multiplication, squaring, addition and subtraction accept
// and produce such values, which saves a compare and a conditional subtraction
// of p on every single operation. fe_normalize produces the canonical value
// and must be called before a value is compared, serialized or has its parity
// inspected.
//
// The host versions of the same functions are plain portable C and always
// return canonical values. They are used to build the table, to double check a
// result the GPU reports and as the reference the device code is tested
// against (see the `fieldtest` mode).
#pragma once
#include <stdint.h>

#define HD __host__ __device__ __forceinline__

typedef struct { uint32_t d[8]; } fe;

// FE_C is the folding constant: 2^256 == 2^32 + FE_C (mod p).
#define FE_C 977u

HD void fe_zero(fe *r) {
#pragma unroll
    for (int i = 0; i < 8; i++) r->d[i] = 0;
}

HD void fe_one(fe *r) {
    fe_zero(r);
    r->d[0] = 1;
}

// ------------------------------------------------------------ host reference

// h_geq_p reports whether a >= p.
static inline int h_geq_p(const uint32_t a[8]) {
    static const uint32_t P[8] = {
        0xFFFFFC2F, 0xFFFFFFFE, 0xFFFFFFFF, 0xFFFFFFFF,
        0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF};
    for (int i = 7; i >= 0; i--) {
        if (a[i] != P[i]) return a[i] > P[i];
    }
    return 1;
}

// h_add_c adds v * (2^32 + 977) into the eight limbs of a and returns the
// carry out of the top limb. v must be below 2^34.
static inline uint32_t h_add_c(uint32_t a[8], uint64_t v) {
    const uint64_t m = v * FE_C;
    const uint64_t add[3] = {
        m & 0xffffffffULL, (m >> 32) + (v & 0xffffffffULL), v >> 32};
    uint64_t carry = 0;
    for (int i = 0; i < 8; i++) {
        uint64_t cur = (uint64_t)a[i] + (i < 3 ? add[i] : 0) + carry;
        a[i] = (uint32_t)cur;
        carry = cur >> 32;
    }
    return (uint32_t)carry;
}

// h_canon brings a value below 2^256 into [0, p). Subtracting p is the same
// as adding 2^32 + 977 and dropping the carry.
static inline void h_canon(uint32_t a[8]) {
    if (h_geq_p(a)) h_add_c(a, 1);
}

static inline void h_reduce512(fe *r, const uint32_t t[16]) {
    // Ten limbs, so that whatever carries out of the 256-bit window has
    // somewhere to land.
    uint32_t acc[10];
    for (int i = 0; i < 8; i++) acc[i] = t[i];
    const uint32_t *hi = t + 8;

    uint64_t carry = 0;
    for (int i = 0; i < 8; i++) {
        uint64_t cur = (uint64_t)acc[i] + (uint64_t)hi[i] * FE_C + carry;
        acc[i] = (uint32_t)cur;
        carry = cur >> 32;
    }
    acc[8] = (uint32_t)carry;

    carry = 0;
    for (int i = 0; i < 8; i++) {
        uint64_t cur = (uint64_t)acc[i + 1] + hi[i] + carry;
        acc[i + 1] = (uint32_t)cur;
        carry = cur >> 32;
    }
    acc[9] = (uint32_t)carry;

    // Fold what ended up above 2^256 back down until nothing carries out.
    uint64_t top = (uint64_t)acc[8] | ((uint64_t)acc[9] << 32);
    while (top) top = h_add_c(acc, top);

    h_canon(acc);
    for (int i = 0; i < 8; i++) r->d[i] = acc[i];
}

static inline void h_mul(fe *r, const fe *a, const fe *b) {
    uint32_t t[16] = {0};
    for (int i = 0; i < 8; i++) {
        uint64_t carry = 0;
        for (int j = 0; j < 8; j++) {
            uint64_t cur = (uint64_t)a->d[i] * b->d[j] + t[i + j] + carry;
            t[i + j] = (uint32_t)cur;
            carry = cur >> 32;
        }
        t[i + 8] = (uint32_t)carry;
    }
    h_reduce512(r, t);
}

static inline void h_add(fe *r, const fe *a, const fe *b) {
    uint32_t t[8];
    uint64_t carry = 0;
    for (int i = 0; i < 8; i++) {
        uint64_t cur = (uint64_t)a->d[i] + b->d[i] + carry;
        t[i] = (uint32_t)cur;
        carry = cur >> 32;
    }
    while (carry) carry = h_add_c(t, carry);
    h_canon(t);
    for (int i = 0; i < 8; i++) r->d[i] = t[i];
}

static inline void h_neg(fe *r, const fe *a) {
    static const uint32_t P[8] = {
        0xFFFFFC2F, 0xFFFFFFFE, 0xFFFFFFFF, 0xFFFFFFFF,
        0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF};
    uint32_t t[8];
    for (int i = 0; i < 8; i++) t[i] = a->d[i];
    h_canon(t);
    uint32_t nz = 0;
    for (int i = 0; i < 8; i++) nz |= t[i];
    uint64_t borrow = 0;
    for (int i = 0; i < 8; i++) {
        uint64_t cur = (uint64_t)P[i] - t[i] - borrow;
        r->d[i] = nz ? (uint32_t)cur : 0;
        borrow = (cur >> 63) & 1;
    }
}

// ---------------------------------------------------------- device primitives
//
// Each helper is exactly one PTX instruction. The carry flag lives in the PTX
// condition code register, which only the .cc instructions touch, so a chain
// of these calls is one hardware carry chain as long as it is not interrupted
// by another chain. They are declared volatile so the compiler neither merges
// two identical looking calls nor reorders them.
#ifdef __CUDA_ARCH__
#define PTX_OP2(name, ins)                                              \
    __device__ __forceinline__ uint32_t name(uint32_t a, uint32_t b) {  \
        uint32_t r;                                                     \
        asm volatile(ins " %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));    \
        return r;                                                       \
    }
#define PTX_OP3(name, ins)                                              \
    __device__ __forceinline__ uint32_t name(uint32_t a, uint32_t b,    \
                                             uint32_t c) {              \
        uint32_t r;                                                     \
        asm volatile(ins " %0, %1, %2, %3;"                             \
                     : "=r"(r) : "r"(a), "r"(b), "r"(c));               \
        return r;                                                       \
    }

PTX_OP2(add_cc, "add.cc.u32")        // a + b, carry out
PTX_OP2(addc_cc, "addc.cc.u32")      // a + b + carry, carry out
PTX_OP2(addc, "addc.u32")            // a + b + carry
PTX_OP2(sub_cc, "sub.cc.u32")        // a - b, borrow out
PTX_OP2(subc_cc, "subc.cc.u32")      // a - b - borrow, borrow out
PTX_OP2(subc, "subc.u32")            // a - b - borrow
PTX_OP3(mad_lo_cc, "mad.lo.cc.u32")    // lo(a*b) + c, carry out
PTX_OP3(madc_lo_cc, "madc.lo.cc.u32")  // lo(a*b) + c + carry, carry out
PTX_OP3(mad_hi_cc, "mad.hi.cc.u32")    // hi(a*b) + c, carry out
PTX_OP3(madc_hi_cc, "madc.hi.cc.u32")  // hi(a*b) + c + carry, carry out
PTX_OP3(madc_hi, "madc.hi.u32")        // hi(a*b) + c + carry

// The wmad helpers add one 32x32 -> 64 bit product into the two limb
// accumulator (lo, hi). Written as a low/high pair on the same operands the
// assembler fuses each of them into a single IMAD.WIDE instruction with carry
// in and out, which is what makes them the unit everything below is built
// from: one instruction per limb product.
#define PTX_WMAD(name, first, second)                                       \
    __device__ __forceinline__ void name(uint32_t &lo, uint32_t &hi,        \
                                         uint32_t a, uint32_t b) {          \
        asm volatile(first " %0, %2, %3, %0;\n\t" second " %1, %2, %3, %1;" \
                     : "+r"(lo), "+r"(hi) : "r"(a), "r"(b));                \
    }

PTX_WMAD(wmad, "mad.lo.cc.u32", "madc.hi.u32")         // no carry in or out
PTX_WMAD(wmad_cc, "mad.lo.cc.u32", "madc.hi.cc.u32")   // carry out
PTX_WMAD(wmadc_cc, "madc.lo.cc.u32", "madc.hi.cc.u32") // carry in and out
PTX_WMAD(wmadc, "madc.lo.cc.u32", "madc.hi.u32")       // carry in

// d_mul512 computes the 512-bit product of a and b.
//
// The product a[j] * b[i] belongs at limb i + j. Products landing on an even
// limb are collected in e and those landing on an odd limb in o, where o[k]
// has the weight of limb k + 1. That way every product is added into the same
// aligned pair of limbs of its accumulator, the four products of a row that
// share an accumulator form one carry chain over consecutive pairs, and no
// limb ever has to be moved from the high half of one pair into the low half
// of another. The two accumulators are merged with a single addition at the
// end.
//
// Carries out of a chain: after row i the partial sum a * b[0..i] fits in
// i + 9 limbs, and so does every part of it. So a chain whose last pair ends
// on limb i + 8 cannot carry out, and one ending on limb i + 7 carries into
// limb i + 8, which nothing has written to before.
__device__ __forceinline__ void d_mul512(uint32_t t[16], const uint32_t a[8],
                                         const uint32_t b[8]) {
    uint32_t e[16], o[16];
#pragma unroll
    for (int k = 0; k < 16; k++) { e[k] = 0; o[k] = 0; }

#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        // Even row: even j lands on even limbs, odd j on odd limbs.
        wmad_cc(e[i], e[i + 1], a[0], b[i]);
        wmadc_cc(e[i + 2], e[i + 3], a[2], b[i]);
        wmadc_cc(e[i + 4], e[i + 5], a[4], b[i]);
        wmadc_cc(e[i + 6], e[i + 7], a[6], b[i]);
        e[i + 8] = addc(0, 0);

        wmad_cc(o[i], o[i + 1], a[1], b[i]);
        wmadc_cc(o[i + 2], o[i + 3], a[3], b[i]);
        wmadc_cc(o[i + 4], o[i + 5], a[5], b[i]);
        wmadc(o[i + 6], o[i + 7], a[7], b[i]);

        // Odd row: the other way around.
        const int k = i + 1;
        wmad_cc(o[k - 1], o[k], a[0], b[k]);
        wmadc_cc(o[k + 1], o[k + 2], a[2], b[k]);
        wmadc_cc(o[k + 3], o[k + 4], a[4], b[k]);
        wmadc_cc(o[k + 5], o[k + 6], a[6], b[k]);
        o[k + 7] = addc(0, 0);

        wmad_cc(e[k + 1], e[k + 2], a[1], b[k]);
        wmadc_cc(e[k + 3], e[k + 4], a[3], b[k]);
        wmadc_cc(e[k + 5], e[k + 6], a[5], b[k]);
        wmadc(e[k + 7], e[k + 8], a[7], b[k]);
    }

    t[0] = e[0];
    t[1] = add_cc(e[1], o[0]);
#pragma unroll
    for (int k = 2; k < 15; k++) t[k] = addc_cc(e[k], o[k - 1]);
    t[15] = addc(e[15], o[14]);
}

// d_sqr512 computes the 512-bit square of a. The 28 cross products a[i]*a[j]
// with i < j are computed once, using the same two accumulators as
// d_mul512, and doubled. The eight squares are then added along the diagonal.
__device__ __forceinline__ void d_sqr512(uint32_t t[16], const uint32_t a[8]) {
    uint32_t e[16], o[16];
#pragma unroll
    for (int k = 0; k < 16; k++) { e[k] = 0; o[k] = 0; }

    wmad_cc(o[0], o[1], a[0], a[1]);
    wmadc_cc(o[2], o[3], a[0], a[3]);
    wmadc_cc(o[4], o[5], a[0], a[5]);
    wmadc(o[6], o[7], a[0], a[7]);
    wmad_cc(e[2], e[3], a[0], a[2]);
    wmadc_cc(e[4], e[5], a[0], a[4]);
    wmadc_cc(e[6], e[7], a[0], a[6]);
    e[8] = addc(0, 0);

    wmad_cc(o[2], o[3], a[1], a[2]);
    wmadc_cc(o[4], o[5], a[1], a[4]);
    wmadc_cc(o[6], o[7], a[1], a[6]);
    o[8] = addc(0, 0);
    wmad_cc(e[4], e[5], a[1], a[3]);
    wmadc_cc(e[6], e[7], a[1], a[5]);
    wmadc(e[8], e[9], a[1], a[7]);

    wmad_cc(o[4], o[5], a[2], a[3]);
    wmadc_cc(o[6], o[7], a[2], a[5]);
    wmadc(o[8], o[9], a[2], a[7]);
    wmad_cc(e[6], e[7], a[2], a[4]);
    wmadc_cc(e[8], e[9], a[2], a[6]);
    e[10] = addc(0, 0);

    wmad_cc(o[6], o[7], a[3], a[4]);
    wmadc_cc(o[8], o[9], a[3], a[6]);
    o[10] = addc(0, 0);
    wmad_cc(e[8], e[9], a[3], a[5]);
    wmadc(e[10], e[11], a[3], a[7]);

    wmad_cc(o[8], o[9], a[4], a[5]);
    wmadc(o[10], o[11], a[4], a[7]);
    wmad_cc(e[10], e[11], a[4], a[6]);
    e[12] = addc(0, 0);

    wmad_cc(o[10], o[11], a[5], a[6]);
    o[12] = addc(0, 0);
    wmad(e[12], e[13], a[5], a[7]);

    wmad(o[12], o[13], a[6], a[7]);

    // Merge the two accumulators. The cross products fit in limbs 1 to 14.
    uint32_t s[15];
    s[1] = o[0];
    s[2] = add_cc(e[2], o[1]);
#pragma unroll
    for (int k = 3; k < 14; k++) s[k] = addc_cc(e[k], o[k - 1]);
    s[14] = addc(o[13], 0);

    // Double them.
    t[0] = 0;
    t[1] = add_cc(s[1], s[1]);
#pragma unroll
    for (int k = 2; k < 15; k++) t[k] = addc_cc(s[k], s[k]);
    t[15] = addc(0, 0);

    // Add the squares along the diagonal as one chain.
    wmad_cc(t[0], t[1], a[0], a[0]);
#pragma unroll
    for (int i = 1; i < 7; i++) wmadc_cc(t[2 * i], t[2 * i + 1], a[i], a[i]);
    wmadc(t[14], t[15], a[7], a[7]);
}

// d_fold512 reduces a 512-bit value to one below 2^256 that is congruent to it
// modulo p, using 2^256 == 2^32 + 977.
__device__ __forceinline__ void d_fold512(uint32_t r[8], uint32_t t[16]) {
    // The eight products t[8 + j] * 977 are split by the parity of j exactly
    // like in d_mul512. The even ones are added onto the low half:
    wmad_cc(t[0], t[1], t[8], FE_C);
    wmadc_cc(t[2], t[3], t[10], FE_C);
    wmadc_cc(t[4], t[5], t[12], FE_C);
    wmadc_cc(t[6], t[7], t[14], FE_C);
    uint32_t c8 = addc(0, 0);

    // The odd ones are one limb up, which is also where t[8..15] * 2^32
    // belongs, so they are added onto a copy of the high half.
    uint32_t q[9];
#pragma unroll
    for (int j = 0; j < 8; j++) q[j] = t[8 + j];
    wmad_cc(q[0], q[1], t[9], FE_C);
    wmadc_cc(q[2], q[3], t[11], FE_C);
    wmadc_cc(q[4], q[5], t[13], FE_C);
    wmadc_cc(q[6], q[7], t[15], FE_C);
    q[8] = addc(0, 0);

    // Add the two together, q shifted up by one limb. The sum is the whole
    // value t[0..7] + t[8..15] * (2^32 + 977), which is below 2^256 * (2^32 +
    // 978), so the part above 2^256 is c = c8 + c9 * 2^32 <= 2^32 + 977. In
    // particular c9 == 1 implies c8 <= 977.
    t[1] = add_cc(t[1], q[0]);
#pragma unroll
    for (int j = 2; j < 8; j++) t[j] = addc_cc(t[j], q[j - 1]);
    c8 = addc_cc(c8, q[7]);
    const uint32_t c9 = addc(q[8], 0);

    // Fold c down the same way: c * 977 + c * 2^32, which has the three limbs
    //   m0 = lo(c8 * 977)
    //   m1 = hi(c8 * 977) + c8 + c9 * 977
    //   m2 = c9 + carry
    // c8 + c9 * 977 cannot overflow because of the bound noted above.
    uint32_t m0 = 0;
    uint32_t m1 = c8 + (c9 ? FE_C : 0);
    wmad_cc(m0, m1, c8, FE_C);
    const uint32_t m2 = addc(c9, 0);

    t[0] = add_cc(t[0], m0);
    t[1] = addc_cc(t[1], m1);
    t[2] = addc_cc(t[2], m2);
#pragma unroll
    for (int j = 3; j < 8; j++) t[j] = addc_cc(t[j], 0);
    const uint32_t over = addc(0, 0);

    // The value added was below 2^65, so if it wrapped the result is tiny and
    // one more 2^32 + 977 cannot wrap again. This needs the top five limbs to
    // be all ones, so it practically never runs, but it has to be right.
    if (over) {
        t[0] = add_cc(t[0], FE_C);
        t[1] = addc_cc(t[1], 1);
#pragma unroll
        for (int j = 2; j < 8; j++) t[j] = addc_cc(t[j], 0);
    }

#pragma unroll
    for (int i = 0; i < 8; i++) r[i] = t[i];
}
#endif  // __CUDA_ARCH__

// ------------------------------------------------------------------ field ops

// fe_normalize brings a lazily reduced value into [0, p).
HD void fe_normalize(fe *r, const fe *a) {
#ifdef __CUDA_ARCH__
    // a >= p exactly when a + 2^32 + 977 carries out of 2^256, and in that
    // case the wrapped sum is a - p.
    uint32_t t[8];
    t[0] = add_cc(a->d[0], FE_C);
    t[1] = addc_cc(a->d[1], 1);
#pragma unroll
    for (int i = 2; i < 8; i++) t[i] = addc_cc(a->d[i], 0);
    const uint32_t ge = addc(0, 0);
#pragma unroll
    for (int i = 0; i < 8; i++) r->d[i] = ge ? t[i] : a->d[i];
#else
    *r = *a;
    h_canon(r->d);
#endif
}

HD void fe_mul(fe *r, const fe *a, const fe *b) {
#ifdef __CUDA_ARCH__
    uint32_t t[16];
    d_mul512(t, a->d, b->d);
    d_fold512(r->d, t);
#else
    h_mul(r, a, b);
#endif
}

HD void fe_sqr(fe *r, const fe *a) {
#ifdef __CUDA_ARCH__
    uint32_t t[16];
    d_sqr512(t, a->d);
    d_fold512(r->d, t);
#else
    h_mul(r, a, a);
#endif
}

HD void fe_add(fe *r, const fe *a, const fe *b) {
#ifdef __CUDA_ARCH__
    uint32_t t[8];
    t[0] = add_cc(a->d[0], b->d[0]);
#pragma unroll
    for (int i = 1; i < 8; i++) t[i] = addc_cc(a->d[i], b->d[i]);
    const uint32_t c = addc(0, 0);

    // A carry out is worth 2^32 + 977.
    t[0] = add_cc(t[0], c * FE_C);
    t[1] = addc_cc(t[1], c);
#pragma unroll
    for (int i = 2; i < 8; i++) t[i] = addc_cc(t[i], 0);
    const uint32_t over = addc(0, 0);

    // Wrapping a second time leaves a value below 2^33, see d_fold512.
    if (over) {
        t[0] = add_cc(t[0], FE_C);
        t[1] = addc_cc(t[1], 1);
#pragma unroll
        for (int i = 2; i < 8; i++) t[i] = addc_cc(t[i], 0);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) r->d[i] = t[i];
#else
    h_add(r, a, b);
#endif
}

HD void fe_sub(fe *r, const fe *a, const fe *b) {
#ifdef __CUDA_ARCH__
    uint32_t t[8];
    t[0] = sub_cc(a->d[0], b->d[0]);
#pragma unroll
    for (int i = 1; i < 8; i++) t[i] = subc_cc(a->d[i], b->d[i]);
    const uint32_t m = subc(0, 0);  // all ones on borrow

    // A borrow means the result is 2^256 too large, i.e. 2^32 + 977 too large
    // modulo p.
    t[0] = sub_cc(t[0], m & FE_C);
    t[1] = subc_cc(t[1], m & 1);
#pragma unroll
    for (int i = 2; i < 8; i++) t[i] = subc_cc(t[i], 0);
    const uint32_t under = subc(0, 0);

    // Borrowing a second time means the value was below 2^32 + 977 before,
    // so it is now just below 2^256 and one more subtraction cannot borrow.
    if (under) {
        t[0] = sub_cc(t[0], FE_C);
        t[1] = subc_cc(t[1], 1);
#pragma unroll
        for (int i = 2; i < 8; i++) t[i] = subc_cc(t[i], 0);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) r->d[i] = t[i];
#else
    fe nb;
    h_neg(&nb, b);
    h_add(r, a, &nb);
#endif
}

// fe_cneg negates a in place if neg is set. a must be canonical and not zero,
// which is true for the coordinates of the points in the comb table, so that
// p - a neither borrows nor needs reducing.
HD void fe_cneg(fe *a, uint32_t neg) {
#ifdef __CUDA_ARCH__
    uint32_t t[8];
    t[0] = sub_cc(0xFFFFFC2Fu, a->d[0]);
    t[1] = subc_cc(0xFFFFFFFEu, a->d[1]);
#pragma unroll
    for (int i = 2; i < 8; i++) t[i] = subc_cc(0xFFFFFFFFu, a->d[i]);
#pragma unroll
    for (int i = 0; i < 8; i++) a->d[i] = neg ? t[i] : a->d[i];
#else
    if (neg) {
        fe t;
        h_neg(&t, a);
        *a = t;
    }
#endif
}

// fe_is_zero reports whether a is congruent to zero. The lazily reduced
// representation has two zeros, 0 and p.
HD int fe_is_zero(const fe *a) {
    fe n;
    fe_normalize(&n, a);
    uint32_t x = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) x |= n.d[i];
    return x == 0;
}

HD int fe_is_odd(const fe *a) {
    fe n;
    fe_normalize(&n, a);
    return n.d[0] & 1;
}

// fe_sqr_n squares a value n times in place.
HD void fe_sqr_n(fe *r, int n) {
#pragma unroll 1
    for (int i = 0; i < n; i++) fe_sqr(r, r);
}

// fe_inv computes a^(p-2) using the standard secp256k1 addition chain, which
// needs 255 squarings and 15 multiplications. The inverse of zero is zero.
HD void fe_inv(fe *r, const fe *a) {
    fe x2, x3, x6, x9, x11, x22, x44, x88, x176, x220, x223, t;

    fe_sqr(&x2, a);
    fe_mul(&x2, &x2, a);

    fe_sqr(&x3, &x2);
    fe_mul(&x3, &x3, a);

    x6 = x3;
    fe_sqr_n(&x6, 3);
    fe_mul(&x6, &x6, &x3);

    x9 = x6;
    fe_sqr_n(&x9, 3);
    fe_mul(&x9, &x9, &x3);

    x11 = x9;
    fe_sqr_n(&x11, 2);
    fe_mul(&x11, &x11, &x2);

    x22 = x11;
    fe_sqr_n(&x22, 11);
    fe_mul(&x22, &x22, &x11);

    x44 = x22;
    fe_sqr_n(&x44, 22);
    fe_mul(&x44, &x44, &x22);

    x88 = x44;
    fe_sqr_n(&x88, 44);
    fe_mul(&x88, &x88, &x44);

    x176 = x88;
    fe_sqr_n(&x176, 88);
    fe_mul(&x176, &x176, &x88);

    x220 = x176;
    fe_sqr_n(&x220, 44);
    fe_mul(&x220, &x220, &x44);

    x223 = x220;
    fe_sqr_n(&x223, 3);
    fe_mul(&x223, &x223, &x3);

    t = x223;
    fe_sqr_n(&t, 23);
    fe_mul(&t, &t, &x22);
    fe_sqr_n(&t, 5);
    fe_mul(&t, &t, a);
    fe_sqr_n(&t, 3);
    fe_mul(&t, &t, &x2);
    fe_sqr_n(&t, 2);
    fe_mul(r, &t, a);
}

// fe_from_bytes reads a 32-byte big-endian value, reducing it mod p.
static inline void fe_from_bytes(fe *r, const uint8_t b[32]) {
    for (int i = 0; i < 8; i++) {
        r->d[i] = ((uint32_t)b[31 - 4 * i]) |
                  ((uint32_t)b[30 - 4 * i] << 8) |
                  ((uint32_t)b[29 - 4 * i] << 16) |
                  ((uint32_t)b[28 - 4 * i] << 24);
    }
    h_canon(r->d);
}

// fe_to_bytes writes the canonical 32-byte big-endian value.
static inline void fe_to_bytes(uint8_t b[32], const fe *a) {
    fe n = *a;
    h_canon(n.d);
    for (int i = 0; i < 8; i++) {
        b[31 - 4 * i] = (uint8_t)(n.d[i]);
        b[30 - 4 * i] = (uint8_t)(n.d[i] >> 8);
        b[29 - 4 * i] = (uint8_t)(n.d[i] >> 16);
        b[28 - 4 * i] = (uint8_t)(n.d[i] >> 24);
    }
}
