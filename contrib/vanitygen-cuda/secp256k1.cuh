// secp256k1 scalar and group arithmetic, and fixed base multiplication.
#pragma once
#include "field.cuh"

typedef struct { fe x, y; } aff;  // affine point

// A point in extended Jacobian (XYZZ) coordinates: x = X/ZZ and y = Y/ZZZ,
// where ZZ^3 == ZZZ^2. Compared to plain Jacobian coordinates this carries the
// square and the cube of Z along instead of Z itself, which saves the squaring
// that would otherwise be needed to get at them in every addition.
typedef struct { fe X, Y, ZZ, ZZZ; } xyzz;

// --------------------------------------------------------------------- scalars
//
// A scalar is four big-endian 64-bit words, w[0] being the most significant.
// That is the layout SHA-512 produces and consumes, so the private keys of the
// derivation never have to be converted.

// The group order n.
#define SC_N0 0xFFFFFFFFFFFFFFFFULL
#define SC_N1 0xFFFFFFFFFFFFFFFEULL
#define SC_N2 0xBAAEDCE6AF48A03BULL
#define SC_N3 0xBFD25E8CD0364141ULL

HD int sc_is_zero(const uint64_t a[4]) {
    return (a[0] | a[1] | a[2] | a[3]) == 0;
}

// sc_lt_n reports whether a < n.
HD int sc_lt_n(const uint64_t a[4]) {
    if (a[0] != SC_N0) return 1;  // n's top word is all ones
    if (a[1] != SC_N1) return a[1] < SC_N1;
    if (a[2] != SC_N2) return a[2] < SC_N2;
    return a[3] < SC_N3;
}

// sc_add computes (a + b) mod n for a, b < n. r may alias a or b.
HD void sc_add(uint64_t r[4], const uint64_t a[4], const uint64_t b[4]) {
    const uint64_t N[4] = {SC_N0, SC_N1, SC_N2, SC_N3};
    uint64_t s[4], d[4];
    uint64_t carry = 0, borrow = 0;

    // The sum and the sum minus n, least significant word first.
#pragma unroll
    for (int i = 3; i >= 0; i--) {
        const uint64_t t = a[i] + carry;
        const uint64_t c1 = t < carry;
        s[i] = t + b[i];
        carry = c1 | (s[i] < t);

        const uint64_t u = s[i] - borrow;
        const uint64_t b1 = s[i] < borrow;
        d[i] = u - N[i];
        borrow = b1 | (u < N[i]);
    }

    // a + b >= n exactly when the addition carried out of 256 bits or the
    // subtraction of n did not borrow.
    const int ge = (int)carry | !borrow;
#pragma unroll
    for (int i = 0; i < 4; i++) r[i] = ge ? d[i] : s[i];
}

// ---------------------------------------------------------------------- points

// no_op is the hook of an addition that has nothing to do in between.
struct no_op {
    HD void operator()() const {}
};

// xyzz_add_mixed adds the affine point q to p in place, using 8
// multiplications and 2 squarings (madd-2008-s).
//
// This is the fast path only: neither point may be infinity and they must not
// be equal or each other's negation. The fixed base multiplication below
// guarantees that, see ecmult_base.
//
// hook is called once, two multiplications before the end. The fixed base
// multiplication uses it to start reading the table entry it is going to add
// next, which is what it would otherwise mostly wait for: the table is far
// too large for any cache, so every entry comes from memory. The GPU carries
// on with a thread while a read is under way as long as the result is not
// needed, so an entry that is requested here has arrived by the time the next
// addition wants it. Requesting it any earlier was measured to be slower,
// because the entry then occupies registers the addition still needs.
template <typename F>
HD void xyzz_add_mixed(xyzz *p, const aff *q, F hook) {
    fe u2, s2, h, r, hh, hhh, v, x3;

    fe_mul(&u2, &q->x, &p->ZZ);
    fe_mul(&s2, &q->y, &p->ZZZ);
    fe_sub(&h, &u2, &p->X);
    fe_sub(&r, &s2, &p->Y);

    fe_sqr(&hh, &h);
    fe_mul(&hhh, &h, &hh);
    fe_mul(&v, &p->X, &hh);
    fe_mul(&p->ZZ, &p->ZZ, &hh);
    fe_mul(&p->ZZZ, &p->ZZZ, &hhh);

    // X3 = r^2 - h^3 - 2 v
    fe_sqr(&x3, &r);
    fe_sub(&x3, &x3, &hhh);
    fe_sub(&x3, &x3, &v);
    fe_sub(&x3, &x3, &v);

    // Y3 = r (v - X3) - Y1 h^3
    fe_sub(&v, &v, &x3);
    hook();
    fe_mul(&v, &v, &r);
    fe_mul(&hhh, &hhh, &p->Y);
    fe_sub(&p->Y, &v, &hhh);
    p->X = x3;
}

// xyzz_add_affine sets p to the sum of the two affine points a and b, which is
// the same formula with ZZ = ZZZ = 1 and therefore only 4 multiplications and
// 2 squarings. The same restrictions apply, and hook is called before the
// last multiplication.
template <typename F>
HD void xyzz_add_affine(xyzz *p, const aff *a, const aff *b, F hook) {
    fe h, r, v, x3;

    fe_sub(&h, &b->x, &a->x);
    fe_sub(&r, &b->y, &a->y);

    fe_sqr(&p->ZZ, &h);
    fe_mul(&p->ZZZ, &h, &p->ZZ);
    fe_mul(&v, &a->x, &p->ZZ);

    fe_sqr(&x3, &r);
    fe_sub(&x3, &x3, &p->ZZZ);
    fe_sub(&x3, &x3, &v);
    fe_sub(&x3, &x3, &v);

    fe_sub(&v, &v, &x3);
    fe_mul(&v, &v, &r);
    hook();
    fe_mul(&h, &p->ZZZ, &a->y);
    fe_sub(&p->Y, &v, &h);
    p->X = x3;
}

// ------------------------------------------------------------------ comb table
//
// The fixed base multiplication cuts the scalar into digits of WINDOW_BITS
// bits and adds up one precomputed multiple of G per digit, so a scalar
// multiplication is one point addition per window and no doubling at all.
//
// The digits are signed: a digit above half the window size is replaced by the
// negative digit that is a whole window smaller, and one is carried into the
// next window. Negating a point only means negating its y coordinate, so a
// window gets by with the multiples 1 to 2^(WINDOW_BITS-1), which is half the
// table an unsigned digit of the same size would need. Entry d-1 of window i
// is d * 2^(i * WINDOW_BITS) * G.
//
// A wider window means fewer point additions per scalar multiplication at the
// cost of a larger table: every extra bit doubles it. See README.md for how to
// choose it.
#ifndef WINDOW_BITS
#define WINDOW_BITS 22
#endif

// The top window only holds what is left of the 256 bits plus the carry, which
// always fits: it has fewer bits than a full window.
#define TABLE_WINDOWS (256 / WINDOW_BITS + 1)
#define TABLE_ENTRIES (1u << (WINDOW_BITS - 1))
#define WINDOW_MASK ((1u << WINDOW_BITS) - 1)
#define TABLE_SIZE ((size_t)TABLE_WINDOWS * TABLE_ENTRIES)

// ecmult_base computes key * G as the sum of one table entry per window. It
// returns 0 if the result is the point at infinity, i.e. if key is zero.
//
// key must be below n. The additions use the fast path only, which is valid
// as long as the two points are neither equal nor each other's negation:
//
// When the term d * 2^(i w) * G of window i is added, the sum so far is s * G
// for the value s of the digits below it, which is not zero and smaller than
// 2^(i w) in magnitude. So s is never plus or minus the term itself, and for
// all but the top window the two are too small to differ by a multiple of n
// either. In the top window s plus the term is the key, which is not a
// multiple of n, so they are not each other's negation. They would be equal
// modulo n only if the term were s + n, which makes the key n + 2 * s for a
// negative s that is -n modulo 2^(i w). As n is only just below 2^256 that s
// is almost a whole 2^(i w) below zero, and the digits below the top window
// reach little more than half of that. So no key takes an addition this
// formula cannot do.
HD int ecmult_base(xyzz *r, const uint64_t key[4], const aff *table) {
    uint64_t k0 = key[3], k1 = key[2], k2 = key[1], k3 = key[0];
    uint32_t carry = 0;
    int window = 0;

    // fetch takes the next digit off the scalar and reads its table entry
    // into next. A zero digit has none.
    aff next;
    uint32_t nextNeg = 0, nextValid = 0;
    auto fetch = [&]() {
        nextValid = 0;
        if (window == TABLE_WINDOWS) return;

        const uint32_t v = ((uint32_t)k0 & WINDOW_MASK) + carry;
        k0 = (k0 >> WINDOW_BITS) | (k1 << (64 - WINDOW_BITS));
        k1 = (k1 >> WINDOW_BITS) | (k2 << (64 - WINDOW_BITS));
        k2 = (k2 >> WINDOW_BITS) | (k3 << (64 - WINDOW_BITS));
        k3 >>= WINDOW_BITS;

        // A digit in the upper half becomes the negative one below zero.
        carry = v > TABLE_ENTRIES;
        const uint32_t d = carry ? (1u << WINDOW_BITS) - v : v;
        if (d != 0) {
            next = table[(size_t)window * TABLE_ENTRIES + d - 1];
            nextNeg = carry;
            nextValid = 1;
        }
        window++;
    };

    // The first entry is simply taken, the second one is added to it with the
    // cheaper affine formula and only from the third one on is the general
    // addition needed. Every addition fetches the entry for the one after it
    // while it runs, see xyzz_add_mixed.
    //
    // The sum is kept in a local variable, because written through r every
    // addition would have to go through memory.
    xyzz sum;
    aff first;
    int have = 0;

    fetch();
#pragma unroll 1
    for (int i = 0; i < TABLE_WINDOWS; i++) {
        if (!nextValid) {
            fetch();
            continue;
        }
        aff q = next;
        fe_cneg(&q.y, nextNeg);

        if (have >= 2) {
            xyzz_add_mixed(&sum, &q, fetch);
        } else if (have == 1) {
            xyzz_add_affine(&sum, &first, &q, fetch);
            have = 2;
        } else {
            first = q;
            have = 1;
            fetch();
        }
    }

    if (have == 1) {
        sum.X = first.x;
        sum.Y = first.y;
        fe_one(&sum.ZZ);
        fe_one(&sum.ZZZ);
    }
    if (have != 0) *r = sum;
    return have != 0;
}

// fe_to_words converts a canonical field element into four big-endian words.
HD void fe_to_words(uint64_t w[4], const fe *a) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
        w[i] = ((uint64_t)a->d[7 - 2 * i] << 32) | a->d[6 - 2 * i];
    }
}
