// CUDA implementation of chantools' vanitygen node identity key search.
//
// This reproduces chantools' derivation exactly, including the non-standard
// left alignment of a private key with leading zero bytes at the account level
// (see lnd.DeriveChildren and btc/fasthd).
//
// Deriving the key of a seed takes three public keys: that of the account
// level key and those of its two non-hardened children, the second of which is
// the node identity key. Every one of them needs a modular inversion to get
// from the projective result of the scalar multiplication to the affine
// coordinates that are hashed or compared, and an inversion is more expensive
// than two scalar multiplications. So the seeds of a batch are arranged in
// columns, and the seeds of a column share one inversion per level.
//
// A batch runs as a pipeline of kernels that hand their state to each other
// through global memory:
//
//   k_account    seed -> master key -> the three hardened levels
//   k_pubkeys    private key -> public key, still in projective coordinates
//   k_children   public key -> non-hardened child key
//   k_match      public key -> compare with the wanted prefix
//
// with k_pubkeys and k_children repeated for the second non-hardened level.
// Hashing and curve arithmetic are kept in separate kernels on purpose: each
// needs most of the registers a thread can have, and a kernel that does both
// has to keep part of its state in memory, which costs more than handing the
// state over does.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include "secp256k1.cuh"
#include "sha512.cuh"

#define HARDENED 0x80000000u

// The lnd node identity path is m/1017'/coinType'/6'/0/0.
struct Path { uint32_t p[5]; };

// MasterPads holds the SHA-512 states after the two HMAC key blocks of the
// master key derivation. Its key is the constant "Bitcoin seed", so these are
// the same for every seed and are computed once on the host.
struct MasterPads { uint64_t inner[8], outer[8]; };

// Per seed flags.
#define FLAG_VALID 1u  // no invalid key was hit so far
#define FLAG_ODD 2u    // the y coordinate of the public key is odd

// ------------------------------------------------------------ derivation steps
//
// These are shared between the kernels and the host, which re-derives every
// hit the GPU reports before printing it.

// apply_child folds the HMAC output of a derivation step into the key and the
// chain code, and reports whether the step was valid.
HD int apply_child(uint64_t key[4], uint64_t cc[4], const uint64_t I[8]) {
    const int ok = sc_lt_n(I) && !sc_is_zero(I);
    sc_add(key, key, I);
#pragma unroll
    for (int i = 0; i < 4; i++) cc[i] = I[4 + i];
    return ok;
}

// child_msg builds the padded 37 byte HMAC message of a child derivation: one
// leading byte, a 32 byte body and the big-endian child index.
HD void child_msg(uint64_t msg[16], uint64_t first, const uint64_t body[4],
                  uint32_t index) {
    msg[0] = (first << 56) | (body[0] >> 8);
    msg[1] = (body[0] << 56) | (body[1] >> 8);
    msg[2] = (body[1] << 56) | (body[2] >> 8);
    msg[3] = (body[2] << 56) | (body[3] >> 8);
    msg[4] = (body[3] << 56) | ((uint64_t)index << 24) | 0x800000ULL;
#pragma unroll
    for (int i = 5; i < 16; i++) msg[i] = 0;
}

// derive_master computes the master key and chain code of a 16 byte seed,
// given as two big-endian words.
HD int derive_master(uint64_t key[4], uint64_t cc[4], uint64_t w0, uint64_t w1,
                     const MasterPads *pads) {
    uint64_t inner[8], outer[8], msg[16];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        inner[i] = pads->inner[i];
        outer[i] = pads->outer[i];
    }
    msg[0] = w0;
    msg[1] = w1;
    msg[2] = 0x8000000000000000ULL;
#pragma unroll
    for (int i = 3; i < 16; i++) msg[i] = 0;
    hmac_finish(outer, inner, msg, 16);

#pragma unroll
    for (int i = 0; i < 4; i++) {
        key[i] = outer[i];
        cc[i] = outer[4 + i];
    }
    return sc_lt_n(key) && !sc_is_zero(key);
}

// derive_hardened performs a hardened BIP32 step. When leftAlign is set the
// private key is hashed left aligned with its leading zero bytes stripped,
// which is the non-standard behaviour lnd's wallet exhibits at the account
// level.
HD int derive_hardened(uint64_t key[4], uint64_t cc[4], uint32_t index,
                       int leftAlign) {
    uint64_t body[4];
#pragma unroll
    for (int i = 0; i < 4; i++) body[i] = key[i];

    if (leftAlign) {
        // One key in 256 has a leading zero byte, so this loop almost never
        // runs. An all zero key stays all zero.
#pragma unroll 1
        for (int n = 0; n < 32 && (body[0] >> 56) == 0; n++) {
            body[0] = (body[0] << 8) | (body[1] >> 56);
            body[1] = (body[1] << 8) | (body[2] >> 56);
            body[2] = (body[2] << 8) | (body[3] >> 56);
            body[3] <<= 8;
        }
    }

    uint64_t msg[16], I[8];
    child_msg(msg, 0, body, index);
    hmac_sha512_key32(I, cc, msg, 37);
    return apply_child(key, cc, I);
}

// derive_normal performs a non-hardened BIP32 step from the already computed
// parent public key, given as its x coordinate and the parity of y.
HD int derive_normal(uint64_t key[4], uint64_t cc[4], uint32_t index,
                     const uint64_t x[4], int odd) {
    uint64_t msg[16], I[8];
    child_msg(msg, odd ? 3 : 2, x, index);
    hmac_sha512_key32(I, cc, msg, 37);
    return apply_child(key, cc, I);
}

// --------------------------------------------------------------------- kernels
//
// The batch of N seeds is laid out as T columns of B seeds: seed s belongs to
// column s % T and is its seed number s / T. The seeds of a column share one
// inversion per level, and their state sits T elements apart, so that threads
// working on neighbouring columns touch neighbouring memory.
//
// The kernels that work on columns run on a grid of `width` threads, which is
// exactly as many as the device can hold at once, and every thread works
// through the columns t, t + width, t + 2 * width and so on. See Pipeline for
// why.
//
// How many threads the device can hold depends on how many registers a thread
// needs: a multiprocessor has 64k of them, which is 8 warps of threads that
// use up to 255, 12 warps at up to 168 and 16 warps at up to 128. The launch
// bounds below tell the compiler which of these a kernel is going to be run
// with, so that it stays within that many registers. Without them the result
// depends on the compiler, and the one in the driver is more generous than
// the one in the toolkit. More warps are not better per se: fewer registers
// mean more work is done in memory. But the scalar multiplication spends much
// of its time waiting for table entries, which more warps cover up.
#ifndef PUBKEY_WARPS
#define PUBKEY_WARPS 12
#endif
#ifndef CHILD_WARPS
#define CHILD_WARPS 12
#endif
#ifndef MATCH_WARPS
#define MATCH_WARPS 12
#endif

// k_account takes every seed of the batch to its key and chain code at the
// account level, i.e. through the master key and the three hardened steps,
// none of which needs any elliptic curve arithmetic.
//
// The seeds are either read from seeds, two big-endian words each, or if that
// is null generated as (salt, ctr + s).
__global__ void k_account(uint64_t salt, uint64_t ctr, const uint64_t *seeds,
                          MasterPads pads, Path path, uint64_t *keys,
                          uint64_t *ccs, uint32_t *flags, uint32_t n) {
    const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;

    uint64_t w0 = salt, w1 = ctr + (uint64_t)s;
    if (seeds) {
        w0 = seeds[2 * (size_t)s];
        w1 = seeds[2 * (size_t)s + 1];
    }

    uint64_t key[4], cc[4];
    int ok = derive_master(key, cc, w0, w1, &pads);

    // Only the second hardened level hashes a key that may have been
    // truncated: the master key is taken verbatim, and btcwallet re-serializes
    // and thereby re-pads the key at the coin type and account level.
#pragma unroll 1
    for (int lv = 0; lv < 3; lv++) {
        ok &= derive_hardened(key, cc, path.p[lv], lv == 1);
    }

#pragma unroll
    for (int k = 0; k < 4; k++) {
        keys[4 * (size_t)s + k] = key[k];
        ccs[4 * (size_t)s + k] = cc[k];
    }
    flags[s] = ok ? FLAG_VALID : 0;
}

// k_pubkeys computes the public key of every seed's current private key.
//
// The points are left in projective coordinates. Making them affine takes a
// modular inversion each, which is by far the most expensive single operation
// here, so instead the denominators of a whole column are multiplied into one
// running product that is inverted once (Montgomery's trick). This kernel does
// the first half of that: next to every point it leaves the product of the
// denominators of the points before it in pre, and the inverse of the product
// of the whole column in invs. The kernel that needs the affine points unwinds
// that with affine_step while it walks over the column backwards.
//
// The running product is kept in invs rather than in a local variable, so that
// it does not take up registers during the scalar multiplication.
__global__ void __launch_bounds__(32 * PUBKEY_WARPS, 1)
k_pubkeys(const uint64_t *keys, const aff *table, xyzz *pts, fe *pre, fe *invs,
          uint32_t *flags, uint32_t T, uint32_t B, uint32_t width) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;

#pragma unroll 1
    for (uint32_t c = t; c < T; c += width) {
        fe_one(&invs[c]);

#pragma unroll 1
        for (uint32_t j = 0; j < B; j++) {
            const size_t s = (size_t)j * T + c;
            uint64_t key[4];
#pragma unroll
            for (int k = 0; k < 4; k++) key[k] = keys[4 * s + k];

            // A seed that hit an invalid key is carried along with a point
            // that leaves the product alone.
            xyzz p;
            if (!(flags[s] & FLAG_VALID) || !ecmult_base(&p, key, table)) {
                flags[s] = 0;
                fe_zero(&p.X);
                fe_zero(&p.Y);
                fe_one(&p.ZZ);
                fe_one(&p.ZZZ);
            }
            pts[s] = p;

            const fe acc = invs[c];
            pre[s] = acc;
            fe_mul(&invs[c], &acc, &p.ZZZ);
        }

        const fe acc = invs[c];
        fe_inv(&invs[c], &acc);
    }
}

// affine_step takes the point p off the product k_pubkeys built and returns
// its affine x coordinate as four big-endian words and the parity of y.
//
// inv is the inverse of the product of the ZZZ of all the points of the column
// up to this one, and pj the product of those before it, so their product is
// 1/ZZZ. That is 1/Z^3 and gives y, and ZZ/ZZZ is 1/Z, which squared gives x.
// Multiplying inv by ZZZ then leaves it ready for the point before.
HD uint32_t affine_step(uint64_t xw[4], fe *inv, const xyzz *p, const fe *pj) {
    fe i3, zi, x, y;
    fe_mul(&i3, inv, pj);
    fe_mul(inv, inv, &p->ZZZ);
    fe_mul(&y, &p->Y, &i3);
    fe_mul(&zi, &p->ZZ, &i3);
    fe_sqr(&zi, &zi);
    fe_mul(&x, &p->X, &zi);
    fe_normalize(&x, &x);
    fe_normalize(&y, &y);
    fe_to_words(xw, &x);
    return y.d[0] & 1;
}

// k_children derives the non-hardened child at the given index for every seed,
// from the public key k_pubkeys left behind.
__global__ void __launch_bounds__(32 * CHILD_WARPS, 1)
k_children(const xyzz *pts, const fe *pre, fe *invs, uint64_t *keys,
           uint64_t *ccs, uint32_t *flags, uint32_t index, uint32_t T,
           uint32_t B, uint32_t width) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;

#pragma unroll 1
    for (uint32_t c = t; c < T; c += width) {
#pragma unroll 1
        for (uint32_t j = B; j-- > 0;) {
            const size_t s = (size_t)j * T + c;

            // Like the running product in k_pubkeys, what is left of the
            // inverse lives in invs so that the hashing has the registers to
            // itself.
            uint64_t x[4];
            uint32_t odd;
            {
                const xyzz p = pts[s];
                const fe pj = pre[s];
                fe inv = invs[c];
                odd = affine_step(x, &inv, &p, &pj);
                invs[c] = inv;
            }
            if (!(flags[s] & FLAG_VALID)) continue;

            uint64_t key[4], cc[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                key[k] = keys[4 * s + k];
                cc[k] = ccs[4 * s + k];
            }
            const int ok = derive_normal(key, cc, index, x, odd);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                keys[4 * s + k] = key[k];
                ccs[4 * s + k] = cc[k];
            }
            if (!ok) flags[s] = 0;
        }
    }
}

// k_match finishes the public keys of the last level and compares them with
// the wanted prefix, given as the parity of y and a mask and value for the
// leading word of x. The lowest index of a matching seed goes to found.
//
// If pubx is not null the keys are written out instead: the x coordinate as
// four big-endian words, and the parity of y into the flags.
__global__ void __launch_bounds__(32 * MATCH_WARPS, 1)
k_match(const xyzz *pts, const fe *pre, const fe *invs, uint32_t *flags,
        uint64_t *pubx, uint64_t mask, uint64_t want, uint32_t wantOdd,
        unsigned long long *found, uint32_t T, uint32_t B, uint32_t width) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;

#pragma unroll 1
    for (uint32_t c = t; c < T; c += width) {
        fe inv = invs[c];

#pragma unroll 1
        for (uint32_t j = B; j-- > 0;) {
            const size_t s = (size_t)j * T + c;
            const xyzz p = pts[s];
            const fe pj = pre[s];
            uint64_t x[4];
            const uint32_t odd = affine_step(x, &inv, &p, &pj);
            if (!(flags[s] & FLAG_VALID)) continue;

            if (pubx) {
#pragma unroll
                for (int k = 0; k < 4; k++) pubx[4 * s + k] = x[k];
                flags[s] = FLAG_VALID | (odd ? FLAG_ODD : 0);
            } else if (odd == wantOdd && (x[0] & mask) == want) {
                atomicMin(found, (unsigned long long)s);
            }
        }
    }
}

// k_fieldtest runs every field operation on a list of operand pairs, so the
// host can compare the device arithmetic to its own.
struct FieldOut { fe mul, sqr, add, sub, nrm, inv; };

__global__ void k_fieldtest(const fe *a, const fe *b, FieldOut *o, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const fe x = a[i], y = b[i];
    FieldOut r;
    fe_mul(&r.mul, &x, &y);
    fe_sqr(&r.sqr, &x);
    fe_add(&r.add, &x, &y);
    fe_sub(&r.sub, &x, &y);
    fe_normalize(&r.nrm, &x);
    fe_inv(&r.inv, &x);
    o[i] = r;
}

// ------------------------------------------------------------------- host side

// h_double doubles a point (dbl-2008-s-1). Only the table build needs it.
static void h_double(xyzz *r, const xyzz *p) {
    fe U, V, W, S, M, X3, Y3, t;
    fe_add(&U, &p->Y, &p->Y);
    fe_sqr(&V, &U);
    fe_mul(&W, &U, &V);
    fe_mul(&S, &p->X, &V);
    fe_sqr(&M, &p->X);
    fe_add(&t, &M, &M);
    fe_add(&M, &M, &t);
    fe_sqr(&X3, &M);
    fe_sub(&X3, &X3, &S);
    fe_sub(&X3, &X3, &S);
    fe_sub(&t, &S, &X3);
    fe_mul(&Y3, &M, &t);
    fe_mul(&t, &W, &p->Y);
    fe_sub(&Y3, &Y3, &t);
    fe_mul(&r->ZZ, &V, &p->ZZ);
    fe_mul(&r->ZZZ, &W, &p->ZZZ);
    r->X = X3;
    r->Y = Y3;
}

static void h_from_affine(xyzz *p, const aff *q) {
    p->X = q->x;
    p->Y = q->y;
    fe_one(&p->ZZ);
    fe_one(&p->ZZZ);
}

// h_add adds an affine point to a projective one, including the cases the
// fast path in xyzz_add_mixed leaves out. A point with ZZ == 0 is infinity.
static void h_add(xyzz *p, const aff *q) {
    if (fe_is_zero(&p->ZZ)) {
        h_from_affine(p, q);
        return;
    }

    fe u2, s2;
    fe_mul(&u2, &q->x, &p->ZZ);
    fe_mul(&s2, &q->y, &p->ZZZ);
    fe_sub(&u2, &u2, &p->X);
    fe_sub(&s2, &s2, &p->Y);
    if (fe_is_zero(&u2)) {
        if (fe_is_zero(&s2)) {
            h_double(p, p);
        } else {
            fe_zero(&p->ZZ);
            fe_zero(&p->ZZZ);
        }
        return;
    }

    xyzz_add_mixed(p, q, no_op());
}

// h_batch_affine converts n points, none of which may be infinity, to affine
// coordinates with a single inversion.
static void h_batch_affine(aff *out, const xyzz *pts, size_t n) {
    std::vector<fe> pre(n);
    fe acc;
    fe_one(&acc);
    for (size_t i = 0; i < n; i++) {
        pre[i] = acc;
        fe_mul(&acc, &acc, &pts[i].ZZZ);
    }

    fe inv;
    fe_inv(&inv, &acc);
    for (size_t i = n; i-- > 0;) {
        fe i3, zi;
        fe_mul(&i3, &inv, &pre[i]);
        fe_mul(&inv, &inv, &pts[i].ZZZ);
        fe_mul(&out[i].y, &pts[i].Y, &i3);
        fe_mul(&zi, &pts[i].ZZ, &i3);
        fe_sqr(&zi, &zi);
        fe_mul(&out[i].x, &pts[i].X, &zi);
    }
}

// buildWindow fills in one window of the comb table: entry d-1 is d * base.
//
// The points are computed by repeated addition in projective coordinates and
// converted to affine a chunk at a time, so that a chunk shares one inversion
// without the whole window having to be held in projective form.
static void buildWindow(aff *window, const aff &base) {
    const uint32_t chunk = 4096;
    std::vector<xyzz> pts(chunk);

    xyzz q;
    fe_zero(&q.X);
    fe_zero(&q.Y);
    fe_zero(&q.ZZ);
    fe_zero(&q.ZZZ);
    for (uint32_t done = 0; done < TABLE_ENTRIES;) {
        uint32_t n = 0;
        for (; n < chunk && done + n < TABLE_ENTRIES; n++) {
            h_add(&q, &base);
            pts[n] = q;
        }
        h_batch_affine(&window[done], pts.data(), n);
        done += n;
    }
}

// basePoint returns the generator G.
static aff basePoint() {
    static const uint8_t GX[32] = {
        0x79, 0xBE, 0x66, 0x7E, 0xF9, 0xDC, 0xBB, 0xAC, 0x55, 0xA0, 0x62,
        0x95, 0xCE, 0x87, 0x0B, 0x07, 0x02, 0x9B, 0xFC, 0xDB, 0x2D, 0xCE,
        0x28, 0xD9, 0x59, 0xF2, 0x81, 0x5B, 0x16, 0xF8, 0x17, 0x98};
    static const uint8_t GY[32] = {
        0x48, 0x3A, 0xDA, 0x77, 0x26, 0xA3, 0xC4, 0x65, 0x5D, 0xA4, 0xFB,
        0xFC, 0x0E, 0x11, 0x08, 0xA8, 0xFD, 0x17, 0xB4, 0x48, 0xA6, 0x85,
        0x54, 0x19, 0x9C, 0x47, 0xD0, 0x8F, 0xFB, 0x10, 0xD4, 0xB8};
    aff g;
    fe_from_bytes(&g.x, GX);
    fe_from_bytes(&g.y, GY);
    return g;
}

// buildTable computes the comb table of base point multiples, see
// secp256k1.cuh for the layout. A wide window means millions of points, so
// the windows are built in parallel.
static std::vector<aff> buildTable() {
    // The base of window i is 2^(i * WINDOW_BITS) * G.
    std::vector<aff> bases(TABLE_WINDOWS);
    bases[0] = basePoint();
    for (int i = 1; i < TABLE_WINDOWS; i++) {
        xyzz q;
        h_from_affine(&q, &bases[i - 1]);
        for (int k = 0; k < WINDOW_BITS; k++) h_double(&q, &q);
        h_batch_affine(&bases[i], &q, 1);
    }

    std::vector<aff> table(TABLE_SIZE);
    std::atomic<int> next(0);
    std::vector<std::thread> workers;
    const unsigned hw = std::thread::hardware_concurrency();
    const int n = std::min<int>(TABLE_WINDOWS, hw ? hw : 1);
    for (int w = 0; w < n; w++) {
        workers.emplace_back([&] {
            for (int i; (i = next.fetch_add(1)) < TABLE_WINDOWS;) {
                buildWindow(&table[(size_t)i * TABLE_ENTRIES], bases[i]);
            }
        });
    }
    for (auto &t : workers) t.join();

    return table;
}

static MasterPads masterPads() {
    // "Bitcoin seed", zero padded.
    const uint64_t key[2] = {0x426974636f696e20ULL, 0x7365656400000000ULL};
    MasterPads pads;
    hmac_pad_state(pads.inner, key, 2, HMAC_IPAD);
    hmac_pad_state(pads.outer, key, 2, HMAC_OPAD);
    return pads;
}

// hostPubSlow computes the public key of a private key by plain double and
// add, which shares nothing with the comb table or its digits.
static int hostPubSlow(uint64_t x[4], int *odd, const uint64_t key[4]) {
    const aff g = basePoint();
    xyzz p;
    fe_zero(&p.X);
    fe_zero(&p.Y);
    fe_zero(&p.ZZ);
    fe_zero(&p.ZZZ);
    for (int bit = 255; bit >= 0; bit--) {
        if (!fe_is_zero(&p.ZZ)) h_double(&p, &p);
        if ((key[3 - bit / 64] >> (bit % 64)) & 1) h_add(&p, &g);
    }
    if (fe_is_zero(&p.ZZ)) return 0;
    aff a;
    h_batch_affine(&a, &p, 1);
    fe_to_words(x, &a.x);
    *odd = fe_is_odd(&a.y);
    return 1;
}

// hostPub computes the public key of a private key on the CPU: through the
// comb table like the GPU does, or without one if table is null.
static int hostPub(uint64_t x[4], int *odd, const uint64_t key[4],
                   const aff *table) {
    if (!table) return hostPubSlow(x, odd, key);

    xyzz p;
    if (!ecmult_base(&p, key, table)) return 0;
    aff a;
    h_batch_affine(&a, &p, 1);
    fe_to_words(x, &a.x);
    *odd = fe_is_odd(&a.y);
    return 1;
}

// hostDerive derives the node identity key of a single seed on the CPU. It is
// what every result of the GPU is checked against. Without a table it shares
// nothing with the GPU but the hashing and the field arithmetic.
static int hostDerive(uint64_t x[4], int *odd, uint64_t w0, uint64_t w1,
                      const MasterPads &pads, const Path &path,
                      const aff *table) {
    uint64_t key[4], cc[4];
    int ok = derive_master(key, cc, w0, w1, &pads);
    for (int lv = 0; lv < 3; lv++) {
        ok &= derive_hardened(key, cc, path.p[lv], lv == 1);
    }
    for (int lv = 3; lv < 5; lv++) {
        if (!hostPub(x, odd, key, table)) return 0;
        ok &= derive_normal(key, cc, path.p[lv], x, *odd);
    }
    if (!hostPub(x, odd, key, table)) return 0;
    return ok;
}

// Config is the geometry of a run. The defaults were tuned on an RTX 5060 Ti,
// see README.md.
struct Config {
    uint32_t batch = 1 << 22;  // seeds per batch, rounded to whole columns
    int depth = 128;           // seeds per column, i.e. sharing an inversion
    int warps = 0;             // limit of warps per multiprocessor, 0 for none
    int hashBlock = 256;       // threads per block of k_account

    // An explicit grid of this many columns and threads instead of one that
    // fills the device, for testing.
    uint32_t columns = 0, width = 0;
};

// Target is the public key prefix to look for.
struct Target {
    uint64_t mask = ~0ULL, want = 0;
    uint32_t odd = 0;
};

static void check(cudaError_t err, const char *what) {
    if (err == cudaSuccess) return;
    fprintf(stderr, "\n%s: %s\n", what, cudaGetErrorString(err));
    exit(1);
}

// Grid is the launch geometry of a kernel that works on columns.
struct Grid {
    int blocks = 0, blockSize = 0;
    uint32_t width() const { return (uint32_t)blocks * blockSize; }
};

// Pipeline owns the device buffers of one batch and runs it.
struct Pipeline {
    Config cfg;
    Path path;
    MasterPads pads;

    // The kernels that work on columns run as one block per multiprocessor
    // with as many warps as the kernel was built for, and every thread works
    // through several columns. All threads are then resident for the whole
    // launch and the device has no choice but to spread them evenly. Left to
    // distribute a grid of many small blocks it keeps some multiprocessors
    // short while others are full, and a grid that needs several rounds of
    // blocks ends on a round that fills only part of the device; both were
    // measured to cost up to a fifth of the throughput.
    //
    // For every thread to get the same number of columns, the number of
    // columns T is a multiple of the width of every one of those grids.
    Grid gPub, gChild, gMatch;
    uint32_t T = 0, N = 0;

    aff *table = nullptr;
    uint64_t *keys = nullptr, *ccs = nullptr;
    xyzz *pts = nullptr;
    fe *pre = nullptr, *invs = nullptr;
    uint32_t *flags = nullptr;
    unsigned long long *found = nullptr;

    // Only allocated when deriving given seeds.
    uint64_t *seeds = nullptr, *pubx = nullptr;

    // Seconds spent per kernel, only filled in when profiling.
    bool profile = false;
    double stage[4] = {0, 0, 0, 0};

    template <typename K>
    Grid columnGrid(K kernel, int sms, int warps) const {
        Grid g;
        if (cfg.width > 0) {
            g.blockSize = 32;
            g.blocks = (int)cfg.width / 32;
            return g;
        }

        // Fewer warps than the kernel was built for if asked to, or if a
        // block of that size does not fit this device.
        if (cfg.warps > 0 && cfg.warps < warps) warps = cfg.warps;
        for (; warps > 1; warps--) {
            int fits = 0;
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                      &fits, kernel, 32 * warps, 0), "occupancy");
            if (fits >= 1) break;
        }
        g.blockSize = 32 * warps;
        g.blocks = sms;
        return g;
    }

    static uint64_t lcm(uint64_t a, uint64_t b) {
        uint64_t x = a, y = b;
        while (y != 0) {
            const uint64_t r = x % y;
            x = y;
            y = r;
        }
        return a / x * b;
    }

    Pipeline(const Config &c, const Path &p, const std::vector<aff> &hTable)
        : cfg(c), path(p), pads(masterPads()) {
        int dev = 0;
        cudaDeviceProp prop;
        check(cudaGetDevice(&dev), "device");
        check(cudaGetDeviceProperties(&prop, dev), "device properties");
        const int sms = prop.multiProcessorCount;

        gPub = columnGrid(k_pubkeys, sms, PUBKEY_WARPS);
        gChild = columnGrid(k_children, sms, CHILD_WARPS);
        gMatch = columnGrid(k_match, sms, MATCH_WARPS);
        if (cfg.columns > 0) {
            T = cfg.columns;
        } else {
            const uint64_t unit = lcm(lcm(gPub.width(), gChild.width()),
                                      gMatch.width());
            const uint64_t want = cfg.batch / (uint64_t)cfg.depth;
            T = (uint32_t)(unit * std::max<uint64_t>(1, (want + unit / 2) /
                                                            unit));
        }
        N = T * (uint32_t)cfg.depth;

        const size_t n = N;
        check(cudaMalloc(&table, hTable.size() * sizeof(aff)), "table");
        check(cudaMemcpy(table, hTable.data(), hTable.size() * sizeof(aff),
                         cudaMemcpyHostToDevice), "table upload");
        check(cudaMalloc(&keys, n * 32), "keys");
        check(cudaMalloc(&ccs, n * 32), "chain codes");
        check(cudaMalloc(&pts, n * sizeof(xyzz)), "points");
        check(cudaMalloc(&pre, n * sizeof(fe)), "products");
        check(cudaMalloc(&invs, (size_t)T * sizeof(fe)), "inverses");
        check(cudaMalloc(&flags, n * sizeof(uint32_t)), "flags");
        check(cudaMalloc(&found, sizeof(unsigned long long)), "result");
    }

    ~Pipeline() {
        cudaFree(table);
        cudaFree(keys);
        cudaFree(ccs);
        cudaFree(pts);
        cudaFree(pre);
        cudaFree(invs);
        cudaFree(flags);
        cudaFree(found);
        cudaFree(seeds);
        cudaFree(pubx);
    }

    // lap is called after every kernel launch. A launch that fails, for
    // example because the block size is not valid for the kernel, is only
    // reported through the last error and would otherwise go unnoticed.
    void lap(int which, std::chrono::steady_clock::time_point &t0) {
        check(cudaGetLastError(), "kernel launch");
        if (!profile) return;
        check(cudaDeviceSynchronize(), "kernel");
        const auto now = std::chrono::steady_clock::now();
        stage[which] += std::chrono::duration<double>(now - t0).count();
        t0 = now;
    }

    // run derives one batch. The seeds are (salt, ctr + s), or the ones in
    // the seeds buffer if fromBuffer is set. With a target the lowest
    // matching seed index is returned, or -1 if there is none; without one the
    // public keys are left in pubx and the flags.
    long long run(uint64_t salt, uint64_t ctr, bool fromBuffer,
                  const Target *target) {
        const uint32_t B = (uint32_t)cfg.depth;
        const int hashBlocks = (int)((N + cfg.hashBlock - 1) / cfg.hashBlock);
        auto t0 = std::chrono::steady_clock::now();

        if (target) {
            const unsigned long long none = ~0ULL;
            check(cudaMemcpy(found, &none, sizeof(none),
                             cudaMemcpyHostToDevice), "reset");
            if (profile) t0 = std::chrono::steady_clock::now();
        }

        k_account<<<hashBlocks, cfg.hashBlock>>>(
            salt, ctr, fromBuffer ? seeds : nullptr, pads, path, keys, ccs,
            flags, N);
        lap(0, t0);

        for (int lv = 3; lv < 5; lv++) {
            k_pubkeys<<<gPub.blocks, gPub.blockSize>>>(
                keys, table, pts, pre, invs, flags, T, B, gPub.width());
            lap(1, t0);
            k_children<<<gChild.blocks, gChild.blockSize>>>(
                pts, pre, invs, keys, ccs, flags, path.p[lv], T, B,
                gChild.width());
            lap(2, t0);
        }

        k_pubkeys<<<gPub.blocks, gPub.blockSize>>>(
            keys, table, pts, pre, invs, flags, T, B, gPub.width());
        lap(1, t0);
        k_match<<<gMatch.blocks, gMatch.blockSize>>>(
            pts, pre, invs, flags, target ? nullptr : pubx,
            target ? target->mask : 0, target ? target->want : 0,
            target ? target->odd : 0, found, T, B, gMatch.width());
        lap(3, t0);

        check(cudaDeviceSynchronize(), "kernel");
        if (!target) return -1;

        unsigned long long hit;
        check(cudaMemcpy(&hit, found, sizeof(hit), cudaMemcpyDeviceToHost),
              "result");
        return hit == ~0ULL ? -1 : (long long)hit;
    }

    // derive computes the public keys of n given seeds, two big-endian words
    // each, a batch at a time. With a target it returns the lowest index of a
    // seed whose key matches instead, or -1.
    long long derive(const uint64_t *hSeeds, size_t n, uint64_t *hPubx,
                     uint32_t *hFlags, const Target *target = nullptr) {
        if (!seeds) {
            check(cudaMalloc(&seeds, (size_t)N * 16), "seeds");
            check(cudaMalloc(&pubx, (size_t)N * 32), "public keys");
        }

        std::vector<uint64_t> chunk(2 * (size_t)N);
        for (size_t off = 0; off < n; off += N) {
            const size_t cnt = std::min((size_t)N, n - off);
            std::fill(chunk.begin(), chunk.end(), 0);
            memcpy(chunk.data(), &hSeeds[2 * off], cnt * 16);
            check(cudaMemcpy(seeds, chunk.data(), chunk.size() * 8,
                             cudaMemcpyHostToDevice), "seed upload");

            const long long hit = run(0, 0, true, target);
            if (target) {
                // The padding of the last batch is not a seed that was asked
                // for.
                if (hit >= 0 && (size_t)hit < cnt) return (long long)off + hit;
                continue;
            }
            check(cudaMemcpy(&hPubx[4 * off], pubx, cnt * 32,
                             cudaMemcpyDeviceToHost), "public keys");
            check(cudaMemcpy(&hFlags[off], flags, cnt * sizeof(uint32_t),
                             cudaMemcpyDeviceToHost), "flags");
        }
        return -1;
    }

    void describe(char *buf, size_t len) const {
        snprintf(buf, len, "batch %u = %u columns x %d, warps per SM %d/%d/%d",
                 N, T, cfg.depth, gPub.blockSize / 32, gChild.blockSize / 32,
                 gMatch.blockSize / 32);
    }
};

// fmtNum formats n with thousands separators into buf.
static const char *fmtNum(char *buf, unsigned long long n) {
    char tmp[32];
    int len = snprintf(tmp, sizeof(tmp), "%llu", n);
    int commas = (len - 1) / 3, o = len + commas;
    buf[o] = 0;
    for (int i = len - 1, j = o - 1, k = 0; i >= 0; i--, j--) {
        buf[j] = tmp[i];
        if (++k == 3 && i > 0) { buf[--j] = ','; k = 0; }
    }
    return buf;
}

// fmtDuration renders seconds as e.g. 1h02m03s.
static const char *fmtDuration(char *buf, double secs) {
    int t = (int)secs, h = t / 3600, m = (t % 3600) / 60, sec = t % 60;
    if (h > 0) snprintf(buf, 32, "%dh%02dm%02ds", h, m, sec);
    else if (m > 0) snprintf(buf, 32, "%dm%02ds", m, sec);
    else snprintf(buf, 32, "%ds", sec);
    return buf;
}

static bool hexToBytes(const char *h, uint8_t *out, int n) {
    for (int i = 0; i < n; i++) {
        unsigned v;
        if (sscanf(h + 2 * i, "%2x", &v) != 1) return false;
        out[i] = (uint8_t)v;
    }
    return true;
}

static uint64_t be64(const uint8_t *b) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v = (v << 8) | b[i];
    return v;
}

static void putBe64(uint8_t *b, uint64_t v) {
    for (int i = 0; i < 8; i++) b[i] = (uint8_t)(v >> (56 - 8 * i));
}

// printPub prints a compressed public key.
static void printPub(const uint64_t x[4], int odd) {
    printf("%02x", odd ? 3 : 2);
    for (int i = 0; i < 4; i++) printf("%016llx", (unsigned long long)x[i]);
}

static uint64_t rngState = 0x9e3779b97f4a7c15ULL;
static uint64_t rng() {
    rngState ^= rngState << 13;
    rngState ^= rngState >> 7;
    rngState ^= rngState << 17;
    return rngState;
}

// parseConfig reads the optional geometry arguments that follow the mode
// specific ones.
static Config parseConfig(int argc, char **argv, int first) {
    Config c;
    const int lg = argc > first ? atoi(argv[first]) : 22;
    if (argc > first + 1) c.depth = atoi(argv[first + 1]);
    if (argc > first + 2) c.warps = atoi(argv[first + 2]);
    if (argc > first + 3) c.hashBlock = atoi(argv[first + 3]);
    if (lg < 10 || lg > 28 || c.depth < 1 || c.warps < 0 ||
        c.hashBlock < 1 || c.hashBlock > 1024) {
        fprintf(stderr, "invalid geometry\n");
        exit(1);
    }
    c.batch = 1u << lg;
    return c;
}

// selfTest checks every layer against something independent of it: the field
// arithmetic of the device against the portable host code, the hashing
// against published vectors, the table against known points and finally the
// whole pipeline against the host derivation.
static int selfTest(const Path &path, const std::vector<aff> &hTable) {
    int failed = 0;
    auto report = [&](const char *name, bool ok) {
        printf("%-34s %s\n", name, ok ? "ok" : "FAILED");
        if (!ok) failed++;
    };

    // SHA-512("abc") and the well known "quick brown fox" HMAC.
    {
        uint8_t d[64];
        sha512_bytes(d, (const uint8_t *)"abc", 3);
        static const uint8_t want[8] = {0xdd, 0xaf, 0x35, 0xa1,
                                        0x93, 0x61, 0x7a, 0xba};
        report("sha512", memcmp(d, want, 8) == 0);

        const char *text = "The quick brown fox jumps over the lazy dog";
        const uint64_t key[1] = {0x6b65790000000000ULL};  // "key"
        uint64_t inner[8], outer[8], msg[16] = {0};
        for (int i = 0; i < 43; i++) {
            msg[i / 8] |= (uint64_t)(uint8_t)text[i] << (56 - 8 * (i % 8));
        }
        msg[43 / 8] |= (uint64_t)0x80 << (56 - 8 * (43 % 8));
        hmac_pad_state(inner, key, 1, HMAC_IPAD);
        hmac_pad_state(outer, key, 1, HMAC_OPAD);
        hmac_finish(outer, inner, msg, 43);
        report("hmac-sha512", outer[0] == 0xb42af09057bac1e2ULL &&
                              outer[1] == 0xd41708e48a902e09ULL);
    }

    // 1*G and 2*G through the table.
    {
        uint64_t x[4];
        int odd;
        const uint64_t one[4] = {0, 0, 0, 1}, two[4] = {0, 0, 0, 2};
        bool ok = hostPub(x, &odd, one, hTable.data()) && !odd &&
                  x[0] == 0x79be667ef9dcbbacULL && x[3] == 0x59f2815b16f81798ULL;
        ok = ok && hostPub(x, &odd, two, hTable.data()) && !odd &&
             x[0] == 0xc6047f9441ed7d6dULL && x[3] == 0xabac09b95c709ee5ULL;
        report("base point table", ok);
    }

    // The fixed base multiplication against plain double and add, on scalars
    // that sit on the edges of the signed digits and on random ones.
    {
        std::vector<std::array<uint64_t, 4>> keys;
        auto add = [&](uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
            keys.push_back({a, b, c, d});
        };
        const uint64_t half = TABLE_ENTRIES, full = 1ULL << WINDOW_BITS;
        for (uint64_t k : {half - 1, half, half + 1, full - 1, full, full + 1,
                           full + half, full * half, full * half + half,
                           full * (half + 1), full * full - 1}) {
            if (k != 0) add(0, 0, 0, k);
        }
        // Every window at, just below and just above half, and all ones.
        for (int delta = -1; delta <= 2; delta++) {
            std::array<uint64_t, 4> k = {0, 0, 0, 0};
            for (int bit = 0; bit + WINDOW_BITS <= 255; bit += WINDOW_BITS) {
                const uint64_t dgt = delta == 2 ? full - 1 : half + delta;
                for (int j = 0; j < WINDOW_BITS; j++) {
                    if ((dgt >> j) & 1) {
                        k[3 - (bit + j) / 64] |= 1ULL << ((bit + j) % 64);
                    }
                }
            }
            keys.push_back(k);
        }
        add(SC_N0, SC_N1, SC_N2, SC_N3 - 1);        // n - 1
        add(SC_N0, SC_N1, SC_N2, SC_N3 - 2);
        add(SC_N0 >> 1, ~0ULL, 0x5D576E7357A4501DULL, 0xDFE92F46681B20A0ULL);
        add(SC_N0 >> 1, ~0ULL, 0x5D576E7357A4501DULL, 0xDFE92F46681B20A1ULL);
        add(1ULL << 63, 0, 0, 0);
        add(~0ULL >> 1, ~0ULL, ~0ULL, ~0ULL);
        for (int i = 0; i < 1500; i++) {
            std::array<uint64_t, 4> k = {rng(), rng(), rng(), rng()};
            // Runs of ones and zeros make for long carry chains.
            if (i % 3 == 1) k[rng() % 4] = ~0ULL;
            if (i % 3 == 2) k[rng() % 4] = 0;
            if (!sc_lt_n(k.data())) k[0] >>= 1;
            if (sc_is_zero(k.data())) k[3] = 1;
            keys.push_back(k);
        }

        int bad = 0;
        for (auto &k : keys) {
            uint64_t x1[4], x2[4];
            int o1 = 0, o2 = 0;
            const int ok1 = hostPub(x1, &o1, k.data(), hTable.data());
            const int ok2 = hostPubSlow(x2, &o2, k.data());
            if (!ok1 || !ok2 || o1 != o2 || memcmp(x1, x2, 32) != 0) bad++;
        }
        char name[64];
        snprintf(name, sizeof(name), "fixed base mult (%zu scalars)",
                 keys.size());
        report(name, bad == 0);
    }

    // Device field arithmetic against the host, on values chosen to hit every
    // carry and wrap around case as well as on random ones.
    {
        std::vector<fe> edge;
        auto mk = [&](uint32_t d0, uint32_t d1, uint32_t rest) {
            fe e;
            e.d[0] = d0;
            e.d[1] = d1;
            for (int i = 2; i < 8; i++) e.d[i] = rest;
            edge.push_back(e);
        };
        const uint32_t F = 0xFFFFFFFF;
        mk(0, 0, 0); mk(1, 0, 0); mk(2, 0, 0); mk(976, 1, 0); mk(977, 1, 0);
        mk(978, 1, 0); mk(F, 0, 0); mk(0, 1, 0); mk(0xFFFFFC2E, F - 1, F);
        mk(0xFFFFFC2F, F - 1, F); mk(0xFFFFFC30, F - 1, F); mk(F, F, F);
        mk(F - 1, F, F); mk(0, 0, F); mk(0, F, F); mk(F, 0, F);
        mk(0xFFFFFC2F, F - 2, F); mk(0, 0, 0x80000000); mk(F, F, 0x7FFFFFFF);
        for (int hole = 0; hole < 8; hole++) {
            fe e;
            for (int i = 0; i < 8; i++) e.d[i] = F;
            e.d[hole] = 0;
            edge.push_back(e);
            for (int i = 0; i < 8; i++) e.d[i] = 0;
            e.d[hole] = F;
            edge.push_back(e);
        }

        std::vector<fe> A, B;
        for (auto &x : edge) {
            for (auto &y : edge) { A.push_back(x); B.push_back(y); }
        }
        for (int i = 0; i < 200000; i++) {
            fe x, y;
            for (int j = 0; j < 8; j++) {
                x.d[j] = (uint32_t)(rng() >> 16);
                y.d[j] = (uint32_t)(rng() >> 16);
            }
            // Bias towards runs of ones and zeros.
            switch (rng() % 8) {
            case 0: for (int j = rng() % 8; j < 8; j++) x.d[j] = F; break;
            case 1: for (int j = rng() % 8; j < 8; j++) y.d[j] = F; break;
            case 2:
                for (int j = rng() % 8; j < 8; j++) x.d[j] = F;
                for (int j = rng() % 8; j < 8; j++) y.d[j] = F;
                break;
            case 3: for (int j = rng() % 8; j < 8; j++) x.d[j] = 0; break;
            case 4: x = edge[rng() % edge.size()]; break;
            case 5: y = edge[rng() % edge.size()]; x.d[rng() % 8] = F; break;
            }
            A.push_back(x);
            B.push_back(y);
        }

        const int n = (int)A.size();
        fe *dA, *dB;
        FieldOut *dO;
        cudaMalloc(&dA, n * sizeof(fe));
        cudaMalloc(&dB, n * sizeof(fe));
        cudaMalloc(&dO, n * sizeof(FieldOut));
        cudaMemcpy(dA, A.data(), n * sizeof(fe), cudaMemcpyHostToDevice);
        cudaMemcpy(dB, B.data(), n * sizeof(fe), cudaMemcpyHostToDevice);
        k_fieldtest<<<(n + 127) / 128, 128>>>(dA, dB, dO, n);
        check(cudaDeviceSynchronize(), "k_fieldtest");
        std::vector<FieldOut> O(n);
        cudaMemcpy(O.data(), dO, n * sizeof(FieldOut), cudaMemcpyDeviceToHost);
        cudaFree(dA);
        cudaFree(dB);
        cudaFree(dO);

        int bad = 0;
        const char *dump = getenv("FIELD_DUMP");
        FILE *f = dump ? fopen(dump, "w") : nullptr;
        auto pr = [&](const fe &v) {
            for (int i = 7; i >= 0; i--) fprintf(f, "%08x", v.d[i]);
            fputc(' ', f);
        };
        for (int i = 0; i < n; i++) {
            FieldOut h, g = O[i];
            fe_mul(&h.mul, &A[i], &B[i]);
            fe_sqr(&h.sqr, &A[i]);
            fe_add(&h.add, &A[i], &B[i]);
            fe_sub(&h.sub, &A[i], &B[i]);
            fe_normalize(&h.nrm, &A[i]);
            // The host inversion is slow, so only spot check it; the product
            // with the operand being one is checked for all of them.
            fe one, chk;
            fe_one(&one);
            fe_mul(&chk, &g.inv, &A[i]);
            const bool invOk = fe_is_zero(&A[i]) ? fe_is_zero(&g.inv)
                                                 : memcmp(&chk, &one, 32) == 0;

            // Device results are lazily reduced, the host ones canonical.
            if (f) {
                pr(A[i]); pr(B[i]); pr(g.mul); pr(g.sqr); pr(g.add);
                pr(g.sub); pr(g.nrm); pr(g.inv);
                fputc('\n', f);
            }
            fe_normalize(&g.mul, &g.mul);
            fe_normalize(&g.sqr, &g.sqr);
            fe_normalize(&g.add, &g.add);
            fe_normalize(&g.sub, &g.sub);
            if (memcmp(&g.mul, &h.mul, 32) || memcmp(&g.sqr, &h.sqr, 32) ||
                memcmp(&g.add, &h.add, 32) || memcmp(&g.sub, &h.sub, 32) ||
                memcmp(&g.nrm, &h.nrm, 32) || !invOk) {
                bad++;
            }
        }
        if (f) fclose(f);
        char name[64];
        snprintf(name, sizeof(name), "field arithmetic (%d vectors)", n);
        report(name, bad == 0);
    }

    // The pipeline against the host derivation: once on a small grid where
    // every seed is checked, every thread works through several columns and
    // the seeds span several batches, and once on the real grid, where a
    // sample is checked.
    for (int round = 0; round < 2; round++) {
        Config cfg;
        if (round == 0) {
            cfg.depth = 16;
            cfg.columns = 1024;
            cfg.width = 128;
        }
        Pipeline pl(cfg, path, hTable);
        const size_t n = round == 0 ? 4 * (size_t)pl.N - 1000 : pl.N;

        std::vector<uint64_t> seeds(2 * n), pubx(4 * n);
        std::vector<uint32_t> flags(n);
        for (auto &w : seeds) w = rng();
        pl.derive(seeds.data(), n, pubx.data(), flags.data());

        const size_t checks = round == 0 ? n : 50000;
        std::atomic<int> bad(0);
        std::vector<std::thread> workers;
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        for (unsigned w = 0; w < hw; w++) {
            workers.emplace_back([&, w] {
                for (size_t c = w; c < checks; c += hw) {
                    // The sample covers both ends of the grid and is spread
                    // over the rest of it.
                    size_t i = c;
                    if (checks < n) {
                        if (c >= checks / 2) i = n - 1 - (c - checks / 2);
                        if (c % 4 == 3) i = (c * 0x9E3779B97F4A7C15ULL) % n;
                    }
                    uint64_t x[4];
                    int odd;
                    const int ok = hostDerive(x, &odd, seeds[2 * i],
                                              seeds[2 * i + 1], pl.pads, path,
                                              hTable.data());
                    const bool gOk = flags[i] & FLAG_VALID;
                    if (ok != gOk ||
                        (ok && (memcmp(x, &pubx[4 * i], 32) != 0 ||
                                odd != ((flags[i] & FLAG_ODD) != 0)))) {
                        bad++;
                    }
                }
            });
        }
        for (auto &t : workers) t.join();

        char name[64];
        snprintf(name, sizeof(name), "%s grid (%zu of %zu seeds)",
                 round == 0 ? "small" : "full", checks, n);
        report(name, bad == 0);

        // And the search path: look for the key of one of those seeds.
        const size_t pick = (2 * n) / 3;
        Target tg;
        tg.want = pubx[4 * pick];
        tg.odd = (flags[pick] & FLAG_ODD) != 0;
        report("prefix match",
               pl.derive(seeds.data(), n, nullptr, nullptr, &tg) ==
                   (long long)pick);
    }

    printf("%s\n", failed ? "SELF TEST FAILED" : "self test passed");
    return failed ? 1 : 0;
}

static int usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s <mode> [args] [geometry]\n\n"
            "  search <prefixhex>   find a seed for the given prefix\n"
            "  bench <seconds>      throughput benchmark\n"
            "  profile <seconds>    time spent per kernel\n"
            "  verify <seedfile>    derive a file of hex seeds, one per line\n"
            "  selftest             check the implementation against itself\n\n"
            "geometry: [log2 batch] [depth] [warps] [hash block], see\n"
            "          README.md\n",
            argv0);
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 2) return usage(argv[0]);
    const char *mode = argv[1];

    Path path = {{HARDENED + 1017, HARDENED + 0, HARDENED + 6, 0, 0}};

    fprintf(stderr, "building base point table (%d windows x %u entries, "
                    "%.1f MB)...\n", TABLE_WINDOWS, TABLE_ENTRIES,
            (double)TABLE_SIZE * sizeof(aff) / 1048576.0);
    std::vector<aff> hTable = buildTable();

    if (strcmp(mode, "selftest") == 0) return selfTest(path, hTable);

    // Everything else only needs the table on the device.
    const auto release = [&hTable] { std::vector<aff>().swap(hTable); };

    if (strcmp(mode, "verify") == 0) {
        if (argc < 3) return usage(argv[0]);
        FILE *f = fopen(argv[2], "r");
        if (!f) { perror("open"); return 1; }
        std::vector<uint64_t> seeds;
        char line[128];
        while (fgets(line, sizeof(line), f)) {
            uint8_t b[16];
            if (strlen(line) < 32 || !hexToBytes(line, b, 16)) continue;
            seeds.push_back(be64(b));
            seeds.push_back(be64(b + 8));
        }
        fclose(f);

        const size_t n = seeds.size() / 2;
        if (n == 0) return 0;
        Pipeline pl(parseConfig(argc, argv, 3), path, hTable);
        release();
        std::vector<uint64_t> pubx(4 * n);
        std::vector<uint32_t> flags(n);
        pl.derive(seeds.data(), n, pubx.data(), flags.data());
        for (size_t i = 0; i < n; i++) {
            if (!(flags[i] & FLAG_VALID)) { printf("INVALID\n"); continue; }
            printPub(&pubx[4 * i], (flags[i] & FLAG_ODD) != 0);
            printf("\n");
        }
        return 0;
    }

    if (strcmp(mode, "bench") == 0 || strcmp(mode, "profile") == 0) {
        if (argc < 3) return usage(argv[0]);
        const double secs = atof(argv[2]);
        Pipeline pl(parseConfig(argc, argv, 3), path, hTable);
        release();
        pl.profile = strcmp(mode, "profile") == 0;

        // A prefix that never matches, so the run is never cut short.
        Target tg;
        tg.want = 0x0123456789abcdefULL;

        // The first batch pays for the driver compiling the kernels.
        pl.run(1, 0, false, &tg);
        memset(pl.stage, 0, sizeof(pl.stage));

        uint64_t total = 0;
        const auto start = std::chrono::steady_clock::now();
        double elapsed = 0;
        while (elapsed < secs) {
            pl.run(1, total, false, &tg);
            total += pl.N;
            elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count();
        }

        if (pl.profile) {
            const char *names[4] = {"k_account  (14 sha512)", "k_pubkeys  (x3)",
                                    "k_children (8 sha512)", "k_match"};
            for (int i = 0; i < 4; i++) {
                printf("%-22s %6.2f ns/seed  %5.1f%%\n", names[i],
                       pl.stage[i] / total * 1e9, 100 * pl.stage[i] / elapsed);
            }
        }
        char geo[128];
        pl.describe(geo, sizeof(geo));
        printf("%s -> %.0f seeds/s\n", geo, total / elapsed);
        return 0;
    }

    if (strcmp(mode, "search") == 0) {
        if (argc < 3) return usage(argv[0]);
        const int hexLen = (int)strlen(argv[2]);
        if (hexLen % 2 != 0) {
            fprintf(stderr, "prefix must have an even number of hex "
                            "characters, got %d\n", hexLen);
            return 1;
        }
        const int prefixLen = hexLen / 2;
        if (prefixLen < 2 || prefixLen > 8) {
            fprintf(stderr, "prefix must be between 2 and 8 bytes\n");
            return 1;
        }
        uint8_t pre[8];
        if (!hexToBytes(argv[2], pre, prefixLen)) {
            fprintf(stderr, "prefix is not valid hex\n");
            return 1;
        }
        if (pre[0] != 0x02 && pre[0] != 0x03) {
            fprintf(stderr, "prefix must start with 02 or 03 because it is "
                            "an EC public key\n");
            return 1;
        }

        // The prefix is the parity of y followed by the leading bytes of x.
        Target tg;
        tg.odd = pre[0] & 1;
        tg.mask = ~0ULL << (64 - 8 * (prefixLen - 1));
        tg.want = 0;
        for (int i = 1; i < prefixLen; i++) {
            tg.want |= (uint64_t)pre[i] << (64 - 8 * i);
        }

        Pipeline pl(parseConfig(argc, argv, 3), path, hTable);
        release();

        // The seed is 16 random bytes, of which the lower half is counted up
        // from its random starting point. That keeps every candidate a
        // uniformly random 128 bit value.
        uint64_t rnd[2] = {0, 0};
        FILE *ur = fopen("/dev/urandom", "rb");
        if (!ur || fread(rnd, sizeof(rnd), 1, ur) != 1) {
            fprintf(stderr, "cannot read /dev/urandom\n");
            return 1;
        }
        fclose(ur);
        const uint64_t salt = rnd[0], ctr0 = rnd[1];

        // Only the parity bit of the leading byte is actually free, so a
        // prefix of n bytes costs (n-1)*8 + 1 bits, matching chantools.
        const int numBits = (prefixLen - 1) * 8 + 1;
        const double expected = pow(2.0, (double)numBits);

        char b1[48], b2[48], b3[32];
        printf("Searching for %s in batches of %s seeds. Prefix bit length "
               "is %d,\nexpecting to approach probability p=1.0 after %s "
               "seeds.\n", argv[2], fmtNum(b2, pl.N), numBits,
               fmtNum(b1, (unsigned long long)expected));
        fflush(stdout);

        uint64_t total = 0, lastTotal = 0;
        const auto start = std::chrono::steady_clock::now();
        auto lastPrint = start;

        for (;;) {
            const long long hit = pl.run(salt, ctr0 + total, false, &tg);
            const uint64_t w1 = ctr0 + total + (uint64_t)(hit < 0 ? 0 : hit);
            total += pl.N;

            // Report at most once a second so the line stays readable.
            const auto now = std::chrono::steady_clock::now();
            const double since =
                std::chrono::duration<double>(now - lastPrint).count();
            const double el =
                std::chrono::duration<double>(now - start).count();
            if (since >= 1.0 || hit >= 0) {
                char line[256];
                snprintf(line, sizeof(line),
                         "Tested %s seeds, p=%.5f, speed=%s/s, elapsed=%s",
                         fmtNum(b1, (unsigned long long)total),
                         (double)total / expected,
                         fmtNum(b2, (unsigned long long)(
                             (double)(total - lastTotal) / since)),
                         fmtDuration(b3, el));
                printf("\r%-100s", line);
                fflush(stdout);
                lastPrint = now;
                lastTotal = total;
            }
            if (hit < 0) continue;

            // Never trust the GPU with the result: derive the key again on
            // the CPU, without the table the GPU used, and only report it if
            // that agrees.
            uint64_t x[4];
            int odd;
            if (!hostDerive(x, &odd, salt, w1, pl.pads, path, nullptr) ||
                (uint32_t)odd != tg.odd || (x[0] & tg.mask) != tg.want) {
                fprintf(stderr, "\nGPU reported a seed the CPU does not "
                                "confirm, ignoring it\n");
                continue;
            }

            uint8_t seed[16];
            putBe64(seed, salt);
            putBe64(seed + 8, w1);

            printf("\n\nFound after %s seeds in %s (avg %s seeds/s)\n",
                   fmtNum(b1, (unsigned long long)total), fmtDuration(b3, el),
                   fmtNum(b2, (unsigned long long)(total / el)));
            printf("seed   = ");
            for (int i = 0; i < 16; i++) printf("%02x", seed[i]);
            printf("\npubkey = ");
            printPub(x, odd);
            printf("\n\nVerify with:\n  FOUND_SEED=");
            for (int i = 0; i < 16; i++) printf("%02x", seed[i]);
            printf(" go test ./btc/fasthd/ -run TestVerifyFound -v\n");
            return 0;
        }
    }

    return usage(argv[0]);
}
