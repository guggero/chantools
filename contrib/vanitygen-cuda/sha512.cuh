// SHA-512 and the two HMAC-SHA512 shapes the BIP32 derivation needs.
//
// Everything works on big-endian 64-bit words rather than bytes: the keys,
// chain codes and digests of the derivation are passed around as four or eight
// such words, so no byte is ever assembled or taken apart on the hot path. The
// compression function is fully unrolled with the message schedule held in
// registers, which also lets the compiler fold the many message words that are
// constant padding into the round constants.
#pragma once
#include <stdint.h>

#ifndef HD
#define HD __host__ __device__ __forceinline__
#endif

// The round constants. They are a macro rather than a global array because
// device code cannot read host globals; expanded into a local array inside
// the fully unrolled compression function every access is a compile time
// constant anyway.
#define SHA512_K_INIT {                                                  \
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, \
    0xe9b5dba58189dbbcULL, 0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, \
    0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL, 0xd807aa98a3030242ULL, \
    0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL, \
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, \
    0xc19bf174cf692694ULL, 0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, \
    0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL, 0x2de92c6f592b0275ULL, \
    0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL, \
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, \
    0xbf597fc7beef0ee4ULL, 0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, \
    0x06ca6351e003826fULL, 0x142929670a0e6e70ULL, 0x27b70a8546d22ffcULL, \
    0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL, \
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, \
    0x92722c851482353bULL, 0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, \
    0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL, 0xd192e819d6ef5218ULL, \
    0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL, \
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, \
    0x34b0bcb5e19b48a8ULL, 0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, \
    0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL, 0x748f82ee5defb2fcULL, \
    0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL, \
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, \
    0xc67178f2e372532bULL, 0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, \
    0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL, 0x06f067aa72176fbaULL, \
    0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL, \
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, \
    0x431d67c49c100d4cULL, 0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, \
    0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL}

HD uint64_t ror64(uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }

HD void sha512_init(uint64_t s[8]) {
    s[0] = 0x6a09e667f3bcc908ULL; s[1] = 0xbb67ae8584caa73bULL;
    s[2] = 0x3c6ef372fe94f82bULL; s[3] = 0xa54ff53a5f1d36f1ULL;
    s[4] = 0x510e527fade682d1ULL; s[5] = 0x9b05688c2b3e6c1fULL;
    s[6] = 0x1f83d9abfb41bd6bULL; s[7] = 0x5be0cd19137e2179ULL;
}

// sha512_compress runs the compression function over one block of sixteen
// big-endian words. The block is used as the rolling message schedule and is
// destroyed.
HD void sha512_compress(uint64_t s[8], uint64_t w[16]) {
    const uint64_t K[80] = SHA512_K_INIT;
    uint64_t a = s[0], b = s[1], c = s[2], d = s[3];
    uint64_t e = s[4], f = s[5], g = s[6], h = s[7];

#pragma unroll
    for (int i = 0; i < 80; i++) {
        if (i >= 16) {
            const uint64_t w15 = w[(i + 1) & 15];
            const uint64_t w2 = w[(i + 14) & 15];
            w[i & 15] += (ror64(w15, 1) ^ ror64(w15, 8) ^ (w15 >> 7)) +
                         w[(i + 9) & 15] +
                         (ror64(w2, 19) ^ ror64(w2, 61) ^ (w2 >> 6));
        }
        const uint64_t t1 =
            h + (ror64(e, 14) ^ ror64(e, 18) ^ ror64(e, 41)) +
            (g ^ (e & (f ^ g))) + K[i] + w[i & 15];
        const uint64_t t2 = (ror64(a, 28) ^ ror64(a, 34) ^ ror64(a, 39)) +
                            ((a & b) | (c & (a | b)));
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    s[0] += a; s[1] += b; s[2] += c; s[3] += d;
    s[4] += e; s[5] += f; s[6] += g; s[7] += h;
}

// hmac_pad_state computes the SHA-512 state after absorbing the HMAC key
// block, i.e. the key (at most eight words here, zero padded) xored with the
// given pad byte pattern. For a constant key this is constant too, so the
// caller can do it once instead of once per message.
HD void hmac_pad_state(uint64_t s[8], const uint64_t *key, int keyWords,
                       uint64_t pad) {
    uint64_t w[16];
#pragma unroll
    for (int i = 0; i < 16; i++) w[i] = pad;
#pragma unroll
    for (int i = 0; i < keyWords; i++) w[i] ^= key[i];
    sha512_init(s);
    sha512_compress(s, w);
}

#define HMAC_IPAD 0x3636363636363636ULL
#define HMAC_OPAD 0x5c5c5c5c5c5c5c5cULL

// hmac_finish runs the two remaining compressions of an HMAC whose key blocks
// have already been absorbed into inner and outer: the message block, and the
// outer block over the inner digest. msg holds the message already padded,
// i.e. followed by the 0x80 terminator, and msgBytes is its unpadded length.
// The result is left in outer.
HD void hmac_finish(uint64_t outer[8], uint64_t inner[8], uint64_t msg[16],
                    int msgBytes) {
    msg[15] = (uint64_t)(128 + msgBytes) * 8;
    sha512_compress(inner, msg);

    uint64_t w[16];
#pragma unroll
    for (int i = 0; i < 8; i++) w[i] = inner[i];
    w[8] = 0x8000000000000000ULL;
#pragma unroll
    for (int i = 9; i < 15; i++) w[i] = 0;
    w[15] = (uint64_t)(128 + 64) * 8;
    sha512_compress(outer, w);
}

// hmac_sha512_key32 computes HMAC-SHA512 with a 32-byte key, which is what
// every child derivation does with the parent chain code as the key. See
// hmac_finish for the message format.
HD void hmac_sha512_key32(uint64_t out[8], const uint64_t key[4],
                          uint64_t msg[16], int msgBytes) {
    uint64_t inner[8];
    hmac_pad_state(inner, key, 4, HMAC_IPAD);
    hmac_pad_state(out, key, 4, HMAC_OPAD);
    hmac_finish(out, inner, msg, msgBytes);
}

// ------------------------------------------------------- host byte interface

// sha512_bytes hashes a short byte string of at most 111 bytes. It only
// exists for the self test.
static inline void sha512_bytes(uint8_t out[64], const uint8_t *msg, int len) {
    uint64_t s[8], w[16] = {0};
    for (int i = 0; i < len; i++) {
        w[i / 8] |= (uint64_t)msg[i] << (56 - 8 * (i % 8));
    }
    w[len / 8] |= (uint64_t)0x80 << (56 - 8 * (len % 8));
    w[15] = (uint64_t)len * 8;
    sha512_init(s);
    sha512_compress(s, w);
    for (int i = 0; i < 64; i++) out[i] = (uint8_t)(s[i / 8] >> (56 - 8 * (i % 8)));
}
