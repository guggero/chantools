# CUDA vanitygen (experiment)

A GPU implementation of `chantools vanitygen`, i.e. the search for an aezeed
whose lnd node identity key (`m/1017'/coinType'/6'/0/0`) starts with a given
prefix.

This is **an experiment, not a shipped feature**. chantools releases are built
with `CGO_ENABLED=0` and cross compiled to eight platforms; this needs the CUDA
toolkit and an NVIDIA GPU, so it is deliberately kept out of the Go build and
is not wired into the `chantools` binary.

## Building

No local CUDA toolkit is needed, the build runs inside the official CUDA
container:

```sh
./build.sh                        # portable PTX, 22 bit table
WINDOW_BITS=20 ./build.sh         # a smaller table, see below
CUDA_ARCH=sm_89 ./build.sh        # ahead of time for one architecture
NVCC_FLAGS=-DPUBKEY_WARPS=8 ./build.sh
```

The default build needs about 2.4 GB of GPU memory (1.5 GB of that is the
table) and 1.5 GB of host memory while it starts. Starting takes about two
seconds, which is the table being computed. The very first start on a machine
takes about two seconds more, because the driver compiles the kernels and
caches the result.

## Running

```sh
./vanitygen-cuda search 02888888    # find a seed for the given prefix
./vanitygen-cuda bench 20           # throughput benchmark, in seconds
./vanitygen-cuda profile 5          # time spent per kernel
./vanitygen-cuda selftest           # check the implementation against itself
./vanitygen-cuda verify seeds.txt   # derive a file of hex seeds, one per line
```

`search`, `bench`, `profile` and `verify` take the geometry of a run as further
optional arguments, `[log2 batch] [depth] [warps] [hash block]`:

| argument   | default | meaning |
|------------|--------:|---------|
| log2 batch |      22 | seeds per batch, rounded to whole columns |
| depth      |     128 | seeds that share one modular inversion |
| warps      |       0 | upper limit of warps per multiprocessor, 0 for what the kernels were built for |
| hash block |     256 | threads per block of the hashing kernel |

A candidate seed is 16 random bytes from `/dev/urandom`, of which the lower
half is counted up from its random start. Every hit the GPU reports is derived
again on the CPU, without the table the GPU used, and only printed if that
agrees.

## How it works

One seed costs 22 SHA-512 compressions (the master key, three hardened and two
non-hardened BIP32 steps) and three public keys: the one of the account level
key and those of its two children, the last of which is the node key. A public
key is a fixed base scalar multiplication followed by a modular inversion to
get affine coordinates.

A batch runs as a pipeline of four kernels that hand their state to each other
through global memory:

| kernel       | does | per seed |
|--------------|------|----------|
| `k_account`  | seed, master key, three hardened levels | 14 compressions |
| `k_pubkeys`  | private key to public key, projective | 1 scalar multiplication |
| `k_children` | affine public key, non-hardened child key | 4 compressions |
| `k_match`    | affine public key, compare with the prefix | |

`k_pubkeys` runs three times and `k_children` twice. The parts that make it
fast:

  - **Columns.** The seeds of a batch are arranged in columns of `depth`
    seeds, and a thread works through a whole column. All points of a column
    share one inversion (Montgomery's trick): `k_pubkeys` multiplies the
    denominators up, inverts the product once, and the next kernel unwinds it
    while it walks the column backwards. At a depth of 128 the inversion is
    about 2 of the roughly 115 field multiplications a public key costs.
  - **A large table of signed digits.** The scalar is cut into digits of
    `WINDOW_BITS` bits and one precomputed multiple of G is added per digit, so
    there is no doubling at all. Digits are signed, because negating a point is
    free and that halves the table. At 22 bits a scalar multiplication is 11
    additions.
  - **XYZZ coordinates.** Adding an affine table entry costs 8 multiplications
    and 2 squarings, and the first addition of two affine entries only 4 and 2.
  - **Reading the table ahead.** The table is far larger than any cache, so a
    thread mostly waits for memory. Every addition therefore starts reading
    the entry for the next one two multiplications before it ends.
  - **Separate kernels with their own register budget.** See below.
  - **Field arithmetic** on eight 32 bit limbs with the carry chains and wide
    multiply-adds written in PTX, and results that are only reduced below
    2^256 rather than below p.

## Correctness

The derivation reproduces `lnd.DeriveChildren` exactly, including the
non-standard left alignment of a private key with leading zero bytes at the
account level.

`selftest` checks every layer against something independent of it: SHA-512 and
HMAC against published vectors, the table against known points, the fixed base
multiplication against plain double-and-add on the edge cases of the signed
digits, the field arithmetic of the device against portable host code on
200,000 operands (random ones and ones chosen to hit every carry and wrap
around), and the whole pipeline against the host derivation.

`verify` exists so the output can be diffed against the Go implementation. The
two agree on 100,000 seeds for every window size from 8 to 24 bits that is
listed below, and keys found by `search` were confirmed with
`TestVerifyFound`, which `search` prints the command for.

Generate the reference vectors with:

```sh
SEEDS=seeds.txt PUBS=pubs.txt GOLDEN_SEEDS=100000 \
    go test ./btc/fasthd/ -run TestDumpVectors
```

Then compare:

```sh
./vanitygen-cuda verify seeds.txt | grep -E '^0[23][0-9a-f]{64}$' | diff - pubs.txt
```

Re-run `selftest` and this comparison after any change, including one of the
build options. They alter the generated code.

## Performance

Measured on an RTX 5060 Ti (36 multiprocessors, 16 GB) with the default build:

| | seeds/s |
|---|---:|
| this code | **41.3 M** |
| the first version of this code, same card | 9.7 M |
| `chantools vanitygen --threads 24`, Ryzen 9 9900X | 0.32 M |

The first version did 7.1 M/s on an RTX 3060 Ti. The current code has not been
measured on that card.

Where the time goes, from `./vanitygen-cuda profile 10`:

| kernel                       | ns/seed | share |
|------------------------------|--------:|------:|
| `k_account` (14 compressions) |   7.47 | 30.8% |
| `k_pubkeys` (three times)     |  11.62 | 47.9% |
| `k_children` (twice)          |   4.76 | 19.6% |
| `k_match`                     |   0.41 |  1.7% |

Hashing and curve arithmetic each take about half. The hashing is at the limit
of this card: a kernel that does nothing but SHA-512 compressions reaches 1.86
billion per second, and `k_account` runs at 1.87. What is left to gain is in
`k_pubkeys`.

### What decides the speed

**The table wants to be as large as memory allows, not as large as the cache.**
A wider window saves additions, and the table lookups it makes more expensive
are hidden by reading ahead and by other threads running in the meantime:

| window | additions | table   | `k_pubkeys` ns/seed | seeds/s |
|-------:|----------:|--------:|--------------------:|--------:|
|      8 |        32 |  0.3 MB |               28.58 |  24.3 M |
|     12 |        21 |  2.8 MB |               19.03 |  31.6 M |
|     14 |        18 |  9.5 MB |               16.40 |  34.5 M |
|     16 |        16 |   34 MB |               15.01 |  36.2 M |
|     18 |        14 |  120 MB |               13.90 |  37.7 M |
|     20 |        12 |  416 MB |               12.54 |  39.8 M |
|     21 |        12 |  832 MB |               12.37 |  40.0 M |
|     22 |        11 |  1.5 GB |           **11.60** |  41.3 M |
|     23 |        11 |  3.0 GB |               11.47 |  41.5 M |
|     24 |        10 |  5.6 GB |               11.68 |  41.2 M |

A step is only worth its memory if it removes an addition, which 21 and 23 do
not, and at 24 the lookups have become too slow for it to pay. Hence the
default of 22.

**Registers decide how many warps run, and each kernel wants a different
number.** A multiprocessor of this card has 65,536 registers, so it runs 8
warps of a kernel that uses up to 255 registers per thread, 12 warps at up to
168 and 16 at up to 128. SHA-512 needs no more than 8 warps. The scalar
multiplication waits for memory and gains from 12, but loses again at 16
because it then has to keep part of its state in memory:

| warps of `k_pubkeys` | seeds/s |
|---------------------:|--------:|
|                    8 |  39.7 M |
|                   12 |  41.2 M |
|                   16 |  39.8 M |

The kernels carry `__launch_bounds__` for that reason. Without them the
compiler picks, and the one in the driver gave `k_pubkeys` only 8 warps.

**One block per multiprocessor.** The column kernels are launched as exactly as
many blocks as there are multiprocessors, each as large as the kernel allows.
A grid of many small blocks that would fit just as well is not spread evenly
over the device: 288 blocks of 32 threads hashed at 1.46 billion compressions
per second where 36 blocks of 256 threads reached 1.86.

**A PTX-only build beats a native one on this card.** `-arch=compute_86` emits
PTX that the driver compiles at first launch:

| build                                | seeds/s |
|--------------------------------------|--------:|
| `compute_86` PTX, compiled by the driver  | 41.3 M |
| `compute_120` PTX, compiled by the driver | 39.5 M |
| native `sm_120`                           | 39.0 M |

So the fast configuration is also the portable one. This only works if no code
for the running GPU is embedded, because the driver prefers that over
compiling, so adding `-gencode` for your own card would undo it.

### Things that measured *worse*

Recorded so nobody repeats them:

  - **One kernel for everything**, 33.5 M/s at best where the split pipeline
    did 38.4 M/s with the same table. Hashing and curve arithmetic each need
    most of the registers a thread can have. Together they need a stack, and
    the hashing is then stuck with the warp count the curve arithmetic wants.
  - **Reading the next table entry earlier than two multiplications before the
    end of an addition.** The entry then sits in registers the addition still
    needs. `k_pubkeys` in ns/seed with a 20 bit table, by the number of field
    operations left when the read starts: none 13.4, one 13.4, **two 12.4**,
    three 13.1, four 13.8, six 15.5, eight 16.8.
  - **Touching the next entry with a read whose result is thrown away**, and
    PTX `prefetch`. The first reads every entry twice and took 22 to 25 ns
    where the plain version took 16, the second changed nothing.

### Tuning for a different card

Start with the table, which is a question of memory:

```sh
for W in 16 18 20 22; do
    WINDOW_BITS=$W ./build.sh
    ./vanitygen-cuda bench 2 >/dev/null   # the first run compiles
    ./vanitygen-cuda bench 8
done
```

Then look at `./vanitygen-cuda profile 8` and try the warp counts of the
kernel that dominates. They are build options (`PUBKEY_WARPS`, `CHILD_WARPS`,
`MATCH_WARPS`, 12 each), and the third geometry argument lowers all of them at
run time for a quick look. The number of warps a kernel actually got is printed
with every result.

The remaining geometry matters little on the 5060 Ti. A batch is also the
unit in which a hit is noticed, so there is no reason to make it large:

| depth      |     16 |     32 |     64 |    128 |    256 |    512 |   1024 |
|------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| seeds/s    | 40.1 M | 40.9 M | 41.4 M | 41.5 M | 41.5 M | 41.6 M | 41.7 M |

| log2 batch |     18 |     20 |     21 |     22 |     23 |     24 |
|------------|-------:|-------:|-------:|-------:|-------:|-------:|
| seeds/s    | 41.1 M | 41.1 M | 41.1 M | 41.3 M | 41.4 M | 41.5 M |

Benchmark on an otherwise idle GPU, and not for less than a few seconds: the
numbers above repeat to within 0.2%, but anything else that uses the card,
even a browser playing video, shows up immediately.
