package fasthd

import (
	"github.com/btcsuite/btcd/btcec/v2"
	"github.com/btcsuite/btcd/chaincfg"
)

// SeedLen is the length of the aezeed entropy that seeds a derivation.
const SeedLen = 16

// Batch derives the same derivation path for many seeds at once.
//
// The point of batching is the modular inversion that converts a public key
// point from Jacobian back to affine coordinates. That inversion costs roughly
// as much as a third of a full scalar multiplication, and the derivation needs
// one for every non-hardened level plus one for the final key.
//
// Because all lanes walk the same path, they can be advanced in lockstep, which
// makes all the inversions at a given level independent. Montgomery's trick
// then replaces n inversions with a single inversion plus three multiplications
// per lane, which is close to free in comparison.
type Batch struct {
	keys    []FastDerivation
	seedBuf []byte
	seeds   [][]byte
	valid   []bool
	points  []btcec.JacobianPoint
	zInv    []btcec.FieldVal
	pubs    [][PubKeyLen]byte

	// prefix holds the running products z_0*..*z_j of the currently active
	// lanes, and active maps a position in prefix back to its lane index.
	prefix []btcec.FieldVal
	active []int

	path []uint32
	net  *chaincfg.Params
}

// NewBatch creates a batch that derives the given path for size seeds at a
// time.
func NewBatch(size int, path []uint32, net *chaincfg.Params) *Batch {
	b := &Batch{
		keys:   make([]FastDerivation, size),
		seeds:  make([][]byte, size),
		valid:  make([]bool, size),
		points: make([]btcec.JacobianPoint, size),
		zInv:   make([]btcec.FieldVal, size),
		pubs:   make([][PubKeyLen]byte, size),
		prefix: make([]btcec.FieldVal, size),
		active: make([]int, size),
		path:   path,
		net:    net,
	}
	// Back all seeds with a single contiguous buffer so the caller can fill
	// the whole batch with one read from the entropy source.
	b.seedBuf = make([]byte, size*SeedLen)
	for i := range b.seeds {
		b.seeds[i] = b.seedBuf[i*SeedLen : (i+1)*SeedLen : (i+1)*SeedLen]
	}

	return b
}

// Seeds returns the contiguous backing buffer of all lane seeds, so the whole
// batch can be filled with a single read from the entropy source.
func (b *Batch) Seeds() []byte {
	return b.seedBuf
}

// Len returns the number of lanes in the batch.
func (b *Batch) Len() int {
	return len(b.keys)
}

// Seed returns the seed buffer of the given lane, to be filled in by the caller
// before calling Derive.
func (b *Batch) Seed(i int) []byte {
	return b.seeds[i]
}

// PubKey returns the compressed public key derived for the given lane, or nil
// if that lane hit an invalid intermediate key. The slice is only valid until
// the next call to Derive.
func (b *Batch) PubKey(i int) []byte {
	if !b.valid[i] {
		return nil
	}

	return b.pubs[i][:]
}

// Derive runs the full derivation path for every lane in the batch.
func (b *Batch) Derive() {
	for i := range b.keys {
		b.valid[i] = b.keys[i].Reset(b.seeds[i], b.net) == nil
	}

	for idx, pathPart := range b.path {
		if pathPart >= HardenedKeyStart {
			// A hardened child is keyed on the private key, so no
			// elliptic curve operation is needed at all here.
			for i := range b.keys {
				if !b.valid[i] {
					continue
				}
				b.valid[i] = b.keys[i].childHardened(
					pathPart,
				) == nil
			}
		} else {
			// A non-hardened child needs the parent public key, so
			// compute all of them in one batch first.
			b.pubKeys()

			for i := range b.keys {
				if !b.valid[i] {
					continue
				}
				b.valid[i] = b.keys[i].childFromPubKey(
					pathPart, b.pubs[i][:],
				) == nil
			}
		}

		// Replicate lnd.DeriveChildren's re-padding at the coin type
		// and account level, see the comment on ChildPath.
		depth := idx + 1
		keyID := pathPart - HardenedKeyStart
		nextID := uint32(0)
		if depth == 2 && len(b.path) > 2 {
			nextID = b.path[idx+1] - HardenedKeyStart
		}
		if (depth == 2 && nextID != 0) || (depth == 3 && keyID != 0) {
			for i := range b.keys {
				if b.valid[i] {
					b.keys[i].padKey()
				}
			}
		}
	}

	// Finally the public key of the fully derived path.
	b.pubKeys()
}

// pubKeys computes the public key of every active lane, converting all of them
// from Jacobian to affine coordinates with a single modular inversion.
func (b *Batch) pubKeys() {
	n := 0
	for i := range b.keys {
		if !b.valid[i] {
			continue
		}

		k := &b.keys[i]
		k.keyNum.SetByteSlice(k.key)
		btcec.ScalarBaseMultNonConst(&k.keyNum, &b.points[i])

		// A zero Z would be the point at infinity and would also
		// poison the batch inversion, so drop the lane. This cannot
		// happen for a valid key, but it is cheap to be safe.
		if b.points[i].Z.Normalize().IsZero() {
			b.valid[i] = false
			continue
		}

		b.active[n] = i
		n++
	}
	if n == 0 {
		return
	}

	// Build the running products z_0, z_0*z_1, ..., z_0*..*z_{n-1}.
	b.prefix[0].Set(&b.points[b.active[0]].Z)
	for j := 1; j < n; j++ {
		b.prefix[j].Mul2(&b.prefix[j-1], &b.points[b.active[j]].Z)
	}

	// One inversion for the whole batch, then unwind it backwards so that
	// each lane ends up with its own z^-1.
	var inv btcec.FieldVal
	inv.Set(&b.prefix[n-1]).Inverse()

	for j := n - 1; j > 0; j-- {
		i := b.active[j]
		b.zInv[i].Mul2(&inv, &b.prefix[j-1])
		inv.Mul(&b.points[i].Z)
	}
	b.zInv[b.active[0]].Set(&inv)

	// Now the affine conversion is just multiplications.
	var tmp btcec.FieldVal
	for j := range n {
		i := b.active[j]
		p := &b.points[i]
		zInv := &b.zInv[i]

		tmp.SquareVal(zInv)    // z^-2
		p.X.Mul(&tmp)          // x / z^2
		p.Y.Mul(tmp.Mul(zInv)) // y / z^3
		p.X.Normalize()
		p.Y.Normalize()

		serializeCompressed(p, &b.pubs[i])
	}
}
