// Copyright (c) 2014-2016 The btcsuite developers
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package fasthd

import (
	"crypto/hmac"
	"crypto/sha512"
	"encoding/binary"
	"errors"

	"github.com/btcsuite/btcd/btcec/v2"
	"github.com/btcsuite/btcd/chaincfg"
)

const (
	HardenedKeyStart = 0x80000000 // 2^31
	keyLen           = 33

	// PubKeyLen is the length of a serialized compressed public key.
	PubKeyLen = 33
)

var (
	ErrInvalidChild = errors.New("the extended key at this index is invalid")
	ErrUnusableSeed = errors.New("unusable seed")
	masterKey       = []byte("Bitcoin seed")
)

// FastDerivation is a minimal, allocation free BIP32 derivation implementation
// that intentionally mirrors hdkeychain's DeriveNonStandard: a private key
// whose big-endian encoding has leading zero bytes is left aligned in the
// hardened derivation buffer instead of right aligned. That is not what BIP32
// specifies, but it is what the wallets we need to be compatible with actually
// do, so the behaviour is deliberate.
type FastDerivation struct {
	keyBuf    [32]byte
	key       []byte
	chainCode [32]byte
	version   []byte
	scratch   [keyLen + 4]byte
	ilr       [sha512.Size]byte

	// The following fields are scratch space that is reused across
	// derivations to keep the hot loop free of allocations.
	ilNum  btcec.ModNScalar
	keyNum btcec.ModNScalar
	point  btcec.JacobianPoint
	pubKey [PubKeyLen]byte
}

// setKey stores the given scalar as the current private key, stripping leading
// zero bytes to match the behaviour of big.Int.Bytes() that this code
// historically relied on.
func (k *FastDerivation) setKey(s *btcec.ModNScalar) {
	k.keyBuf = s.Bytes()

	var i int
	for i < len(k.keyBuf) && k.keyBuf[i] == 0 {
		i++
	}
	k.key = k.keyBuf[i:]
}

// PubKeyBytes returns the compressed public key of the current private key.
// The returned slice is only valid until the next call on this instance.
func (k *FastDerivation) PubKeyBytes() []byte {
	k.keyNum.SetByteSlice(k.key)
	btcec.ScalarBaseMultNonConst(&k.keyNum, &k.point)
	k.point.ToAffine()
	serializeCompressed(&k.point, &k.pubKey)

	return k.pubKey[:]
}

// Child derives the child key at the given index in place.
func (k *FastDerivation) Child(i uint32) error {
	if i >= HardenedKeyStart {
		return k.childHardened(i)
	}

	return k.childFromPubKey(i, k.PubKeyBytes())
}

// childHardened derives a hardened child, which is keyed on the private key and
// therefore needs no elliptic curve operation.
func (k *FastDerivation) childHardened(i uint32) error {
	// The derivation buffer has to be zeroed for every level. A private key
	// with leading zero bytes is shorter than 32 bytes, so without clearing
	// it first the copy below would leave stale bytes from the previous
	// level in place. hdkeychain allocates a fresh buffer per call, which is
	// what we need to match here.
	clear(k.scratch[:keyLen])
	copy(k.scratch[1:], k.key)

	return k.hmacChild(i)
}

// childFromPubKey derives a non-hardened child from an already computed parent
// public key. Splitting this out lets a Batch compute the public keys of many
// lanes at once.
func (k *FastDerivation) childFromPubKey(i uint32, pubKey []byte) error {
	clear(k.scratch[:keyLen])
	copy(k.scratch[:], pubKey)

	return k.hmacChild(i)
}

// hmacChild runs the BIP32 HMAC step over the prepared scratch buffer.
func (k *FastDerivation) hmacChild(i uint32) error {
	binary.BigEndian.PutUint32(k.scratch[keyLen:], i)

	hmac512 := hmac.New(sha512.New, k.chainCode[:])
	_, _ = hmac512.Write(k.scratch[:])

	return k.applyChild(hmac512.Sum(k.ilr[:0]))
}

// applyChild folds the HMAC result of a derivation step into the current key
// and chain code.
func (k *FastDerivation) applyChild(ilr []byte) error {
	if overflow := k.ilNum.SetByteSlice(ilr[:32]); overflow {
		return ErrInvalidChild
	}
	if k.ilNum.IsZero() {
		return ErrInvalidChild
	}

	k.keyNum.SetByteSlice(k.key)
	k.ilNum.Add(&k.keyNum)
	k.setKey(&k.ilNum)
	copy(k.chainCode[:], ilr[32:])

	return nil
}

// ChildPath derives every child along the given path.
//
// This mirrors lnd.DeriveChildren exactly, including the quirk that btcwallet
// serializes and re-parses the extended key at the coin type and account level.
// That round trip writes the private key out as a fixed 32 byte string, which
// re-pads a key that has leading zero bytes and therefore cancels the
// non-standard derivation for the level that follows it.
func (k *FastDerivation) ChildPath(path []uint32) error {
	for idx, pathPart := range path {
		if err := k.Child(pathPart); err != nil {
			return err
		}

		depth := idx + 1
		keyID := pathPart - HardenedKeyStart
		nextID := uint32(0)
		if depth == 2 && len(path) > 2 {
			nextID = path[idx+1] - HardenedKeyStart
		}

		if (depth == 2 && nextID != 0) || (depth == 3 && keyID != 0) {
			k.padKey()
		}
	}

	return nil
}

// padKey restores the full 32 byte representation of the current private key,
// undoing the leading zero truncation for the next derivation step.
func (k *FastDerivation) padKey() {
	k.key = k.keyBuf[:]
}

// Reset re-initializes the derivation state from the given seed, without
// allocating a new instance.
func (k *FastDerivation) Reset(seed []byte, net *chaincfg.Params) error {
	// First take the HMAC-SHA512 of the master key and the seed data:
	//   I = HMAC-SHA512(Key = "Bitcoin seed", Data = S)
	hmac512 := hmac.New(sha512.New, masterKey)
	_, _ = hmac512.Write(seed)
	lr := hmac512.Sum(k.ilr[:0])

	// Split "I" into two 32-byte sequences Il and Ir where:
	//   Il = master secret key
	//   Ir = master chain code
	var secretKey btcec.ModNScalar
	if overflow := secretKey.SetByteSlice(lr[:32]); overflow {
		return ErrUnusableSeed
	}
	if secretKey.IsZero() {
		return ErrUnusableSeed
	}

	// The master key is taken verbatim from the HMAC output and is always
	// exactly 32 bytes long, so it is never truncated here.
	copy(k.keyBuf[:], lr[:32])
	k.key = k.keyBuf[:]
	copy(k.chainCode[:], lr[32:])
	k.version = net.HDPrivateKeyID[:]

	return nil
}

func NewFastDerivation(seed []byte, net *chaincfg.Params) (*FastDerivation,
	error) {

	k := &FastDerivation{}
	if err := k.Reset(seed, net); err != nil {
		return nil, err
	}

	return k, nil
}

// serializeCompressed writes the compressed serialization of the given affine
// point into out.
func serializeCompressed(p *btcec.JacobianPoint, out *[PubKeyLen]byte) {
	out[0] = 0x02
	if p.Y.IsOdd() {
		out[0] = 0x03
	}
	p.X.PutBytesUnchecked(out[1:])
}
