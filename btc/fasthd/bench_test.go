package fasthd

import (
	"crypto/rand"
	"testing"

	"github.com/btcsuite/btcd/btcec/v2"
	"github.com/btcsuite/btcd/chaincfg"
)

var path = []uint32{
	HardenedKeyStart + 1017, HardenedKeyStart + 0, HardenedKeyStart + 6, 0, 0,
}

func BenchmarkFullDerivation(b *testing.B) {
	var entropy [16]byte
	_, _ = rand.Read(entropy[:])
	b.ReportAllocs()
	for b.Loop() {
		k, err := NewFastDerivation(entropy[:], &chaincfg.MainNetParams)
		if err != nil {
			b.Fatal(err)
		}
		if err := k.ChildPath(path); err != nil {
			b.Fatal(err)
		}
		_ = k.PubKeyBytes()
	}
}

func BenchmarkPubKeyBytes(b *testing.B) {
	var entropy [16]byte
	_, _ = rand.Read(entropy[:])
	k, _ := NewFastDerivation(entropy[:], &chaincfg.MainNetParams)
	b.ReportAllocs()
	for b.Loop() {
		_ = k.PubKeyBytes()
	}
}

func BenchmarkScalarBaseMult(b *testing.B) {
	var s btcec.ModNScalar
	var buf [32]byte
	_, _ = rand.Read(buf[:])
	s.SetBytes(&buf)
	var res btcec.JacobianPoint
	b.ReportAllocs()
	for b.Loop() {
		btcec.ScalarBaseMultNonConst(&s, &res)
	}
}

func BenchmarkToAffine(b *testing.B) {
	var s btcec.ModNScalar
	var buf [32]byte
	_, _ = rand.Read(buf[:])
	s.SetBytes(&buf)
	var res btcec.JacobianPoint
	btcec.ScalarBaseMultNonConst(&s, &res)
	b.ReportAllocs()
	for b.Loop() {
		p := res
		p.ToAffine()
	}
}
