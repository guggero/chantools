package fasthd

import (
	"testing"

	"github.com/btcsuite/btcd/btcec/v2"
)

// BenchmarkBtcecFieldMul measures btcec's real, hand-optimized secp256k1 field
// multiplication, to calibrate against a vectorized model.
func BenchmarkBtcecFieldMul(b *testing.B) {
	var x, y, z btcec.FieldVal
	x.SetBytes(&[32]byte{0x9c, 0xbc, 0x9b, 0x0b, 0x8b, 0x5c, 0x8a, 0x4e})
	y.SetBytes(&[32]byte{0x1a, 0x2b, 0x3c, 0x4d, 0x5e, 0x6f, 0x70, 0x81})
	n := 0
	for b.Loop() {
		z.Mul2(&x, &y)
		n++
	}
	b.ReportMetric(float64(n)/b.Elapsed().Seconds()/1e6, "Mfieldmul/s")
	sinkField = z
}

// BenchmarkBtcecFieldInverse shows why batching the inversions pays off.
func BenchmarkBtcecFieldInverse(b *testing.B) {
	var x btcec.FieldVal
	x.SetBytes(&[32]byte{0x9c, 0xbc, 0x9b, 0x0b, 0x8b, 0x5c, 0x8a, 0x4e})
	n := 0
	for b.Loop() {
		var z btcec.FieldVal
		z.Set(&x).Inverse()
		n++
		sinkField = z
	}
	b.ReportMetric(float64(n)/b.Elapsed().Seconds()/1e6, "Minv/s")
}

// BenchmarkJacobianAdd is the operation the comb-based base point
// multiplication performs 32 times.
func BenchmarkJacobianAdd(b *testing.B) {
	var s btcec.ModNScalar
	s.SetBytes(&[32]byte{0x9c, 0xbc, 0x9b, 0x0b, 0x8b, 0x5c, 0x8a, 0x4e})
	var p, q, r btcec.JacobianPoint
	btcec.ScalarBaseMultNonConst(&s, &p)
	q = p
	for b.Loop() {
		btcec.AddNonConst(&p, &q, &r)
	}
	sinkPoint = r
}

var (
	sinkField btcec.FieldVal
	sinkPoint btcec.JacobianPoint
)
