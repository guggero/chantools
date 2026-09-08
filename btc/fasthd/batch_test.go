package fasthd

import (
	"encoding/hex"
	"testing"

	"github.com/btcsuite/btcd/chaincfg"
)

// TestBatchMatchesGolden checks that the batched derivation produces exactly
// the same keys as the known-correct lnd.DeriveChildren implementation.
func TestBatchMatchesGolden(t *testing.T) {
	const size = 64

	b := NewBatch(size, NodePath, &chaincfg.MainNetParams)
	total := goldenCount()

	var checked, mismatch int
	for base := 0; base+size <= total; base += size {
		for i := range size {
			copy(b.Seed(i), goldenSeed(base+i))
		}
		b.Derive()

		for i := range size {
			pub := b.PubKey(i)
			if pub == nil {
				t.Fatalf("lane %d invalid", i)
			}
			got := hex.EncodeToString(pub)
			if want := golden(t, goldenSeed(base+i)); got != want {
				if mismatch < 3 {
					t.Logf("seed %x:\n got  %s\n want %s",
						goldenSeed(base+i), got, want)
				}
				mismatch++
			}
			checked++
		}
	}
	t.Logf("checked %d seeds via Batch", checked)
	if mismatch > 0 {
		t.Fatalf("%d batched seeds disagree with lnd.DeriveChildren",
			mismatch)
	}
}

func BenchmarkBatchDerive(b *testing.B) {
	for _, size := range []int{1, 8, 32, 128, 512} {
		b.Run(sizeName(size), func(b *testing.B) {
			batch := NewBatch(size, NodePath, &chaincfg.MainNetParams)
			for i := range size {
				copy(batch.Seed(i), goldenSeed(i))
			}
			b.ReportAllocs()
			n := 0
			for b.Loop() {
				batch.Derive()
				n += size
			}
			b.ReportMetric(float64(n)/b.Elapsed().Seconds(), "seeds/s")
		})
	}
}

func sizeName(n int) string {
	switch n {
	case 1:
		return "size1"
	case 8:
		return "size8"
	case 32:
		return "size32"
	case 128:
		return "size128"
	default:
		return "size512"
	}
}
