package fasthd

import (
	"encoding/hex"
	"os"
	"strconv"
	"testing"

	"github.com/btcsuite/btcd/btcutil/hdkeychain"
	"github.com/btcsuite/btcd/chaincfg"
	"github.com/lightninglabs/chantools/lnd"
)

// NodePath is the lnd node identity key derivation path, m/1017'/0'/6'/0/0.
var NodePath = []uint32{
	HardenedKeyStart + 1017, HardenedKeyStart + 0, HardenedKeyStart + 6, 0, 0,
}

func goldenSeed(i int) []byte {
	seed := make([]byte, 16)
	for j := range seed {
		seed[j] = byte(i>>(8*(j%4))) ^ byte(j*7+i)
	}
	return seed
}

// golden derives the identity public key the way chantools itself does it, via
// lnd.DeriveChildren, which is the tested and known-correct implementation that
// `chantools derivekey --identity` uses.
func golden(t *testing.T, seed []byte) string {
	t.Helper()
	master, err := hdkeychain.NewMaster(seed, &chaincfg.MainNetParams)
	if err != nil {
		t.Fatal(err)
	}
	derived, err := lnd.DeriveChildren(master, NodePath)
	if err != nil {
		t.Fatal(err)
	}
	pub, err := derived.ECPubKey()
	if err != nil {
		t.Fatal(err)
	}
	return hex.EncodeToString(pub.SerializeCompressed())
}

func TestMatchesGolden(t *testing.T) {
	var mismatch int
	for i := range goldenCount() {
		seed := goldenSeed(i)

		k, err := NewFastDerivation(seed, &chaincfg.MainNetParams)
		if err != nil {
			t.Fatal(err)
		}
		if err := k.ChildPath(NodePath); err != nil {
			t.Fatal(err)
		}
		got := hex.EncodeToString(k.PubKeyBytes())

		if want := golden(t, seed); got != want {
			if mismatch < 3 {
				t.Logf("seed %x:\n got  %s\n want %s",
					seed, got, want)
			}
			mismatch++
		}
	}
	if mismatch > 0 {
		t.Fatalf("%d seeds disagree with lnd.DeriveChildren",
			mismatch)
	}
}

// goldenCount allows widening the sweep via an environment variable.
func goldenCount() int {
	if v := os.Getenv("GOLDEN_SEEDS"); v != "" {
		n, err := strconv.Atoi(v)
		if err == nil {
			return n
		}
	}
	return 20000
}
