package fasthd

import (
	"encoding/hex"
	"os"
	"testing"

	"github.com/btcsuite/btcd/btcutil/hdkeychain"
	"github.com/btcsuite/btcd/chaincfg"
)

// TestVerifyFound checks a seed found by an external implementation (such as
// the CUDA vanitygen in contrib/) against both fasthd and the golden
// lnd.DeriveChildren path, and prints the root key so the result can also be
// fed to `chantools derivekey --identity --rootkey <xprv>`.
func TestVerifyFound(t *testing.T) {
	sh := os.Getenv("FOUND_SEED")
	if sh == "" {
		t.Skip("FOUND_SEED not set")
	}
	seed, err := hex.DecodeString(sh)
	if err != nil {
		t.Fatal(err)
	}

	k, err := NewFastDerivation(seed, &chaincfg.MainNetParams)
	if err != nil {
		t.Fatal(err)
	}
	if err := k.ChildPath(NodePath); err != nil {
		t.Fatal(err)
	}
	got := hex.EncodeToString(k.PubKeyBytes())
	want := golden(t, seed)

	t.Logf("fasthd pubkey      = %s", got)
	t.Logf("lnd.DeriveChildren = %s", want)
	if got != want {
		t.Fatalf("mismatch")
	}

	master, err := hdkeychain.NewMaster(seed, &chaincfg.MainNetParams)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("ROOTKEY %s", master.String())
}
