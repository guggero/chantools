package fasthd

import (
	"bufio"
	"encoding/hex"
	"os"
	"testing"

	"github.com/btcsuite/btcd/chaincfg"
)

// TestDumpVectors writes seed/pubkey pairs for cross-checking an external
// implementation. Seeds go to $SEEDS, expected pubkeys to $PUBS.
func TestDumpVectors(t *testing.T) {
	seedFile := os.Getenv("SEEDS")
	pubFile := os.Getenv("PUBS")
	if seedFile == "" {
		t.Skip("SEEDS not set")
	}
	sf, err := os.Create(seedFile)
	if err != nil {
		t.Fatal(err)
	}
	defer sf.Close()
	pf, err := os.Create(pubFile)
	if err != nil {
		t.Fatal(err)
	}
	defer pf.Close()

	sw, pw := bufio.NewWriter(sf), bufio.NewWriter(pf)
	defer sw.Flush()
	defer pw.Flush()

	n := goldenCount()
	for i := range n {
		seed := goldenSeed(i)
		k, err := NewFastDerivation(seed, &chaincfg.MainNetParams)
		if err != nil {
			t.Fatal(err)
		}
		if err := k.ChildPath(NodePath); err != nil {
			t.Fatal(err)
		}
		sw.WriteString(hex.EncodeToString(seed) + "\n")
		pw.WriteString(hex.EncodeToString(k.PubKeyBytes()) + "\n")
	}
	t.Logf("wrote %d vectors", n)
}
