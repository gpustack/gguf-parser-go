package main

import (
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"

	gguf "github.com/gpustack/gguf-parser-go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The flag definitions carry their own validation through the per-flag Action hook. Testing the
// helper alone cannot see a hook that stopped being wired, so run the real app and let the hook
// reject the llama.cpp word values.
func TestGPULayersFlagsRejectTheLlamaCppAutoValue(t *testing.T) {
	cases := []struct {
		name    string
		flag    string
		wantErr string
	}{
		{
			name:    "the main flag rejects the llama.cpp auto value",
			flag:    "--gpu-layers",
			wantErr: `--gpu-layers -1 is llama.cpp's "auto"`,
		},
		{
			name:    "the draft flag rejects the llama.cpp auto value",
			flag:    "--gpu-layers-draft",
			wantErr: `--gpu-layers-draft -1 is llama.cpp's "auto"`,
		},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			app := newApp("gguf-parser")

			err := app.Run([]string{"gguf-parser", c.flag, "-1"})

			assert.ErrorContains(t, err, c.wantErr)
		})
	}
}

func TestReadLimitFlags(t *testing.T) {
	for _, tc := range []struct{ flag, value string }{
		{"--max-remote-shards", "0"},
		{"--max-remote-shards", "100000"},
		{"--metadata-budget-mib", "0"},
		{"--metadata-budget-mib", "17592186044416"},
		{"--remote-read-timeout", "0s"},
	} {
		t.Run(tc.flag+"="+tc.value, func(t *testing.T) {
			err := newApp("gguf-parser").Run([]string{"gguf-parser", tc.flag, tc.value})
			assert.ErrorContains(t, err, tc.flag)
		})
	}
}

// writeDenseLlamaGGUF writes a minimal dense llama GGUF file and returns its path.
func writeDenseLlamaGGUF(t *testing.T) string {
	t.Helper()

	// The GGUF v3 wire values the writer below needs.
	const (
		metadataValueTypeUint32  = 4
		metadataValueTypeFloat32 = 6
		metadataValueTypeString  = 8
		ggmlTypeF16              = 1
	)

	var b []byte
	u32 := func(v uint32) { b = binary.LittleEndian.AppendUint32(b, v) }
	u64 := func(v uint64) { b = binary.LittleEndian.AppendUint64(b, v) }
	str := func(s string) { u64(uint64(len(s))); b = append(b, s...) }
	kv := func(key string, typ uint32, value func()) { str(key); u32(typ); value() }

	tensors := []struct {
		name string
		dims []uint64
	}{
		{name: "token_embd.weight", dims: []uint64{64, 16}},
		{name: "blk.0.attn_q.weight", dims: []uint64{128, 64}},
		{name: "output.weight", dims: []uint64{16, 64}},
	}

	u32(0x46554747) // magic "GGUF"
	u32(3)          // version 3
	u64(uint64(len(tensors)))
	u64(11) // metadata count
	kv("general.architecture", metadataValueTypeString, func() { str("llama") })
	kv("general.file_type", metadataValueTypeUint32, func() { u32(1) })
	kv("llama.context_length", metadataValueTypeUint32, func() { u32(512) })
	kv("llama.embedding_length", metadataValueTypeUint32, func() { u32(64) })
	kv("llama.block_count", metadataValueTypeUint32, func() { u32(2) })
	kv("llama.feed_forward_length", metadataValueTypeUint32, func() { u32(128) })
	kv("llama.attention.head_count", metadataValueTypeUint32, func() { u32(4) })
	kv("llama.attention.head_count_kv", metadataValueTypeUint32, func() { u32(2) })
	kv("llama.attention.key_length", metadataValueTypeUint32, func() { u32(32) })
	kv("llama.attention.layer_norm_rms_epsilon", metadataValueTypeFloat32, func() {
		u32(math.Float32bits(1e-5))
	})
	kv("llama.rope.dimension_count", metadataValueTypeUint32, func() { u32(32) })
	for _, ti := range tensors {
		str(ti.name)
		u32(uint32(len(ti.dims)))
		for _, d := range ti.dims {
			u64(d)
		}
		u32(ggmlTypeF16)
		u64(0) // offset
	}
	for len(b)%32 != 0 {
		b = append(b, 0)
	}
	for _, ti := range tensors {
		elements := uint64(1)
		for _, d := range ti.dims {
			elements *= d
		}
		b = append(b, make([]byte, elements*2)...) // F16 data
	}

	p := filepath.Join(t.TempDir(), "dense_llama.gguf")
	require.NoError(t, os.WriteFile(p, b, 0o644))
	return p
}

// runGGUFParserJSON runs the app with the given arguments and returns the decoded JSON output.
func runGGUFParserJSON(t *testing.T, args ...string) map[string]any {
	t.Helper()

	// The flag destinations are package variables, so each run must start from
	// the flag defaults to stay independent of the runs before it.
	logicalBatchSize, physicalBatchSize := lmcLogicalBatchSize, lmcPhysicalBatchSize
	lmcLogicalBatchSize, lmcPhysicalBatchSize = 2048, 512
	t.Cleanup(func() {
		lmcLogicalBatchSize, lmcPhysicalBatchSize = logicalBatchSize, physicalBatchSize
	})

	r, w, err := os.Pipe()
	require.NoError(t, err)
	stdout := os.Stdout
	os.Stdout = w
	appErr := newApp("gguf-parser").Run(append([]string{"gguf-parser"}, args...))
	require.NoError(t, w.Close())
	os.Stdout = stdout
	require.NoError(t, appErr)
	out, err := io.ReadAll(r)
	require.NoError(t, err)

	var o map[string]any
	require.NoError(t, json.Unmarshal(out, &o))
	return o
}

func TestFP8CacheTypeEstimate(t *testing.T) {
	f, err := gguf.ParseGGUFFile(writeDenseLlamaGGUF(t))
	require.NoError(t, err)

	// E4M3 stores one byte per element, half the default F16 cache.
	base := f.EstimateLLaMACppRun().Devices[1].KVCache
	require.NotZero(t, base.Key)
	require.NotZero(t, base.Value)
	fp8 := toGGMLType("f8_e4m3")
	cache := f.EstimateLLaMACppRun(gguf.WithLLaMACppCacheKeyType(fp8), gguf.WithLLaMACppCacheValueType(fp8)).Devices[1].KVCache
	assert.Equal(t, base.Key/2, cache.Key)
	assert.Equal(t, base.Value/2, cache.Value)
}

func TestBatchSizeFlagAcceptsSub32LogicalBatch(t *testing.T) {
	// llama.cpp deleted the 32-token batch floor it kept for GGML_KQ_MASK_PAD
	// (ggml PR #17910) and clamps the physical batch to the logical one instead
	// of refusing a smaller --batch-size, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L319-L321
	// The flags must pass a sub-32 --batch-size through, and the estimate must
	// resolve the physical batch to it whatever the --ubatch-size says.
	p := writeDenseLlamaGGUF(t)

	estimateOf := func(t *testing.T, args ...string) map[string]any {
		o := runGGUFParserJSON(t, append([]string{"--json", "--path", p}, args...)...)
		e, ok := o["estimate"].(map[string]any)
		require.True(t, ok, "the JSON output carries an estimate")
		return e
	}
	computeOf := func(t *testing.T, e map[string]any) float64 {
		items, ok := e["items"].([]any)
		require.True(t, ok, "the estimate carries its items")
		item, ok := items[0].(map[string]any)
		require.True(t, ok)
		ram, ok := item["ram"].(map[string]any)
		require.True(t, ok)
		compute, ok := ram["uma"].(float64)
		require.True(t, ok, "the summary item carries the RAM usage")
		return compute
	}

	for _, tc := range []struct {
		name string
		args []string
	}{
		{name: "batch only", args: []string{"--batch-size", "4"}},
		{name: "ubatch above the batch", args: []string{"--batch-size", "4", "--ubatch-size", "600"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e := estimateOf(t, tc.args...)
			assert.InDelta(t, 4, e["logicalBatchSize"], 0)
			assert.InDelta(t, 4, e["physicalBatchSize"], 0)
		})
	}

	// The input rows follow the resolved batch, so the batch-4 run computes
	// over fewer rows than the default-batch run.
	t.Run("compute shrinks with the batch", func(t *testing.T) {
		batch4 := estimateOf(t, "--batch-size", "4")
		defaults := estimateOf(t)
		assert.Less(t, computeOf(t, batch4), computeOf(t, defaults))
	})
}
