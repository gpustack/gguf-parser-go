package gguf_parser

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/davecgh/go-spew/spew"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestParseGGUFFile(t *testing.T) {
	mp, ok := os.LookupEnv("TEST_MODEL_PATH")
	if !ok {
		t.Skip("TEST_MODEL_PATH is not set")
		return
	}

	// Slow read.
	{
		f, err := ParseGGUFFile(mp)
		if err != nil {
			t.Fatal(err)
			return
		}
		s := spew.ConfigState{
			Indent:   "  ",
			MaxDepth: 5, // Avoid console overflow.
		}
		t.Log("\n", s.Sdump(f), "\n")
	}

	// Fast read.
	{
		f, err := ParseGGUFFile(mp, SkipLargeMetadata(), UseMMap())
		if err != nil {
			t.Fatal(err)
			return
		}
		t.Log("\n", spew.Sdump(f), "\n")
	}
}

func BenchmarkParseGGUFFileMMap(b *testing.B) {
	mp, ok := os.LookupEnv("TEST_MODEL_PATH")
	if !ok {
		b.Skip("TEST_MODEL_PATH is not set")
		return
	}

	b.ReportAllocs()

	b.ResetTimer()
	b.Run("Normal", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			_, err := ParseGGUFFile(mp)
			if err != nil {
				b.Fatal(err)
				return
			}
		}
	})

	b.ResetTimer()
	b.Run("UseMMap", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			_, err := ParseGGUFFile(mp, UseMMap())
			if err != nil {
				b.Fatal(err)
				return
			}
		}
	})
}

func BenchmarkParseGGUFFileSkipLargeMetadata(b *testing.B) {
	mp, ok := os.LookupEnv("TEST_MODEL_PATH")
	if !ok {
		b.Skip("TEST_MODEL_PATH is not set")
		return
	}

	b.ReportAllocs()

	b.ResetTimer()
	b.Run("Normal", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			_, err := ParseGGUFFile(mp, UseMMap())
			if err != nil {
				b.Fatal(err)
				return
			}
		}
	})

	b.ResetTimer()
	b.Run("SkipLargeMetadata", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			_, err := ParseGGUFFile(mp, SkipLargeMetadata(), UseMMap())
			if err != nil {
				b.Fatal(err)
				return
			}
		}
	})
}

func TestParseGGUFFileRemote(t *testing.T) {
	const u = "https://huggingface.co/NousResearch/Hermes-2-Theta-Llama-3-8B-GGUF" +
		"/resolve/main/Hermes-2-Pro-Llama-3-Instruct-Merged-DPO-Q4_K_M.gguf"

	ctx := context.Background()

	// Slow read.
	{
		f, err := ParseGGUFFileRemote(ctx, u, UseDebug())
		if err != nil {
			t.Fatal(err)
			return
		}
		s := spew.ConfigState{
			Indent:   "  ",
			MaxDepth: 5, // Avoid console overflow.
		}
		t.Log("\n", s.Sdump(f), "\n")
	}

	// Fast read.
	{
		f, err := ParseGGUFFileRemote(ctx, u, UseDebug(), SkipLargeMetadata())
		if err != nil {
			t.Fatal(err)
			return
		}
		t.Log("\n", spew.Sdump(f), "\n")
	}
}

func BenchmarkParseGGUFFileRemoteWithBufferSize(b *testing.B) {
	const u = "https://huggingface.co/NousResearch/Hermes-2-Theta-Llama-3-8B-GGUF" +
		"/resolve/main/Hermes-2-Pro-Llama-3-Instruct-Merged-DPO-Q4_K_M.gguf"

	ctx := context.Background()

	b.ReportAllocs()

	b.ResetTimer()
	b.Run("256KibBuffer", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			_, err := ParseGGUFFileRemote(ctx, u, SkipLargeMetadata(), UseBufferSize(256*1024))
			if err != nil {
				b.Fatal(err)
				return
			}
		}
	})

	b.ResetTimer()
	b.Run("1MibBuffer", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			_, err := ParseGGUFFileRemote(ctx, u, SkipLargeMetadata(), UseBufferSize(1024*1024))
			if err != nil {
				b.Fatal(err)
				return
			}
		}
	})

	b.ResetTimer()
	b.Run("4MibBuffer", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			_, err := ParseGGUFFileRemote(ctx, u, SkipLargeMetadata(), UseBufferSize(4*1024*1024))
			if err != nil {
				b.Fatal(err)
				return
			}
		}
	})
}

func TestParseGGUFFileFromHuggingFace(t *testing.T) {
	ctx := context.Background()

	cases := [][2]string{
		{
			"TheBloke/Llama-2-13B-chat-GGUF",
			"llama-2-13b-chat.Q8_0.gguf",
		},
		{
			"lmstudio-community/Yi-1.5-9B-Chat-GGUF",
			"Yi-1.5-9B-Chat-Q5_K_M.gguf",
		},
		{
			"bartowski/gemma-2-9b-it-GGUF",
			"gemma-2-9b-it-Q3_K_M.gguf",
		},
	}
	for _, tc := range cases {
		t.Run(tc[0]+"/"+tc[1], func(t *testing.T) {
			f, err := ParseGGUFFileFromHuggingFace(ctx, tc[0], tc[1], SkipLargeMetadata())
			if err != nil {
				t.Fatal(err)
				return
			}
			t.Log("\n", spew.Sdump(f), "\n")
		})
	}
}

func TestParseGGUFFileFromModelScope(t *testing.T) {
	ctx := context.Background()

	cases := [][2]string{
		{
			"qwen/Qwen1.5-0.5B-Chat-GGUF",
			"qwen1_5-0_5b-chat-q5_k_m.gguf",
		},
		{
			"HIT-SCIR/huozi3-gguf",
			"huozi3-q2_k.gguf",
		},
		{
			"shaowenchen/chinese-alpaca-2-13b-16k-gguf",
			"chinese-alpaca-2-13b-16k.Q5_K.gguf",
		},
	}
	for _, tc := range cases {
		t.Run(tc[0]+"/"+tc[1], func(t *testing.T) {
			f, err := ParseGGUFFileFromModelScope(ctx, tc[0], tc[1], SkipLargeMetadata())
			if err != nil {
				t.Fatal(err)
				return
			}
			t.Log("\n", spew.Sdump(f), "\n")
		})
	}
}

func TestParseGGUFFileFromOllama(t *testing.T) {
	ctx := context.Background()

	cases := []string{
		"gemma2",
		"llama3.1",
		"qwen2:72b-instruct-q3_K_M",
	}
	for _, tc := range cases {
		t.Run(tc, func(t *testing.T) {
			start := time.Now()
			f, err := ParseGGUFFileFromOllama(ctx, tc, SkipLargeMetadata())
			if err != nil {
				t.Fatal(err)
				return
			}
			t.Logf("cost: %v\n", time.Since(start))
			t.Log("\n", spew.Sdump(f), "\n")
		})
	}
}

// FuzzParseGGUFFile parses the input through the seam the remote readers use,
// an in-memory seeker, then drives every reader a caller can reach on what the
// parse accepted. Nothing may panic, and the sizes may not exceed the file.
// The seeds are the shapes that reached a strict accessor or an unguarded
// index before the readers were validated.
func FuzzParseGGUFFile(f *testing.F) {
	bo := binary.LittleEndian
	for _, v := range []GGUFMagic{GGUFMagicGGML, GGUFMagicGGMF, GGUFMagicGGJT, GGUFMagicGGUFLe, GGUFMagicGGUFBe} {
		f.Add(bo.AppendUint32(nil, uint32(v)))
	}
	f.Add([]byte("FUGG\x00\x00\x00\x00GG>?\x00\x00\x00\x000000"))

	str := func(key, value string) GGUFMetadataKV {
		return GGUFMetadataKV{Key: key, ValueType: GGUFMetadataValueTypeString, Value: value}
	}
	u32 := func(key string, value uint32) GGUFMetadataKV {
		return GGUFMetadataKV{Key: key, ValueType: GGUFMetadataValueTypeUint32, Value: value}
	}
	u64 := func(key string, value uint64) GGUFMetadataKV {
		return GGUFMetadataKV{Key: key, ValueType: GGUFMetadataValueTypeUint64, Value: value}
	}
	array := func(key string, items ...any) GGUFMetadataKV {
		return GGUFMetadataKV{
			Key: key, ValueType: GGUFMetadataValueTypeArray,
			Value: GGUFMetadataKVArrayValue{Type: GGUFMetadataValueTypeUint64, Array: items},
		}
	}
	llama := str("general.architecture", "llama")
	for _, kvs := range [][]GGUFMetadataKV{
		{llama},
		{llama, str("llama.context_length", "x")},
		{llama, u64("llama.pooling_type", 1)},
		{llama, u32("llama.attention.causal", 1)},
		{llama, u32("llama.rope.scaling.finetuned", 1)},
		{llama, u32("llama.rope.scaling.type", 1)},
		{llama, array("llama.attention.head_count")},
		{llama, array("llama.attention.sliding_window")},
		{llama, array("llama.feed_forward_length")},
		{llama, array("llama.attention.head_count_kv", uint64(8))},
		{llama, u32("general.alignment", 0x80000000)},
		{u32("general.alignment", 0xFFFFFFFF)},
		{str("general.architecture", "clip"), str("clip.projector_type", "x"), u32("clip.has_llava_projector", 1)},
		{str("general.type", "adapter"), u32("adapter.type", 1)},
	} {
		f.Add(projectorGGUFBytes(kvs))
	}
	f.Add(tensorGGUFBytes([]GGUFMetadataKV{llama, u32("general.alignment", 1)}, 1, 0, 4))
	f.Add(tensorGGUFBytes([]GGUFMetadataKV{llama, u32("general.alignment", 64)}, 1, 64, 4))
	f.Add(tensorGGUFBytes([]GGUFMetadataKV{llama}, 1, 0, 0))
	f.Add(tensorGGUFBytes([]GGUFMetadataKV{llama, u32("general.alignment", 32)}, 2, 32, 8))
	f.Add(tensorGGUFBytes([]GGUFMetadataKV{llama, u32("general.alignment", 32)}, 2, 32, 4))
	f.Add(ggufBytes([]GGUFMetadataKV{u32("general.alignment", 0x80000000)}, []testTensor{{name: "t", dims: []uint64{1, 0}}}, 0, 0))
	// A diffusion model whose in-paint feature tensor has one dimension, and a
	// vision projector whose tensors have one dimension. Both used to index past
	// the tensor's rank.
	f.Add(ggufBytes(nil, []testTensor{
		{name: "model.diffusion_model.output_blocks.11.1.transformer_blocks.0.attn2.to_v.weight", dims: []uint64{1, 1}},
		{name: "model.diffusion_model.input_blocks.0.0.weight", dims: []uint64{1}},
	}, 32, 8))
	for _, name := range []string{"resampler.query", "a.position_embd.weight"} {
		f.Add(ggufBytes(projectorKVs("resampler", 14), []testTensor{{name: name, dims: []uint64{4}}}, 32, 4))
	}
	f.Add(projectorGGUFBytes(projectorKVs("mlp", 0)))

	f.Fuzz(func(t *testing.T, data []byte) {
		// A metadata-only file fits well under this; larger inputs only slow the
		// mutation engine down.
		if len(data) > 1<<20 {
			return
		}
		gf, err := parseGGUFFile(ggufShardFiles("fuzz.gguf"), _GGUFReadOptions{}, func(string) (_GGUFFileReadSeeker, error) {
			r := bytes.NewReader(data)
			return _GGUFFileReadSeeker{io.NopCloser(r), r, int64(len(data))}, nil
		})
		if err != nil {
			return
		}
		_ = gf.Architecture()
		_ = gf.Tokenizer()
		_ = gf.Metadata()
		_ = gf.EstimateLLaMACppRun()
		_ = gf.EstimateStableDiffusionCppRun()
		if gf.ModelSize > gf.Size {
			t.Fatalf("model size %d exceeds the file size %d", gf.ModelSize, gf.Size)
		}
		if gf.TensorDataStartOffset > int64(gf.Size) {
			t.Fatalf("tensor data offset %d lies past the file size %d", gf.TensorDataStartOffset, gf.Size)
		}
		if len(gf.SplitModelSizes) != len(gf.SplitSizes) || len(gf.SplitModelSizes) != len(gf.SplitTensorDataStartOffsets) {
			t.Fatalf("split sizes disagree: %d sizes, %d model sizes, %d offsets",
				len(gf.SplitSizes), len(gf.SplitModelSizes), len(gf.SplitTensorDataStartOffsets))
		}
	})
}

func TestParseGGUFFileWithFuzzInput(t *testing.T) {
	// Use the fuzz-generated data
	// data := []byte("GGUF\x00\x00\x00\x030000000000000000")
	data := []byte("FUGG\x00\x00\x00\x00GG>?\x00\x00\x00\x000000")

	// Create temp file
	tmpFile, err := os.CreateTemp("", "fuzz_test_gguf_*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer os.Remove(tmpFile.Name())

	_, err = tmpFile.Write(data)
	if err != nil {
		t.Fatal(err)
	}
	tmpFile.Close()

	// Parse should return error (since it's invalid or triggers the check)
	_, err = ParseGGUFFile(tmpFile.Name())
	if err == nil {
		t.Error("expected error for fuzz-generated data")
	} else {
		t.Logf("got expected error: %v", err)
	}
}

// Regression tests for CWE-190 (integer overflow) hardening — analog of
// llama.cpp GHSA-vgg9-87g3-85w8. A crafted GGUF with tensor dimensions like
// [0xFFFFFFFFFFFFFFFF, 2, 1, 1] must not silently wrap to a tiny size.

func TestElementsOverflowPanics(t *testing.T) {
	ti := GGUFTensorInfo{
		Name:        "overflow",
		NDimensions: 2,
		Dimensions:  []uint64{math.MaxUint64, 2},
		Type:        GGMLTypeF32,
	}
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("expected panic on Elements overflow, got none")
		}
	}()
	_ = ti.Elements()
}

func TestBytesOverflowPanics(t *testing.T) {
	ti := GGUFTensorInfo{
		Name:        "overflow",
		NDimensions: 2,
		Dimensions:  []uint64{math.MaxUint64, 2},
		Type:        GGMLTypeF32,
	}
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("expected panic on Bytes overflow, got none")
		}
	}()
	_ = ti.Bytes()
}

func TestTensorInfoReaderRejectsOverflowingShapes(t *testing.T) {
	cases := []struct {
		name string
		dims []uint64
	}{
		{"elements overflow", []uint64{1 << 32, 1 << 32}},
		{"bytes overflow", []uint64{1 << 62, 1}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var buf bytes.Buffer
			bo := binary.LittleEndian
			_ = binary.Write(&buf, bo, uint64(1)) // name length
			buf.WriteByte('x')
			_ = binary.Write(&buf, bo, uint32(len(c.dims)))
			_ = binary.Write(&buf, bo, c.dims)
			_ = binary.Write(&buf, bo, uint32(GGMLTypeF32))
			_ = binary.Write(&buf, bo, uint64(0)) // offset

			rd := _GGUFTensorInfoReader{_GGUFReader: _GGUFReader{v: GGUFVersionV3, bo: bo, f: bytes.NewReader(buf.Bytes())}}
			if _, err := rd.Read(); err == nil {
				t.Fatalf("expected error for dimensions %v", c.dims)
			}
		})
	}
}

func TestElementsAndBytesValid(t *testing.T) {
	ti := GGUFTensorInfo{
		Name:        "ok",
		NDimensions: 2,
		Dimensions:  []uint64{4, 8},
		Type:        GGMLTypeF32, // TypeSize=4, BlockSize=1
	}
	if got, want := ti.Elements(), uint64(32); got != want {
		t.Fatalf("Elements: got %d, want %d", got, want)
	}
	// nb[0]=4, nb[1]=16; ret = 4 + (4-1)*4 + (8-1)*16 = 4 + 12 + 112 = 128
	if got, want := ti.Bytes(), uint64(128); got != want {
		t.Fatalf("Bytes: got %d, want %d", got, want)
	}
}

func TestMulU64Overflow(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("expected panic on mulU64 overflow")
		}
	}()
	_ = mulU64(math.MaxUint64, 2, "test")
}

func TestAddU64Overflow(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("expected panic on addU64 overflow")
		}
	}()
	_ = addU64(math.MaxUint64, 1, "test")
}

func TestSafeSeekDeltaOverflow(t *testing.T) {
	cases := []struct {
		name   string
		count  uint64
		size   uint64
		wantOK bool
	}{
		{"zero", 0, 8, true},
		{"small", 1024, 8, true},
		{"maxInt64 boundary", math.MaxInt64, 1, true},
		{"just over int64", math.MaxInt64 + 1, 1, false},
		{"uint64-product overflow", math.MaxUint64, 2, false},
		{"len times size overflow", 1 << 62, 8, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := safeSeekDelta(c.count, c.size, c.name)
			if (err == nil) != c.wantOK {
				t.Fatalf("safeSeekDelta(%d,%d) err=%v, wantOK=%v", c.count, c.size, err, c.wantOK)
			}
		})
	}
}

func TestSkipReadingStringRejectsHugeLength(t *testing.T) {
	// Length = math.MaxUint64; int64(l) would have wrapped to -1 and seek
	// backwards. Expect SkipReadingString to surface a parse error instead.
	var buf bytes.Buffer
	_ = binary.Write(&buf, binary.LittleEndian, uint64(math.MaxUint64))
	rd := _GGUFReader{
		v:  GGUFVersionV3,
		bo: binary.LittleEndian,
		f:  bytes.NewReader(buf.Bytes()),
	}
	if err := rd.SkipReadingString(); err == nil {
		t.Fatal("expected error skipping a string with length > MaxInt64")
	}
}

func TestReadStringRejectsOversizedLength(t *testing.T) {
	// A metadata key that declares a length far larger than the file must be
	// refused before allocation — not crash the parser via OOM or a slice
	// bounds panic in bytex.GetBytes. Reachable in the default configuration
	// because every metadata key is read through ReadString.
	var buf bytes.Buffer
	buf.WriteString("GGUF")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(GGUFVersionV3)) // version
	_ = binary.Write(&buf, binary.LittleEndian, uint64(0))             // tensor count
	_ = binary.Write(&buf, binary.LittleEndian, uint64(1))             // metadata kv count
	_ = binary.Write(&buf, binary.LittleEndian, uint64(1_000_000))     // key length >> file size
	buf.WriteByte('A')                                                 // 1 byte of key
	_ = binary.Write(&buf, binary.LittleEndian, uint32(GGUFMetadataValueTypeString))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(0)) // value length

	tmp, err := os.CreateTemp("", "oversized_string_*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer os.Remove(tmp.Name())
	if _, err := tmp.Write(buf.Bytes()); err != nil {
		t.Fatal(err)
	}
	tmp.Close()

	_, err = ParseGGUFFile(tmp.Name())
	if err == nil {
		t.Fatal("expected error for oversized string length, got nil")
	}
	if !strings.Contains(err.Error(), "exceeds") {
		t.Fatalf("expected a length-bound error, got: %v", err)
	}
}

func TestReadArraySkipRejectsOverflowingLen(t *testing.T) {
	// Build the minimal byte stream ReadArray expects: u32 element type +
	// u64 length. Use Uint16 (size 2) with v.Len > MaxInt64/2 so the
	// pre-fix code (int64(v.Len)*2) would have wrapped negative.
	var buf bytes.Buffer
	_ = binary.Write(&buf, binary.LittleEndian, uint32(GGUFMetadataValueTypeUint16))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(math.MaxUint64))

	rd := _GGUFReader{
		v:  GGUFVersionV3,
		o:  _GGUFReadOptions{SkipLargeMetadata: true},
		bo: binary.LittleEndian,
		f:  bytes.NewReader(buf.Bytes()),
	}
	// Use a key that does NOT match the always-load suffixes, so we enter
	// the seek-skip branch.
	if _, err := rd.ReadArray("test.array"); err == nil {
		t.Fatal("expected error reading array with overflowing length")
	}
}

func TestTensorInfoReaderRejectsBadNDimensions(t *testing.T) {
	cases := []struct {
		name        string
		nDimensions uint32
	}{
		{"zero dimensions", 0},
		{"too many dimensions", 5},
		{"max uint32", math.MaxUint32},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var buf bytes.Buffer
			// name: u64 length=1, body "x"
			_ = binary.Write(&buf, binary.LittleEndian, uint64(1))
			buf.WriteByte('x')
			// n_dimensions
			_ = binary.Write(&buf, binary.LittleEndian, c.nDimensions)

			rd := _GGUFTensorInfoReader{
				_GGUFReader: _GGUFReader{
					v:  GGUFVersionV3,
					bo: binary.LittleEndian,
					f:  bytes.NewReader(buf.Bytes()),
				},
			}
			if _, err := rd.Read(); err == nil {
				t.Fatalf("expected error for NDimensions=%d", c.nDimensions)
			}
		})
	}
}

func TestTensorInfoReaderRejectsRemovedTypes(t *testing.T) {
	for _, typ := range []GGMLType{GGMLTypeQ4_2, GGMLTypeQ4_3} {
		t.Run(typ.String(), func(t *testing.T) {
			var buf bytes.Buffer
			bo := binary.LittleEndian
			_ = binary.Write(&buf, bo, uint64(1)) // name length
			buf.WriteByte('x')
			_ = binary.Write(&buf, bo, uint32(1))  // n dimensions
			_ = binary.Write(&buf, bo, uint64(32)) // dimension
			_ = binary.Write(&buf, bo, uint32(typ))
			_ = binary.Write(&buf, bo, uint64(0)) // offset

			rd := _GGUFTensorInfoReader{_GGUFReader: _GGUFReader{v: GGUFVersionV3, bo: bo, f: bytes.NewReader(buf.Bytes())}}
			if _, err := rd.Read(); err == nil {
				t.Fatalf("expected error for type %v", typ)
			}
		})
	}
}

func TestParseGGUFFile_F8E4M3Tensor(t *testing.T) {
	// F8_E4M3 is one byte per element and not quantized, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/ggml/src/ggml.c#L777-L783,
	// so a tensor of n elements holds exactly n data bytes, and the reader
	// still refuses the next free id beyond the type count.
	cases := []struct {
		name    string
		typ     uint32
		refused bool
	}{
		{name: "F8_E4M3", typ: 43, refused: false},
		{name: "the next free id", typ: 44, refused: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ti := testTensor{name: "token_embd.weight", dims: []uint64{300}, typ: GGMLType(tc.typ)}
			p := filepath.Join(t.TempDir(), "typed.gguf")
			require.NoError(t, os.WriteFile(p, ggufBytes(nil, []testTensor{ti}, 32, 300), 0o644))
			f, err := ParseGGUFFile(p)
			if tc.refused {
				require.Error(t, err)
				return
			}
			require.NoError(t, err)
			require.Len(t, f.TensorInfos, 1)
			assert.Equal(t, GGMLType(tc.typ), f.TensorInfos[0].Type)
			// Byte-exact for the declared elements: 300 elements at 1 byte each.
			assert.Equal(t, uint64(300), f.TensorInfos[0].Bytes())
			assert.Equal(t, uint64(300), GGMLType(tc.typ).RowSizeOf([]uint64{300}))
		})
	}
}

func TestBytesZeroDimension(t *testing.T) {
	// A tensor with an empty dimension holds no bytes. The stride arithmetic
	// subtracts 1 from each dimension, so an unsigned zero wraps to 2^64-1 and
	// the overflow guard refuses the multiplication.
	cases := []struct {
		name       string
		dimensions []uint64
		typ        GGMLType
	}{
		{"unblocked", []uint64{0}, GGMLTypeF32},
		{"blocked", []uint64{32, 0}, GGMLTypeQ4_0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			ti := GGUFTensorInfo{
				Name:        "empty",
				NDimensions: uint32(len(c.dimensions)),
				Dimensions:  c.dimensions,
				Type:        c.typ,
			}
			if got := ti.Bytes(); got != 0 {
				t.Fatalf("Bytes: got %d, want 0", got)
			}
		})
	}
}

func TestParseGGUFFileFromHuggingFace_ZeroLengthTensorDimension(t *testing.T) {
	// One tensor of 748 declares dimensions [0].
	ctx := context.Background()

	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"mudler/face-detect-gguf",
		"antelopev2.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}
	if f.ModelSize == 0 {
		t.Fatal("ModelSize: got 0, want a positive size")
	}
}

func TestParseGGUFFileFromHuggingFace_Refuses(t *testing.T) {
	ctx := context.Background()

	cases := []struct {
		name string
		repo string
		file string
	}{
		// "general.file_type" is written as a string rather than a number.
		{"non-numeric file type", "Serveurperso/ACE-Step-1.5-GGUF", "acestep-v15-base-Q4_K_M.gguf"},
		// The mmproj format that predates "clip.projector_type" names no type at all.
		{"projector with no type", "mys/ggml_llava-v1.5-7b", "mmproj-model-f16.gguf"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := ParseGGUFFileFromHuggingFace(ctx, c.repo, c.file, SkipLargeMetadata())
			if err == nil {
				t.Fatal("expected an error, got none")
			}
			t.Logf("got expected error: %v", err)
		})
	}
}

// Regression test: a crafted metadata array must not allocate based on an
// untrusted length before the items are read. A GGUF file declaring an array
// with a huge Len previously ran make([]any, Len) in ReadArray, which either
// panics ("makeslice: len out of range") or allocates gigabytes and OOMs the
// host. Every array item occupies at least one byte on disk, so the declared
// length is bounded by the bytes remaining in the file.
func TestParseGGUFArrayLengthDoS(t *testing.T) {
	bo := binary.LittleEndian
	var b []byte
	u32 := func(v uint32) { t := make([]byte, 4); bo.PutUint32(t, v); b = append(b, t...) }
	u64 := func(v uint64) { t := make([]byte, 8); bo.PutUint64(t, v); b = append(b, t...) }

	u32(0x46554747) // magic "GGUF"
	u32(3)          // version 3
	u64(0)          // tensorCount = 0
	u64(1)          // metadataKVCount = 1
	key := "x"
	u64(uint64(len(key)))
	b = append(b, key...)
	u32(uint32(GGUFMetadataValueTypeArray))  // value type = Array
	u32(uint32(GGUFMetadataValueTypeUint32)) // array item type = Uint32
	u64(0xFFFFFFFFFFFF)                      // array Len ~ 281 trillion, far past EOF

	tmp, err := os.CreateTemp("", "gguf_arraydos_*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer os.Remove(tmp.Name())
	if _, err := tmp.Write(b); err != nil {
		t.Fatal(err)
	}
	tmp.Close()

	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("ParseGGUFFile panicked on crafted array length: %v", r)
		}
	}()
	if _, err := ParseGGUFFile(tmp.Name()); err == nil {
		t.Fatal("expected an error for an out-of-range array length, got nil")
	}
}

func TestParseGGUFFile_InvalidSplitTensorsCount(t *testing.T) {
	kv := GGUFMetadataKV{Key: "split.tensors.count", ValueType: GGUFMetadataValueTypeString, Value: "-1"}
	if _, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{kv})); err != nil {
		t.Errorf("unexpected error: %v", err)
	}
}

// writeProjectorGGUF writes a projector file with no tensors and the given
// vision metadata, in the order llama.cpp's loader reads it.
func writeProjectorGGUF(t *testing.T, kvs []GGUFMetadataKV) string {
	t.Helper()
	b := projectorGGUFBytes(kvs)

	tmp, err := os.CreateTemp("", "gguf_projector_*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.Remove(tmp.Name()) })
	if _, err := tmp.Write(b); err != nil {
		t.Fatal(err)
	}
	_ = tmp.Close()
	return tmp.Name()
}

// projectorGGUFBytes encodes a GGUF v3 file with the metadata and no tensors.
// An unsupported value type is a programming error in the caller.
func projectorGGUFBytes(kvs []GGUFMetadataKV) []byte {
	bo := binary.LittleEndian
	var b []byte
	u32 := func(v uint32) { x := make([]byte, 4); bo.PutUint32(x, v); b = append(b, x...) }
	u64 := func(v uint64) { x := make([]byte, 8); bo.PutUint64(x, v); b = append(b, x...) }
	str := func(s string) { u64(uint64(len(s))); b = append(b, s...) }

	u32(0x46554747) // magic "GGUF"
	u32(3)          // version 3
	u64(0)          // tensorCount
	u64(uint64(len(kvs)))
	for _, kv := range kvs {
		str(kv.Key)
		u32(uint32(kv.ValueType))
		switch v := kv.Value.(type) {
		case string:
			str(v)
		case bool:
			if v {
				b = append(b, 1)
			} else {
				b = append(b, 0)
			}
		case uint32:
			u32(v)
		case uint64:
			u64(v)
		case int32:
			u32(uint32(v))
		case float32:
			u32(math.Float32bits(v))
		case GGUFMetadataKVArrayValue:
			u32(uint32(v.Type))
			u64(uint64(len(v.Array)))
			for _, item := range v.Array {
				switch item := item.(type) {
				case uint64:
					u64(item)
				case int32:
					u32(uint32(item))
				case float32:
					u32(math.Float32bits(item))
				case bool:
					if item {
						b = append(b, 1)
					} else {
						b = append(b, 0)
					}
				case string:
					str(item)
				default:
					panic(fmt.Sprintf("unsupported array item %T", item))
				}
			}
		default:
			panic(fmt.Sprintf("unsupported value %T", kv.Value))
		}
	}
	return b
}

func TestParseGGUFFile_ProjectorHyperparameters(t *testing.T) {
	// llama.cpp requires clip.vision.image_size and clip.vision.patch_size for a
	// vision projector, and refuses a scale factor of 0 or of 65536 and above,
	// see tools/mtmd/clip.cpp at c841aeeb8: get_u32(KEY_PATCH_SIZE, ...) and the
	// n_merge bound in clip_model_loader::load_hparams. A scale factor of 65536
	// squares to 2^32, which wraps a uint32 product to zero.
	base := func(patch, image, scale *uint32) []GGUFMetadataKV {
		kvs := []GGUFMetadataKV{
			{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "clip"},
			{Key: "clip.projector_type", ValueType: GGUFMetadataValueTypeString, Value: "idefics3"},
			{Key: "clip.has_vision_encoder", ValueType: GGUFMetadataValueTypeBool, Value: true},
		}
		if image != nil {
			kvs = append(kvs, GGUFMetadataKV{Key: "clip.vision.image_size", ValueType: GGUFMetadataValueTypeUint32, Value: *image})
		}
		if patch != nil {
			kvs = append(kvs, GGUFMetadataKV{Key: "clip.vision.patch_size", ValueType: GGUFMetadataValueTypeUint32, Value: *patch})
		}
		if scale != nil {
			kvs = append(kvs, GGUFMetadataKV{Key: "clip.vision.projector.scale_factor", ValueType: GGUFMetadataValueTypeUint32, Value: *scale})
		}
		return kvs
	}
	u := func(v uint32) *uint32 { return &v }
	cases := []struct {
		name    string
		kvs     []GGUFMetadataKV
		refused bool
	}{
		{"complete", base(u(14), u(512), u(4)), false},
		{"no scale factor", base(u(14), u(512), nil), false},
		{"no patch size", base(nil, u(512), u(4)), true},
		{"no image size", base(u(14), nil, u(4)), true},
		{"scale factor 0", base(u(14), u(512), u(0)), true},
		{"scale factor 65536", base(u(14), u(512), u(65536)), true},
		{"scale factor 65535", base(u(14), u(512), u(65535)), false},
		{"patch size as a string", append(base(nil, u(512), u(4)),
			GGUFMetadataKV{Key: "clip.vision.patch_size", ValueType: GGUFMetadataValueTypeString, Value: "14"}), true},
		{"patch size as a string without the vision flag", []GGUFMetadataKV{
			{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "clip"},
			{Key: "clip.projector_type", ValueType: GGUFMetadataValueTypeString, Value: "idefics3"},
			{Key: "clip.vision.patch_size", ValueType: GGUFMetadataValueTypeString, Value: "14"},
		}, true},
		{"vision flag as a number", append(base(u(14), u(512), u(4))[:2],
			GGUFMetadataKV{Key: "clip.has_vision_encoder", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
			GGUFMetadataKV{Key: "clip.vision.image_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(512)},
			GGUFMetadataKV{Key: "clip.vision.patch_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(14)}), true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := ParseGGUFFile(writeProjectorGGUF(t, c.kvs))
			if c.refused && err == nil {
				t.Fatal("expected an error, got none")
			}
			if !c.refused && err != nil {
				t.Fatalf("expected no error, got %v", err)
			}
		})
	}
}

func TestParseGGUFFile_DuplicateMetadataKey(t *testing.T) {
	cases := []struct {
		name string
		kvs  []GGUFMetadataKV
	}{
		{
			name: "identical entries",
			kvs: []GGUFMetadataKV{
				{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"},
				{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"},
			},
		},
		{
			name: "distinct values under same key",
			kvs: []GGUFMetadataKV{
				{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"},
				{Key: "tokenizer.chat_template", ValueType: GGUFMetadataValueTypeString, Value: "TEMPLATE_A\n"},
				{Key: "tokenizer.chat_template", ValueType: GGUFMetadataValueTypeString, Value: "TEMPLATE_B\n"},
			},
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := ParseGGUFFile(writeProjectorGGUF(t, c.kvs))
			require.Error(t, err)
			assert.Contains(t, err.Error(), "duplicate metadata key")
		})
	}
}

func TestParseGGUFFile_InvalidMetadataKey(t *testing.T) {
	cases := []struct {
		name string
		key  string
	}{
		{"empty key", ""},
		{"key containing NUL byte", "tokenizer.\x00chat_template"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			kv := GGUFMetadataKV{Key: c.key, ValueType: GGUFMetadataValueTypeString, Value: "x"}
			_, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{kv}))
			require.Error(t, err)
		})
	}
}

func TestReadStringPreservesWhitespace(t *testing.T) {
	large := " " + strings.Repeat("A", 40000) + "\n"
	t.Run("scalar strings", func(t *testing.T) {
		cases := []struct {
			name  string
			key   string
			value string
		}{
			{"trailing newline", "tokenizer.chat_template", "TEMPLATE_A\n"},
			{"leading and trailing whitespace", "custom.padded", "  padded\t"},
			{"large string over 32KiB", "custom.large", large},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				f, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{
					{Key: c.key, ValueType: GGUFMetadataValueTypeString, Value: c.value},
				}))
				require.NoError(t, err)
				got, ok := f.Header.MetadataKV.Get(c.key)
				require.True(t, ok)
				assert.Equal(t, c.value, got.ValueString())
			})
		}
	})

	t.Run("string array elements", func(t *testing.T) {
		tokens := []any{" ", "\n", " the"}
		f, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{
			{
				Key:       "tokenizer.ggml.tokens",
				ValueType: GGUFMetadataValueTypeArray,
				Value:     GGUFMetadataKVArrayValue{Type: GGUFMetadataValueTypeString, Array: tokens},
			},
		}))
		require.NoError(t, err)
		got, ok := f.Header.MetadataKV.Get("tokenizer.ggml.tokens")
		require.True(t, ok)
		assert.Equal(t, []string{" ", "\n", " the"}, got.ValueArray().ValuesString())
	})

	t.Run("metadata keys stay exact", func(t *testing.T) {
		f, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{
			{Key: " tokenizer.chat_template ", ValueType: GGUFMetadataValueTypeString, Value: "PADDED\n"},
			{Key: "tokenizer.chat_template", ValueType: GGUFMetadataValueTypeString, Value: "EXACT\n"},
		}))
		require.NoError(t, err)
		padded, ok := f.Header.MetadataKV.Get(" tokenizer.chat_template ")
		require.True(t, ok)
		assert.Equal(t, "PADDED\n", padded.ValueString())
		exact, ok := f.Header.MetadataKV.Get("tokenizer.chat_template")
		require.True(t, ok)
		assert.Equal(t, "EXACT\n", exact.ValueString())
	})

	t.Run("tensor names stay exact", func(t *testing.T) {
		ti := testTensor{name: " w ", dims: []uint64{4}}
		p := filepath.Join(t.TempDir(), "tensor_ws.gguf")
		require.NoError(t, os.WriteFile(p, ggufBytes(nil, []testTensor{ti}, 32, ti.f32Bytes()), 0o644))
		f, err := ParseGGUFFile(p)
		require.NoError(t, err)
		require.Len(t, f.TensorInfos, 1)
		assert.Equal(t, " w ", f.TensorInfos[0].Name)
	})
}

func TestParseGGUFFile_InvalidAlignment(t *testing.T) {
	for _, kv := range []GGUFMetadataKV{
		{Key: "general.alignment", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(0)},
		{Key: "general.alignment", ValueType: GGUFMetadataValueTypeString, Value: "32"},
	} {
		if _, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{kv})); err == nil {
			t.Errorf("expected an error for general.alignment = %v", kv.Value)
		}
	}
}

func TestParseGGUFFile_MetadataKeyTypes(t *testing.T) {
	cases := []struct {
		name    string
		kv      GGUFMetadataKV
		refused bool
	}{
		{"string key as a number", GGUFMetadataKV{Key: "general.architecture", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)}, true},
		{"tokenizer string key as a number", GGUFMetadataKV{Key: "tokenizer.ggml.model", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)}, true},
		{"array key as a number", GGUFMetadataKV{Key: "tokenizer.ggml.tokens", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)}, true},
		{"numeric key as a string", GGUFMetadataKV{Key: "tokenizer.ggml.bos_token_id", ValueType: GGUFMetadataValueTypeString, Value: "1"}, true},
		{"author as a number", GGUFMetadataKV{Key: "general.author", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)}, false},
		{
			"quantization version as a string",
			GGUFMetadataKV{Key: "general.quantization_version", ValueType: GGUFMetadataValueTypeString, Value: "2"},
			false,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			f, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{c.kv}))
			if c.refused && (err == nil || !strings.Contains(err.Error(), c.kv.Key)) {
				t.Fatalf("expected an error naming %q, got %v", c.kv.Key, err)
			}
			if !c.refused && err != nil {
				t.Fatalf("expected no error, got %v", err)
			}
			if err == nil {
				f.Architecture()
				f.Tokenizer()
				if m := f.Metadata(); m.Author != "" || m.QuantizationVersion != 0 {
					t.Errorf("expected no author or quantization version, got %q and %d", m.Author, m.QuantizationVersion)
				}
			}
		})
	}
}

func TestGGUFMetadataKVs_IndexRepeatedKey(t *testing.T) {
	kvs := GGUFMetadataKVs{
		{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"},
		{Key: "general.architecture", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
		{Key: "general.name", ValueType: GGUFMetadataValueTypeString, Value: "x"},
	}
	m, found := kvs.Index([]string{"general.architecture", "general.name"})
	if found != 2 {
		t.Fatalf("found %d keys, want 2", found)
	}
	if v := m["general.architecture"]; v.ValueType != GGUFMetadataValueTypeString {
		t.Errorf("general.architecture holds a %v, want the first entry", v.ValueType)
	}
	if _, ok := m["general.name"]; !ok {
		t.Error("general.name is missing")
	}
}
