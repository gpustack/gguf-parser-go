package gguf_parser

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// writeTensorGGUF writes a GGUF v3 file with the metadata, tensorCount F32
// tensors of one element each, padding up to padTo bytes from the start when
// padTo is positive, and dataBytes bytes of tensor data. It returns the path.
func writeTensorGGUF(t *testing.T, kvs []GGUFMetadataKV, tensorCount, padTo, dataBytes int) string {
	t.Helper()
	b := tensorGGUFBytes(kvs, tensorCount, padTo, dataBytes)

	tmp, err := os.CreateTemp("", "gguf_tensor_*.gguf")
	require.NoError(t, err)
	t.Cleanup(func() { _ = os.Remove(tmp.Name()) })
	_, err = tmp.Write(b)
	require.NoError(t, err)
	require.NoError(t, tmp.Close())
	return tmp.Name()
}

// tensorGGUFBytes encodes what writeTensorGGUF writes.
func tensorGGUFBytes(kvs []GGUFMetadataKV, tensorCount, padTo, dataBytes int) []byte {
	tensors := make([]testTensor, 0, tensorCount)
	for i := 0; i < tensorCount; i++ {
		tensors = append(tensors, testTensor{name: "t" + string(rune('a'+i)), dims: []uint64{1, 1}})
	}
	return ggufBytes(kvs, tensors, padTo, dataBytes)
}

// testTensor is a tensor descriptor for ggufBytes, F32 by default.
type testTensor struct {
	name string
	dims []uint64
	typ  GGMLType
}

// f32Bytes is the size of a testTensor's data.
func (t testTensor) f32Bytes() int {
	elements := 1
	for _, d := range t.dims {
		elements *= int(d)
	}
	return elements * 4
}

// ggufBytes encodes a GGUF v3 file with the metadata, the tensor descriptors
// at their declared types, padding up to padTo bytes from the start when padTo
// is positive, and dataBytes bytes of tensor data.
func ggufBytes(kvs []GGUFMetadataKV, tensors []testTensor, padTo, dataBytes int) []byte {
	var b []byte
	u32 := func(v uint32) { b = binary.LittleEndian.AppendUint32(b, v) }
	u64 := func(v uint64) { b = binary.LittleEndian.AppendUint64(b, v) }

	u32(0x46554747) // magic "GGUF"
	u32(3)          // version 3
	u64(uint64(len(tensors)))
	u64(uint64(len(kvs)))
	for _, kv := range kvs {
		u64(uint64(len(kv.Key)))
		b = append(b, kv.Key...)
		u32(uint32(kv.ValueType))
		switch v := kv.Value.(type) {
		case string:
			u64(uint64(len(v)))
			b = append(b, v...)
		case uint32:
			u32(v)
		case bool:
			if v {
				b = append(b, 1)
			} else {
				b = append(b, 0)
			}
		default:
			panic(fmt.Sprintf("unsupported value %T", kv.Value))
		}
	}
	for _, t := range tensors {
		u64(uint64(len(t.name)))
		b = append(b, t.name...)
		u32(uint32(len(t.dims)))
		for _, d := range t.dims {
			u64(d)
		}
		u32(uint32(t.typ))
		u64(0) // offset
	}
	if padTo > 0 {
		for len(b)%padTo != 0 {
			b = append(b, 0)
		}
	}
	b = append(b, make([]byte, dataBytes)...)
	return b
}

// TestParseGGUFFile_ArchitectureKeyTypes feeds every key the architecture
// readers consume with a type its accessor refuses, and requires a parse error
// instead of a panic. It iterates the tables, so it pins the spec of each entry
// and not the tables' completeness; TestArchitectureReaderKeysAreValidated
// reads the readers' source for that.
func TestParseGGUFFile_ArchitectureKeyTypes(t *testing.T) {
	numeric := GGUFMetadataKV{ValueType: GGUFMetadataValueTypeUint64, Value: uint64(1)}
	wrong := map[metadataValueTypeSpec]GGUFMetadataKV{
		metadataValueNumeric:      {ValueType: GGUFMetadataValueTypeString, Value: "1"},
		metadataValueUint32:       {ValueType: GGUFMetadataValueTypeUint64, Value: uint64(1)},
		metadataValueBool:         {ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
		metadataValueString:       {ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
		metadataValueNumericArray: {ValueType: GGUFMetadataValueTypeString, Value: "1"},
		metadataValueAnyArray:     {ValueType: GGUFMetadataValueTypeString, Value: "1"},
	}
	right := map[metadataValueTypeSpec]GGUFMetadataKV{
		metadataValueNumeric:      numeric,
		metadataValueUint32:       {ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
		metadataValueBool:         {ValueType: GGUFMetadataValueTypeBool, Value: true},
		metadataValueString:       {ValueType: GGUFMetadataValueTypeString, Value: "x"},
		metadataValueNumericArray: {ValueType: GGUFMetadataValueTypeArray, Value: GGUFMetadataKVArrayValue{Type: GGUFMetadataValueTypeUint64, Array: []any{uint64(1)}}},
		metadataValueAnyArray:     {ValueType: GGUFMetadataValueTypeArray, Value: GGUFMetadataKVArrayValue{Type: GGUFMetadataValueTypeBool, Array: []any{true}}},
	}

	type group struct {
		name  string
		base  []GGUFMetadataKV
		keys  func(suffix string) string
		specs map[string]metadataValueTypeSpec
	}
	groups := []group{
		{
			name:  "transformer",
			base:  []GGUFMetadataKV{{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"}},
			keys:  func(suffix string) string { return "llama." + suffix },
			specs: _GGUFTransformerKeyTypeSpecs,
		},
		{
			name: "clip",
			base: []GGUFMetadataKV{
				{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "clip"},
				{Key: "clip.projector_type", ValueType: GGUFMetadataValueTypeString, Value: "x"},
			},
			keys:  func(key string) string { return key },
			specs: _GGUFClipKeyTypeSpecs,
		},
		{
			name:  "adapter",
			base:  []GGUFMetadataKV{{Key: "general.type", ValueType: GGUFMetadataValueTypeString, Value: "adapter"}},
			keys:  func(key string) string { return key },
			specs: _GGUFAdapterKeyTypeSpecs,
		},
	}

	for _, g := range groups {
		for suffix, spec := range g.specs {
			key := g.keys(suffix)
			t.Run(g.name+"/"+key, func(t *testing.T) {
				// Drop the key under test from the base so the file carries it once.
				base := slices.DeleteFunc(slices.Clone(g.base), func(k GGUFMetadataKV) bool { return k.Key == key })
				// A per-layer array must name every layer, and a NextN count
				// lives inside the layer count, so both forms carry one.
				if spec == metadataValueNumericArray || suffix == kvNextNPredictLayers {
					base = append(base, GGUFMetadataKV{Key: "llama.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)})
				}
				kv := wrong[spec]
				kv.Key = key
				_, err := ParseGGUFFile(writeProjectorGGUF(t, append(base, kv)))
				require.Error(t, err, "a %v under %q must be refused", kv.ValueType, key)
				assert.Contains(t, err.Error(), key)

				kv = right[spec]
				kv.Key = key
				f, err := ParseGGUFFile(writeProjectorGGUF(t, append(base, kv)))
				require.NoError(t, err, "a well-typed %q must parse", key)
				assert.NotPanics(t, func() { f.Architecture() })
			})
		}
	}

	// An array of the wrong element type reaches a ValuesNumeric panic.
	for _, key := range []string{"llama.feed_forward_length", "llama.attention.head_count", "llama.attention.head_count_kv"} {
		kv := GGUFMetadataKV{
			Key: key, ValueType: GGUFMetadataValueTypeArray,
			Value: GGUFMetadataKVArrayValue{Type: GGUFMetadataValueTypeString, Array: []any{"1"}},
		}
		_, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{
			{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"}, kv,
		}))
		require.Error(t, err, "%q as an array of strings must be refused", key)
		assert.Contains(t, err.Error(), key)
	}
}

// TestParseGGUFFile_ArchitectureEmptyPerLayerArrays requires an empty per-layer
// array to read as an absent key rather than panic in Architecture().
func TestParseGGUFFile_ArchitectureEmptyPerLayerArrays(t *testing.T) {
	arch := GGUFMetadataKV{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"}
	empty := GGUFMetadataKVArrayValue{Type: GGUFMetadataValueTypeUint64}
	one := GGUFMetadataKVArrayValue{Type: GGUFMetadataValueTypeUint64, Array: []any{uint64(8)}}

	for _, c := range []struct {
		key   string
		empty uint64
		one   uint64
	}{
		{"llama.attention.head_count", 0, 8},
		{"llama.attention.sliding_window", 0, 8},
	} {
		t.Run(c.key, func(t *testing.T) {
			f, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{
				arch,
				{Key: c.key, ValueType: GGUFMetadataValueTypeArray, Value: empty},
			}))
			require.NoError(t, err)
			var a GGUFArchitecture
			assert.NotPanics(t, func() { a = f.Architecture() })
			if c.key == "llama.attention.head_count" {
				assert.Equal(t, c.empty, a.AttentionHeadCount)
			} else {
				assert.Equal(t, c.empty, a.AttentionSlidingWindow)
			}

			f, err = ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{
				arch,
				{Key: "llama.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
				{Key: c.key, ValueType: GGUFMetadataValueTypeArray, Value: one},
			}))
			require.NoError(t, err)
			a = f.Architecture()
			if c.key == "llama.attention.head_count" {
				assert.Equal(t, c.one, a.AttentionHeadCount)
			} else {
				assert.Equal(t, c.one, a.AttentionSlidingWindow)
			}
		})
	}
}

// TestParseGGUFFile_TensorDataOffset pins the tensor data offset to the file:
// a shard without tensors has no data section, and a shard that declares
// tensor bytes it does not hold is refused instead of reporting a wrapped size.
func TestParseGGUFFile_TensorDataOffset(t *testing.T) {
	align := func(v uint32) GGUFMetadataKV {
		return GGUFMetadataKV{Key: "general.alignment", ValueType: GGUFMetadataValueTypeUint32, Value: v}
	}
	arch := GGUFMetadataKV{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"}

	t.Run("no tensors, no padding in the file", func(t *testing.T) {
		f, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{arch}))
		require.NoError(t, err)
		assert.Equal(t, GGUFBytesScalar(0), f.ModelSize)
		assert.Equal(t, int64(0), f.Padding)
		assert.Equal(t, f.Size, GGUFBytesScalar(f.TensorDataStartOffset))
	})
	t.Run("no tensors, oversized power-of-2 alignment", func(t *testing.T) {
		f, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{arch, align(0x80000000)}))
		require.NoError(t, err)
		assert.Equal(t, GGUFBytesScalar(0), f.ModelSize)
		assert.Equal(t, int64(0), f.Padding)
	})
	t.Run("tensors without their data, default alignment", func(t *testing.T) {
		_, err := ParseGGUFFile(writeTensorGGUF(t, []GGUFMetadataKV{arch}, 1, 0, 0))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "the shard ends at")
	})
	t.Run("tensors without their data, oversized alignment", func(t *testing.T) {
		_, err := ParseGGUFFile(writeTensorGGUF(t, []GGUFMetadataKV{arch, align(0x80000000)}, 1, 0, 0))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "the shard ends at")
	})
	t.Run("zero-dimension tensor at an offset past the file", func(t *testing.T) {
		// Bytes() is 0 for a zero dimension, so only the offset rule refuses it.
		p := filepath.Join(t.TempDir(), "m.gguf")
		data := ggufBytes([]GGUFMetadataKV{align(0x80000000)}, []testTensor{{name: "t", dims: []uint64{1, 0}}}, 0, 0)
		require.NoError(t, os.WriteFile(p, data, 0o644))
		_, err := ParseGGUFFile(p)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "the shard ends at")
	})
	t.Run("alignment that is not a power of 2", func(t *testing.T) {
		for _, v := range []uint32{48, 0xFFFFFFFF} {
			_, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{align(v)}))
			require.Error(t, err, "alignment %d", v)
			assert.Contains(t, err.Error(), "power of 2")
		}
	})
	t.Run("two tensors with data for one", func(t *testing.T) {
		_, err := ParseGGUFFile(writeTensorGGUF(t, []GGUFMetadataKV{align(1)}, 2, 0, 4))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "tensor data needs 8 bytes but only 4 follow")
	})
	t.Run("alignment 1 with the data present", func(t *testing.T) {
		f, err := ParseGGUFFile(writeTensorGGUF(t, []GGUFMetadataKV{align(1)}, 1, 0, 4))
		require.NoError(t, err)
		assert.Equal(t, GGUFBytesScalar(4), f.ModelSize)
		assert.Equal(t, int64(0), f.Padding)
	})
	t.Run("alignment 64 with the padding and data present", func(t *testing.T) {
		f, err := ParseGGUFFile(writeTensorGGUF(t, []GGUFMetadataKV{align(64)}, 1, 64, 4))
		require.NoError(t, err)
		assert.Equal(t, GGUFBytesScalar(4), f.ModelSize)
		assert.Equal(t, f.Size-4, GGUFBytesScalar(f.TensorDataStartOffset))
		assert.Equal(t, int64(0), f.TensorDataStartOffset%64)
	})
	t.Run("size fields stay finite for a vocab-only file", func(t *testing.T) {
		f, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{arch}))
		require.NoError(t, err)
		assert.Less(t, f.ModelSize, GGUFBytesScalar(math.MaxInt64), "ModelSize must not wrap")
		assert.Equal(t, f.Size, f.ModelSize+GGUFBytesScalar(f.TensorDataStartOffset))
	})
}

// TestParseGGUFFile_ArchitectureNeverPanics drives the readers end to end on
// files that used to panic them: the parse refuses the mistyped keys and the
// readers tolerate an empty array, so nothing panics on what the parse accepted.
func TestParseGGUFFile_ArchitectureNeverPanics(t *testing.T) {
	arch := GGUFMetadataKV{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"}
	for _, kv := range []GGUFMetadataKV{
		{Key: "llama.pooling_type", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(1)},
		{Key: "llama.attention.causal", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
		{Key: "llama.rope.scaling.type", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
		{Key: "llama.embedding_length", ValueType: GGUFMetadataValueTypeString, Value: "x"},
		{Key: "llama.rope.scaling.finetuned", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
		{Key: "adapter.type", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
		{Key: "clip.has_llava_projector", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
	} {
		t.Run(kv.Key, func(t *testing.T) {
			_, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{arch, kv}))
			require.Error(t, err)
			assert.True(t, strings.Contains(err.Error(), kv.Key), "error must name the key: %v", err)
		})
	}

	// An empty array parses, and the readers and the estimator tolerate it.
	for _, key := range []string{"llama.attention.head_count", "llama.attention.sliding_window"} {
		f, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{
			arch,
			{Key: key, ValueType: GGUFMetadataValueTypeArray, Value: GGUFMetadataKVArrayValue{Type: GGUFMetadataValueTypeUint64}},
		}))
		require.NoError(t, err)
		assert.NotPanics(t, func() { f.Architecture() })
		assert.NotPanics(t, func() { f.EstimateLLaMACppRun() })
	}

	// A mistyped key on an architecture outside the tables is still refused
	// when a reader consumes it.
	_, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{
		{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "tinyarch"},
		{Key: "tinyarch.context_length", ValueType: GGUFMetadataValueTypeString, Value: "x"},
	}))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "tinyarch.context_length")
}

// TestParseGGUFFile_PerLayerArrayLength holds a per-layer array to the rule the
// llama.cpp loader applies through get_key_or_arr: its length is the layer count.
func TestParseGGUFFile_PerLayerArrayLength(t *testing.T) {
	arch := GGUFMetadataKV{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"}
	blocks := func(n uint32) GGUFMetadataKV {
		return GGUFMetadataKV{Key: "llama.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: n}
	}
	arr := func(key string, items ...uint64) GGUFMetadataKV {
		values := make([]any, len(items))
		for i, v := range items {
			values[i] = v
		}
		return GGUFMetadataKV{
			Key: key, ValueType: GGUFMetadataValueTypeArray,
			Value: GGUFMetadataKVArrayValue{Type: GGUFMetadataValueTypeUint64, Array: values},
		}
	}
	for _, c := range []struct {
		name    string
		kvs     []GGUFMetadataKV
		refused bool
	}{
		{"one value for one layer", []GGUFMetadataKV{arch, blocks(1), arr("llama.attention.head_count", 8)}, false},
		{"one value for two layers", []GGUFMetadataKV{arch, blocks(2), arr("llama.attention.head_count", 8)}, true},
		{"two values for two layers", []GGUFMetadataKV{arch, blocks(2), arr("llama.feed_forward_length", 8, 8)}, false},
		{"no values for two layers", []GGUFMetadataKV{arch, blocks(2), arr("llama.attention.head_count_kv")}, true},
		{"no values for no layers", []GGUFMetadataKV{arch, arr("llama.attention.head_count")}, false},
		{"a value with no layer count", []GGUFMetadataKV{arch, arr("llama.feed_forward_length", 8)}, true},
		{"sliding window keeps its own length", []GGUFMetadataKV{arch, blocks(1), arr("llama.attention.sliding_window", 8, 8)}, false},
		{"expert used count per layer", []GGUFMetadataKV{arch, blocks(2), arr("llama.expert_used_count", 8, 8)}, false},
		{"expert used count short", []GGUFMetadataKV{arch, blocks(2), arr("llama.expert_used_count", 8)}, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, err := ParseGGUFFile(writeProjectorGGUF(t, c.kvs))
			if c.refused {
				require.Error(t, err)
				assert.Contains(t, err.Error(), "layers")
			} else {
				require.NoError(t, err)
			}
		})
	}

	// The reader takes the first value, as it does for the other per-layer keys.
	f, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{arch, blocks(2), arr("llama.expert_used_count", 4, 8)}))
	require.NoError(t, err)
	assert.Equal(t, uint32(4), f.Architecture().ExpertUsedCount)
}

// TestParseGGUFFile_NextNPredictLayersBound refuses a nextn_predict_layers
// value outside block_count: the estimator subtracts the count from the layer
// count, and an unbounded value would wrap that subtraction into a huge
// footprint.
func TestParseGGUFFile_NextNPredictLayersBound(t *testing.T) {
	arch := GGUFMetadataKV{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"}
	blocks := func(n uint32) GGUFMetadataKV {
		return GGUFMetadataKV{Key: "llama.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: n}
	}
	nextN := func(v any) GGUFMetadataKV {
		return GGUFMetadataKV{Key: "llama.nextn_predict_layers", ValueType: GGUFMetadataValueTypeUint32, Value: v}
	}
	for _, c := range []struct {
		name    string
		kvs     []GGUFMetadataKV
		refused bool
	}{
		{"nextN inside the layers", []GGUFMetadataKV{arch, blocks(2), nextN(uint32(2))}, false},
		{"nextN beyond the layers", []GGUFMetadataKV{arch, blocks(2), nextN(uint32(3))}, true},
		{"nextN without a layer count", []GGUFMetadataKV{arch, nextN(uint32(1))}, true},
		{"negative nextN", []GGUFMetadataKV{arch, blocks(2), {Key: "llama.nextn_predict_layers", ValueType: GGUFMetadataValueTypeInt32, Value: int32(-1)}}, true},
		{"fractional nextN", []GGUFMetadataKV{arch, blocks(2), {Key: "llama.nextn_predict_layers", ValueType: GGUFMetadataValueTypeFloat32, Value: float32(1.5)}}, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, err := ParseGGUFFile(writeProjectorGGUF(t, c.kvs))
			if c.refused {
				require.Error(t, err)
				assert.Contains(t, err.Error(), "NextN")
			} else {
				require.NoError(t, err)
			}
		})
	}
}

// TestParseGGUFFile_PerLayerArraySkipLargeMetadata keeps the per-layer arrays a
// reader consumes when the large metadata is skipped, which is how the CLI
// reads a file.
func TestParseGGUFFile_PerLayerArraySkipLargeMetadata(t *testing.T) {
	arr := func(key string, items ...uint64) GGUFMetadataKV {
		values := make([]any, len(items))
		for i, v := range items {
			values[i] = v
		}
		return GGUFMetadataKV{
			Key: key, ValueType: GGUFMetadataValueTypeArray,
			Value: GGUFMetadataKVArrayValue{Type: GGUFMetadataValueTypeUint64, Array: values},
		}
	}
	p := writeProjectorGGUF(t, []GGUFMetadataKV{
		{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"},
		{Key: "llama.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(2)},
		arr("llama.expert_used_count", 4, 8),
		arr("llama.feed_forward_length", 8, 8),
	})
	full, err := ParseGGUFFile(p)
	require.NoError(t, err)
	skipped, err := ParseGGUFFile(p, SkipLargeMetadata())
	require.NoError(t, err)
	assert.Equal(t, uint32(4), full.Architecture().ExpertUsedCount)
	assert.Equal(t, uint32(4), skipped.Architecture().ExpertUsedCount)
	assert.Equal(t, []uint64{8, 8}, skipped.Architecture().FeedForwardLength)
}

// TestParseGGUFFile_DiffusionInPaintRank reads a rank-1 in-paint feature tensor
// as ggml does, with ne[2] equal to 1, so it is not an in-paint model and the
// diffuser reader does not index past the tensor's rank.
func TestParseGGUFFile_DiffusionInPaintRank(t *testing.T) {
	sd := testTensor{name: "model.diffusion_model.output_blocks.11.1.transformer_blocks.0.attn2.to_v.weight", dims: []uint64{1, 1}}
	for _, c := range []struct {
		name    string
		inpaint testTensor
		inPaint bool
	}{
		{"rank 1 is not in-paint", testTensor{name: "model.diffusion_model.input_blocks.0.0.weight", dims: []uint64{1}}, false},
		{"rank 3 with 9 is in-paint", testTensor{name: "model.diffusion_model.input_blocks.0.0.weight", dims: []uint64{4, 4, 9}}, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			tensors := []testTensor{sd, c.inpaint}
			data := 0
			for _, ti := range tensors {
				data += ti.f32Bytes()
			}
			p := filepath.Join(t.TempDir(), "m.gguf")
			require.NoError(t, os.WriteFile(p, ggufBytes(nil, tensors, 32, data), 0o644))
			f, err := ParseGGUFFile(p)
			require.NoError(t, err)
			var a GGUFArchitecture
			assert.NotPanics(t, func() { a = f.Architecture() })
			assert.Equal(t, c.inPaint, strings.HasSuffix(a.DiffusionArchitecture, " InPaint"), a.DiffusionArchitecture)
			assert.NotPanics(t, func() { f.EstimateStableDiffusionCppRun() })
		})
	}
}

// projectorKVs is a vision projector of the given type that the estimate runs
// on. Without a vision encoder it is a projector llama.cpp loads without the
// vision checks.
func projectorKVs(typ string, patch uint32) []GGUFMetadataKV {
	return projectorKVsNoVision(typ, patch, true)
}

// projectorKVsNoVision is projectorKVs with the vision encoder flag chosen.
func projectorKVsNoVision(typ string, patch uint32, vision bool) []GGUFMetadataKV {
	return []GGUFMetadataKV{
		{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "clip"},
		{Key: "clip.projector_type", ValueType: GGUFMetadataValueTypeString, Value: typ},
		{Key: "clip.has_vision_encoder", ValueType: GGUFMetadataValueTypeBool, Value: vision},
		{Key: "clip.vision.image_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(336)},
		{Key: "clip.vision.patch_size", ValueType: GGUFMetadataValueTypeUint32, Value: patch},
	}
}

// TestParseGGUFFile_ProjectorPatchSize refuses the patch sizes llama.cpp refuses
// when it loads a vision projector, since the estimate divides the image size
// by it. A projector without a vision encoder keeps whatever it declares.
func TestParseGGUFFile_ProjectorPatchSize(t *testing.T) {
	for _, c := range []struct {
		name    string
		patch   uint32
		vision  bool
		refused bool
	}{
		{"zero with a vision encoder", 0, true, true},
		{"65536 with a vision encoder", 65536, true, true},
		{"14 with a vision encoder", 14, true, false},
		{"zero without a vision encoder", 0, false, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, err := ParseGGUFFile(writeProjectorGGUF(t, projectorKVsNoVision("mlp", c.patch, c.vision)))
			if c.refused {
				require.Error(t, err)
				assert.Contains(t, err.Error(), "patch size")
			} else {
				require.NoError(t, err)
			}
		})
	}
}

// TestParseGGUFFile_ProjectorEstimateRank reads a rank-1 projector tensor as
// ggml does, with ne[1] equal to 1, so the estimate does not index past the
// tensor's rank. Each site sits behind its projector type or the audio flag.
func TestParseGGUFFile_ProjectorEstimateRank(t *testing.T) {
	for _, c := range []struct {
		tensor string
		typ    string
		audio  bool
	}{
		{"resampler.query", "resampler", false},
		{"adapter.linear.dense_4h_to_h.weight", "adapter", false},
		{"mm.model.fc.weight", "idefics3", false},
		{"mm.model.mlp.3.weight", "internvl", false},
		{"a.position_embd.weight", "mlp", true},
	} {
		t.Run(c.tensor, func(t *testing.T) {
			kvs := projectorKVs(c.typ, 14)
			if c.audio {
				kvs = append(kvs, GGUFMetadataKV{Key: "clip.has_audio_encoder", ValueType: GGUFMetadataValueTypeBool, Value: true})
			}
			ti := testTensor{name: c.tensor, dims: []uint64{4}}
			p := filepath.Join(t.TempDir(), "m.gguf")
			require.NoError(t, os.WriteFile(p, ggufBytes(kvs, []testTensor{ti}, 32, ti.f32Bytes()), 0o644))
			f, err := ParseGGUFFile(p)
			require.NoError(t, err)
			assert.NotPanics(t, func() { f.EstimateLLaMACppRun() })
		})
	}
}

// TestParseGGUFFile_SplitShards pins the per-shard sizes and refuses a shard
// that declares tensors it does not hold.
func TestParseGGUFFile_SplitShards(t *testing.T) {
	write := func(t *testing.T, shards ...[]byte) string {
		t.Helper()
		dir := t.TempDir()
		for i, data := range shards {
			p := filepath.Join(dir, fmt.Sprintf("model-%05d-of-%05d.gguf", i+1, len(shards)))
			require.NoError(t, os.WriteFile(p, data, 0o644))
		}
		return filepath.Join(dir, fmt.Sprintf("model-%05d-of-%05d.gguf", 1, len(shards)))
	}
	one := []testTensor{{name: "a", dims: []uint64{1, 1}}}

	t.Run("sizes per shard", func(t *testing.T) {
		first, second := ggufBytes(nil, one, 32, 4), ggufBytes(nil, nil, 0, 0)
		f, err := ParseGGUFFile(write(t, first, second))
		require.NoError(t, err)
		// Shard 1: a 65-byte header, 31 bytes of padding, then 4 bytes of data.
		assert.Equal(t, int64(96), f.SplitTensorDataStartOffsets[0])
		assert.Equal(t, int64(31), f.SplitPaddings[0])
		assert.Equal(t, []GGUFBytesScalar{4, 0}, f.SplitModelSizes)
		assert.Equal(t, GGUFBytesScalar(4), f.ModelSize)
		// Shard 2: no tensors, so no padding and an offset at the end of the file.
		assert.Equal(t, int64(len(second)), f.SplitTensorDataStartOffsets[1])
		assert.Equal(t, int64(0), f.SplitPaddings[1])
		assert.Equal(t, []GGUFBytesScalar{GGUFBytesScalar(len(first)), GGUFBytesScalar(len(second))}, f.SplitSizes)
	})
	t.Run("first shard without its data", func(t *testing.T) {
		_, err := ParseGGUFFile(write(t, ggufBytes(nil, one, 32, 0), ggufBytes(nil, nil, 0, 0)))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shard 1 of 2")
	})
	t.Run("second shard without its data", func(t *testing.T) {
		_, err := ParseGGUFFile(write(t, ggufBytes(nil, one, 32, 4), ggufBytes(nil, one, 32, 2)))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "tensor data needs 4 bytes but only 2 follow the header of shard 2 of 2")
	})
	t.Run("each shard pads by its own alignment", func(t *testing.T) {
		align := func(v uint32) []GGUFMetadataKV {
			return []GGUFMetadataKV{{Key: "general.alignment", ValueType: GGUFMetadataValueTypeUint32, Value: v}}
		}
		// Shard 1 declares 64: a 98-byte header, 30 bytes of padding. Shard 2
		// declares nothing, so it pads by the default 32: a 65-byte header, 31
		// bytes of padding. Padded by shard 1's alignment, shard 2's offset
		// would pass the end of the file.
		f, err := ParseGGUFFile(write(t, ggufBytes(align(64), one, 64, 4), ggufBytes(nil, one, 32, 4)))
		require.NoError(t, err)
		assert.Equal(t, []int64{128, 96}, f.SplitTensorDataStartOffsets)
		assert.Equal(t, []int64{30, 31}, f.SplitPaddings)
	})
	t.Run("retains metadata only from first shard", func(t *testing.T) {
		firstKVs := []GGUFMetadataKV{
			{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"},
			{Key: "tokenizer.chat_template", ValueType: GGUFMetadataValueTypeString, Value: "PRIMARY\n"},
			{Key: "split.no", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(0)},
			{Key: "split.count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(2)},
			{Key: "split.tensors.count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(2)},
		}
		secondKVs := []GGUFMetadataKV{
			{Key: "split.no", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
			{Key: "split.count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(2)},
			{Key: "split.tensors.count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(2)},
			{Key: "general.alignment", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(64)},
			{Key: "tokenizer.chat_template", ValueType: GGUFMetadataValueTypeString, Value: "INJECTED\n"},
			{Key: "custom.shard2", ValueType: GGUFMetadataValueTypeString, Value: "ignored"},
		}
		f, err := ParseGGUFFile(write(t, ggufBytes(firstKVs, one, 32, 4), ggufBytes(secondKVs, one, 64, 4)))
		require.NoError(t, err)
		assert.Equal(t, uint64(4), f.Header.MetadataKVCount)
		assert.Len(t, f.Header.MetadataKV, 4)
		got, ok := f.Header.MetadataKV.Get("tokenizer.chat_template")
		require.True(t, ok)
		assert.Equal(t, "PRIMARY\n", got.ValueString())
		_, ok = f.Header.MetadataKV.Get("custom.shard2")
		assert.False(t, ok)
		// Shard 2 still padded using its own general.alignment (64).
		assert.Zero(t, f.SplitTensorDataStartOffsets[1]%64)
	})
	t.Run("still validates later shard metadata", func(t *testing.T) {
		firstKVs := []GGUFMetadataKV{
			{Key: "split.no", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(0)},
			{Key: "split.count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(2)},
		}
		cases := []struct {
			name    string
			kvs     []GGUFMetadataKV
			wantErr string
		}{
			{
				name: "duplicate key",
				kvs: []GGUFMetadataKV{
					{Key: "split.no", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
					{Key: "split.count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(2)},
					{Key: "split.count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(2)},
				},
				wantErr: "duplicate metadata key",
			},
			{
				name: "mismatched split.count",
				kvs: []GGUFMetadataKV{
					{Key: "split.no", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
					{Key: "split.count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(3)},
				},
				wantErr: "split.count differs",
			},
			{
				name: "mismatched split.no",
				kvs: []GGUFMetadataKV{
					{Key: "split.no", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(0)},
					{Key: "split.count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(2)},
				},
				wantErr: "split.no differs",
			},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				_, err := ParseGGUFFile(write(t, ggufBytes(firstKVs, one, 32, 4), ggufBytes(c.kvs, one, 32, 4)))
				require.Error(t, err)
				assert.Contains(t, err.Error(), c.wantErr)
			})
		}
	})
}

// TestGGUFFileCache_SkipsOlderEntries keeps entries written under earlier cache
// versions out of reach when parse semantics change.
func TestGGUFFileCache_SkipsOlderEntries(t *testing.T) {
	o := _GGUFReadOptions{CachePath: t.TempDir()}
	const url = "https://example.invalid/m.gguf"
	limits := fmt.Sprintf("%d-%d", o.metadataBudget(), o.remoteShardLimit())
	entry := GGUFFile{TensorInfos: GGUFTensorInfos{{Name: "a"}}}
	bs, err := json.Marshal(entry)
	require.NoError(t, err)
	for _, ver := range []string{"v2", "v3"} {
		old := GGUFFileCache(filepath.Join(o.CachePath, ver, "remote", limits))
		require.NoError(t, os.MkdirAll(filepath.Dir(old.getKeyPath(url)), 0o755))
		require.NoError(t, os.WriteFile(old.getKeyPath(url), bs, 0o644))
	}

	_, err = o.parsedFileCache("remote").Get(url, time.Hour)
	require.ErrorIs(t, err, ErrGGUFFileCacheMissed)
}

func TestParseGGUFFile_ProjectorPinpoints(t *testing.T) {
	// llama.cpp reads the llava pinpoints as an Int32 array of width-height
	// pairs and refuses any other shape before the preprocessor runs, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L222-L231.
	// A negative side would wrap through uint32 into a huge tile count, so it
	// is refused with the shape.
	base := []GGUFMetadataKV{
		{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "clip"},
		{Key: "clip.projector_type", ValueType: GGUFMetadataValueTypeString, Value: "mlp"},
		{Key: "clip.has_vision_encoder", ValueType: GGUFMetadataValueTypeBool, Value: true},
		{Key: "clip.vision.image_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(336)},
		{Key: "clip.vision.patch_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(14)},
	}
	cases := []struct {
		name    string
		kv      GGUFMetadataKV
		refused bool
	}{
		{"odd length", GGUFMetadataKV{
			Key: "clip.vision.image_grid_pinpoints", ValueType: GGUFMetadataValueTypeArray,
			Value: GGUFMetadataKVArrayValue{Type: GGUFMetadataValueTypeInt32, Array: []any{int32(336)}},
		}, true},
		{"float array", GGUFMetadataKV{
			Key: "clip.vision.image_grid_pinpoints", ValueType: GGUFMetadataValueTypeArray,
			Value: GGUFMetadataKVArrayValue{Type: GGUFMetadataValueTypeFloat32, Array: []any{float32(336), float32(672)}},
		}, true},
		{"scalar", GGUFMetadataKV{
			Key: "clip.vision.image_grid_pinpoints", ValueType: GGUFMetadataValueTypeInt32, Value: int32(336),
		}, true},
		{"negative side", GGUFMetadataKV{
			Key: "clip.vision.image_grid_pinpoints", ValueType: GGUFMetadataValueTypeArray,
			Value: GGUFMetadataKVArrayValue{Type: GGUFMetadataValueTypeInt32, Array: []any{int32(-1), int32(-1)}},
		}, true},
		{"pairs", GGUFMetadataKV{
			Key: "clip.vision.image_grid_pinpoints", ValueType: GGUFMetadataValueTypeArray,
			Value: GGUFMetadataKVArrayValue{Type: GGUFMetadataValueTypeInt32, Array: []any{int32(336), int32(672)}},
		}, false},
		{"empty", GGUFMetadataKV{
			Key: "clip.vision.image_grid_pinpoints", ValueType: GGUFMetadataValueTypeArray,
			Value: GGUFMetadataKVArrayValue{Type: GGUFMetadataValueTypeInt32, Array: []any{}},
		}, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := ParseGGUFFile(writeProjectorGGUF(t, append(slices.Clone(base), tc.kv)))
			if tc.refused {
				require.Error(t, err, "a malformed pinpoints array must be refused")
				assert.Contains(t, err.Error(), "clip.vision.image_grid_pinpoints")
				return
			}
			require.NoError(t, err)
			if tc.name == "pairs" {
				assert.Equal(t, []uint32{336, 672}, f.Architecture().ClipVisionImageGridPinpoints)
			}
			if tc.name == "empty" {
				assert.Empty(t, f.Architecture().ClipVisionImageGridPinpoints)
			}
		})
	}
}

func TestParseGGUFFile_ProjectorSliceAndTileKeys(t *testing.T) {
	// The llava-uhd slice cap defaults to 9 when the file declares none, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.h#L99.
	// A negative or over-wide count would wrap through uint32 into a huge
	// entry count, so it reads as absent and the default stands.
	base := []GGUFMetadataKV{
		{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "clip"},
		{Key: "clip.projector_type", ValueType: GGUFMetadataValueTypeString, Value: "mlp"},
		{Key: "clip.has_vision_encoder", ValueType: GGUFMetadataValueTypeBool, Value: true},
		{Key: "clip.vision.image_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(336)},
		{Key: "clip.vision.patch_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(14)},
	}
	cases := []struct {
		name  string
		kv    *GGUFMetadataKV
		slice uint32
		tiles uint32
	}{
		{"defaults", nil, 9, 0},
		{"declared", &GGUFMetadataKV{
			Key: "clip.vision.max_slice_nums", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(12),
		}, 12, 0},
		{"declared tiles", &GGUFMetadataKV{
			Key: "clip.vision.preproc_max_tiles", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(6),
		}, 9, 6},
		{"negative slice", &GGUFMetadataKV{
			Key: "clip.vision.max_slice_nums", ValueType: GGUFMetadataValueTypeInt32, Value: int32(-1),
		}, 9, 0},
		{"negative tiles", &GGUFMetadataKV{
			Key: "clip.vision.preproc_max_tiles", ValueType: GGUFMetadataValueTypeInt32, Value: int32(-1),
		}, 9, 0},
		{"over-wide slice", &GGUFMetadataKV{
			Key: "clip.vision.max_slice_nums", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(1) << 33,
		}, 9, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			kvs := slices.Clone(base)
			if tc.kv != nil {
				kvs = append(kvs, *tc.kv)
			}
			f, err := ParseGGUFFile(writeProjectorGGUF(t, kvs))
			require.NoError(t, err)
			a := f.Architecture()
			assert.Equal(t, tc.slice, a.ClipVisionMaxSliceNums)
			assert.Equal(t, tc.tiles, a.ClipVisionPreprocMaxTiles)
		})
	}
}

func TestParseGGUFFile_AudioProjectorTypePrecedence(t *testing.T) {
	// master's audio subcontext reads the default clip.projector_type first
	// and only falls back to the audio-specific key when the default is
	// absent or empty, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L130-L149.
	base := func(projType, audioType string) []GGUFMetadataKV {
		kvs := []GGUFMetadataKV{
			{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "clip"},
			{Key: "clip.has_audio_encoder", ValueType: GGUFMetadataValueTypeBool, Value: true},
		}
		if projType != "" {
			kvs = append(kvs, GGUFMetadataKV{Key: "clip.projector_type", ValueType: GGUFMetadataValueTypeString, Value: projType})
		}
		if audioType != "" {
			kvs = append(kvs, GGUFMetadataKV{Key: "clip.audio.projector_type", ValueType: GGUFMetadataValueTypeString, Value: audioType})
		}
		return kvs
	}
	cases := []struct {
		name  string
		kvs   []GGUFMetadataKV
		audio string
	}{
		{"default wins", base("ultravox", "qwen2a"), "ultravox"},
		{"empty default falls back", append([]GGUFMetadataKV{
			{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "clip"},
			{Key: "clip.has_audio_encoder", ValueType: GGUFMetadataValueTypeBool, Value: true},
			{Key: "clip.projector_type", ValueType: GGUFMetadataValueTypeString, Value: ""},
		}, GGUFMetadataKV{Key: "clip.audio.projector_type", ValueType: GGUFMetadataValueTypeString, Value: "qwen2a"}), "qwen2a"},
		{"no default", base("", "qwen2a"), "qwen2a"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := ParseGGUFFile(writeProjectorGGUF(t, tc.kvs))
			require.NoError(t, err)
			assert.Equal(t, tc.audio, f.Architecture().ClipAudioProjectorType)
		})
	}
}

func TestParseGGUFFile_QwenSpatialMergeSize(t *testing.T) {
	// The Qwen vision family builds its 2x2 patch merge into the vision tower,
	// and llama.cpp refuses a declared spatial_merge_size other than 2, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L668-L673.
	// The bound covers the qwen2.5o type master maps onto the qwen2.5 vision
	// merger, and no other family: a huge merge elsewhere only skips the
	// pixel-bound conversion.
	base := func(projType string, merge *uint32) []GGUFMetadataKV {
		kvs := []GGUFMetadataKV{
			{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "clip"},
			{Key: "clip.vision.projector_type", ValueType: GGUFMetadataValueTypeString, Value: projType},
			{Key: "clip.has_vision_encoder", ValueType: GGUFMetadataValueTypeBool, Value: true},
			{Key: "clip.vision.image_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(768)},
			{Key: "clip.vision.patch_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(16)},
		}
		if merge != nil {
			kvs = append(kvs, GGUFMetadataKV{Key: "clip.vision.spatial_merge_size", ValueType: GGUFMetadataValueTypeUint32, Value: *merge})
		}
		return kvs
	}
	u := func(v uint32) *uint32 { return &v }
	cases := []struct {
		name    string
		kvs     []GGUFMetadataKV
		refused bool
	}{
		{"qwen3vl merge 2", base("qwen3vl_merger", u(2)), false},
		{"qwen3vl no merge key", base("qwen3vl_merger", nil), false},
		{"qwen3vl merge 3", base("qwen3vl_merger", u(3)), true},
		{"qwen2vl merge 3", base("qwen2vl_merger", u(3)), true},
		{"qwen2.5vl merge 3", base("qwen2.5vl_merger", u(3)), true},
		{"qwen2.5o merge 3", base("qwen2.5o", u(3)), true},
		{"ling3vl merge 3", base("ling3vl", u(3)), true},
		{"dots merge 3", base("dots_ocr", u(3)), false},
		{"qwen3vl string merge", append(base("qwen3vl_merger", nil),
			GGUFMetadataKV{Key: "clip.vision.spatial_merge_size", ValueType: GGUFMetadataValueTypeString, Value: "2"}), true},
		{"qwen3vl bool merge", append(base("qwen3vl_merger", nil),
			GGUFMetadataKV{Key: "clip.vision.spatial_merge_size", ValueType: GGUFMetadataValueTypeBool, Value: true}), true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseGGUFFile(writeProjectorGGUF(t, tc.kvs))
			assert.NotPanics(t, func() { _, _ = ParseGGUFFile(writeProjectorGGUF(t, tc.kvs)) })
			if tc.refused {
				require.Error(t, err, "a non-2 qwen spatial merge must be refused")
				assert.Contains(t, err.Error(), "spatial_merge_size")
				return
			}
			require.NoError(t, err)
		})
	}
}
