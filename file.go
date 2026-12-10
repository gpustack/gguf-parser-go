package gguf_parser

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"math/bits"
	"regexp"
	"slices"
	"strings"

	"golang.org/x/exp/constraints"

	"github.com/gpustack/gguf-parser-go/util/anyx"
	"github.com/gpustack/gguf-parser-go/util/bytex"
	"github.com/gpustack/gguf-parser-go/util/osx"
	"github.com/gpustack/gguf-parser-go/util/stringx"
)

// GGUFFile represents a GGUF file,
// see https://github.com/ggerganov/ggml/blob/master/docs/gguf.md#file-structure.
//
// Compared with the complete GGUF file,
// this structure lacks the tensor data part.
type GGUFFile struct {
	/* Basic */

	// Header is the header of the GGUF file.
	Header GGUFHeader `json:"header"`
	// TensorInfos are the tensor infos of the GGUF file,
	// the size of TensorInfos is equal to `Header.TensorCount`.
	TensorInfos GGUFTensorInfos `json:"tensorInfos"`
	// Padding is the padding size of the GGUF file,
	// which is used to split Header and TensorInfos from tensor data.
	Padding int64 `json:"padding"`
	// SplitPaddings holds the padding size slice of the GGUF file splits,
	// each item represents splitting Header and TensorInfos from tensor data.
	//
	// The length of SplitPaddings is the number of split files.
	SplitPaddings []int64 `json:"splitPaddings,omitempty"`
	// TensorDataStartOffset is the offset in bytes of the tensor data in this file.
	//
	// The offset is the start of the file.
	TensorDataStartOffset int64 `json:"tensorDataStartOffset"`
	// SplitTensorDataStartOffsets holds the offset slice in bytes of the tensor data of the GGUF file splits,
	// each item represents the offset of the tensor data in the split file.
	//
	// The length of SplitTensorDataStartOffsets is the number of split files.
	SplitTensorDataStartOffsets []int64 `json:"splitTensorDataStartOffsets,omitempty"`

	/* Appendix */

	// Size is the size of the GGUF file,
	// if the file is split, the size is the sum of all split files.
	Size GGUFBytesScalar `json:"size"`
	// SplitSizes holds the size slice of the GGUF file splits,
	// each item represents the size of the split file.
	//
	// The length of SplitSizes is the number of split files.
	SplitSizes []GGUFBytesScalar `json:"splitSizes,omitempty"`
	// ModelSize is the size of the model when loading.
	ModelSize GGUFBytesScalar `json:"modelSize"`
	// SplitModelSizes holds the size slice of the model,
	// each item represents a size when loading of the split file.
	//
	// The length of SplitModelSizes is the number of split files.
	SplitModelSizes []GGUFBytesScalar `json:"splitModelSizes,omitempty"`
	// ModelParameters is the number of the model parameters.
	ModelParameters GGUFParametersScalar `json:"modelParameters"`
	// ModelBitsPerWeight is the bits per weight of the model,
	// which describes how many bits are used to store a weight,
	// higher is better.
	ModelBitsPerWeight GGUFBitsPerWeightScalar `json:"modelBitsPerWeight"`
}

// GGUFMagic is a magic number of GGUF file,
// see https://github.com/ggerganov/ggml/blob/master/docs/gguf.md#historical-state-of-affairs.
type GGUFMagic uint32

// GGUFMagic constants.
const (
	GGUFMagicGGML   GGUFMagic = 0x67676d6c
	GGUFMagicGGMF   GGUFMagic = 0x67676d66
	GGUFMagicGGJT   GGUFMagic = 0x67676a74
	GGUFMagicGGUFLe GGUFMagic = 0x46554747 // GGUF
	GGUFMagicGGUFBe GGUFMagic = 0x47475546 // GGUF
)

// GGUFVersion is a version of GGUF file format,
// see https://github.com/ggerganov/ggml/blob/master/docs/gguf.md#version-history.
type GGUFVersion uint32

// GGUFVersion constants.
const (
	GGUFVersionV1 GGUFVersion = iota + 1
	GGUFVersionV2
	GGUFVersionV3
)

// GGUFHeader represents the header of a GGUF file.
type GGUFHeader struct {
	// Magic is a magic number that announces that this is a GGUF file.
	Magic GGUFMagic `json:"magic"`
	// Version is a version of the GGUF file format.
	Version GGUFVersion `json:"version"`
	// TensorCount is the number of tensors in the file.
	TensorCount uint64 `json:"tensorCount"`
	// MetadataKVCount is the number of key-value pairs in the metadata.
	MetadataKVCount uint64 `json:"metadataKVCount"`
	// MetadataKV are the key-value pairs in the metadata,
	MetadataKV GGUFMetadataKVs `json:"metadataKV"`
}

// GGUFMetadataValueType is a type of GGUF metadata value,
// see https://github.com/ggerganov/ggml/blob/master/docs/gguf.md#file-structure.
type GGUFMetadataValueType uint32

// GGUFMetadataValueType constants.
const (
	GGUFMetadataValueTypeUint8 GGUFMetadataValueType = iota
	GGUFMetadataValueTypeInt8
	GGUFMetadataValueTypeUint16
	GGUFMetadataValueTypeInt16
	GGUFMetadataValueTypeUint32
	GGUFMetadataValueTypeInt32
	GGUFMetadataValueTypeFloat32
	GGUFMetadataValueTypeBool
	GGUFMetadataValueTypeString
	GGUFMetadataValueTypeArray
	GGUFMetadataValueTypeUint64
	GGUFMetadataValueTypeInt64
	GGUFMetadataValueTypeFloat64
	_GGUFMetadataValueTypeCount // Unknown
)

// Types for GGUFMetadataKV.
type (
	// GGUFMetadataKV is a key-value pair in the metadata of a GGUF file.
	GGUFMetadataKV struct {
		// Key is the key of the metadata key-value pair,
		// which is no larger than 64 bytes long.
		Key string `json:"key"`
		// ValueType is the type of the metadata value.
		ValueType GGUFMetadataValueType `json:"valueType"`
		// Value is the value of the metadata key-value pair.
		Value any `json:"value"`
	}

	// GGUFMetadataKVArrayValue is a value of a GGUFMetadataKV with type GGUFMetadataValueTypeArray.
	GGUFMetadataKVArrayValue struct {
		/* Basic */

		// Type is the type of the array item.
		Type GGUFMetadataValueType `json:"type"`
		// Len is the length of the array.
		Len uint64 `json:"len"`
		// Array holds all array items.
		Array []any `json:"array,omitempty"`

		/* Appendix */

		// StartOffset is the offset in bytes of the GGUFMetadataKVArrayValue in the GGUFFile file.
		//
		// The offset is the start of the file.
		StartOffset int64 `json:"startOffset"`

		// Size is the size of the array in bytes.
		Size int64 `json:"size"`
	}

	// GGUFMetadataKVs is a list of GGUFMetadataKV.
	GGUFMetadataKVs []GGUFMetadataKV
)

// Types for GGUFTensorInfo.
type (
	// GGUFTensorInfo represents a tensor info in a GGUF file.
	GGUFTensorInfo struct {
		/* Basic */

		// Name is the name of the tensor,
		// which is no larger than 64 bytes long.
		Name string `json:"name"`
		// NDimensions is the number of dimensions of the tensor.
		NDimensions uint32 `json:"nDimensions"`
		// Dimensions is the dimensions of the tensor,
		// the length is NDimensions.
		Dimensions []uint64 `json:"dimensions"`
		// Type is the type of the tensor.
		Type GGMLType `json:"type"`
		// Offset is the offset in bytes of the tensor's data in this file.
		//
		// The offset is relative to tensor data, not to the start of the file.
		Offset uint64 `json:"offset"`

		/* Appendix */

		// StartOffset is the offset in bytes of the GGUFTensorInfo in the GGUFFile file.
		//
		// The offset is the start of the file.
		StartOffset int64 `json:"startOffset"`
	}

	// GGUFTensorInfos is a list of GGUFTensorInfo.
	GGUFTensorInfos []GGUFTensorInfo
)

var ErrGGUFFileInvalidFormat = errors.New("invalid GGUF format")

// GGMLMaxDims is the maximum number of tensor dimensions supported by GGML,
// mirroring GGML_MAX_DIMS in ggml.h. A NDimensions value above this bound
// is rejected to avoid pathological allocations and to keep tensor size math
// bounded — see CWE-190 hardening (analog of llama.cpp GHSA-vgg9-87g3-85w8).
const GGMLMaxDims uint32 = 4

// mulU64 returns a*b and panics on uint64 overflow. Used in tensor element
// and byte size math where a wrapped result would silently understate memory
// usage and mislead downstream sizing (e.g. GPU layer allocation). Panic is
// chosen over a return error to keep the public Elements/Bytes signatures
// intact; a crafted GGUF that hits this is already malformed.
func mulU64(a, b uint64, what string) uint64 {
	hi, lo := bits.Mul64(a, b)
	if hi != 0 {
		panic(fmt.Errorf("gguf: uint64 overflow in %s: %d * %d", what, a, b))
	}
	return lo
}

// addU64 returns a+b and panics on uint64 overflow. Paired with mulU64 in
// Bytes() so that the accumulated stride sum cannot wrap either.
func addU64(a, b uint64, what string) uint64 {
	s := a + b
	if s < a {
		panic(fmt.Errorf("gguf: uint64 overflow in %s: %d + %d", what, a, b))
	}
	return s
}

// safeSeekDelta computes count*size and converts to a positive int64 suitable
// for io.SeekCurrent. Returns an error rather than panicking because the
// inputs come straight from untrusted file bytes (string lengths, array
// lengths); a crafted GGUF should surface as a parse error, not a crash.
// Without this guard, int64(uint64) silently wraps to a negative offset when
// the value exceeds math.MaxInt64, letting an attacker seek backwards.
func safeSeekDelta(count, size uint64, what string) (int64, error) {
	hi, lo := bits.Mul64(count, size)
	if hi != 0 || lo > math.MaxInt64 {
		return 0, fmt.Errorf("seek delta overflow in %s: %d * %d", what, count, size)
	}
	return int64(lo), nil
}

// ParseGGUFFile parses a GGUF file from the local given path,
// and returns the GGUFFile, or an error if any.
func ParseGGUFFile(path string, opts ...GGUFReadOption) (*GGUFFile, error) {
	var o _GGUFReadOptions
	for _, opt := range opts {
		opt(&o)
	}

	return parseGGUFFile(ggufShardFiles(path), o, func(path string) (_GGUFFileReadSeeker, error) {
		if o.MMap {
			mf, err := osx.OpenMmapFile(path)
			if err != nil {
				return _GGUFFileReadSeeker{}, fmt.Errorf("open mmap file: %w", err)
			}
			return _GGUFFileReadSeeker{mf, io.NewSectionReader(mf, 0, mf.Len()), mf.Len()}, nil
		}
		ff, err := osx.Open(path)
		if err != nil {
			return _GGUFFileReadSeeker{}, fmt.Errorf("open file: %w", err)
		}
		st, err := ff.Stat()
		if err != nil {
			osx.Close(ff)
			return _GGUFFileReadSeeker{}, err
		}
		return _GGUFFileReadSeeker{ff, ff, st.Size()}, nil
	})
}

type _GGUFFileReadSeeker struct {
	io.Closer
	io.ReadSeeker
	Size int64
}

func _validateCountWithRemaining(f _GGUFFileReadSeeker, count uint64, version GGUFVersion, what string) error {
	if count == 0 {
		return nil
	}
	var minItemSize int64

	switch strings.ToLower(what) {
	case "metadatakvcount":
		if version <= GGUFVersionV1 {
			minItemSize = 12 // key length (uint32) + value type (uint32) + min value (string length uint32)
		} else {
			minItemSize = 20 // key length (uint64) + value type (uint32) + min value (string length uint64)
		}
	case "tensor":
		if version <= GGUFVersionV1 {
			minItemSize = 20 // name length (uint32) + n_dims (uint32) + type (uint32) + offset (uint64)
		} else {
			minItemSize = 24 // name length (uint64) + n_dims (uint32) + type (uint32) + offset (uint64)
		}
	}

	if minItemSize <= 0 {
		return fmt.Errorf("invalid min item size for %s: %d", what, minItemSize)
	}
	pos, err := f.Seek(0, io.SeekCurrent)
	if err != nil {
		return fmt.Errorf("seek %s count position: %w", what, err)
	}
	remaining := f.Size - pos
	if remaining < 0 {
		return fmt.Errorf("invalid file size: %d", f.Size)
	}
	maxCount := uint64(remaining / minItemSize)
	if maxCount < count {
		return fmt.Errorf("%s count too large for remaining bytes: %d", what, count)
	}

	return nil
}

func parseGGUFFile(files ggufFiles, o _GGUFReadOptions, open func(string) (_GGUFFileReadSeeker, error)) (*GGUFFile, error) {
	var gf GGUFFile
	budget := metadataReadBudget(o.metadataBudget())
	for i := 0; i < files.count; i++ {
		f, err := open(files.path(i))
		if err != nil {
			return nil, err
		}
		err = gf.readShard(f, o, i, files.count, &budget)
		if err != nil {
			return nil, err
		}
	}

	if err := gf.validateMetadata(); err != nil {
		return nil, err
	}

	// model parameters
	gf.ModelParameters = GGUFParametersScalar(gf.TensorInfos.Elements())

	// bpw
	if gf.ModelParameters != 0 {
		gf.ModelBitsPerWeight = GGUFBitsPerWeightScalar(float64(gf.ModelSize) * 8 / float64(gf.ModelParameters))
	}

	return &gf, nil
}

func (gf *GGUFFile) readShard(f _GGUFFileReadSeeker, o _GGUFReadOptions, index, total int, budget *metadataReadBudget) error {
	defer osx.Close(f)
	var err error
	var bo binary.ByteOrder = binary.LittleEndian

	// magic
	var magic GGUFMagic
	if err = binary.Read(f, bo, &magic); err != nil {
		return fmt.Errorf("read magic: %w", err)
	}
	switch magic {
	default:
		return ErrGGUFFileInvalidFormat
	case GGUFMagicGGML, GGUFMagicGGMF, GGUFMagicGGJT:
		return fmt.Errorf("unsupported format: %s", magic)
	case GGUFMagicGGUFLe:
	case GGUFMagicGGUFBe:
		bo = binary.BigEndian
	}
	gf.Header.Magic = magic

	// version
	var version GGUFVersion
	if err = binary.Read(f, bo, &version); err != nil {
		return fmt.Errorf("read version: %w", err)
	}
	if version > GGUFVersionV3 {
		return fmt.Errorf("unsupported GGUF version: %d (supported: %d-%d)",
			version, GGUFVersionV1, GGUFVersionV3)
	}
	gf.Header.Version = version

	rd := _GGUFReader{v: version, o: o, f: f, bo: bo, size: f.Size, budget: budget}

	// tensor count
	var tensorCount uint64
	if version <= GGUFVersionV1 {
		tensorCount, err = rd.ReadUint64FromUint32()
	} else {
		tensorCount, err = rd.ReadUint64()
	}
	if err != nil {
		return fmt.Errorf("read tensor count: %w", err)
	}
	if err := _validateCountWithRemaining(f, tensorCount, version, "tensor"); err != nil {
		return err
	}
	gf.Header.TensorCount += tensorCount

	// metadata kv count
	var metadataKVCount uint64
	if version <= GGUFVersionV1 {
		metadataKVCount, err = rd.ReadUint64FromUint32()
	} else {
		metadataKVCount, err = rd.ReadUint64()
	}
	if err != nil {
		return fmt.Errorf("read metadata kv count: %w", err)
	}
	if err := _validateCountWithRemaining(f, metadataKVCount, version, "metadatakvcount"); err != nil {
		return err
	}

	// The alignment of this shard, which pads its own data section; a later
	// shard does not inherit the first one's. Some writers omit it; 32 is the
	// default.
	var ag uint32 = 32

	// metadata kv
	{
		rd := _GGUFMetadataReader{_GGUFReader: rd}
		if err := budget.reserve(metadataKVCount, 96); err != nil {
			return fmt.Errorf("metadata records: %w", err)
		}
		seen := make(map[string]struct{})
		for i := uint64(0); i < metadataKVCount; i++ {
			kv, err := rd.Read()
			if err != nil {
				return fmt.Errorf("read metadata kv %d: %w", i, err)
			}
			// llama.cpp refuses empty keys, keys with embedded NUL bytes, and
			// duplicate keys, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/ggml/src/gguf.cpp#L553-L564
			if kv.Key == "" {
				return fmt.Errorf("metadata key %d is empty", i)
			}
			if strings.IndexByte(kv.Key, 0) >= 0 {
				return fmt.Errorf("metadata key %d contains a NUL byte", i)
			}
			if _, ok := seen[kv.Key]; ok {
				return fmt.Errorf("duplicate metadata key %q", kv.Key)
			}
			seen[kv.Key] = struct{}{}
			if kv.Key == "general.alignment" {
				if kv.ValueType != GGUFMetadataValueTypeUint32 {
					return fmt.Errorf("metadata key %q holds a %v, but it must hold a uint32", kv.Key, kv.ValueType)
				}
				if ag = kv.ValueUint32(); ag == 0 {
					return fmt.Errorf("metadata key %q holds 0, but it must be positive", kv.Key)
				}
				// llama.cpp refuses an alignment that is not a power of 2, see
				// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/ggml/src/gguf.cpp#L618-L622
				if ag&(ag-1) != 0 {
					return fmt.Errorf("metadata key %q holds %d, but it must be a power of 2", kv.Key, ag)
				}
			}
			if total > 1 {
				switch kv.Key {
				case "split.count":
					if !kv.ValueType.IsNumeric() || ValueNumeric[float64](kv) != float64(total) {
						return fmt.Errorf("split.count differs from the filename total %d", total)
					}
				case "split.no":
					if !kv.ValueType.IsNumeric() || ValueNumeric[float64](kv) != float64(index) {
						return fmt.Errorf("split.no differs from the expected shard index %d", index)
					}
				}
			}
			// Model metadata lives only in shard 0, matching llama.cpp's
			// llama_model_loader, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model-loader.cpp#L575-L739
			// Later shards are still read and validated above for their own
			// keys, alignment, and split numbers.
			if index != 0 || kv.Key == "split.no" {
				continue
			}
			gf.Header.MetadataKV = append(gf.Header.MetadataKV, kv)
		}
		if index == 0 {
			gf.Header.MetadataKVCount = uint64(len(gf.Header.MetadataKV))
		}
	}

	// tensor infos
	if gf.TensorInfos == nil {
		// avoid preallocating with tensorCount (could be huge); start empty and append
		gf.TensorInfos = make(GGUFTensorInfos, 0)
	}
	var tis GGUFTensorInfos
	{
		rd := _GGUFTensorInfoReader{_GGUFReader: rd}
		tis = make(GGUFTensorInfos, 0)
		for i := uint64(0); i < tensorCount; i++ {
			ti, err := rd.Read()
			if err != nil {
				return fmt.Errorf("read tensor info %d: %w", i, err)
			}
			tis = append(tis, ti)
		}
		gf.TensorInfos = append(gf.TensorInfos, tis...)
	}

	pds, err := f.Seek(0, io.SeekCurrent)
	if err != nil {
		return fmt.Errorf("seek padding start: %w", err)
	}

	// padding
	var padding int64
	{
		// ag is this shard's general.alignment, read with its metadata above.
		// llama.cpp pads the data section only for a shard that holds tensors, see
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/ggml/src/gguf.cpp#L777-L781
		// A shard without tensors has no data section, and the padding it would
		// need is not in it: padding it anyway puts the offset past the end of
		// the file. llama.cpp's vocabulary-only files are written this way.
		//
		// A header that already ends on the alignment boundary needs no
		// padding. Without the outer modulo this adds a whole alignment
		// block, putting TensorDataStartOffset past where the data starts
		// and understating ModelSize by the same amount.
		if tensorCount > 0 {
			padding = (int64(ag) - pds%int64(ag)) % int64(ag)
		}
	}
	if total == 1 {
		gf.Padding = padding
	}
	gf.SplitPaddings = append(gf.SplitPaddings, padding)

	// tensor data offset
	tensorDataStartOffset := pds + padding
	if total == 1 {
		gf.TensorDataStartOffset = tensorDataStartOffset
	}
	gf.SplitTensorDataStartOffsets = append(gf.SplitTensorDataStartOffsets, tensorDataStartOffset)

	// The data section lies within the shard. A shard that holds tensors
	// declares its padding, so an offset past the end means the file was not
	// written as its header says. A shard without tensors gets no padding and
	// ends at its offset.
	if tensorCount > 0 && tensorDataStartOffset > f.Size {
		return fmt.Errorf("tensor data starts at %d but the shard ends at %d", tensorDataStartOffset, f.Size)
	}

	// tensor data consistency
	//
	// A tensor type identifies a block layout. A file written with a different
	// layout under the same type id declares tensors whose bytes the file cannot
	// hold, and llama.cpp refuses it with "failed to read tensor data", see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/ggml/src/gguf.cpp#L786-L815
	// Reporting such a file as parsed tells a caller it can load something it
	// cannot. Checked per shard, since each shard accounts for its own tensors.
	where := "the header"
	if total > 1 {
		where = fmt.Sprintf("the header of shard %d of %d", index+1, total)
	}
	if held, want := f.Size-tensorDataStartOffset, tis.Bytes(); want > uint64(held) {
		return fmt.Errorf("tensor data needs %d bytes but only %d follow %s", want, held, where)
	}

	// size
	size := GGUFBytesScalar(f.Size)
	gf.Size += size
	gf.SplitSizes = append(gf.SplitSizes, size)

	// model size
	modelSize := GGUFBytesScalar(f.Size - tensorDataStartOffset)
	gf.ModelSize += modelSize
	gf.SplitModelSizes = append(gf.SplitModelSizes, modelSize)
	return nil
}

// validateMetadata refuses a file whose metadata llama.cpp refuses to load,
// so that a caller gets an error instead of a confident answer about a file
// that cannot run.
func (gf *GGUFFile) validateMetadata() error {
	// A file type of the wrong value type.
	//
	// llama.cpp reads "general.file_type" as a uint32 and throws
	// "key general.file_type has wrong type" when the file declares another one, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model-loader.cpp#L166-L174
	// Reading it here panics instead, which a caller cannot catch.
	const fileTypeKey = "general.file_type"
	if v, ok := gf.Header.MetadataKV.Get(fileTypeKey); ok && !v.ValueType.IsNumeric() {
		return fmt.Errorf("metadata key %q holds a %v, but it must hold a number", fileTypeKey, v.ValueType)
	}

	// A projector that names no type.
	//
	// llama.cpp resolves the projector type from "clip.projector_type", then from
	// the key of the modality it is loading, and refuses the load with
	// "unknown projector type" when neither names one, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L132-L155
	// The mmproj format that predates "clip.projector_type" carries no such key at all.
	const architectureKey = "general.architecture"
	v, ok := gf.Header.MetadataKV.Get(architectureKey)
	isClip := ok && v.ValueType == GGUFMetadataValueTypeString && v.ValueString() == "clip"
	if isClip {
		if _, found := gf.Header.MetadataKV.Index(_GGUFClipProjectorTypeKeys); found == 0 {
			return fmt.Errorf("the projector declares no type under any of %v, and llama.cpp cannot load it",
				_GGUFClipProjectorTypeKeys)
		}
	}

	// A projector key of the wrong type, a vision projector without the sizes
	// llama.cpp requires, or a scale factor it refuses.
	//
	// llama.cpp reads these keys through gguf_get_val_bool and gguf_get_val_u32,
	// which assert the stored type, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/ggml/src/gguf.cpp#L194-L205
	// It throws when a vision projector lacks one of _GGUFClipVisionRequiredKeys,
	// and refuses a merge factor of 0 or of 65536 and above, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L1442-L1444
	// 65536 squared is 2^32, which wraps a uint32 product to zero.
	const (
		hasVisionEncoderKey = "clip.has_vision_encoder"
		scaleFactorKey      = "clip.vision.projector.scale_factor"
		patchSizeKey        = "clip.vision.patch_size"
	)
	if isClip {
		// The architecture reader reads every one of these keys that is present,
		// whatever the vision flag says, so each one must hold its type.
		if v, ok := gf.Header.MetadataKV.Get(hasVisionEncoderKey); ok && v.ValueType != GGUFMetadataValueTypeBool {
			return fmt.Errorf("metadata key %q holds a %v, but it must hold a bool", hasVisionEncoderKey, v.ValueType)
		}
		typed := make([]string, 0, len(_GGUFClipVisionRequiredKeys)+1)
		typed = append(typed, _GGUFClipVisionRequiredKeys...)
		typed = append(typed, scaleFactorKey)
		for _, key := range typed {
			if v, ok := gf.Header.MetadataKV.Get(key); ok && v.ValueType != GGUFMetadataValueTypeUint32 {
				return fmt.Errorf("metadata key %q holds a %v, but it must hold a uint32", key, v.ValueType)
			}
		}
		if v, ok := gf.Header.MetadataKV.Get(scaleFactorKey); ok {
			if s := ValueNumeric[uint64](v); s == 0 || s >= 65536 {
				return fmt.Errorf("the vision projector declares a scale factor of %d, but llama.cpp requires 1 to 65535", s)
			}
		}
		if v, ok := gf.Header.MetadataKV.Get(hasVisionEncoderKey); ok && v.ValueBool() {
			for _, key := range _GGUFClipVisionRequiredKeys {
				if _, ok := gf.Header.MetadataKV.Get(key); !ok {
					return fmt.Errorf("the vision projector declares no %q, and llama.cpp cannot load it", key)
				}
			}
			// llama.cpp refuses a patch size of 0 or of 65536 and above when it
			// loads a vision projector, and the estimate divides the image size
			// by it, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L1433-L1435
			if v, ok := gf.Header.MetadataKV.Get(patchSizeKey); ok {
				if p := v.ValueUint32(); p == 0 || p >= 65536 {
					return fmt.Errorf("the vision projector declares a patch size of %d, but llama.cpp requires 1 to 65535", p)
				}
			}
			// The llava pinpoints carry width-height pairs, and llama.cpp reads them
			// as an Int32 array of an even length, refusing any other shape before
			// the preprocessor runs, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L222-L231
			// A negative side would also wrap through uint32 into a huge tile count,
			// so it is refused with the shape.
			const gridPinpointsKey = "clip.vision.image_grid_pinpoints"
			if v, ok := gf.Header.MetadataKV.Get(gridPinpointsKey); ok {
				refusePinpoints := func(reason string) error {
					return fmt.Errorf("metadata key %q must hold an even-length Int32 array of width-height pairs, but it %s",
						gridPinpointsKey, reason)
				}
				if v.ValueType != GGUFMetadataValueTypeArray {
					return refusePinpoints(fmt.Sprintf("holds a %v", v.ValueType))
				}
				pinpoints := v.ValueArray()
				if pinpoints.Type != GGUFMetadataValueTypeInt32 {
					return refusePinpoints(fmt.Sprintf("holds an array of %v", pinpoints.Type))
				}
				if pinpoints.Len%2 != 0 {
					return refusePinpoints(fmt.Sprintf("holds %d entries", pinpoints.Len))
				}
				for _, x := range pinpoints.ValuesInt32() {
					if x < 0 {
						return refusePinpoints(fmt.Sprintf("holds the negative side %d", x))
					}
				}
			}
			// The Qwen vision family builds its 2x2 patch merge into the vision
			// tower, and llama.cpp refuses a declared spatial_merge_size other
			// than 2, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L668-L673
			const spatialMergeSizeKey = "clip.vision.spatial_merge_size"
			if v, ok := gf.Header.MetadataKV.Get(spatialMergeSizeKey); ok && isQwenVisionProjector(gf) {
				if !v.ValueType.IsNumeric() {
					return fmt.Errorf("metadata key %q holds a %v, but llama.cpp requires the numeric 2",
						spatialMergeSizeKey, v.ValueType)
				}
				if merge := ValueNumeric[int64](v); merge != 2 {
					return fmt.Errorf("the %q vision projector declares spatial_merge_size %d, but llama.cpp requires 2",
						visionProjectorType(gf), merge)
				}
			}
		}
	}

	// General and tokenizer keys must hold the type the readers expect.
	for _, key := range []string{
		"general.type", "general.architecture", "general.name", "controlvector.model_hint", "tokenizer.ggml.model",
	} {
		if v, ok := gf.Header.MetadataKV.Get(key); ok && v.ValueType != GGUFMetadataValueTypeString {
			return fmt.Errorf("metadata key %q holds a %v, but it must hold a string", key, v.ValueType)
		}
	}
	// Check the layer counts used by this architecture. Extension keys can have their own semantics.
	arch := "llama" //nolint:goconst
	if ok {
		arch = v.ValueString()
	}
	layerKeys := []string{arch + ".block_count"}
	if isClip {
		layerKeys = []string{"clip.vision.block_count", "clip.audio.block_count"}
	}
	for _, key := range layerKeys {
		if count, found := gf.Header.MetadataKV.Get(key); found && !validBlockCount(count) {
			return fmt.Errorf("metadata key %q must hold a layer count between 0 and %d", key, maxSaneBlockCount)
		}
	}

	// The keys the architecture readers consume must hold the type their
	// accessors read, and a per-layer array must name every layer, as the
	// llama.cpp loader requires, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model-loader.cpp#L464-L502
	// A reader calls a strict accessor that panics on a mismatch, see
	// GGUFMetadataKV.ValueUint32, so the file is refused here instead. The tables
	// share their key names with the readers. Keys are checked in order so a file
	// with several faults reports the same one every time.
	var blockCount uint64
	if v, ok := gf.Header.MetadataKV.Get(arch + "." + kvBlockCount); ok && validBlockCount(v) {
		blockCount = ValueNumeric[uint64](v)
	}
	keys := make([]string, 0, len(_GGUFTransformerKeyTypeSpecs)+len(_GGUFClipKeyTypeSpecs)+len(_GGUFAdapterKeyTypeSpecs))
	for suffix := range _GGUFTransformerKeyTypeSpecs {
		keys = append(keys, arch+"."+suffix)
	}
	keys = append(keys, sortedKeys(_GGUFClipKeyTypeSpecs)...)
	keys = append(keys, sortedKeys(_GGUFAdapterKeyTypeSpecs)...)
	typed, _ := gf.Header.MetadataKV.Index(keys)
	check := func(key string, spec metadataValueTypeSpec) error {
		if v, ok := typed[key]; ok && !spec.accepts(v) {
			return fmt.Errorf("metadata key %q holds a %v, but it must hold %s", key, v.ValueType, spec)
		}
		return nil
	}
	for _, suffix := range sortedKeys(_GGUFTransformerKeyTypeSpecs) {
		key := arch + "." + suffix
		if err := check(key, _GGUFTransformerKeyTypeSpecs[suffix]); err != nil {
			return err
		}
		if _, perLayer := _GGUFPerLayerArrayKeys[suffix]; perLayer {
			if v, ok := typed[key]; ok && v.ValueType == GGUFMetadataValueTypeArray && v.ValueArray().Len != blockCount {
				return fmt.Errorf("metadata key %q holds %d values but the file declares %d layers, and llama.cpp requires one per layer",
					key, v.ValueArray().Len, blockCount)
			}
		}
	}
	// NextN blocks live inside block_count, and the estimator subtracts the
	// count from the layer count, so a value beyond the layers would wrap
	// that subtraction into a huge footprint, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-hparams.cpp#L362-L364.
	if v, ok := gf.Header.MetadataKV.Get(arch + "." + kvNextNPredictLayers); ok {
		if n := ValueNumeric[float64](v); n < 0 || n != float64(uint64(n)) || n > float64(blockCount) {
			return fmt.Errorf("metadata key %q declares %v NextN layers, but the file declares %d layers",
				arch+"."+kvNextNPredictLayers, n, blockCount)
		}
	}
	for _, key := range sortedKeys(_GGUFClipKeyTypeSpecs) {
		if err := check(key, _GGUFClipKeyTypeSpecs[key]); err != nil {
			return err
		}
	}
	for _, key := range sortedKeys(_GGUFAdapterKeyTypeSpecs) {
		if err := check(key, _GGUFAdapterKeyTypeSpecs[key]); err != nil {
			return err
		}
	}
	for _, key := range []string{"tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.added_tokens"} {
		if v, ok := gf.Header.MetadataKV.Get(key); ok && v.ValueType != GGUFMetadataValueTypeArray {
			return fmt.Errorf("metadata key %q holds a %v, but it must hold an array", key, v.ValueType)
		}
	}
	for _, key := range []string{
		"tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id",
		"tokenizer.ggml.unknown_token_id", "tokenizer.ggml.separator_token_id", "tokenizer.ggml.padding_token_id",
	} {
		if v, ok := gf.Header.MetadataKV.Get(key); ok && !v.ValueType.IsNumeric() {
			return fmt.Errorf("metadata key %q holds a %v, but it must hold a number", key, v.ValueType)
		}
	}

	return nil
}

// Types for GGUF hierarchical tensors.
type (
	// GGUFTensorInfoFilter is a filter to filter out if the given tensor name matches.
	// Return true if the name matches, and false otherwise.
	GGUFTensorInfoFilter func(name string) bool

	// IGGUFTensorInfos is an interface for GGUF tensor infos,
	// which includes basic operations.
	IGGUFTensorInfos interface {
		// Get returns the GGUFTensorInfo with the given name,
		// and true if found, and false otherwise.
		Get(name string) (info GGUFTensorInfo, found bool)
		// GetFileType returns the GGUFFileType.
		GetFileType() GGUFFileType
		// Match returns true if the name matches the given regex, and false otherwise.
		Match(nameRegex *regexp.Regexp) bool
		// Search returns a list of GGUFTensorInfo with the names that match the given regex.
		Search(nameRegex *regexp.Regexp) (infos []GGUFTensorInfo)
		// Index returns a map value to the GGUFTensorInfo with the given names,
		// and the number of names found.
		Index(names []string) (infos map[string]GGUFTensorInfo, found int)
		// Elements returns the number of elements(parameters).
		Elements(filter ...GGUFTensorInfoFilter) uint64
		// Bytes returns the number of bytes.
		Bytes(filter ...GGUFTensorInfoFilter) uint64
		// Count returns the number of tensors.
		Count() uint64
	}

	// GGUFLayerTensorInfos represents hierarchical tensor infos of a GGUF file,
	// it can save GGUFNamedTensorInfos, GGUFTensorInfos, and GGUFTensorInfo.
	GGUFLayerTensorInfos []IGGUFTensorInfos

	// GGUFNamedTensorInfos is the namespace for relevant tensors,
	// which must has a name.
	GGUFNamedTensorInfos struct {
		// Name is the name of the namespace.
		Name string `json:"name"`
		// GGUFLayerTensorInfos can save GGUFNamedTensorInfos, GGUFTensorInfos, or GGUFTensorInfo.
		//
		// If the item is type of GGUFTensorInfo, it must be the leaf node.
		//
		// Any branch nodes are type of GGUFNamedTensorInfos or GGUFTensorInfos,
		// which can be nested.
		//
		// Branch nodes store in type pointer.
		GGUFLayerTensorInfos `json:"items,omitempty"`
	}
)

// Layers converts the GGUFTensorInfos to GGUFLayerTensorInfos.
func (gf *GGUFFile) Layers(ignores ...string) GGUFLayerTensorInfos {
	return gf.TensorInfos.Layers(ignores...)
}

func (kv GGUFMetadataKV) ValueUint8() uint8 {
	if kv.ValueType != GGUFMetadataValueTypeUint8 {
		panic(fmt.Errorf("key %q try to get type Uint8 but type %v", kv.Key, kv.ValueType))
	}
	return anyx.Number[uint8](kv.Value)
}

func (kv GGUFMetadataKV) ValueInt8() int8 {
	if kv.ValueType != GGUFMetadataValueTypeInt8 {
		panic(fmt.Errorf("key %q try to get type Int8 but type %v", kv.Key, kv.ValueType))
	}
	return anyx.Number[int8](kv.Value)
}

func (kv GGUFMetadataKV) ValueUint16() uint16 {
	if kv.ValueType != GGUFMetadataValueTypeUint16 {
		panic(fmt.Errorf("key %q try to get type Uint16 but type %v", kv.Key, kv.ValueType))
	}
	return anyx.Number[uint16](kv.Value)
}

func (kv GGUFMetadataKV) ValueInt16() int16 {
	if kv.ValueType != GGUFMetadataValueTypeInt16 {
		panic(fmt.Errorf("key %q try to get type Int16 but type %v", kv.Key, kv.ValueType))
	}
	return anyx.Number[int16](kv.Value)
}

func (kv GGUFMetadataKV) ValueUint32() uint32 {
	if kv.ValueType != GGUFMetadataValueTypeUint32 {
		panic(fmt.Errorf("key %q try to get type Uint32 but type %v", kv.Key, kv.ValueType))
	}
	return anyx.Number[uint32](kv.Value)
}

func (kv GGUFMetadataKV) ValueInt32() int32 {
	if kv.ValueType != GGUFMetadataValueTypeInt32 {
		panic(fmt.Errorf("key %q try to get type Int32 but type %v", kv.Key, kv.ValueType))
	}
	return anyx.Number[int32](kv.Value)
}

func (kv GGUFMetadataKV) ValueFloat32() float32 {
	if kv.ValueType != GGUFMetadataValueTypeFloat32 {
		panic(fmt.Errorf("key %q try to get type Float32 but type %v", kv.Key, kv.ValueType))
	}
	return anyx.Number[float32](kv.Value)
}

func (kv GGUFMetadataKV) ValueBool() bool {
	if kv.ValueType != GGUFMetadataValueTypeBool {
		panic(fmt.Errorf("key %q try to get type Bool but type %v", kv.Key, kv.ValueType))
	}
	return anyx.Bool(kv.Value)
}

func (kv GGUFMetadataKV) ValueString() string {
	if kv.ValueType != GGUFMetadataValueTypeString {
		panic(fmt.Errorf("key %q try to get type String but type %v", kv.Key, kv.ValueType))
	}
	return anyx.String(kv.Value)
}

func (kv GGUFMetadataKV) ValueArray() GGUFMetadataKVArrayValue {
	if kv.ValueType != GGUFMetadataValueTypeArray {
		panic(fmt.Errorf("key %q try to get type Array but type %v", kv.Key, kv.ValueType))
	}
	switch t := kv.Value.(type) {
	case GGUFMetadataKVArrayValue:
		return t
	case map[string]any:
		return GGUFMetadataKVArrayValue{
			Type: anyx.Number[GGUFMetadataValueType](t["type"]),
			Len:  anyx.Number[uint64](t["len"]),
			Array: func() []any {
				if vv, ok := t["array"].([]any); ok {
					return vv
				}
				return nil
			}(),
			StartOffset: anyx.Number[int64](t["startOffset"]),
			Size:        anyx.Number[int64](t["size"]),
		}
	default:
		panic(fmt.Errorf("key %q try to get type Array but type %T", kv.Key, kv.Value))
	}
}

func (kv GGUFMetadataKV) ValueUint64() uint64 {
	if kv.ValueType != GGUFMetadataValueTypeUint64 {
		panic(fmt.Errorf("key %q try to get type Uint64 but type %v", kv.Key, kv.ValueType))
	}
	return anyx.Number[uint64](kv.Value)
}

func (kv GGUFMetadataKV) ValueInt64() int64 {
	if kv.ValueType != GGUFMetadataValueTypeInt64 {
		panic(fmt.Errorf("key %q try to get type Int64 but type %v", kv.Key, kv.ValueType))
	}
	return anyx.Number[int64](kv.Value)
}

func (kv GGUFMetadataKV) ValueFloat64() float64 {
	if kv.ValueType != GGUFMetadataValueTypeFloat64 {
		panic(fmt.Errorf("key %q try to get type Float64 but type %v", kv.Key, kv.ValueType))
	}
	return anyx.Number[float64](kv.Value)
}

// ValueNumeric returns the numeric values of the GGUFMetadataKV,
// and panics if the value type is not numeric.
//
// ValueNumeric is a generic function, and the type T must be constraints.Integer or constraints.Float.
//
// Compare to the GGUFMetadataKV's Value* functions,
// ValueNumeric will cast the original value to the target type.
func ValueNumeric[T constraints.Integer | constraints.Float](kv GGUFMetadataKV) T {
	if !kv.ValueType.IsNumeric() {
		panic(fmt.Errorf("key %q try to get type Numeric but got type %v", kv.Key, kv.ValueType))
	}
	return anyx.Number[T](kv.Value)
}

// IsNumeric returns true if the GGUFMetadataValueType holds a number.
func (t GGUFMetadataValueType) IsNumeric() bool {
	switch t {
	case GGUFMetadataValueTypeUint8,
		GGUFMetadataValueTypeInt8,
		GGUFMetadataValueTypeUint16,
		GGUFMetadataValueTypeInt16,
		GGUFMetadataValueTypeUint32,
		GGUFMetadataValueTypeInt32,
		GGUFMetadataValueTypeFloat32,
		GGUFMetadataValueTypeUint64,
		GGUFMetadataValueTypeInt64,
		GGUFMetadataValueTypeFloat64:
		return true
	}
	return false
}

func (av GGUFMetadataKVArrayValue) ValuesUint8() []uint8 {
	if av.Type != GGUFMetadataValueTypeUint8 {
		panic(fmt.Errorf("try to get type Uint8 but got type %v", av.Type))
	}
	v := make([]uint8, av.Len)
	for i := uint64(0); i < av.Len; i++ {
		v[i] = anyx.Number[uint8](av.Array[i])
	}
	return v
}

func (av GGUFMetadataKVArrayValue) ValuesInt8() []int8 {
	if av.Type != GGUFMetadataValueTypeInt8 {
		panic(fmt.Errorf("try to get type Int8 but got type %v", av.Type))
	}
	v := make([]int8, av.Len)
	for i := uint64(0); i < av.Len; i++ {
		v[i] = anyx.Number[int8](av.Array[i])
	}
	return v
}

func (av GGUFMetadataKVArrayValue) ValuesUint16() []uint16 {
	if av.Type != GGUFMetadataValueTypeUint16 {
		panic(fmt.Errorf("try to get type Uint16 but got type %v", av.Type))
	}
	v := make([]uint16, av.Len)
	for i := uint64(0); i < av.Len; i++ {
		v[i] = anyx.Number[uint16](av.Array[i])
	}
	return v
}

func (av GGUFMetadataKVArrayValue) ValuesInt16() []int16 {
	if av.Type != GGUFMetadataValueTypeInt16 {
		panic(fmt.Errorf("try to get type Int16 but got type %v", av.Type))
	}
	v := make([]int16, av.Len)
	for i := uint64(0); i < av.Len; i++ {
		v[i] = anyx.Number[int16](av.Array[i])
	}
	return v
}

func (av GGUFMetadataKVArrayValue) ValuesUint32() []uint32 {
	if av.Type != GGUFMetadataValueTypeUint32 {
		panic(fmt.Errorf("try to get type Uint8 but got type %v", av.Type))
	}
	v := make([]uint32, av.Len)
	for i := uint64(0); i < av.Len; i++ {
		v[i] = anyx.Number[uint32](av.Array[i])
	}
	return v
}

func (av GGUFMetadataKVArrayValue) ValuesInt32() []int32 {
	if av.Type != GGUFMetadataValueTypeInt32 {
		panic(fmt.Errorf("try to get type Int32 but got type %v", av.Type))
	}
	v := make([]int32, av.Len)
	for i := uint64(0); i < av.Len; i++ {
		v[i] = anyx.Number[int32](av.Array[i])
	}
	return v
}

func (av GGUFMetadataKVArrayValue) ValuesFloat32() []float32 {
	if av.Type != GGUFMetadataValueTypeFloat32 {
		panic(fmt.Errorf("try to get type Float32 but got type %v", av.Type))
	}
	v := make([]float32, av.Len)
	for i := uint64(0); i < av.Len; i++ {
		v[i] = anyx.Number[float32](av.Array[i])
	}
	return v
}

func (av GGUFMetadataKVArrayValue) ValuesBool() []bool {
	if av.Type != GGUFMetadataValueTypeBool {
		panic(fmt.Errorf("try to get type Bool but got type %v", av.Type))
	}
	v := make([]bool, av.Len)
	for i := uint64(0); i < av.Len; i++ {
		v[i] = anyx.Bool(av.Array[i])
	}
	return v
}

func (av GGUFMetadataKVArrayValue) ValuesString() []string {
	if av.Type != GGUFMetadataValueTypeString {
		panic(fmt.Errorf("try to get type String but got type %v", av.Type))
	}
	v := make([]string, av.Len)
	for i := uint64(0); i < av.Len; i++ {
		v[i] = anyx.String(av.Array[i])
	}
	return v
}

func (av GGUFMetadataKVArrayValue) ValuesArray() []GGUFMetadataKVArrayValue {
	if av.Type != GGUFMetadataValueTypeArray {
		panic(fmt.Errorf("try to get type Array but got type %v", av.Type))
	}
	v := make([]GGUFMetadataKVArrayValue, av.Len)
	for i := uint64(0); i < av.Len; i++ {
		switch t := av.Array[i].(type) {
		case GGUFMetadataKVArrayValue:
			v[i] = t
		case map[string]any:
			v[i] = GGUFMetadataKVArrayValue{
				Type: anyx.Number[GGUFMetadataValueType](t["type"]),
				Len:  anyx.Number[uint64](t["len"]),
				Array: func() []any {
					if vv, ok := t["array"].([]any); ok {
						return vv
					}
					return nil
				}(),
				StartOffset: anyx.Number[int64](t["startOffset"]),
				Size:        anyx.Number[int64](t["size"]),
			}
		default:
			panic(fmt.Errorf("try to get type Array but got type %T", av.Array[i]))
		}
	}
	return v
}

func (av GGUFMetadataKVArrayValue) ValuesUint64() []uint64 {
	if av.Type != GGUFMetadataValueTypeUint64 {
		panic(fmt.Errorf("try to get type Uint16 but got type %v", av.Type))
	}
	v := make([]uint64, av.Len)
	for i := uint64(0); i < av.Len; i++ {
		v[i] = anyx.Number[uint64](av.Array[i])
	}
	return v
}

func (av GGUFMetadataKVArrayValue) ValuesInt64() []int64 {
	if av.Type != GGUFMetadataValueTypeInt64 {
		panic(fmt.Errorf("try to get type Int64 but got type %v", av.Type))
	}
	v := make([]int64, av.Len)
	for i := uint64(0); i < av.Len; i++ {
		v[i] = anyx.Number[int64](av.Array[i])
	}
	return v
}

func (av GGUFMetadataKVArrayValue) ValuesFloat64() []float64 {
	if av.Type != GGUFMetadataValueTypeFloat64 {
		panic(fmt.Errorf("try to get type Float64 but got type %v", av.Type))
	}
	v := make([]float64, av.Len)
	for i := uint64(0); i < av.Len; i++ {
		v[i] = anyx.Number[float64](av.Array[i])
	}
	return v
}

// ValuesNumeric returns the numeric values of the GGUFMetadataKVArrayValue,
// and panics if the value type is not numeric.
//
// ValuesNumeric is a generic function, and the type T must be constraints.Integer or constraints.Float.
//
// Compare to the GGUFMetadataKVArrayValue's Value* functions,
// ValuesNumeric will cast the original value to the target type.
func ValuesNumeric[T constraints.Integer | constraints.Float](av GGUFMetadataKVArrayValue) []T {
	v := make([]T, av.Len)
	for i := uint64(0); i < av.Len; i++ {
		switch av.Type {
		case GGUFMetadataValueTypeUint8:
		case GGUFMetadataValueTypeInt8:
		case GGUFMetadataValueTypeUint16:
		case GGUFMetadataValueTypeInt16:
		case GGUFMetadataValueTypeUint32:
		case GGUFMetadataValueTypeInt32:
		case GGUFMetadataValueTypeFloat32:
		case GGUFMetadataValueTypeUint64:
		case GGUFMetadataValueTypeInt64:
		case GGUFMetadataValueTypeFloat64:
		default:
			panic(fmt.Errorf("try to get type Numeric but got type %v", av.Type))
		}
		if av.Array != nil {
			v[i] = anyx.Number[T](av.Array[i])
		}
	}
	return v
}

// Get returns the GGUFMetadataKV with the given key,
// and true if found, and false otherwise.
func (kvs GGUFMetadataKVs) Get(key string) (value GGUFMetadataKV, found bool) {
	for i := range kvs {
		if kvs[i].Key == key {
			return kvs[i], true
		}
	}
	return GGUFMetadataKV{}, false
}

// Search returns a list of GGUFMetadataKV with the keys that match the given regex.
func (kvs GGUFMetadataKVs) Search(keyRegex *regexp.Regexp) (values []GGUFMetadataKV) {
	for i := range kvs {
		if keyRegex.MatchString(kvs[i].Key) {
			values = append(values, kvs[i])
		}
	}
	return values
}

// Index returns a map value to the GGUFMetadataKVs with the given keys,
// and the number of keys found.
func (kvs GGUFMetadataKVs) Index(keys []string) (values map[string]GGUFMetadataKV, found int) {
	ks := make(map[string]struct{}, len(keys))
	for i := range keys {
		ks[keys[i]] = struct{}{}
	}
	values = make(map[string]GGUFMetadataKV)
	for i := range kvs {
		if _, ok := ks[kvs[i].Key]; ok {
			if _, seen := values[kvs[i].Key]; seen {
				continue
			}
			values[kvs[i].Key] = kvs[i]
			found++
		}
		if found == len(ks) {
			break
		}
	}
	return values, found
}

// Get returns the GGUFTensorInfo with the given name,
// and true if found, and false otherwise.
func (ti GGUFTensorInfo) Get(name string) (info GGUFTensorInfo, found bool) {
	if ti.Name == name {
		return ti, true
	}
	return GGUFTensorInfo{}, false
}

// GetFileType returns the GGUFFileType.
func (ti GGUFTensorInfo) GetFileType() GGUFFileType {
	return GetFileType(map[GGMLType]int{ti.Type: 1})
}

// dim returns the i-th dimension, or 1 past the declared rank, which is the
// value ggml gives a tensor's unused ne[] entries.
func (ti GGUFTensorInfo) dim(i int) uint64 {
	if i < len(ti.Dimensions) {
		return ti.Dimensions[i]
	}
	return 1
}

// sortedKeys returns the map's keys in order.
func sortedKeys[V any](m map[string]V) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	slices.Sort(ks)
	return ks
}

// Match returns true if the name of the GGUFTensorInfo matches the given regex.
func (ti GGUFTensorInfo) Match(nameRegex *regexp.Regexp) bool {
	return nameRegex.MatchString(ti.Name)
}

// Search returns a list of GGUFTensorInfo with the names that match the given regex.
func (ti GGUFTensorInfo) Search(nameRegex *regexp.Regexp) (infos []GGUFTensorInfo) {
	if nameRegex.MatchString(ti.Name) {
		return []GGUFTensorInfo{ti}
	}
	return nil
}

// Index returns a map value to the GGUFTensorInfo with the given names,
// and the number of names found.
func (ti GGUFTensorInfo) Index(names []string) (infos map[string]GGUFTensorInfo, found int) {
	if len(names) == 0 {
		return nil, 0
	}
	if names[0] == ti.Name {
		return map[string]GGUFTensorInfo{ti.Name: ti}, 1
	}
	return nil, 0
}

// Elements returns the number of elements of the GGUFTensorInfo,
// which is inspired by
// https://github.com/ggerganov/ggml/blob/a10a8b880c059b3b29356eb9a9f8df72f03cdb6a/src/ggml.c#L2597-L2601.
func (ti GGUFTensorInfo) Elements(filter ...GGUFTensorInfoFilter) uint64 {
	if ti.NDimensions == 0 {
		return 0
	}

	for i := range filter {
		if filter[i] != nil && !filter[i](ti.Name) {
			return 0
		}
	}

	ret := uint64(1)
	for i := uint32(0); i < ti.NDimensions; i++ {
		// Overflow-checked: a wrapped product would silently understate the
		// element count and mislead memory/VRAM estimation downstream.
		ret = mulU64(ret, ti.Dimensions[i], "Elements")
	}
	return ret
}

// Bytes returns the number of bytes of the GGUFTensorInfo,
// which is inspired by
// https://github.com/ggerganov/ggml/blob/a10a8b880c059b3b29356eb9a9f8df72f03cdb6a/src/ggml.c#L2609-L2626.
func (ti GGUFTensorInfo) Bytes(filter ...GGUFTensorInfoFilter) uint64 {
	if ti.NDimensions == 0 {
		return 0
	}

	// An empty tensor holds no bytes. ggml_nbytes returns 0 before it computes
	// the strides below, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/ggml/src/ggml.c#L1319-L1324
	// The stride arithmetic subtracts 1 from each dimension, so an unsigned zero
	// wraps to 2^64-1 and the overflow guard then refuses the multiplication.
	for i := uint32(0); i < ti.NDimensions; i++ {
		if ti.Dimensions[i] == 0 {
			return 0
		}
	}

	tt, ok := ti.Type.Trait()
	if !ok {
		panic(fmt.Errorf("invalid type: %v", ti.Type))
	}

	for i := range filter {
		if filter[i] != nil && !filter[i](ti.Name) {
			return 0
		}
	}

	// https://github.com/ggerganov/ggml/blob/a10a8b880c059b3b29356eb9a9f8df72f03cdb6a/src/ggml.c#L3210-L3214
	//
	// Every uint64 multiplication and addition below is overflow-checked. A
	// silent wrap here would cause Bytes() to drastically understate tensor
	// memory and let crafted GGUFs bypass sizing/allocation guards.
	nb := make([]uint64, 0, ti.NDimensions)
	{
		nb = append(nb, tt.TypeSize)
		nb = append(nb, mulU64(nb[0], ti.Dimensions[0]/tt.BlockSize, "Bytes nb[1]"))
		for i := uint32(2); i < ti.NDimensions; i++ {
			nb = append(nb, mulU64(nb[i-1], ti.Dimensions[i-1], "Bytes nb[i]"))
		}
	}

	var ret uint64
	if tt.BlockSize == 1 {
		ret = tt.TypeSize
		for i := uint32(0); i < ti.NDimensions; i++ {
			ret = addU64(ret, mulU64(ti.Dimensions[i]-1, nb[i], "Bytes stride"), "Bytes sum")
		}
		return ret
	}

	ret = mulU64(ti.Dimensions[0], nb[0], "Bytes head") / tt.BlockSize
	for i := uint32(1); i < ti.NDimensions; i++ {
		ret = addU64(ret, mulU64(ti.Dimensions[i]-1, nb[i], "Bytes stride"), "Bytes sum")
	}
	return ret
}

// Count returns the number of GGUF tensors of the GGUFTensorInfo,
// which is always 1.
func (ti GGUFTensorInfo) Count() uint64 {
	return 1
}

// Get returns the GGUFTensorInfo with the given name,
// and true if found, and false otherwise.
func (tis GGUFTensorInfos) Get(name string) (info GGUFTensorInfo, found bool) {
	for i := range tis {
		if tis[i].Name == name {
			return tis[i], true
		}
	}
	return GGUFTensorInfo{}, false
}

// GetFileType returns the GGUFFileType represented the mostly GGMLType of the GGUFTensorInfos.
func (tis GGUFTensorInfos) GetFileType() GGUFFileType {
	if len(tis) == 0 {
		return _GGUFFileTypeCount
	}

	cm := make(map[GGMLType]int)
	for i := range tis {
		cm[tis[i].Type]++
	}

	return GetFileType(cm)
}

// Match returns true if a tensor of GGUFTensorInfos matches the given regex.
func (tis GGUFTensorInfos) Match(nameRegex *regexp.Regexp) bool {
	for i := range tis {
		if nameRegex.MatchString(tis[i].Name) {
			return true
		}
	}
	return false
}

// Search returns a list of GGUFTensorInfo with the names that match the given regex.
func (tis GGUFTensorInfos) Search(nameRegex *regexp.Regexp) (infos []GGUFTensorInfo) {
	for i := range tis {
		if nameRegex.MatchString(tis[i].Name) {
			infos = append(infos, tis[i])
		}
	}
	return infos
}

// Index returns a map value to the GGUFTensorInfos with the given names,
// and the number of names found.
func (tis GGUFTensorInfos) Index(names []string) (infos map[string]GGUFTensorInfo, found int) {
	ns := make(map[string]struct{}, len(names))
	for i := range names {
		ns[names[i]] = struct{}{}
	}
	infos = make(map[string]GGUFTensorInfo)
	for i := range tis {
		if _, ok := ns[tis[i].Name]; ok {
			infos[tis[i].Name] = tis[i]
			found++
		}
		if found == len(ns) {
			break
		}
	}
	return infos, found
}

// Elements returns the number of elements of the GGUFTensorInfos.
func (tis GGUFTensorInfos) Elements() uint64 {
	var ret uint64
	for i := range tis {
		ret += tis[i].Elements()
	}
	return ret
}

// Bytes returns the number of bytes of the GGUFTensorInfos.
func (tis GGUFTensorInfos) Bytes() uint64 {
	var ret uint64
	for i := range tis {
		ret += tis[i].Bytes()
	}
	return ret
}

// Count returns the number of GGUF tensors of the GGUFTensorInfos.
func (tis GGUFTensorInfos) Count() uint64 {
	return uint64(len(tis))
}

// Layers converts the GGUFTensorInfos to GGUFLayerTensorInfos.
func (tis GGUFTensorInfos) Layers(ignores ...string) GGUFLayerTensorInfos {
	if len(tis) == 0 {
		return nil
	}

	ls := tis.layers()
	if len(ignores) != 0 {
		_, ls, _ = ls.Cut(ignores)
		return ls
	}
	return ls
}

var numberRegex = regexp.MustCompile(`^\d+$`)

func (tis GGUFTensorInfos) layers() GGUFLayerTensorInfos {
	var ret GGUFLayerTensorInfos

	pm := make(map[string]any)
	for i := range tis {
		ps := strings.Split(tis[i].Name, ".")
		if len(ps) < 2 {
			ret = append(ret, tis[i])
			continue
		}
		switch {
		default:
			ret = append(ret, tis[i])
		case ps[0] == "blk" || ps[0] == "block":
			// LLaMACpp.
			p := strings.Join([]string{ps[0], ps[1]}, ".")
			if _, ok := pm[p]; !ok {
				l := &GGUFNamedTensorInfos{Name: p}
				pm[p] = l
				ret = append(ret, l)
			}
			l := pm[p].(*GGUFNamedTensorInfos)
			l.GGUFLayerTensorInfos = append(l.GGUFLayerTensorInfos, tis[i])
		case (ps[0] == "v" || ps[0] == "t" || ps[0] == "a") && ps[1] == "blk":
			// LLaMACpp CLIP.
			p := ps[0]
			if _, ok := pm[p]; !ok {
				l := &GGUFNamedTensorInfos{Name: p}
				pm[p] = l
				ret = append(ret, l)
			}
			l := pm[p].(*GGUFNamedTensorInfos)
			if len(ps) < 3 {
				l.GGUFLayerTensorInfos = append(l.GGUFLayerTensorInfos, tis[i])
				continue
			}
			p = strings.Join([]string{ps[0], ps[1], ps[2]}, ".")
			if _, ok := pm[p]; !ok {
				xl := &GGUFNamedTensorInfos{Name: p}
				pm[p] = xl
				l.GGUFLayerTensorInfos = append(l.GGUFLayerTensorInfos, xl)
			}
			xl := pm[p].(*GGUFNamedTensorInfos)
			xl.GGUFLayerTensorInfos = append(xl.GGUFLayerTensorInfos, tis[i])
		case ((ps[0] == "dec" || ps[0] == "enc") && ps[1] == "blk") ||
			((ps[0] == "decoder" || ps[0] == "encoder") && ps[1] == "block"):
			// BERT.
			p := ps[0]
			if _, ok := pm[p]; !ok {
				l := &GGUFNamedTensorInfos{Name: p}
				pm[p] = l
				ret = append(ret, l)
			}
			l := pm[p].(*GGUFNamedTensorInfos)
			if len(ps) < 3 {
				l.GGUFLayerTensorInfos = append(l.GGUFLayerTensorInfos, tis[i])
				continue
			}
			p = strings.Join([]string{ps[0], ps[1], ps[2]}, ".")
			if _, ok := pm[p]; !ok {
				xl := &GGUFNamedTensorInfos{Name: p}
				pm[p] = xl
				l.GGUFLayerTensorInfos = append(l.GGUFLayerTensorInfos, xl)
			}
			xl := pm[p].(*GGUFNamedTensorInfos)
			xl.GGUFLayerTensorInfos = append(xl.GGUFLayerTensorInfos, tis[i])
		case ps[0] == "first_stage_model":
			// StableDiffusionCpp Autoencoder.
			p := strings.Join([]string{ps[0], ps[1]}, ".")
			if _, ok := pm[p]; !ok {
				l := &GGUFNamedTensorInfos{Name: p}
				pm[p] = l
				ret = append(ret, l)
			}
			l := pm[p].(*GGUFNamedTensorInfos)
			if len(ps) < 3 {
				l.GGUFLayerTensorInfos = append(l.GGUFLayerTensorInfos, tis[i])
				continue
			}
			p = strings.Join([]string{ps[0], ps[1], ps[2]}, ".")
			if _, ok := pm[p]; !ok {
				xl := &GGUFNamedTensorInfos{Name: p}
				pm[p] = xl
				l.GGUFLayerTensorInfos = append(l.GGUFLayerTensorInfos, xl)
			}
			xl := pm[p].(*GGUFNamedTensorInfos)
			xl.GGUFLayerTensorInfos = append(xl.GGUFLayerTensorInfos, tis[i])
		case ps[0] == "cond_stage_model":
			// StableDiffusionCpp Conditioner.
			if len(ps) < 3 {
				ret = append(ret, tis[i])
				continue
			}
			p := strings.Join([]string{ps[0], ps[1], ps[2]}, ".")
			if !numberRegex.MatchString(ps[1]) {
				p = strings.Join([]string{ps[0], ps[1]}, ".")
			}
			if _, ok := pm[p]; !ok {
				l := &GGUFNamedTensorInfos{Name: p}
				pm[p] = l
				ret = append(ret, l)
			}
			l := pm[p].(*GGUFNamedTensorInfos)
			if len(ps) < 4 {
				l.GGUFLayerTensorInfos = append(l.GGUFLayerTensorInfos, tis[i])
				continue
			}
			p = strings.Join([]string{ps[0], ps[1], ps[2], ps[3]}, ".")
			if !numberRegex.MatchString(ps[1]) {
				p = strings.Join([]string{ps[0], ps[1], ps[2]}, ".")
			}
			if _, ok := pm[p]; !ok {
				xl := &GGUFNamedTensorInfos{Name: p}
				pm[p] = xl
				l.GGUFLayerTensorInfos = append(l.GGUFLayerTensorInfos, xl)
			}
			xl := pm[p].(*GGUFNamedTensorInfos)
			xl.GGUFLayerTensorInfos = append(xl.GGUFLayerTensorInfos, tis[i])
		case ps[0] == "model" && ps[1] == "diffusion_model": // nolint: goconst
			// StableDiffusionCpp.
			p := "model.diffusion_model"
			if _, ok := pm[p]; !ok {
				l := &GGUFNamedTensorInfos{Name: p}
				pm[p] = l
				ret = append(ret, l)
			}
			l := pm[p].(*GGUFNamedTensorInfos)
			if len(ps) < 3 {
				l.GGUFLayerTensorInfos = append(l.GGUFLayerTensorInfos, tis[i])
				continue
			}
			p = strings.Join([]string{"model.diffusion_model", ps[2]}, ".")
			if _, ok := pm[p]; !ok {
				xl := &GGUFNamedTensorInfos{Name: p}
				pm[p] = xl
				l.GGUFLayerTensorInfos = append(l.GGUFLayerTensorInfos, xl)
			}
			xl := pm[p].(*GGUFNamedTensorInfos)
			xl.GGUFLayerTensorInfos = append(xl.GGUFLayerTensorInfos, tis[i])
		}
	}
	return ret
}

// Get returns the IGGUFTensorInfos with the given name,
// and true if found, and false otherwise.
func (ltis GGUFLayerTensorInfos) Get(name string) (info GGUFTensorInfo, found bool) {
	for i := range ltis {
		switch v := ltis[i].(type) {
		case GGUFTensorInfo:
			if v.Name == name {
				return v, true
			}
		case *GGUFNamedTensorInfos:
			info, found = v.GGUFLayerTensorInfos.Get(name)
			if found {
				return info, true
			}
		}
	}
	return GGUFTensorInfo{}, false
}

// GetFileType returns the GGUFFileType represented the mostly GGMLType of the GGUFLayerTensorInfos.
func (ltis GGUFLayerTensorInfos) GetFileType() GGUFFileType {
	if len(ltis) == 0 {
		return _GGUFFileTypeCount
	}

	cm := make(map[GGMLType]int)
	for i := range ltis {
		switch v := ltis[i].(type) {
		case GGUFTensorInfo:
			cm[v.Type]++
		case *GGUFNamedTensorInfos:
			cm[v.GetFileType().GGMLType()]++
		}
	}

	return GetFileType(cm)
}

// Match returns true if a tensor of GGUFLayerTensorInfos matches the given regex.
func (ltis GGUFLayerTensorInfos) Match(nameRegex *regexp.Regexp) bool {
	for i := range ltis {
		switch v := ltis[i].(type) {
		case GGUFTensorInfo:
			if nameRegex.MatchString(v.Name) {
				return true
			}
		case *GGUFNamedTensorInfos:
			if v.Match(nameRegex) {
				return true
			}
		}
	}
	return false
}

// Search returns a list of GGUFTensorInfo with the names that match the given regex.
func (ltis GGUFLayerTensorInfos) Search(nameRegex *regexp.Regexp) (infos []GGUFTensorInfo) {
	for i := range ltis {
		switch v := ltis[i].(type) {
		case GGUFTensorInfo:
			if nameRegex.MatchString(v.Name) {
				infos = append(infos, v)
			}
		case *GGUFNamedTensorInfos:
			infos = append(infos, v.Search(nameRegex)...)
		}
	}
	return infos
}

// Index returns a map value to the GGUFTensorInfos with the given names,
// and the number of names found.
func (ltis GGUFLayerTensorInfos) Index(names []string) (infos map[string]GGUFTensorInfo, found int) {
	ns := make(map[string]struct{}, len(names))
	for i := range names {
		ns[names[i]] = struct{}{}
	}
	infos = make(map[string]GGUFTensorInfo)
	for i := range ltis {
		switch v := ltis[i].(type) {
		case GGUFTensorInfo:
			if _, ok := ns[v.Name]; ok {
				infos[v.Name] = v
				found++
			}
		case *GGUFNamedTensorInfos:
			inf, _ := v.Index(names)
			for k := range inf {
				infos[k] = inf[k]
				found++
			}
		}
		if found == len(ns) {
			break
		}
	}
	return infos, found
}

// Elements returns the number of elements of the GGUFLayerTensorInfos.
func (ltis GGUFLayerTensorInfos) Elements(filter ...GGUFTensorInfoFilter) uint64 {
	var ret uint64
	for i := range ltis {
		ret += ltis[i].Elements(filter...)
	}
	return ret
}

// Bytes returns the number of bytes of the GGUFLayerTensorInfos.
func (ltis GGUFLayerTensorInfos) Bytes(filter ...GGUFTensorInfoFilter) uint64 {
	var ret uint64
	for i := range ltis {
		ret += ltis[i].Bytes(filter...)
	}
	return ret
}

// Count returns the number of GGUF tensors of the GGUFLayerTensorInfos.
func (ltis GGUFLayerTensorInfos) Count() uint64 {
	var ret uint64
	for i := range ltis {
		ret += ltis[i].Count()
	}
	return ret
}

// Cut splits the GGUFLayerTensorInfos into two parts,
// and returns the GGUFLayerTensorInfos with the names that match the given names at first,
// and the GGUFLayerTensorInfos without the names at second,
// and true if the GGUFLayerTensorInfos with the names are found, and false otherwise.
//
// The given names support glob pattern, for example, "a*" matches "a", "ab", "abc", and so on.
func (ltis GGUFLayerTensorInfos) Cut(names []string) (before, after GGUFLayerTensorInfos, found bool) {
	prefixes := make(map[string]struct{})
	matches := make(map[string]struct{})
	for i := range names {
		if strings.HasSuffix(names[i], "*") {
			prefixes[strings.TrimSuffix(names[i], "*")] = struct{}{}
		} else {
			matches[names[i]] = struct{}{}
		}
	}
	before = make(GGUFLayerTensorInfos, 0, len(names))
	after = make(GGUFLayerTensorInfos, 0, len(ltis))

	for i := range ltis {
		switch v := ltis[i].(type) {
		case GGUFTensorInfo:
			if len(matches) != 0 {
				if _, ok := matches[v.Name]; ok {
					before = append(before, v)
					continue
				}
			}
			if len(prefixes) != 0 {
				var check bool
				for prefix := range prefixes {
					if strings.HasPrefix(v.Name, prefix) {
						before = append(before, v)
						check = true
						break
					}
				}
				if check {
					continue
				}
			}
			after = append(after, v)
		case *GGUFNamedTensorInfos:
			if len(matches) != 0 {
				if _, ok := matches[v.Name]; ok {
					before = append(before, v)
					continue
				}
			}
			if len(prefixes) != 0 {
				var check bool
				for prefix := range prefixes {
					if strings.HasPrefix(v.Name, prefix) {
						before = append(before, v)
						check = true
						break
					}
				}
				if check {
					continue
				}
			}
			after = append(after, v)
		}
	}
	return before, after, len(before) > 0
}

type metadataReadBudget uint64

func (b *metadataReadBudget) reserve(count, cost uint64) error {
	if b == nil {
		// Standalone readers use the same per-value limit.
		if count > DefaultMetadataReadBudget/cost {
			return errors.New("metadata exceeds read budget")
		}
		return nil
	}
	if count > uint64(*b)/cost {
		return errors.New("metadata exceeds read budget")
	}
	*b -= metadataReadBudget(count * cost)
	return nil
}

type _GGUFReader struct {
	budget *metadataReadBudget
	depth  int
	v      GGUFVersion
	o      _GGUFReadOptions
	f      io.ReadSeeker
	bo     binary.ByteOrder
	size   int64 // total file size, 0 when unknown; bounds untrusted string lengths
}

func (rd _GGUFReader) ReadUint8() (v uint8, err error) {
	err = binary.Read(rd.f, rd.bo, &v)
	if err != nil {
		return 0, fmt.Errorf("read uint8: %w", err)
	}
	return v, nil
}

func (rd _GGUFReader) ReadInt8() (v int8, err error) {
	err = binary.Read(rd.f, rd.bo, &v)
	if err != nil {
		return 0, fmt.Errorf("read int8: %w", err)
	}
	return v, nil
}

func (rd _GGUFReader) ReadUint16() (v uint16, err error) {
	err = binary.Read(rd.f, rd.bo, &v)
	if err != nil {
		return 0, fmt.Errorf("read uint16: %w", err)
	}
	return v, nil
}

func (rd _GGUFReader) ReadInt16() (v int16, err error) {
	err = binary.Read(rd.f, rd.bo, &v)
	if err != nil {
		return 0, fmt.Errorf("read int16: %w", err)
	}
	return v, nil
}

func (rd _GGUFReader) ReadUint32() (v uint32, err error) {
	err = binary.Read(rd.f, rd.bo, &v)
	if err != nil {
		return 0, fmt.Errorf("read uint32: %w", err)
	}
	return v, nil
}

func (rd _GGUFReader) ReadUint64FromUint32() (uint64, error) {
	v, err := rd.ReadUint32()
	return uint64(v), err
}

func (rd _GGUFReader) ReadInt32() (v int32, err error) {
	err = binary.Read(rd.f, rd.bo, &v)
	if err != nil {
		return 0, fmt.Errorf("read int32: %w", err)
	}
	return v, nil
}

func (rd _GGUFReader) ReadFloat32() (v float32, err error) {
	err = binary.Read(rd.f, rd.bo, &v)
	if err != nil {
		return 0, fmt.Errorf("read float32: %w", err)
	}
	return v, nil
}

func (rd _GGUFReader) ReadBool() (v bool, err error) {
	b, err := rd.ReadUint8()
	if err != nil {
		return false, fmt.Errorf("read bool: %w", err)
	}
	return b != 0, nil
}

func (rd _GGUFReader) ReadString() (v string, err error) {
	var l uint64
	if rd.v <= GGUFVersionV1 {
		l, err = rd.ReadUint64FromUint32()
	} else {
		l, err = rd.ReadUint64()
	}
	if err != nil {
		return "", fmt.Errorf("read string length: %w", err)
	}

	// Bound the untrusted length before allocating. Mirrors the SkipReadingString
	// guard on the read path: an int64 cast of l > MaxInt64 would wrap negative
	// (bytex.GetBytes truncates to int and panics on a negative slice bound), and
	// a valid string can never exceed the bytes remaining in the file.
	if l > math.MaxInt64 {
		return "", fmt.Errorf("read string: length %d exceeds maximum %d", l, int64(math.MaxInt64))
	}
	if rd.size > 0 {
		pos, err := rd.f.Seek(0, io.SeekCurrent)
		if err != nil {
			return "", fmt.Errorf("seek string start: %w", err)
		}
		if remaining := rd.size - pos; remaining < 0 || l > uint64(remaining) {
			return "", fmt.Errorf("read string: length %d exceeds %d remaining bytes", l, remaining)
		}
	}

	// An empty string holds no bytes. Reading zero would hand a default-sized
	// pooled buffer to the reader, which swallows the rest of the file.
	if l == 0 {
		return "", nil
	}

	if err := rd.budget.reserve(l, 1); err != nil {
		return "", err
	}
	// Grow large strings only as their bytes arrive. Return raw bytes verbatim,
	// matching llama.cpp's gguf_reader::read(std::string &), see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/ggml/src/gguf.cpp#L325-L340
	if l > 32<<10 {
		var value strings.Builder
		if _, err := io.CopyN(&value, rd.f, int64(l)); err != nil {
			return "", fmt.Errorf("read string: %w", err)
		}
		return value.String(), nil
	}
	b := bytex.GetBytes(l)
	defer bytex.Put(b)
	if _, err = io.ReadFull(rd.f, b); err != nil {
		return "", fmt.Errorf("read string: %w", err)
	}

	return string(b), nil
}

func (rd _GGUFReader) SkipReadingString() (err error) {
	var l uint64
	if rd.v <= GGUFVersionV1 {
		l, err = rd.ReadUint64FromUint32()
	} else {
		l, err = rd.ReadUint64()
	}
	if err != nil {
		return fmt.Errorf("read string length: %w", err)
	}
	// Bound-check before casting to int64: a length > math.MaxInt64 would
	// wrap to a negative offset and seek backwards through the file.
	delta, err := safeSeekDelta(l, 1, "skip string")
	if err != nil {
		return err
	}
	if rd.size > 0 {
		pos, err := rd.f.Seek(0, io.SeekCurrent)
		if err != nil {
			return err
		}
		if delta > rd.size-pos {
			return errors.New("skipped string exceeds remaining bytes")
		}
	}
	_, err = rd.f.Seek(delta, io.SeekCurrent)
	if err != nil {
		return fmt.Errorf("seek string: %w", err)
	}
	return nil
}

func (rd _GGUFReader) ReadArray(key string) (v GGUFMetadataKVArrayValue, err error) {
	v.StartOffset, err = rd.f.Seek(0, io.SeekCurrent)
	if err != nil {
		return v, fmt.Errorf("read array start: %w", err)
	}

	if err = binary.Read(rd.f, rd.bo, &v.Type); err != nil {
		return v, fmt.Errorf("read array item type: %w", err)
	}

	if rd.v <= GGUFVersionV1 {
		v.Len, err = rd.ReadUint64FromUint32()
	} else {
		v.Len, err = rd.ReadUint64()
	}
	if err != nil {
		return v, fmt.Errorf("read array length: %w", err)
	}

	itemStart, err := rd.f.Seek(0, io.SeekCurrent)
	if err != nil {
		return v, fmt.Errorf("seek array item start: %w", err)
	}

	width := uint64(1)
	switch v.Type {
	case GGUFMetadataValueTypeUint8, GGUFMetadataValueTypeInt8, GGUFMetadataValueTypeBool:
	case GGUFMetadataValueTypeUint16, GGUFMetadataValueTypeInt16:
		width = 2
	case GGUFMetadataValueTypeUint32, GGUFMetadataValueTypeInt32, GGUFMetadataValueTypeFloat32:
		width = 4
	case GGUFMetadataValueTypeUint64, GGUFMetadataValueTypeInt64, GGUFMetadataValueTypeFloat64:
		width = 8
	case GGUFMetadataValueTypeString, GGUFMetadataValueTypeArray:
		width = 8
		if rd.v <= GGUFVersionV1 {
			width = 4
		}
	default:
		return v, fmt.Errorf("invalid array element type: %v", v.Type)
	}
	delta, err := safeSeekDelta(v.Len, width, "array elements")
	if err != nil {
		return v, err
	}
	if rd.size > 0 && delta > rd.size-itemStart {
		return v, fmt.Errorf("read array: length %d exceeds remaining bytes", v.Len)
	}
	if rd.depth >= 32 {
		return v, errors.New("metadata arrays nested too deeply")
	}
	rd.depth++
	if !rd.o.SkipLargeMetadata ||
		stringx.HasSuffixes(key,
			".feed_forward_length", ".attention.head_count", ".attention.head_count_kv",
			".attention.sliding_window", ".attention.sliding_window_pattern", ".expert_used_count",
			".vision.image_grid_pinpoints") {
		if err := rd.budget.reserve(v.Len, 32); err != nil {
			return v, err
		}
		v.Array = make([]any, 0, min(v.Len, 1024))
		for i := uint64(0); i < v.Len; i++ {
			value, err := rd.ReadValue(key, v.Type)
			if err != nil {
				return v, fmt.Errorf("read array item %d: %w", i, err)
			}
			v.Array = append(v.Array, value)
		}

		itemEnd, err := rd.f.Seek(0, io.SeekCurrent)
		if err != nil {
			return v, fmt.Errorf("seek array item end: %w", err)
		}
		v.Size = itemEnd - itemStart

		return v, nil
	}

	switch v.Type {
	case GGUFMetadataValueTypeString:
		for i := uint64(0); i < v.Len; i++ {
			if err = rd.SkipReadingString(); err != nil {
				return v, fmt.Errorf("seek array[string] %d: %w", i, err)
			}
		}
	case GGUFMetadataValueTypeArray:
		for i := uint64(0); i < v.Len; i++ {
			if _, err = rd.ReadArray(key); err != nil {
				return v, err
			}
		}
	default:
		_, err = rd.f.Seek(delta, io.SeekCurrent)
	}
	if err != nil {
		return v, fmt.Errorf("seek array end: %w", err)
	}

	itemEnd, err := rd.f.Seek(0, io.SeekCurrent)
	if err != nil {
		return v, fmt.Errorf("seek array item end: %w", err)
	}
	v.Size = itemEnd - itemStart

	return v, nil
}

func (rd _GGUFReader) ReadUint64() (v uint64, err error) {
	err = binary.Read(rd.f, rd.bo, &v)
	if err != nil {
		return 0, fmt.Errorf("read uint64: %w", err)
	}
	return v, nil
}

func (rd _GGUFReader) ReadInt64() (v int64, err error) {
	err = binary.Read(rd.f, rd.bo, &v)
	if err != nil {
		return 0, fmt.Errorf("read int64: %w", err)
	}
	return v, nil
}

func (rd _GGUFReader) ReadFloat64() (v float64, err error) {
	err = binary.Read(rd.f, rd.bo, &v)
	if err != nil {
		return 0, fmt.Errorf("read float64: %w", err)
	}
	return v, nil
}

func (rd _GGUFReader) ReadValue(vk string, vt GGUFMetadataValueType) (v any, err error) {
	if vt >= _GGUFMetadataValueTypeCount {
		return nil, fmt.Errorf("invalid type: %v", vt)
	}

	switch vt {
	case GGUFMetadataValueTypeUint8:
		v, err = rd.ReadUint8()
	case GGUFMetadataValueTypeInt8:
		v, err = rd.ReadInt8()
	case GGUFMetadataValueTypeUint16:
		v, err = rd.ReadUint16()
	case GGUFMetadataValueTypeInt16:
		v, err = rd.ReadInt16()
	case GGUFMetadataValueTypeUint32:
		v, err = rd.ReadUint32()
	case GGUFMetadataValueTypeInt32:
		v, err = rd.ReadInt32()
	case GGUFMetadataValueTypeFloat32:
		v, err = rd.ReadFloat32()
	case GGUFMetadataValueTypeBool:
		v, err = rd.ReadBool()
	case GGUFMetadataValueTypeString:
		v, err = rd.ReadString()
	case GGUFMetadataValueTypeArray:
		v, err = rd.ReadArray(vk)
	case GGUFMetadataValueTypeUint64:
		v, err = rd.ReadUint64()
	case GGUFMetadataValueTypeInt64:
		v, err = rd.ReadInt64()
	case GGUFMetadataValueTypeFloat64:
		v, err = rd.ReadFloat64()
	default:
		// Should not happen.
		panic(fmt.Errorf("invalid type: %v", vt))
	}
	if err != nil {
		return nil, err
	}
	return v, nil
}

type _GGUFMetadataReader struct {
	_GGUFReader
}

func (rd _GGUFMetadataReader) Read() (kv GGUFMetadataKV, err error) {
	kv.Key, err = rd.ReadString()
	if err != nil {
		return kv, fmt.Errorf("read key: %w", err)
	}

	{
		vt, err := rd.ReadUint32()
		if err != nil {
			return kv, fmt.Errorf("read value type: %w", err)
		}
		kv.ValueType = GGUFMetadataValueType(vt)
		if kv.ValueType >= _GGUFMetadataValueTypeCount {
			return kv, fmt.Errorf("invalid value type: %v", kv.ValueType)
		}
	}

	kv.Value, err = rd.ReadValue(kv.Key, kv.ValueType)
	if err != nil {
		return kv, fmt.Errorf("read %s value: %w", kv.Key, err)
	}

	return kv, nil
}

type _GGUFTensorInfoReader struct {
	_GGUFReader
}

func (rd _GGUFTensorInfoReader) Read() (ti GGUFTensorInfo, err error) {
	ti.StartOffset, err = rd.f.Seek(0, io.SeekCurrent)
	if err != nil {
		return ti, fmt.Errorf("seek tensor info start: %w", err)
	}

	ti.Name, err = rd.ReadString()
	if err != nil {
		return ti, fmt.Errorf("read name: %w", err)
	}

	ti.NDimensions, err = rd.ReadUint32()
	if err != nil {
		return ti, fmt.Errorf("read n dimensions: %w", err)
	}
	// Reject malformed dimension counts before allocating; GGML caps tensors
	// at GGMLMaxDims, and 0 is meaningless. Without this a crafted file with
	// NDimensions == math.MaxUint32 would request a huge slice allocation.
	if ti.NDimensions == 0 || ti.NDimensions > GGMLMaxDims {
		return ti, fmt.Errorf("invalid n dimensions: %d (must be 1..%d)", ti.NDimensions, GGMLMaxDims)
	}

	ti.Dimensions = make([]uint64, ti.NDimensions)
	for i := uint32(0); i < ti.NDimensions; i++ {
		if rd.v <= GGUFVersionV1 {
			ti.Dimensions[i], err = rd.ReadUint64FromUint32()
		} else {
			ti.Dimensions[i], err = rd.ReadUint64()
		}
		if err != nil {
			return ti, fmt.Errorf("read dimension %d: %w", i, err)
		}
	}

	{
		v, err := rd.ReadUint32()
		if err != nil {
			return ti, fmt.Errorf("read type: %w", err)
		}
		ti.Type = GGMLType(v)
		// Q4_2 and Q4_3 were removed from ggml and have no block size.
		if tt, _ := ti.Type.Trait(); ti.Type >= _GGMLTypeCount || tt.BlockSize == 0 {
			return ti, fmt.Errorf("%v: This quantized type is currently unsupported", ti.Type)
		}
	}

	// Refuse shapes whose size overflows uint64, which would make Elements or Bytes panic.
	tt, _ := ti.Type.Trait()
	elements := uint64(1)
	for _, d := range ti.Dimensions {
		var hi uint64
		if hi, elements = bits.Mul64(elements, d); hi != 0 {
			return ti, fmt.Errorf("invalid dimensions: %v (size overflows uint64)", ti.Dimensions)
		}
	}
	if hi, _ := bits.Mul64(elements, tt.TypeSize); hi != 0 {
		return ti, fmt.Errorf("invalid dimensions: %v (size overflows uint64)", ti.Dimensions)
	}

	ti.Offset, err = rd.ReadUint64()
	if err != nil {
		return ti, fmt.Errorf("read offset: %w", err)
	}

	return ti, nil
}

// visionProjectorType resolves the vision projector type the way master's
// vision subcontext does: the default key first, then the vision key, see
// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L130-L149
func visionProjectorType(gf *GGUFFile) string {
	for _, key := range []string{"clip.projector_type", "clip.vision.projector_type"} {
		if v, ok := gf.Header.MetadataKV.Get(key); ok && v.ValueType == GGUFMetadataValueTypeString && v.ValueString() != "" {
			return v.ValueString()
		}
	}
	return ""
}

// isQwenVisionProjector reports whether the vision projector belongs to the
// Qwen merger family, whose vision tower carries a fixed 2x2 patch merge, see
// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L660-L673
// The qwen2.5o type maps onto the qwen2.5 vision merger there.
func isQwenVisionProjector(gf *GGUFFile) bool {
	switch visionProjectorType(gf) {
	case "qwen2vl_merger", "qwen2.5vl_merger", "qwen3vl_merger", "qwen2.5o", "ling3vl":
		return true
	}
	return false
}
