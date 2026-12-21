package gguf_parser

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/davecgh/go-spew/spew"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGGUFFile_EstimateLLaMACppRun(t *testing.T) {
	ctx := context.Background()

	cases := []struct {
		name  string
		given *GGUFFile
	}{
		{
			name: "mixtral 7B",
			given: func() *GGUFFile {
				f, err := ParseGGUFFileFromHuggingFace(
					ctx,
					"NousResearch/Hermes-2-Pro-Mistral-7B-GGUF",
					"Hermes-2-Pro-Mistral-7B.Q5_K_M.gguf",
					SkipLargeMetadata())
				if err != nil {
					t.Fatal(err)
				}
				return f
			}(),
		},
		{
			name: "mixtral 8x7B",
			given: func() *GGUFFile {
				f, err := ParseGGUFFileFromHuggingFace(
					ctx,
					"NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO-GGUF",
					"Nous-Hermes-2-Mixtral-8x7B-DPO.Q5_K_M.gguf",
					SkipLargeMetadata())
				if err != nil {
					t.Fatal(err)
				}
				return f
			}(),
		},
		{
			name: "wizardlm 8x22B",
			given: func() *GGUFFile {
				f, err := ParseGGUFFileFromHuggingFace(
					ctx,
					"MaziyarPanahi/WizardLM-2-8x22B-GGUF",
					"WizardLM-2-8x22B.IQ1_M.gguf",
					SkipLargeMetadata())
				if err != nil {
					t.Fatal(err)
				}
				return f
			}(),
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := tc.given
			t.Log("\n", spew.Sdump(f.EstimateLLaMACppRun()), "\n")
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_ContextSize(t *testing.T) {
	ctx := context.Background()

	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"NousResearch/Hermes-2-Pro-Mistral-7B-GGUF",
		"Hermes-2-Pro-Mistral-7B.Q5_K_M.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	cases := []struct {
		name string
		opts []GGUFRunEstimateOption
	}{
		{"1024(fp16)", []GGUFRunEstimateOption{WithLLaMACppContextSize(1024)}},
		{"1024(fp32)", []GGUFRunEstimateOption{WithLLaMACppContextSize(1024), WithLLaMACppCacheKeyType(GGMLTypeF32), WithLLaMACppCacheValueType(GGMLTypeF32)}},
		{"4096(fp16)", []GGUFRunEstimateOption{WithLLaMACppContextSize(4096)}},
		{"4096(fp32)", []GGUFRunEstimateOption{WithLLaMACppContextSize(4096), WithLLaMACppCacheKeyType(GGMLTypeF32), WithLLaMACppCacheValueType(GGMLTypeF32)}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("\n", spew.Sdump(f.EstimateLLaMACppRun(tc.opts...)), "\n")
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_OffloadLayers(t *testing.T) {
	ctx := context.Background()

	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"NousResearch/Hermes-2-Pro-Mistral-7B-GGUF",
		"Hermes-2-Pro-Mistral-7B.Q5_K_M.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	cases := []struct {
		name string
		opts []GGUFRunEstimateOption
	}{
		{"offload 0 layer", []GGUFRunEstimateOption{WithLLaMACppOffloadLayers(0)}},
		{"offload 1 layer", []GGUFRunEstimateOption{WithLLaMACppOffloadLayers(1)}},
		{"offload 10 layers", []GGUFRunEstimateOption{WithLLaMACppOffloadLayers(10)}},
		{"offload all layers", []GGUFRunEstimateOption{}},
		{"offload 33 layers", []GGUFRunEstimateOption{WithLLaMACppOffloadLayers(33)}}, // exceeds the number of layers
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("\n", spew.Sdump(f.EstimateLLaMACppRun(tc.opts...)), "\n")
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_Projector(t *testing.T) {
	ctx := context.Background()

	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"noctrex/LightOnOCR-2-1B-GGUF",
		"mmproj-BF16.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	const gib = 1 << 30

	// The projector must not be estimated with the native image size,
	// which charges an 8.7 GiB attention buffer for this one,
	// see https://github.com/gpustack/gguf-parser-go/issues/21.
	// lightonocr derives its warm-up square from the 46*46*4 default patch
	// grid, 1288 px here, so the bound sits above that square's own 4.7 GiB
	// attention buffer, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L502-L511.
	dflt := f.EstimateLLaMACppRun().SummarizeItem(false, 0, 0)
	if nonUMA := dflt.VRAMs[0].NonUMA; nonUMA > 6*gib {
		t.Errorf("default estimate: NonUMA VRAM %s exceeds 6 GiB", nonUMA)
	}

	// The visual max image size option must take effect for this projector type.
	smaller := f.EstimateLLaMACppRun(WithLLaMACppVisualMaxImageSize(512)).SummarizeItem(false, 0, 0)
	if smaller.VRAMs[0].NonUMA >= dflt.VRAMs[0].NonUMA {
		t.Errorf("visual max image size 512 estimate: NonUMA VRAM %s is not lower than default %s",
			smaller.VRAMs[0].NonUMA, dflt.VRAMs[0].NonUMA)
	}

	// Flash attention must take effect for the projector as well:
	// the clip encoder does not materialize the attention score matrix with it,
	// see https://github.com/gpustack/gguf-parser-go/issues/23.
	fa := f.EstimateLLaMACppRun(WithFlashAttention()).SummarizeItem(false, 0, 0)
	if fa.VRAMs[0].NonUMA >= dflt.VRAMs[0].NonUMA {
		t.Errorf("flash attention estimate: NonUMA VRAM %s is not lower than default %s",
			fa.VRAMs[0].NonUMA, dflt.VRAMs[0].NonUMA)
	}

	// Unknown or new projector types must be bounded as well,
	// instead of falling through every special case.
	for i := range f.Header.MetadataKV {
		if f.Header.MetadataKV[i].Key == "clip.projector_type" {
			f.Header.MetadataKV[i].Value = "future_projector_type"
		}
	}
	unknown := f.EstimateLLaMACppRun().SummarizeItem(false, 0, 0)
	if nonUMA := unknown.VRAMs[0].NonUMA; nonUMA > 6*gib {
		t.Errorf("unknown projector type estimate: NonUMA VRAM %s exceeds 6 GiB", nonUMA)
	}
}

func TestGGUFFile_EstimateLLaMACppRun_ProjectorWithoutImageSize(t *testing.T) {
	ctx := context.Background()

	// dots.ocr's projector declares no clip.vision.image_size; assuming zero-pixel images
	// charged nothing for the 42-block encoder, and real usage measured above the estimate.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"ggml-org/dots.ocr-GGUF",
		"mmproj-dots.ocr-f16.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	const gib = 1 << 30
	weights := uint64(f.ModelSize)
	dflt := f.EstimateLLaMACppRun().SummarizeItem(false, 0, 0)
	if nonUMA := uint64(dflt.VRAMs[0].NonUMA); nonUMA < weights+gib/2 {
		t.Errorf("default estimate: NonUMA VRAM %s charges almost nothing beyond the %s weights",
			dflt.VRAMs[0].NonUMA, GGUFBytesScalar(weights))
	}
	if nonUMA := dflt.VRAMs[0].NonUMA; nonUMA > 8*gib {
		t.Errorf("default estimate: NonUMA VRAM %s exceeds 8 GiB", nonUMA)
	}
}

func TestGGUFFile_EstimateLLaMACppRun_ProjectorMergedClassEmbedding(t *testing.T) {
	ctx := context.Background()

	// InternVL's encoder carries a class embedding token.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"ggml-org/InternVL2_5-1B-GGUF",
		"mmproj-InternVL2_5-1B-f16.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	// A spatial merge reduces the projector's output tokens, so declaring a larger merge must
	// never increase the estimate. The class embedding is a single position regardless of the
	// merge; multiplying it by the merge factor too would grow the attention buffer
	// quadratically with the merge instead.
	for i := range f.Header.MetadataKV {
		if f.Header.MetadataKV[i].Key == "clip.projector_type" {
			f.Header.MetadataKV[i].Value = "future_projector_type"
		}
	}
	f.Header.MetadataKV = append(f.Header.MetadataKV, GGUFMetadataKV{
		Key:       "clip.vision.spatial_merge_size",
		ValueType: GGUFMetadataValueTypeUint32,
		Value:     uint32(2),
	})
	merged2 := f.EstimateLLaMACppRun().SummarizeItem(false, 0, 0)
	// 448px at patch size 14 is 32 patches per side, so a merge of 32 collapses the projector's
	// output to a single token while the encoder still attends over every patch.
	f.Header.MetadataKV[len(f.Header.MetadataKV)-1].Value = uint32(32)
	merged32 := f.EstimateLLaMACppRun().SummarizeItem(false, 0, 0)
	if merged32.VRAMs[0].NonUMA > merged2.VRAMs[0].NonUMA {
		t.Errorf("spatial merge 32 estimate: NonUMA VRAM %s exceeds the spatial merge 2 estimate %s",
			merged32.VRAMs[0].NonUMA, merged2.VRAMs[0].NonUMA)
	}
}

func TestGGUFFile_EstimateLLaMACppRun_ProjectorAudioChunked(t *testing.T) {
	ctx := context.Background()

	// LFM2.5-Audio's position table holds 16392 positions but its encoder runs on 1-second
	// chunks (~100 positions); sizing attention over the whole table charged 8.5 GiB for
	// this 0.4 GB projector,
	// see https://github.com/gpustack/gguf-parser-go/issues/26.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"LiquidAI/LFM2.5-Audio-1.5B-GGUF",
		"mmproj-LFM2.5-Audio-1.5B-F16.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	const gib = 1 << 30
	dflt := f.EstimateLLaMACppRun().SummarizeItem(false, 0, 0)
	if nonUMA := dflt.VRAMs[0].NonUMA; nonUMA > 2*gib {
		t.Errorf("default estimate: NonUMA VRAM %s exceeds 2 GiB", nonUMA)
	}
}

func TestGGUFFile_EstimateLLaMACppRun_ProjectorLLaVASliceCount(t *testing.T) {
	ctx := context.Background()

	// master sizes the image embedding buffer out_embd from the image's own
	// token count, and an LLaVA-UHD image carries the overview plus at most
	// max_slice_nums slices (default 9), or the tile grid of the pinpoints it
	// declares, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd.cpp#L2602-L2626
	// and
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-image.cpp#L533-L580.
	// The estimator charges exactly that worst case: the 672x672 largest
	// pinpoint pair of this file holds 4 tiles, so the image carries 5 entries
	// of the image's own patch count.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"cjpais/llava-v1.6-vicuna-7b-gguf",
		"mmproj-model-f16.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}
	a := f.Architecture()

	// One 336px tile at patch 14 is 24*24 patches, and mm.2.bias carries the
	// language model's embedding width.
	nPatches := uint64(a.ClipVisionImageSize / a.ClipVisionPatchSize)
	nPatches *= nPatches
	projectionDim := uint64(1)
	if ti, ok := f.TensorInfos.Get("mm.2.bias"); ok {
		projectionDim = ti.Dimensions[0]
	}

	want := uint64(5*1024*1024) + uint64(f.Size-f.ModelSize) + 5*nPatches*projectionDim*4
	if got := uint64(f.EstimateLLaMACppRun().Devices[0].Footprint); got != want {
		t.Errorf("llava image embedding footprint: got %s, want %s",
			GGUFBytesScalar(got), GGUFBytesScalar(want))
	}

	// A caller's image-size maximum must not shrink the fixed-tile families:
	// llama.cpp reserves their declared tile sizes, so the estimate stays
	// at the native one whatever the caller passes.
	withMax := f.EstimateLLaMACppRun(WithLLaMACppVisualMaxImageSize(224)).Devices[0].Footprint
	if withMax != f.EstimateLLaMACppRun().Devices[0].Footprint {
		t.Errorf("visual max image size 224 moved the llava footprint: got %s, want %s",
			withMax, f.EstimateLLaMACppRun().Devices[0].Footprint)
	}
}

func TestGGUFFile_EstimateLLaMACppRun_ProjectorAudioConformerChunks(t *testing.T) {
	ctx := context.Background()

	// LFM2A and D1OMNI_A run fixed 30-second conformer chunks: 30 s of 16 kHz
	// audio at a 160 hop is 3000 mel frames, and the centered padding of the
	// warm-up chunk adds one frame over, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L1316-L1327
	// and
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/models/models.h#L211,
	// https://github.com/gpustack/gguf-parser-go/issues/26.
	// The conformer graph derives every sequence from that frame count itself,
	// see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/models/conformer.cpp#L5-L46:
	// three stride-2 convolutions subsample the frames into the attention
	// sequence, the relative position embedding covers twice that sequence
	// minus one row, and the first convolution dominates the pre-encode
	// subsampler together with its bias and relu continuation.
	const frames = 30*16000/160 + 1
	seq := uint64(frames)
	seq = (seq + 1) / 2
	seq = (seq + 1) / 2
	seq = (seq + 1) / 2
	posRows := 2*seq - 1

	cases := []struct {
		name  string
		repo  string
		file  string
		table bool
	}{
		// The position table the first case declares holds 16392 rows, which
		// never sizes anything the graph builds.
		{"lfm2a", "LiquidAI/LFM2.5-Audio-1.5B-GGUF", "mmproj-LFM2.5-Audio-1.5B-F16.gguf", true},
		{"d1omni_a", "LiquidAI/d1-omni-600M-GGUF", "mmproj-d1-omni-600M-F16.gguf", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := ParseGGUFFileFromHuggingFace(ctx, tc.repo, tc.file, SkipLargeMetadata())
			if err != nil {
				t.Fatal(err)
			}
			a := f.Architecture()

			// The pre-encode channel count comes from the first convolution.
			channels := uint64(256)
			if ti, ok := f.TensorInfos.Get("a.conv1d.0.weight"); ok && len(ti.Dimensions) == 4 {
				channels = ti.Dimensions[3]
			}
			nMel := uint64(a.ClipAudioNumMelBins)

			wantCompute := 3*GGMLTypeF32.RowSizeOf([]uint64{a.ClipAudioEmbeddingLength, seq}) +
				GGMLTypeF32.RowSizeOf([]uint64{seq, seq, a.ClipAudioAttentionHeadCount}) +
				GGMLTypeF32.RowSizeOf([]uint64{frames, nMel}) +
				2*GGMLTypeF32.RowSizeOf([]uint64{(nMel + 1) / 2, (frames + 1) / 2, channels}) +
				2*GGMLTypeF32.RowSizeOf([]uint64{posRows, seq, a.ClipAudioAttentionHeadCount}) +
				GGMLTypeF32.RowSizeOf([]uint64{a.ClipAudioEmbeddingLength, posRows})
			wantInput := GGMLTypeF32.RowSizeOf([]uint64{frames, nMel}) +
				GGMLTypeF32.RowSizeOf([]uint64{512, posRows})

			// The d1omni file carries both towers: the d1omni_v vision encoder
			// runs its declared 256 px image at patch 16 with a 2x2 scale
			// factor, so its rows, attention, and raw input join the audio
			// terms on the same device.
			if a.ClipProjectorType == "d1omni_v" {
				grid := uint64(a.ClipVisionImageSize) / uint64(a.ClipVisionPatchSize)
				pooled := grid / uint64(a.ClipVisionProjectorScaleFactor)
				visionPatches := pooled * pooled
				visionPositions := visionPatches * uint64(a.ClipVisionProjectorScaleFactor) * uint64(a.ClipVisionProjectorScaleFactor)
				wantCompute += 4*GGMLTypeF32.RowSizeOf([]uint64{a.ClipVisionEmbeddingLength, visionPositions}) +
					GGMLTypeF32.RowSizeOf([]uint64{visionPositions, visionPositions, a.ClipVisionAttentionHeadCount})
				wantInput += GGMLTypeF32.RowSizeOf([]uint64{uint64(a.ClipVisionImageSize), uint64(a.ClipVisionImageSize), 3}) +
					GGMLTypeF32.RowSizeOf([]uint64{visionPatches, a.ClipVisionEmbeddingLength}) +
					GGMLTypeI32.RowSizeOf([]uint64{visionPositions}) +
					GGMLTypeI32.RowSizeOf([]uint64{visionPatches})
			}

			e := f.EstimateLLaMACppRun()
			if got := uint64(e.Devices[1].Computation.Compute); got != wantCompute {
				t.Errorf("device compute at 30-second chunks: got %s, want %s",
					GGUFBytesScalar(got), GGUFBytesScalar(wantCompute))
			}
			if got := uint64(e.Devices[1].Computation.Input); got != wantInput {
				t.Errorf("device input at 30-second chunks: got %s, want %s",
					GGUFBytesScalar(got), GGUFBytesScalar(wantInput))
			}

			if tc.table {
				wantCtx := GGMLTensorOverhead()*8192 + GGMLComputationGraphOverhead(8192, false) +
					4*1024*1024 + GGMLTensorOverhead()*(uint64(len(f.TensorInfos))+1)
				if got := uint64(e.Devices[0].Computation.Footprint); got != wantCtx {
					t.Errorf("computation footprint: got %s, want %s",
						GGUFBytesScalar(got), GGUFBytesScalar(wantCtx))
				}
			}
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_ProjectorSpatialMergeOverflow(t *testing.T) {
	// A spatial merge of 2^31 squares past uint64 and wraps the merged patch
	// area of a 16 px patch to zero, which used to panic the warm-up division.
	// master refuses the merge only for the Qwen family, so a conforming
	// lfm3vl file must still estimate without a panic.
	f, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{
		{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "clip"},
		{Key: "clip.vision.projector_type", ValueType: GGUFMetadataValueTypeString, Value: "lfm3vl"},
		{Key: "clip.has_vision_encoder", ValueType: GGUFMetadataValueTypeBool, Value: true},
		{Key: "clip.vision.image_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(512)},
		{Key: "clip.vision.patch_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(16)},
		{Key: "clip.vision.spatial_merge_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1) << 31},
		{Key: "clip.vision.image_max_pixels", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(16777216)},
	}))
	if err != nil {
		t.Fatal(err)
	}
	assert.NotPanics(t, func() { f.EstimateLLaMACppRun() })
}

func TestGGUFFile_ClipPinpointsUnderSkipLargeMetadata(t *testing.T) {
	ctx := context.Background()

	// The pinpoints stay populated under SkipLargeMetadata: the read
	// allowlist carries the key, so the llava-uhd entry count keeps the
	// declared grid.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"cjpais/llava-v1.6-vicuna-7b-gguf",
		"mmproj-model-f16.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
	}
	want := []uint32{336, 672, 672, 336, 672, 672, 1008, 336, 336, 1008}
	if got := f.Architecture().ClipVisionImageGridPinpoints; !slices.Equal(got, want) {
		t.Errorf("pinpoints under SkipLargeMetadata: got %v, want %v", got, want)
	}
}

func TestGGUFFile_EstimateLLaMACppRun_ProjectorConvolutionalEncoder(t *testing.T) {
	ctx := context.Background()

	// Gemma 3n's MobileNetV5 encoder outputs a fixed token grid and its patch size is a
	// convolution stride; treating it as transformer patches charged a ~130 GiB attention
	// buffer for this ~1.4 GB projector.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"Anthonyg5005/gemma-3n-e4b-mmproj-gguf",
		"gemma-3n-mmproj.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	const gib = 1 << 30
	dflt := f.EstimateLLaMACppRun().SummarizeItem(false, 0, 0)
	if nonUMA := dflt.VRAMs[0].NonUMA; nonUMA > 3*gib {
		t.Errorf("default estimate: NonUMA VRAM %s exceeds 3 GiB", nonUMA)
	}
}

func TestGGUFFile_EstimateLLaMACppRun_ProjectorFlashAttention(t *testing.T) {
	ctx := context.Background()

	cases := []struct {
		name string
		repo string
		file string
	}{
		{"vision", "ggml-org/pixtral-12b-GGUF", "mmproj-pixtral-12b-f16.gguf"},
		{"audio", "ggml-org/ultravox-v0_5-llama-3_2-1b-GGUF", "mmproj-ultravox-v0_5-llama-3_2-1b-f16.gguf"},
		// Declares no attention head count, so the encoder's attention is not modeled at all;
		// enabling flash attention must not conjure a buffer the estimate did not charge before.
		{"without attention head count", "ggml-org/gemma-4-12B-it-GGUF", "mmproj-gemma-4-12B-it-BF16.gguf"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := ParseGGUFFileFromHuggingFace(ctx, tc.repo, tc.file, SkipLargeMetadata())
			if err != nil {
				t.Fatal(err)
				return
			}

			// Flash attention never costs more than not using it,
			// see https://github.com/gpustack/gguf-parser-go/issues/23.
			dflt := f.EstimateLLaMACppRun().SummarizeItem(false, 0, 0)
			fa := f.EstimateLLaMACppRun(WithFlashAttention()).SummarizeItem(false, 0, 0)
			if fa.VRAMs[0].NonUMA > dflt.VRAMs[0].NonUMA {
				t.Errorf("flash attention estimate: NonUMA VRAM %s exceeds the estimate without it %s",
					fa.VRAMs[0].NonUMA, dflt.VRAMs[0].NonUMA)
			}
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_HybridInterleavedKVCache(t *testing.T) {
	ctx := context.Background()

	// Qwen3.6 interleaves 30 recurrent layers with 10 full (self-)attention layers over its 40 blocks,
	// declaring the interleaving with "qwen35moe.full_attention_interval" = 4.
	// llama.cpp caches a KV for the full (self-)attention layers only,
	// and a recurrent state for the recurrent layers only,
	// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3482-L3489
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"unsloth/Qwen3.6-35B-A3B-GGUF",
		"Qwen3.6-35B-A3B-UD-IQ1_M.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}
	if a := f.Architecture(); a.Architecture != "qwen35moe" || a.BlockCount != 40 || a.FullAttentionInterval != 4 {
		t.Fatalf("architecture: got %q with %d blocks at an interval of %d, want %q with 40 blocks at an interval of 4",
			a.Architecture, a.BlockCount, a.FullAttentionInterval, "qwen35moe")
	}

	// declareInterval rewrites the declared interval, or drops the key declaring it.
	declareInterval := func(interval uint32, declared bool) {
		kvs := make(GGUFMetadataKVs, 0, len(f.Header.MetadataKV))
		for _, kv := range f.Header.MetadataKV {
			if kv.Key == "qwen35moe.full_attention_interval" {
				if !declared {
					continue
				}
				kv.Value = interval
			}
			kvs = append(kvs, kv)
		}
		f.Header.MetadataKV = kvs
	}
	// Full offload places every block on the single GPU device.
	kvCache := func() uint64 {
		return uint64(f.EstimateLLaMACppRun(WithLLaMACppContextSize(131072)).Devices[1].KVCache.Sum())
	}

	// Each full (self-)attention layer caches 2 kv heads * (256 key + 256 value) head size *
	// 131072 context * 2 bytes, which is 256 MiB, so the 10 of them cache 2.5 GiB,
	// plus about 2 MiB of context independent state for each of the 30 recurrent layers.
	const mib = 1 << 20
	got := kvCache()
	if got < 2500*mib || got > 2700*mib {
		t.Errorf("KV cache at an interval of 4: got %s, want within [2500 MiB, 2700 MiB]", GGUFBytesScalar(got))
	}

	// Splitting the blocks over three GPU devices splits the interleaved KV cache with them,
	// while not offloading it puts all of it back on the host device.
	split := f.EstimateLLaMACppRun(WithLLaMACppContextSize(131072), WithTensorSplitFraction([]float64{1.0 / 3, 2.0 / 3, 1}))
	var splitted uint64
	for i := range split.Devices[1:] {
		if split.Devices[i+1].KVCache.Sum() == 0 {
			t.Errorf("KV cache of the device %d: got 0, want more", i+1)
		}
		splitted += uint64(split.Devices[i+1].KVCache.Sum())
	}
	if splitted != got {
		t.Errorf("KV cache over three devices: got %s, want %s", GGUFBytesScalar(splitted), GGUFBytesScalar(got))
	}
	hosted := f.EstimateLLaMACppRun(WithLLaMACppContextSize(131072), WithoutLLaMACppOffloadKVCache())
	if uint64(hosted.Devices[0].KVCache.Sum()) != got {
		t.Errorf("KV cache without offloading: got %s, want %s", hosted.Devices[0].KVCache.Sum(), GGUFBytesScalar(got))
	}

	// Halving the declared interval doubles the full (self-)attention layers, and so the KV cache.
	declareInterval(2, true)
	if halved := kvCache(); halved < 5000*mib || halved > 5400*mib {
		t.Errorf("KV cache at an interval of 2: got %s, want within [5000 MiB, 5400 MiB]", GGUFBytesScalar(halved))
	}

	// Dropping the key leaves the estimate as it was before any interleaving was parsed:
	// a KV cache charged to all 40 blocks, 10 GiB of it.
	declareInterval(0, false)
	if undeclared := kvCache(); undeclared < 10*1024*mib || undeclared > 10*1024*mib+8*mib {
		t.Errorf("KV cache without a declared interval: got %s, want about 10 GiB", GGUFBytesScalar(undeclared))
	}
}

func TestGGUFFile_EstimateLLaMACppRun_PerLayerKVHeadsKVCache(t *testing.T) {
	ctx := context.Background()

	// LFM2 marks its 10 short-convolution layers with zero entries in the per-layer
	// "lfm2.attention.head_count_kv"; the other 6 layers hold a KV cache with 8 KV heads.
	// llama.cpp allocates the two caches from complementary per-layer filters,
	// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/models/lfm2.cpp#L14-L16
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"LiquidAI/LFM2-1.2B-GGUF",
		"LFM2-1.2B-Q8_0.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	// Full offload places every block on the single GPU device.
	kvCache := func(contextSize int32) uint64 {
		return uint64(f.EstimateLLaMACppRun(WithLLaMACppContextSize(contextSize)).Devices[1].KVCache.Sum())
	}

	// Each of the 6 attention layers caches 8 kv heads * (64 key + 64 value) head size *
	// 32768 context * 2 bytes, which is 64 MiB; the 10 short-convolution layers hold
	// n_embd * (l_cache - 1) floats each, about 16 KiB, independent of the context.
	const mib = 1 << 20
	got := kvCache(32768)
	if got < 384*mib || got > 386*mib {
		t.Errorf("KV cache at 32768 context: got %s, want within [384 MiB, 386 MiB]", GGUFBytesScalar(got))
	}

	// An eighth of the context caches an eighth of the KV, over the same constant state.
	if gotSmall := kvCache(4096); gotSmall < 48*mib || gotSmall > 50*mib {
		t.Errorf("KV cache at 4096 context: got %s, want within [48 MiB, 50 MiB]", GGUFBytesScalar(gotSmall))
	}

	// Splitting the blocks over two GPU devices splits the interleaved KV cache with them,
	// while not offloading it puts all of it back on the host device.
	split := f.EstimateLLaMACppRun(WithLLaMACppContextSize(32768), WithTensorSplitFraction([]float64{0.5, 1}))
	var splitted uint64
	for i := range split.Devices[1:] {
		if split.Devices[i+1].KVCache.Sum() == 0 {
			t.Errorf("KV cache of the device %d: got 0, want more", i+1)
		}
		splitted += uint64(split.Devices[i+1].KVCache.Sum())
	}
	if splitted != got {
		t.Errorf("KV cache over two devices: got %s, want %s", GGUFBytesScalar(splitted), GGUFBytesScalar(got))
	}
	hosted := f.EstimateLLaMACppRun(WithLLaMACppContextSize(32768), WithoutLLaMACppOffloadKVCache())
	if uint64(hosted.Devices[0].KVCache.Sum()) != got {
		t.Errorf("KV cache without offloading: got %s, want %s", hosted.Devices[0].KVCache.Sum(), GGUFBytesScalar(got))
	}
}

func TestGGUFFile_EstimateLLaMACppRun_SlidingWindowKVCache(t *testing.T) {
	ctx := context.Background()

	const mib = 1 << 20
	cases := []struct {
		name string
		repo string
		file string

		// kvCacheMin/kvCacheMax bound the KV cache of the fully offloaded device
		// at a context of 32768 with the default f16 cache.
		kvCacheMin, kvCacheMax uint64
	}{
		{
			// gpt-oss-20b holds a full KV cache on 12 of its 24 layers (64 MiB each at 32768)
			// and a 128-token window on the other 12: the windowed layers cache
			// PAD(min(n_kv, n_swa + n_ubatch), 256) = PAD(640, 256) = 768 cells,
			// 1.5 MiB each, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-kv-cache-iswa.cpp#L71-L81
			// 12*64 + 12*1.5 = 786 MiB.
			name: "gpt-oss", repo: "ggml-org/gpt-oss-20b-GGUF", file: "gpt-oss-20b-MXFP4.gguf",
			kvCacheMin: 782 * mib, kvCacheMax: 790 * mib,
		},
		{
			// gemma-3n-E4B holds a full KV cache on 4 of its first 20 layers (64 MiB each at 32768),
			// a 512-token window on the other 16: PAD(min(n_kv, 512 + 512), 256) = 1024
			// cells, 2 MiB each, and nothing on the remaining 15, which reuse the
			// leading caches: 4*64 + 16*2 = 288 MiB.
			name: "gemma3n", repo: "ggml-org/gemma-3n-E4B-it-GGUF", file: "gemma-3n-E4B-it-Q8_0.gguf",
			kvCacheMin: 284 * mib, kvCacheMax: 292 * mib,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := ParseGGUFFileFromHuggingFace(ctx, tc.repo, tc.file, SkipLargeMetadata())
			if err != nil {
				t.Fatal(err)
				return
			}
			got := uint64(f.EstimateLLaMACppRun(WithLLaMACppContextSize(32768)).Devices[1].KVCache.Sum())
			if got < tc.kvCacheMin || got > tc.kvCacheMax {
				t.Errorf("KV cache at 32768 context: got %s, want within [%s, %s]",
					GGUFBytesScalar(got), GGUFBytesScalar(tc.kvCacheMin), GGUFBytesScalar(tc.kvCacheMax))
			}
			// The full-size SWA cache option restores a full KV cache on every windowed layer.
			full := uint64(f.EstimateLLaMACppRun(WithLLaMACppContextSize(32768), WithLLaMACppFullSizeSWACache()).Devices[1].KVCache.Sum())
			if full <= got {
				t.Errorf("full-size SWA cache: got %s, want more than %s", GGUFBytesScalar(full), GGUFBytesScalar(got))
			}
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_Sub32LogicalBatch(t *testing.T) {
	ctx := context.Background()

	// llama.cpp deleted the 32-token batch floor it kept for GGML_KQ_MASK_PAD
	// (ggml PR #17910); the logical batch is only bounded by the context, and the
	// physical batch follows the logical one, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L319-L321
	// A sub-32 logical batch must reach the input rows as given, without the
	// estimator refusing the default physical batch above it.
	f, err := ParseGGUFFileFromHuggingFace(ctx, "Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf", SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	e := f.EstimateLLaMACppRun(WithLLaMACppLogicalBatchSize(4))
	if e.LogicalBatchSize != 4 {
		t.Errorf("logical batch size: got %d, want 4", e.LogicalBatchSize)
	}
	if e.PhysicalBatchSize != 4 {
		t.Errorf("physical batch size: got %d, want the logical 4", e.PhysicalBatchSize)
	}

	// The input rows size at the given batch: tokens, embeddings, positions,
	// the attention mask over the padded context, and the output ids.
	a := f.Architecture()
	want := GGMLTypeI32.RowSizeOf([]uint64{4}) +
		GGMLTypeF32.RowSizeOf([]uint64{a.EmbeddingLength, 4}) +
		GGMLTypeI32.RowSizeOf([]uint64{4}) +
		GGMLTypeF32.RowSizeOf([]uint64{e.ContextSize, 4}) +
		GGMLTypeI32.RowSizeOf([]uint64{4})
	if got := e.Devices[0].Computation.Input; uint64(got) != want {
		t.Errorf("input rows at batch 4: got %s, want %s", got, GGUFBytesScalar(want))
	}
}

func TestGGUFFile_EstimateLLaMACppRun_ContextPadsTo256(t *testing.T) {
	ctx := context.Background()

	// llama.cpp pads the context to 256 unconditionally, whatever the flash
	// attention setting, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L394-L401
	// (PR #17046).
	f, err := ParseGGUFFileFromHuggingFace(ctx, "Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf", SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	for _, ctxSize := range []int32{1000, 1056} {
		want := GGMLPadding(uint64(ctxSize), 256)
		plain := f.EstimateLLaMACppRun(WithLLaMACppContextSize(ctxSize))
		if plain.ContextSize != want {
			t.Errorf("context size at %d without flash attention: got %d, want %d", ctxSize, plain.ContextSize, want)
		}
		flash := f.EstimateLLaMACppRun(WithLLaMACppContextSize(ctxSize), WithFlashAttention())
		if flash.ContextSize != want {
			t.Errorf("context size at %d with flash attention: got %d, want %d", ctxSize, flash.ContextSize, want)
		}
	}
}

func TestGGUFFile_EstimateLLaMACppRun_MemorylessMaskPadsTo256(t *testing.T) {
	ctx := context.Background()

	// A memoryless graph attends over the ubatch only and sizes its attention
	// mask rows as GGML_PAD(n_tokens, 256), padded like the KV cache, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-graph.cpp#L3384-L3386
	f, err := ParseGGUFFileFromHuggingFace(ctx, "unsloth/bge-small-en-v1.5-GGUF", "bge-small-en-v1.5-f16.gguf", SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	e := f.EstimateLLaMACppRun(WithLLaMACppPhysicalBatchSize(100))
	a := f.Architecture()
	// The input rows size at the ubatch: tokens, embeddings, positions, the
	// padded mask, and the output ids.
	want := GGMLTypeI32.RowSizeOf([]uint64{100}) +
		GGMLTypeF32.RowSizeOf([]uint64{a.EmbeddingLength, 100}) +
		GGMLTypeI32.RowSizeOf([]uint64{100}) +
		GGMLTypeF32.RowSizeOf([]uint64{GGMLPadding(100, 256), 100}) +
		GGMLTypeI32.RowSizeOf([]uint64{100})
	if got := e.Devices[0].Computation.Input; uint64(got) != want {
		t.Errorf("input rows with the padded memoryless mask: got %s, want %s", got, GGUFBytesScalar(want))
	}
}

func TestGGUFFile_EstimateLLaMACppRun_NextNPredictLayersKVCache(t *testing.T) {
	ctx := context.Background()

	// The hybrid family filters its NextN/MTP blocks out of the main context cache,
	// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3482-L3489
	// Qwen3.6 declares no NextN blocks; declaring one must uncharge exactly the last
	// layer, a full (self-)attention one at an interval of 4 over 64 blocks.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"unsloth/Qwen3.6-27B-GGUF",
		"Qwen3.6-27B-Q4_K_M.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	kvCache := func() uint64 {
		return uint64(f.EstimateLLaMACppRun(WithLLaMACppContextSize(32768)).Devices[1].KVCache.Sum())
	}
	before := kvCache()

	f.Header.MetadataKV = append(f.Header.MetadataKV, GGUFMetadataKV{
		Key:       "qwen35.nextn_predict_layers",
		ValueType: GGUFMetadataValueTypeUint32,
		Value:     uint32(1),
	})
	after := kvCache()

	// One less full (self-)attention layer: 4 KV heads * (256 key + 256 value) head size *
	// 32768 context * 2 bytes.
	const wantDelta = 4 * (256 + 256) * 32768 * 2
	if before-after != wantDelta {
		t.Errorf("KV cache delta for one NextN block: got %s, want %s",
			GGUFBytesScalar(before-after), GGUFBytesScalar(uint64(wantDelta)))
	}
}

func TestGGUFFile_EstimateLLaMACppRun_NextNContextCacheMatrix(t *testing.T) {
	ctx := context.Background()

	// The main context cache holds the trunk layers for every family that
	// bounds its caches to the trunk, at the generic dense filter and at the
	// explicit DSA, DSV4, GLM5-NEXT, and interleaved-hybrid branches, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3586-L3594
	// and its L3117-L3151 (GLM_DSA, DEEPSEEK32), L3196-L3215 (GLM5_NEXT),
	// L3304-L3341 (DOTS3NOTE, HY_V4_FLASH), and L3356-L3381 (DEEPSEEK4/41).
	// The nemotrons drop the NextN layer through their n_ff-keyed filter, and
	// the families with no bound anywhere keep the charge: the graniteswitch
	// router layer, the all-true-filter hybrids, the hybrid default filters
	// split by recurrence alone, and the HY_V4 non-flash, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3475-L3483,
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/models/granite-switch.cpp#L57-L67,
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3472-L3474,
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-memory-hybrid.cpp#L49-L67,
	// and https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3262-L3303.
	// A file of NextN layers only has an empty trunk and excludes nothing, and
	// no MTP-context reservation joins the drop: the draft cache exists only
	// under speculative decoding.
	//
	// Qwen3.6-27B is a 64-block interleaved hybrid at an interval of 4 with 4 KV
	// heads of 256 key and 256 value size, and layer 63 is a full (self-)attention
	// one; every row rewrites its parsed header into a family shape, so the
	// matrix adds no new remote fetch.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"unsloth/Qwen3.6-27B-GGUF",
		"Qwen3.6-27B-Q4_K_M.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	// snapshot holds the parsed metadata, so every row restarts from the original header.
	snapshot := append(GGUFMetadataKVs(nil), f.Header.MetadataKV...)

	// apply rewrites the header into a family shape: the architecture name with
	// every key re-prefixed, the declared interval dropped for the families that
	// declare no interleaving, and the NextN block count set.
	apply := func(arch string, interval bool, nextn uint32) {
		if arch == "" {
			arch = "qwen35"
		}
		kvs := make(GGUFMetadataKVs, 0, len(f.Header.MetadataKV)+1)
		for _, kv := range f.Header.MetadataKV {
			switch {
			case kv.Key == "general.architecture":
				kv.Value = arch
			case strings.HasPrefix(kv.Key, "qwen35."):
				kv.Key = arch + kv.Key[len("qwen35"):]
				if kv.Key == arch+".full_attention_interval" && !interval {
					continue
				}
				if kv.Key == arch+".nextn_predict_layers" {
					continue
				}
			}
			kvs = append(kvs, kv)
		}
		if nextn > 0 {
			kvs = append(kvs, GGUFMetadataKV{
				Key:       arch + ".nextn_predict_layers",
				ValueType: GGUFMetadataValueTypeUint32,
				Value:     nextn,
			})
		}
		f.Header.MetadataKV = kvs
	}

	cases := []struct {
		name     string
		arch     string
		interval bool
		nextn    uint32
		drop     bool
		whole    bool
	}{
		// The uniform rule: the main cache drops the trailing NextN layers.
		{"dense nextn family (glm4moe, GLM-4.5 shape)", "glm4moe", false, 1, true, false},
		// Already-excluded families, unchanged by the inversion.
		{"interleaved hybrid (qwen35, Qwen3.5 style)", "", true, 1, true, false},
		{"glm-dsa", "glm-dsa", false, 1, true, false},
		{"deepseek32", "deepseek32", false, 1, true, false},
		// The master branches the old exception list missed.
		{"glm5-next", "glm5-next", false, 1, true, false},
		{"dots3note", "dots3note", false, 1, true, false},
		{"hy_v4_flash", "hy_v4_flash", false, 1, true, false},
		{"deepseek4 (DSV4)", "deepseek4", false, 1, true, false},
		{"deepseek2 (V3 shape)", "deepseek2", false, 1, true, false},
		// The exceptions: their NextN layers stay charged.
		{"graniteswitch (router layer)", "graniteswitch", false, 1, false, false},
		{"falcon-h1 (all-true filter)", "falcon-h1", false, 1, false, false},
		{"inkling2 (all-true filter)", "inkling2", false, 1, false, false},
		{"zaya1 (all-true filter)", "zaya1", false, 1, false, false},
		// The no-bound families: the hybrid default filters split by recurrence
		// alone over every layer, and the HY_V4 non-flash caches filter nothing,
		// so their NextN layers stay charged too.
		{"jamba (default filter)", "jamba", false, 1, false, false},
		{"plamo2 (default filter)", "plamo2", false, 1, false, false},
		{"granitehybrid (default filter)", "granitehybrid", false, 1, false, false},
		{"lfm2 (default filter)", "lfm2", false, 1, false, false},
		{"lfm2moe (default filter)", "lfm2moe", false, 1, false, false},
		{"lfm3 (default filter)", "lfm3", false, 1, false, false},
		{"metis16 (default filter)", "metis16", false, 1, false, false},
		{"kimi-linear (default filter)", "kimi-linear", false, 1, false, false},
		{"kimi-k3 (default filter)", "kimi-k3", false, 1, false, false},
		{"bailingmoe3 (default filter)", "bailingmoe3", false, 1, false, false},
		{"raon1 (default filter)", "raon1", false, 1, false, false},
		{"hy_v4 (no filter)", "hy_v4", false, 1, false, false},
		{"moshi (no filter)", "moshi", false, 1, false, false},
		// The all-NextN edge: the interleaved filters bind unconditionally, so
		// an empty trunk caches nothing; the dense default branch guards its
		// filter and keeps every layer.
		{"all-NextN interleaved (empty trunk)", "", true, 64, true, true},
		{"all-NextN dense (empty trunk)", "glm4moe", false, 64, false, false},
	}

	estimate := func() (uint64, uint64) {
		e := f.EstimateLLaMACppRun(WithLLaMACppContextSize(32768))
		return uint64(e.Devices[1].KVCache.Sum()), e.ContextSize
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f.Header.MetadataKV = append(GGUFMetadataKVs(nil), snapshot...)
			apply(tc.arch, tc.interval, 0)
			before, _ := estimate()

			f.Header.MetadataKV = append(GGUFMetadataKVs(nil), snapshot...)
			apply(tc.arch, tc.interval, tc.nextn)
			after, n := estimate()
			delta := before - after

			if !tc.drop {
				if delta != 0 {
					t.Errorf("KV cache delta for %d NextN blocks: got %s, want 0",
						tc.nextn, GGUFBytesScalar(delta))
				}
				return
			}

			if tc.whole {
				// The empty trunk caches nothing at all for the trunk-bounded
				// filters, so the whole charge drops.
				if after != 0 || delta != before {
					t.Errorf("KV cache for %d NextN blocks: got %s left of %s, want 0",
						tc.nextn, GGUFBytesScalar(after), GGUFBytesScalar(before))
				}
				return
			}

			// The dropped charge is exactly the last layer's KV term, computed
			// from the declared shapes: 4 KV heads of 256 key and 256 value size
			// over the padded context at the F16 cache types, and no reservation
			// appears beside it.
			a := f.Architecture()
			kGQA := uint64(a.AttentionKeyLength) * a.AttentionHeadCountKV
			vGQA := uint64(a.AttentionValueLength) * a.AttentionHeadCountKV
			want := GGMLTypeF16.RowSizeOf([]uint64{kGQA * n}) + GGMLTypeF16.RowSizeOf([]uint64{vGQA * n})
			if delta != want {
				t.Errorf("KV cache delta for %d NextN blocks: got %s, want %s",
					tc.nextn, GGUFBytesScalar(delta), GGUFBytesScalar(want))
			}
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_WeightContextsFollowTrunkLayers(t *testing.T) {
	ctx := context.Background()

	// The per-buffer-type ggml contexts size tensor overhead * (n_tensors + 1 +
	// 2 * n_layer()), with n_layer() the trunk count, BlockCount minus
	// NextNPredictLayers, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model-loader.cpp#L1221-L1250
	// and https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-hparams.cpp#L362-L364.
	// Qwen3.6 declares no NextN blocks; declaring one must drop two rope slots
	// per buffer type from the compute footprint.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"unsloth/Qwen3.6-27B-GGUF",
		"Qwen3.6-27B-Q4_K_M.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	footprint := func() uint64 {
		return uint64(f.EstimateLLaMACppRun().Devices[0].Computation.Footprint)
	}
	before := footprint()

	f.Header.MetadataKV = append(f.Header.MetadataKV, GGUFMetadataKV{
		Key:       "qwen35.nextn_predict_layers",
		ValueType: GGUFMetadataValueTypeUint32,
		Value:     uint32(1),
	})
	after := footprint()

	// Two rope slots per buffer type: 2 (buffer count) * 2 * tensor overhead.
	want := 2 * 2 * GGMLTensorOverhead()
	if before-after != want {
		t.Errorf("compute footprint delta for one NextN block: got %d bytes, want %d bytes", before-after, want)
	}
}

func TestGGUFFile_EstimateLLaMACppRun_RecurrentInputsGatherRows(t *testing.T) {
	ctx := context.Background()

	// The recurrent graph input (llm_graph_input_rs) gathers one row index per
	// recurrent cache slot: s_copy I32 [n_rs], with n_rs the cache's row count
	// max(1, n_seq_max), see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-graph.h#L323-L364.
	// The replay pair (rep_n, rep_cols) exists only under rs_replay, which
	// defaults off, so the host bundle of a recurrent file carries the tokens,
	// the embeddings, the row indices, and the output ids only.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"shoumenchougou/RWKV7-G1c-1.5B-GGUF",
		"rwkv7-g1c-1.5b-Q8_0.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	const ctxSize, batchSize = 8192, 512
	e := f.EstimateLLaMACppRun(
		WithLLaMACppContextSize(ctxSize),
		WithLLaMACppLogicalBatchSize(batchSize),
		WithLLaMACppPhysicalBatchSize(batchSize),
	)

	a := f.Architecture()
	want := GGMLTypeI32.RowSizeOf([]uint64{batchSize}) +
		GGMLTypeF32.RowSizeOf([]uint64{a.EmbeddingLength, batchSize}) +
		GGMLTypeI32.RowSizeOf([]uint64{1}) + // I32 [n_rs], n_seq_max = 1
		GGMLTypeI32.RowSizeOf([]uint64{batchSize})
	if got := e.Devices[0].Computation.Input; uint64(got) != want {
		t.Errorf("recurrent host input bundle: got %s, want %s", got, GGUFBytesScalar(want))
	}
}

func TestGGUFFile_EstimateLLaMACppRun_MambaConvolutionPerSequence(t *testing.T) {
	ctx := context.Background()

	// The mamba convolution concatenates the cached state columns with the new
	// tokens per sequence, {d_conv - 1 + n_seq_tokens, d_inner, n_seqs}, and
	// its output row {n_seq_tokens, d_inner, n_seqs} is a separate allocation,
	// where n_seq_tokens is the per-sequence token count n_tokens / n_seqs,
	// never the batch total, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/models/mamba-base.cpp#L53-L78
	// and the per-sequence ubatch split that produces it, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-memory-hybrid-iswa.cpp#L71-L84.
	// Parallel sequences grow the device compute by the per-sequence rows only:
	// the convolution state cache columns, the d_conv - 1 concatenated input
	// columns, and the ssm state columns.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"QuantFactory/mamba-130m-hf-GGUF",
		"mamba-130m-hf.Q4_K_M.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}
	a := f.Architecture()

	// A batch of 8 keeps the mamba charge above the recurrent compute floor at
	// every parallel size, so the conv moment shows in the device total.
	const tokens = 8
	compute := func(parallel int32) uint64 {
		return uint64(f.EstimateLLaMACppRun(
			WithLLaMACppContextSize(tokens),
			WithLLaMACppLogicalBatchSize(tokens),
			WithLLaMACppPhysicalBatchSize(tokens),
			WithParallelSize(parallel),
		).Devices[1].Computation.Compute)
	}

	delta := compute(4) - compute(1)
	// Three more sequences hold the per-sequence columns once each: the
	// convolution state, the d_conv - 1 input columns, and the ssm state.
	want := uint64(3) * GGMLTypeF32.RowSizeOf([]uint64{
		a.ssmConvolutionStateSize() +
			(uint64(a.SSMConvolutionKernel)-1)*uint64(a.SSMInnerSize) +
			uint64(a.SSMStateSize)*uint64(a.SSMInnerSize),
	})
	if delta != want {
		t.Errorf("device compute delta for 3 more sequences: got %s, want %s",
			GGUFBytesScalar(delta), GGUFBytesScalar(want))
	}
}

func TestGGUFFile_EstimateLLaMACppRun_LFM2SlidingWindowKVCache(t *testing.T) {
	ctx := context.Background()

	// LFM2 windows its attention layers when it declares a sliding window; the shipped
	// LFM2-1.2B declares none, so declare one and the 6 attention layers must shrink from
	// full context rows to windowed rows while the conv layers stay recurrent,
	// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/models/lfm2.cpp#L38-L43
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"LiquidAI/LFM2-1.2B-GGUF",
		"LFM2-1.2B-Q8_0.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	kvCache := func() uint64 {
		return uint64(f.EstimateLLaMACppRun(WithLLaMACppContextSize(32768)).Devices[1].KVCache.Sum())
	}
	before := kvCache()

	f.Header.MetadataKV = append(f.Header.MetadataKV, GGUFMetadataKV{
		Key:       "lfm2.attention.sliding_window",
		ValueType: GGUFMetadataValueTypeUint32,
		Value:     uint32(4096),
	})
	a := f.Architecture()
	swaLayers := 0
	for i := uint64(0); i < a.BlockCount; i++ {
		if a.isSWALayer(i) {
			swaLayers++
		}
	}
	if swaLayers != 6 {
		t.Errorf("sliding window layers: got %d, want the 6 attention layers", swaLayers)
	}

	// 6 layers * 512 K elems * 2 (K+V) * 2 bytes over 4608 window rows
	// (4096 window + 512 physical batch), plus the constant conv state.
	const mib = 1 << 20
	after := kvCache()
	if after >= before || after < 53*mib || after > 55*mib {
		t.Errorf("windowed KV cache: got %s, want within [53 MiB, 55 MiB] and below %s",
			GGUFBytesScalar(after), GGUFBytesScalar(before))
	}
}

func TestGGUFFile_EstimateLLaMACppRun_OutputBufferStaysOnHost(t *testing.T) {
	// llama_context::output_reserve allocates the logits buffer from
	// ggml_backend_cpu_buffer_type, or from the output device's host buffer type,
	// which is pinned system memory rather than VRAM. Offloading every layer must
	// therefore not move that buffer onto the card. Charging it to the device
	// reported roughly 700 MiB of VRAM that no card holds, which is enough to
	// reject a model that fits.
	ctx := context.Background()

	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"NousResearch/Hermes-2-Pro-Mistral-7B-GGUF",
		"Hermes-2-Pro-Mistral-7B.Q5_K_M.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	const ctxSize, batchSize = 4096, 512
	a := f.Architecture()
	// nOutputs is min(context, physical batch); the buffer is float32.
	nOutputs := uint64(batchSize)
	wantAtLeast := (a.EmbeddingLength + a.VocabularyLength) * nOutputs * 4

	base := []GGUFRunEstimateOption{
		WithLLaMACppContextSize(ctxSize),
		WithLLaMACppLogicalBatchSize(batchSize),
		WithLLaMACppPhysicalBatchSize(batchSize),
	}

	cases := []struct {
		name   string
		layers uint64
	}{
		{"at the block count", a.BlockCount},
		{"past the block count", a.BlockCount + 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e := f.EstimateLLaMACppRun(append(append([]GGUFRunEstimateOption{}, base...),
				WithLLaMACppOffloadLayers(tc.layers))...)
			if got := uint64(e.Devices[0].Footprint); got < wantAtLeast {
				t.Errorf("host footprint %d is below the output buffer alone (%d): the buffer was charged to a device",
					got, wantAtLeast)
			}
			// The same bytes are also reached through Computation.Output. Both
			// belong to the host, and charging either to a device counts the
			// logits twice.
			if got := uint64(e.Devices[0].Computation.Output); got < wantAtLeast {
				t.Errorf("host Computation.Output %d is below the output buffer alone (%d): the projection was charged to a device",
					got, wantAtLeast)
			}
			for i, d := range e.Devices[1:] {
				if got := uint64(d.Computation.Output); got != 0 {
					t.Errorf("device %d carries Computation.Output %d, but logits live on the host", i+1, got)
				}
			}
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_AttentionMaskFollowsFlashAttention(t *testing.T) {
	// llama.cpp types the attention mask F16 whenever flash attention is on and
	// F32 otherwise (src/llama-graph.cpp, build_attn_inp_kq_mask). The mask rides
	// the host input bundle, so flipping the flag must halve exactly the mask
	// bytes of Computation.Input and leave the rest of the bundle alone.
	ctx := context.Background()

	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"NousResearch/Hermes-2-Pro-Mistral-7B-GGUF",
		"Hermes-2-Pro-Mistral-7B.Q5_K_M.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	// A context and a batch divisible by 256 keep the padding out of the delta.
	const ctxSize, batchSize = 8192, 512
	base := []GGUFRunEstimateOption{
		WithLLaMACppContextSize(ctxSize),
		WithLLaMACppLogicalBatchSize(batchSize),
		WithLLaMACppPhysicalBatchSize(batchSize),
	}

	noFlash := f.EstimateLLaMACppRun(base...)
	flash := f.EstimateLLaMACppRun(append(append([]GGUFRunEstimateOption{}, base...), WithFlashAttention())...)

	// F32 [n_kv, n_batch] against F16 [n_kv, n_batch].
	wantDelta := uint64(ctxSize) * uint64(batchSize) * (4 - 2)
	gotDelta := uint64(noFlash.Devices[0].Computation.Input) - uint64(flash.Devices[0].Computation.Input)
	if gotDelta != wantDelta {
		t.Errorf("host input charge under flash attention: got a delta of %d bytes, want exactly the mask halving of %d bytes",
			gotDelta, wantDelta)
	}
}

func TestGGUFFile_EstimateLLaMACppRun_SplitInputsStayOnHost(t *testing.T) {
	// The graph inputs live on the host: llama.cpp assigns them to the CPU
	// backend, which uses the first device's host buffer type when devices exist
	// (src/llama-context.cpp, the backend_buft loop). A backend that consumes an
	// input gets one copy at its real size in its own buffer
	// (ggml/src/ggml-backend.cpp, split-graph pass 5), and the flash compute
	// moments already price that copy on the device. A tensor split must
	// therefore not multiply the input bundle on every device: a flat x4 of an
	// F32-sized bundle charged about 9.2 GiB of phantom VRAM per card at a
	// 262144-token context with a 2048 ubatch, which is enough to reject a
	// deployment that fits (gpustack/gpustack#6861).
	ctx := context.Background()

	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"NousResearch/Hermes-2-Pro-Mistral-7B-GGUF",
		"Hermes-2-Pro-Mistral-7B.Q5_K_M.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	const ctxSize, batchSize = 8192, 512
	e := f.EstimateLLaMACppRun(
		WithLLaMACppContextSize(ctxSize),
		WithLLaMACppLogicalBatchSize(batchSize),
		WithLLaMACppPhysicalBatchSize(batchSize),
		WithFlashAttention(),
		WithTensorSplitFraction([]float64{0.5, 1}),
	)

	if got := uint64(e.Devices[0].Computation.Input); got == 0 {
		t.Errorf("host Computation.Input is 0, but the graph inputs live on the host")
	}
	for i, d := range e.Devices[1:] {
		if got := uint64(d.Computation.Input); got != 0 {
			t.Errorf("device %d carries Computation.Input %d, but the inputs stay on the host and the device copy is priced by the compute moments",
				i+1, got)
		}
		// The device-side mask is the one the flash compute moments price.
		wantMask := uint64(ctxSize) * uint64(batchSize) * 2
		if got := uint64(d.Computation.Compute); got < wantMask {
			t.Errorf("device %d compute moment %d is below the F16 mask alone (%d): the mask is missing from the device",
				i+1, got, wantMask)
		}
	}
}

func TestGGUFFile_EstimateLLaMACppRun_OutputLayerCountsWithinOffloadLayers(t *testing.T) {
	// llama.cpp fills the card from the end and counts the output layer inside
	// n_gpu_layers: i_gpu_start = max(n_layer_all + 1 - n_gpu_layers, 0). The
	// output layer is therefore the first thing offloaded, not the last. At
	// --gpu-layers 1 it assigns layer n_layer_all, the output, to the device and
	// leaves every block on the host.
	ctx := context.Background()

	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"NousResearch/Hermes-2-Pro-Mistral-7B-GGUF",
		"Hermes-2-Pro-Mistral-7B.Q5_K_M.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}
	blocks := f.Architecture().BlockCount

	cases := []struct {
		name        string
		layers      uint64
		wantBlocks  uint64
		wantOutputs bool
	}{
		{"zero offloads nothing", 0, 0, false},
		{"one offloads the output layer alone", 1, 0, true},
		{"two offloads the output layer and one block", 2, 1, true},
		{"block count leaves one block on the host", blocks, blocks - 1, true},
		{"one past the block count offloads everything", blocks + 1, blocks, true},
		{"beyond that is clamped", blocks + 10, blocks, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e := f.EstimateLLaMACppRun(WithLLaMACppOffloadLayers(tc.layers))
			if e.OffloadLayers != tc.wantBlocks {
				t.Errorf("offloaded blocks = %d, want %d", e.OffloadLayers, tc.wantBlocks)
			}
			// Devices[0] is the host; the output layer is on a device only when
			// the offload reaches it.
			onHost := e.Devices[0].HandleOutputLayer
			if onHost == tc.wantOutputs {
				t.Errorf("output layer on host = %v, want it on a device = %v", onHost, tc.wantOutputs)
			}
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_SpeculatorLogitsStayOnDevice(t *testing.T) {
	// A speculator head scores every position it proposes, so llama.cpp reserves
	// the full vocabulary by batch tensor on the device that holds the head. The
	// host placement that TestGGUFFile_EstimateLLaMACppRun_OutputBufferStaysOnHost
	// asserts is correct only for a decoder reserved with n_outputs = 1.
	//
	// Measured on an MI300X at ctx 4096, every layer offloaded: this model really
	// allocates 1068.71 MiB. Charging the output buffer to the host reports 378.2,
	// which is 64% low, in the direction that accepts a model the card cannot hold.
	ctx := context.Background()

	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"ggml-org/gpt-oss-20b-GGUF",
		"eagle3-gpt-oss-20b-BF16.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	a := f.Architecture()
	if !a.emitsLogitsAtEveryPosition() {
		t.Fatalf("architecture %q is not recognized as a speculator head", a.Architecture)
	}

	const ctxSize, batchSize = 4096, 512
	wantAtLeast := (a.EmbeddingLength + a.VocabularyLength) * uint64(batchSize) * 4

	e := f.EstimateLLaMACppRun(
		WithLLaMACppContextSize(ctxSize),
		WithLLaMACppLogicalBatchSize(batchSize),
		WithLLaMACppPhysicalBatchSize(batchSize),
		WithLLaMACppOffloadLayers(a.BlockCount+1))

	var onDevice uint64
	for _, d := range e.Devices[1:] {
		onDevice += uint64(d.Footprint) + uint64(d.Computation.Output)
	}
	if onDevice < wantAtLeast {
		t.Errorf("device carries %d for the output, below the logits buffer alone (%d): the carve-out did not apply",
			onDevice, wantAtLeast)
	}
}

func TestGGUFFile_EstimateLLaMACppRun_RecurrentTimeMixDecay(t *testing.T) {
	ctx := context.Background()

	// RWKV6 and RWKV7 both name a tensor "time_mix_w2", and the node built from it
	// has a different rank in each, so the estimate has to tell the two apart.
	//
	// Measured on an A40 with llama-server, context 2304, one sequence, flash
	// attention, q8_0 key and value cache. "want" is the device's own total from
	// llama.cpp's memory breakdown: model plus context plus compute, in MiB.
	cases := []struct {
		name string
		repo string
		file string
		want float64
	}{
		{"rwkv7", "shoumenchougou/RWKV7-G1c-1.5B-GGUF", "rwkv7-g1c-1.5b-Q8_0.gguf", 1562},
		{"arwkv7", "mradermacher/ARWKV-7B-Preview-0.1-GGUF", "ARWKV-7B-Preview-0.1.Q8_0.gguf", 8089},
		// Control: RWKV6 keeps the four-dimensional node and its estimate must not move.
		{"rwkv6", "latestissue/rwkv-6-world-1b6-gguf", "rwkv-6-world-1.6b-Q8_0.gguf", 1600},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := ParseGGUFFileFromHuggingFace(ctx, tc.repo, tc.file, SkipLargeMetadata())
			if err != nil {
				t.Fatal(err)
				return
			}

			e := f.EstimateLLaMACppRun(
				WithLLaMACppContextSize(2304),
				WithParallelSize(1),
				WithFlashAttention(),
				WithLLaMACppCacheKeyType(GGMLTypeQ8_0),
				WithLLaMACppCacheValueType(GGMLTypeQ8_0),
			).SummarizeItem(false, 0, 0)

			got := float64(e.VRAMs[0].NonUMA) / (1024 * 1024)
			if got < tc.want*0.9 || got > tc.want*1.1 {
				t.Errorf("NonUMA VRAM: got %.2f MiB, want within 10%% of the measured %.0f MiB", got, tc.want)
			}
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_ProjectorPooledPositions(t *testing.T) {
	ctx := context.Background()

	// gemma3 pools its patch grid 4x4 into one token per pooled cell, and the
	// pooling runs after the vision transformer, so the encoder's attention is
	// quadratic in the whole grid rather than in the projector's output tokens.
	//
	// Measured on an A40 with llama-server, context 4096, one sequence: the
	// projector's own device total is its weights plus its compute buffer, in MiB.
	f, err := ParseGGUFFileFromHuggingFace(ctx, "ggml-org/gemma-3-4b-it-GGUF", "mmproj-model-f16.gguf", SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	cases := []struct {
		name string
		fa   bool
		want float64
	}{
		{"without flash attention", false, 1943.79},
		{"with flash attention", true, 933.04},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opts := []GGUFRunEstimateOption{WithLLaMACppContextSize(4096), WithParallelSize(1)}
			if tc.fa {
				opts = append(opts, WithFlashAttention())
			}

			got := float64(f.EstimateLLaMACppRun(opts...).SummarizeItem(false, 0, 0).VRAMs[0].NonUMA) / (1024 * 1024)
			if got < tc.want*0.9 || got > tc.want*1.1 {
				t.Errorf("NonUMA VRAM: got %.2f MiB, want within 10%% of the measured %.2f MiB", got, tc.want)
			}
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_PixtralWarmupTokenCap(t *testing.T) {
	ctx := context.Background()

	// Pixtral reserves its graph for one square warm-up image derived from the
	// 1024-token cap it carries itself, 32 tokens per side of patch_size *
	// n_merge pixels, not from image_max_pixels, which the family never reads,
	// see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L475-L501
	// and the warm-up derivation
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.h#L296-L312.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"ggml-org/pixtral-12b-GGUF",
		"mmproj-pixtral-12b-f16.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}
	a := f.Architecture()

	// The warm-up image is 32 x 32 patches, and the projector emits one
	// [IMG_BREAK] row between them: 32*32 + 31 positions.
	nPositions := uint64(32*32 + 32 - 1)
	want := 4*GGMLTypeF32.RowSizeOf([]uint64{a.ClipVisionEmbeddingLength, nPositions}) +
		GGMLTypeF32.RowSizeOf([]uint64{nPositions, nPositions, a.ClipVisionAttentionHeadCount})
	got := uint64(f.EstimateLLaMACppRun().Devices[1].Computation.Compute)
	if got != want {
		t.Errorf("pixtral device compute at the 1024-token warm-up: got %s, want %s",
			GGUFBytesScalar(got), GGUFBytesScalar(want))
	}
}

func TestGGUFFile_EstimateLLaMACppRun_Qwen2VLWarmupPixelKeys(t *testing.T) {
	ctx := context.Background()

	// The Qwen vision family caps the image tokens at 4096 over the 46*46
	// default grid, and a clip.vision.image_max_pixels the file declares below
	// the cap shrinks the warm-up square: ceil(sqrt(n_max_tokens)) tokens per
	// side of patch_size * n_merge pixels, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L660-L691
	// and
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.h#L296-L312.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"ggml-org/Qwen2-VL-2B-Instruct-GGUF",
		"mmproj-Qwen2-VL-2B-Instruct-f16.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}
	a := f.Architecture()

	// The encoder attends over the patches before the 2x2 merge, so every
	// merged token counts four positions.
	compute := func(tokensPerSide uint64) uint64 {
		nPositions := 4 * tokensPerSide * tokensPerSide
		return 4*GGMLTypeF32.RowSizeOf([]uint64{a.ClipVisionEmbeddingLength, nPositions}) +
			GGMLTypeF32.RowSizeOf([]uint64{nPositions, nPositions, a.ClipVisionAttentionHeadCount})
	}

	// Without declared pixel keys, the 46*46 default grid stands.
	if got := uint64(f.EstimateLLaMACppRun().Devices[1].Computation.Compute); got != compute(46) {
		t.Errorf("qwen2vl device compute without pixel keys: got %s, want %s",
			GGUFBytesScalar(got), GGUFBytesScalar(compute(46)))
	}

	// The Qwen2-VL preprocessor bound: 802816 max pixels, 3136 min pixels.
	// 802816 pixels over the 784-pixel merged patch area is 1024 tokens, so
	// the warm-up square shrinks to 32 tokens per side.
	f.Header.MetadataKV = append(f.Header.MetadataKV,
		GGUFMetadataKV{
			Key:       "clip.vision.image_min_pixels",
			ValueType: GGUFMetadataValueTypeUint32,
			Value:     uint32(3136),
		},
		GGUFMetadataKV{
			Key:       "clip.vision.image_max_pixels",
			ValueType: GGUFMetadataValueTypeUint32,
			Value:     uint32(802816),
		})
	if got := f.Architecture().ClipVisionImageMaxPixels; got != 802816 {
		t.Errorf("parser reads clip.vision.image_max_pixels: got %d, want 802816", got)
	}
	if got := f.Architecture().ClipVisionImageMinPixels; got != 3136 {
		t.Errorf("parser reads clip.vision.image_min_pixels: got %d, want 3136", got)
	}
	if got := uint64(f.EstimateLLaMACppRun().Devices[1].Computation.Compute); got != compute(32) {
		t.Errorf("qwen2vl device compute with declared pixel keys: got %s, want %s",
			GGUFBytesScalar(got), GGUFBytesScalar(compute(32)))
	}

	// A declared bound above the cap cannot grow the square: master lowers
	// image_max_pixels to the 46*46 default grid, whatever larger pixel count
	// the file carries.
	f.Header.MetadataKV[len(f.Header.MetadataKV)-1].Value = uint32(80281600)
	if got := uint64(f.EstimateLLaMACppRun().Devices[1].Computation.Compute); got != compute(46) {
		t.Errorf("qwen2vl device compute with pixel keys above the cap: got %s, want %s",
			GGUFBytesScalar(got), GGUFBytesScalar(compute(46)))
	}
}

func TestGGUFFile_EstimateLLaMACppRun_ProjectorWarmupImage(t *testing.T) {
	ctx := context.Background()

	// A dynamic-resolution projector reserves its graph for one square warm-up
	// image sized from a token count llama.cpp carries itself, not from the
	// largest image a caller might send.
	//
	// Measured on an A40 with llama-server, context 4096, one sequence: the
	// projector's own device total is its weights plus its compute buffer, in MiB.
	cases := []struct {
		name string
		repo string
		file string
		fa   bool
		want float64
	}{
		{"qwen2vl", "ggml-org/Qwen2-VL-2B-Instruct-GGUF", "mmproj-Qwen2-VL-2B-Instruct-f16.gguf", false, 5868.21},
		{"qwen2.5vl", "ggml-org/Qwen2.5-VL-3B-Instruct-GGUF", "mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf", false, 6147.96},
		{"qwen3vl", "unsloth/Qwen3-VL-4B-Instruct-GGUF", "mmproj-F16.gguf", false, 5525.50},
		// The pixtral figure is derived, not measured: master 279ba5e94 raised
		// the warm-up from 256 tokens to the 1024-token cap, moving the estimate
		// off the 845.81 MiB the 256-token warm-up measured on the A40.
		{"pixtral", "ggml-org/pixtral-12b-GGUF", "mmproj-pixtral-12b-f16.gguf", false, 921.30},
		// Fixed-resolution control: reserves for the image size it declares, and
		// must not move.
		{"gemma3", "ggml-org/gemma-3-4b-it-GGUF", "mmproj-model-f16.gguf", false, 1943.79},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := ParseGGUFFileFromHuggingFace(ctx, tc.repo, tc.file, SkipLargeMetadata())
			if err != nil {
				t.Fatal(err)
				return
			}

			opts := []GGUFRunEstimateOption{WithLLaMACppContextSize(4096), WithParallelSize(1)}
			if tc.fa {
				opts = append(opts, WithFlashAttention())
			}

			got := float64(f.EstimateLLaMACppRun(opts...).SummarizeItem(false, 0, 0).VRAMs[0].NonUMA) / (1024 * 1024)
			if got < tc.want*0.9 || got > tc.want*1.1 {
				t.Errorf("NonUMA VRAM: got %.2f MiB, want within 10%% of the measured %.2f MiB", got, tc.want)
			}
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_PartialOffloadComputeBuffer(t *testing.T) {
	ctx := context.Background()

	// The figures below are the real "CUDA0 compute buffer size" that llama.cpp (c841aeeb8)
	// reserves on a GTX 1070 Ti, read from sched_reserve with
	// `llama-server -c <ctx> -fa on -ctk <cache> -ctv <cache> -b 2048 -ub 512 -np 1 -v`.
	// The estimate is a bound over the graph's peak moments: it must not fall below the
	// measurement, and stays within about half above it. The upper slack is the price of
	// staying above the measurement on every one of the hundred-family sweep in the PR;
	// the lower bound is the one that protects a fit decision. The real buffer is flat
	// across partial depths and steps down only at full offload.
	cases := []struct {
		name       string
		repo, file string
		ctx        int32
		cache      GGMLType
		full       uint64  // layers for a full offload
		partialMiB float64 // measured at a 4-layer offload
		fullMiB    float64 // measured at full offload
		deepMiB    float64 // measured one layer short of full; 0 means equal to partialMiB
	}{
		{"qwen3 q8_0 cache", "Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf", 4096, GGMLTypeQ8_0, 29, 41.64, 32.09, 0},
		{"qwen3 f16 cache", "Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf", 4096, GGMLTypeF16, 29, 34.13, 30.01, 0},
		{"qwen3 q8_0 cache 8k ctx", "Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf", 8192, GGMLTypeQ8_0, 29, 78.64, 52.09, 0},
		{"olmoe q8_0 cache", "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF", "OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf", 4096, GGMLTypeQ8_0, 17, 172.37, 64.09, 0},
		{"olmoe f16 cache", "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF", "OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf", 4096, GGMLTypeF16, 17, 171.26, 64.01, 0},
		// granitemoe: the down projection outsizes the freed gate and up hole,
		// so the full-offload peak stacks all four FFN stages.
		{"granitemoe q8_0 cache", "bartowski/granite-3.1-3b-a800m-instruct-GGUF", "granite-3.1-3b-a800m-instruct-Q4_K_M.gguf", 4096, GGMLTypeQ8_0, 33, 73.02, 61.04, 0},
		// dots1: leading dense blocks. The expert weights live past block zero,
		// the dense hole strands under the mixture's attention peak, and the
		// buffer is not flat across depths: with only the dense block on the
		// host, no expert tensor is staged.
		{"dots1 q8_0 cache", "KBlueLeaf/TIPOv2-1B-A200M", "TIPOv2-1B-A200M-f16.gguf", 4096, GGMLTypeQ8_0, 17, 70.03, 34.42, 40.03},
	}
	const mib = float64(1 << 20)
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := ParseGGUFFileFromHuggingFace(ctx, tc.repo, tc.file, SkipLargeMetadata())
			if err != nil {
				t.Fatal(err)
			}
			estimate := func(layers uint64) float64 {
				e := f.EstimateLLaMACppRun(
					WithLLaMACppContextSize(tc.ctx),
					WithFlashAttention(),
					WithLLaMACppCacheKeyType(tc.cache),
					WithLLaMACppCacheValueType(tc.cache),
					WithLLaMACppPhysicalBatchSize(512),
					WithLLaMACppLogicalBatchSize(2048),
					WithLLaMACppOffloadLayers(layers),
				)
				return float64(e.Devices[1].Computation.Compute)
			}

			// A uniform model holds one figure at every partial depth. A model
			// with leading dense blocks steps down once its expert blocks are
			// all on the device.
			partial := estimate(4)
			if got := estimate(1); got != partial {
				t.Errorf("partial offload at 1 layer: got %s, want %s as at 4 layers",
					GGUFBytesScalar(got), GGUFBytesScalar(partial))
			}
			deep := estimate(tc.full - 1)
			deepMiB := tc.partialMiB
			if tc.deepMiB != 0 {
				deepMiB = tc.deepMiB
			}
			if lo, hi := deepMiB*0.99*mib, deepMiB*1.55*mib; float64(deep) < lo || float64(deep) > hi {
				t.Errorf("offload one short of full: got %s, want within [%s, %s]",
					GGUFBytesScalar(deep), GGUFBytesScalar(lo), GGUFBytesScalar(hi))
			}
			if lo, hi := tc.partialMiB*0.99*mib, tc.partialMiB*1.55*mib; partial < lo || partial > hi {
				t.Errorf("partial offload compute: got %s, want within [%s, %s]",
					GGUFBytesScalar(partial), GGUFBytesScalar(lo), GGUFBytesScalar(hi))
			}

			full := estimate(tc.full)
			if lo, hi := tc.fullMiB*0.99*mib, tc.fullMiB*1.55*mib; full < lo || full > hi {
				t.Errorf("full offload compute: got %s, want within [%s, %s]",
					GGUFBytesScalar(full), GGUFBytesScalar(lo), GGUFBytesScalar(hi))
			}
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_BackendUnholdableComputeBuffer(t *testing.T) {
	ctx := context.Background()

	// llama.cpp (c841aeeb8) has no CUDA kernels for nanbeige: it assigns every
	// layer to the CPU whatever the offload asks, and the batch offload path
	// streams each layer's weights through the device compute buffer. The real
	// "CUDA0 compute buffer size" on a GTX 1070 Ti is 1854.23 MiB at every
	// offload depth, read from sched_reserve with
	// `llama-server -c 4096 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -np 1 -v`.
	// The estimate must not fall below that measurement, and stays within
	// less than half above it.
	f, err := ParseGGUFFileFromHuggingFace(ctx,
		"owao/Nanbeige4.2-3B-GGUF", "Nanbeige4.2-3B-Q4_K_M.gguf", SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
	}
	estimate := func(layers uint64) float64 {
		e := f.EstimateLLaMACppRun(
			WithLLaMACppContextSize(4096),
			WithFlashAttention(),
			WithLLaMACppCacheKeyType(GGMLTypeQ8_0),
			WithLLaMACppCacheValueType(GGMLTypeQ8_0),
			WithLLaMACppPhysicalBatchSize(512),
			WithLLaMACppLogicalBatchSize(2048),
			WithLLaMACppOffloadLayers(layers),
		)
		return float64(e.Devices[1].Computation.Compute)
	}
	const measuredMiB, mib = 1854.23, float64(1 << 20)
	full := f.Architecture().BlockCount + 1
	for name, layers := range map[string]uint64{"4-layer offload": 4, "full offload": full} {
		got := estimate(layers)
		if lo, hi := measuredMiB*mib, measuredMiB*1.4*mib; got < lo || got > hi {
			t.Errorf("%s compute: got %s, want within [%s, %s]",
				name, GGUFBytesScalar(got), GGUFBytesScalar(lo), GGUFBytesScalar(hi))
		}
	}
}

func TestGGUFFile_EstimateLLaMACppRun_EncoderComputeBuffer(t *testing.T) {
	ctx := context.Background()

	// The figures below are the real device compute buffer that llama.cpp (c841aeeb8)
	// reserves on an A40 for a non-causal model, read from sched_reserve with
	// `llama-server -c <ctx> -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -np 1 -v`.
	// llama.cpp encodes in n_ubatch slices whatever the context is, so the reserve
	// graph is priced over min(n_ctx, n_ubatch) tokens, not the window. t5encoder
	// also declines the flash path: build_attn_mha requires kq_b == nullptr, so the
	// relative-bias graph holds the quadratic kq and its bias rows.
	cases := []struct {
		name       string
		repo, file string
		ctx        int32
		full       uint64  // layers for a full offload
		partialMiB float64 // measured at a 4-layer offload
		fullMiB    float64 // measured at full offload
	}{
		{"nomic-bert", "nomic-ai/nomic-embed-text-v1.5-GGUF", "nomic-embed-text-v1.5.Q4_K_M.gguf", 2048, 13, 23.00, 21.51},
		{"jina-bert-v3", "second-state/jina-embeddings-v3-GGUF", "jina-embeddings-v3-Q4_K_M.gguf", 4096, 25, 16.04, 13.51},
		{"t5encoder", "city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q4_K_M.gguf", 512, 25, 233.50, 248.50},
	}
	const mib = float64(1 << 20)
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := ParseGGUFFileFromHuggingFace(ctx, tc.repo, tc.file, SkipLargeMetadata())
			if err != nil {
				t.Fatal(err)
			}
			estimate := func(layers uint64) float64 {
				e := f.EstimateLLaMACppRun(
					WithLLaMACppContextSize(tc.ctx),
					WithFlashAttention(),
					WithLLaMACppCacheKeyType(GGMLTypeQ8_0),
					WithLLaMACppCacheValueType(GGMLTypeQ8_0),
					WithLLaMACppPhysicalBatchSize(512),
					WithLLaMACppLogicalBatchSize(2048),
					WithLLaMACppOffloadLayers(layers),
				)
				return float64(e.Devices[1].Computation.Compute)
			}

			partial := estimate(4)
			if lo, hi := tc.partialMiB*0.99*mib, tc.partialMiB*2.0*mib; partial < lo || partial > hi {
				t.Errorf("partial offload compute: got %s, want within [%s, %s]",
					GGUFBytesScalar(partial), GGUFBytesScalar(lo), GGUFBytesScalar(hi))
			}

			full := estimate(tc.full)
			if lo, hi := tc.fullMiB*0.99*mib, tc.fullMiB*2.0*mib; full < lo || full > hi {
				t.Errorf("full offload compute: got %s, want within [%s, %s]",
					GGUFBytesScalar(full), GGUFBytesScalar(lo), GGUFBytesScalar(hi))
			}
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_BoundedHyperparameters(t *testing.T) {
	ctx := context.Background()

	// Each case rewrites one metadata value in memory to a value the parser's
	// validation does not see, and checks that the estimator's arithmetic
	// widens, clamps or saturates rather than wrapping.
	t.Run("scale factor squared in uint64", func(t *testing.T) {
		// 65536 squared is 2^32, which a uint32 product wraps to zero.
		f, err := ParseGGUFFileFromHuggingFace(ctx,
			"ggml-org/SmolVLM-256M-Instruct-GGUF", "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf", SkipLargeMetadata())
		if err != nil {
			t.Fatal(err)
		}
		for i := range f.Header.MetadataKV {
			if f.Header.MetadataKV[i].Key == "clip.vision.projector.scale_factor" {
				f.Header.MetadataKV[i].Value = uint32(65536)
			}
		}
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("estimate panicked: %v", r)
			}
		}()
		// The projector keeps no token past that merge, so only the absence of a
		// panic is asserted.
		f.EstimateLLaMACppRun()
	})

	t.Run("context above int32 clamps", func(t *testing.T) {
		// The embedding-only path derives the context option, an int32, from the
		// file's declared context, a uint64.
		f, err := ParseGGUFFileFromHuggingFace(ctx, "unsloth/bge-small-en-v1.5-GGUF", "bge-small-en-v1.5-f16.gguf", SkipLargeMetadata())
		if err != nil {
			t.Fatal(err)
		}
		for i := range f.Header.MetadataKV {
			if f.Header.MetadataKV[i].Key == "bert.context_length" {
				f.Header.MetadataKV[i].Value = uint32(1<<31 + 4096)
			}
		}
		e := f.EstimateLLaMACppRun()
		// The estimate covers at most the int32 range, padded to llama.cpp's cache
		// alignment, rather than a wrapped negative context.
		if e.ContextSize > 1<<31 || e.ContextSize < 1<<30 {
			t.Errorf("context size %d is not the clamped declared context", e.ContextSize)
		}
	})

	t.Run("no block tensors", func(t *testing.T) {
		// A file whose block_count promises layers its tensor list does not hold
		// leaves the layer list empty. llama.cpp refuses such a file; the
		// estimator must not read past the list at a partial offload.
		f, err := ParseGGUFFileFromHuggingFace(ctx, "Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf", SkipLargeMetadata())
		if err != nil {
			t.Fatal(err)
		}
		var kept GGUFTensorInfos
		for _, ti := range f.TensorInfos {
			if len(ti.Name) < 4 || ti.Name[:4] != "blk." {
				kept = append(kept, ti)
			}
		}
		f.TensorInfos = kept
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("estimate panicked: %v", r)
			}
		}()
		f.EstimateLLaMACppRun(WithLLaMACppOffloadLayers(4), WithFlashAttention())
		f.EstimateLLaMACppRun(WithLLaMACppOffloadLayers(4))
	})

	t.Run("nextn beyond the block count saturates", func(t *testing.T) {
		f, err := ParseGGUFFileFromHuggingFace(ctx,
			"sszymczyk/DeepSeek-V3.2-4Layers-GGUF", "DeepSeek-V3.2-4Layers-Q8_0.gguf", SkipLargeMetadata())
		if err != nil {
			t.Fatal(err)
		}
		a := f.Architecture()
		// The parse-time guard refuses a NextN count beyond the block count, so
		// only a post-parse mutation reaches one. The empty-trunk guard then keeps
		// every layer cached,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3586-L3594.
		kvCache := func(nextn uint32) []uint64 {
			for i := range f.Header.MetadataKV {
				if f.Header.MetadataKV[i].Key == "deepseek32.nextn_predict_layers" {
					f.Header.MetadataKV[i].Value = nextn
				}
			}
			e := f.EstimateLLaMACppRun(WithLLaMACppContextSize(4096))
			ks := make([]uint64, len(e.Devices))
			for i := range e.Devices {
				ks[i] = uint64(e.Devices[i].KVCache.Sum())
			}
			return ks
		}
		// Dropping the NextN count caches every block; pushing it beyond the block
		// count saturates the file into all-NextN, an empty trunk, which stays
		// charged at the same bounded cache instead of wrapping away.
		want := kvCache(0)
		got := kvCache(uint32(a.BlockCount) + 1)
		for i := range got {
			if got[i] != want[i] {
				t.Errorf("device %d charges %s of KV cache beyond the block count, want the full cache %s",
					i, GGUFBytesScalar(got[i]), GGUFBytesScalar(want[i]))
			}
		}
	})
}

func TestGGUFFile_EstimateLLaMACppRun_MeasuredSweep(t *testing.T) {
	// The table holds the "CUDA0 compute buffer size" llama.cpp c841aeeb8 reserved
	// for every text architecture with a servable GGUF on HuggingFace, read from
	// sched_reserve with `llama-server -c <ctx> -fa on -ctk q8_0 -ctv q8_0 -b 2048
	// -ub 512 -np 1 -v` at a 4-layer offload and at a full offload. The estimate
	// must not fall below a measurement: a low estimate approves a model that does
	// not fit. The one allowance is the allocator's alignment padding: ggml-alloc
	// rounds every allocation up to the CUDA buffer alignment of 128 bytes, and a
	// graph holds about a thousand allocations, so a measurement sits up to 0.1 MiB
	// above the rows the estimate sums. The sweep parses every file remotely, one
	// at a time because concurrent ranged reads from the HuggingFace CDN come back
	// corrupted, and it takes minutes, so it runs only when
	// TEST_COMPUTE_BUFFER_SWEEP is set.
	if _, ok := os.LookupEnv("TEST_COMPUTE_BUFFER_SWEEP"); !ok {
		t.Skip("TEST_COMPUTE_BUFFER_SWEEP is not set")
	}
	ctx := context.Background()

	b, err := os.ReadFile("testdata/llamacpp_compute_buffer_sweep.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Architecture      string  `json:"architecture"`
		Repository        string  `json:"repository"`
		File              string  `json:"file"`
		ContextSize       int32   `json:"contextSize"`
		FullOffloadLayers uint64  `json:"fullOffloadLayers"`
		MeasuredPartial   float64 `json:"measuredPartialMiB"`
		MeasuredFull      float64 `json:"measuredFullMiB"`
	}
	if err := json.Unmarshal(b, &cases); err != nil {
		t.Fatal(err)
	}
	const mib = float64(1 << 20)
	const alignmentPaddingMiB = 0.1
	for _, tc := range cases {
		t.Run(tc.Architecture, func(t *testing.T) {
			f, err := ParseGGUFFileFromHuggingFace(ctx, tc.Repository, tc.File, SkipLargeMetadata())
			if err != nil {
				t.Fatal(err)
			}
			estimate := func(layers uint64) float64 {
				e := f.EstimateLLaMACppRun(
					WithLLaMACppContextSize(tc.ContextSize),
					WithFlashAttention(),
					WithLLaMACppCacheKeyType(GGMLTypeQ8_0),
					WithLLaMACppCacheValueType(GGMLTypeQ8_0),
					WithLLaMACppPhysicalBatchSize(512),
					WithLLaMACppLogicalBatchSize(2048),
					WithLLaMACppOffloadLayers(layers),
				)
				// llama.cpp's compute buffer also holds the output tensor when a
				// speculator keeps its logits on the device (eagle3), which the
				// estimate books under the device footprint. Every other family
				// reports zero there, so the sum compares the same buffer.
				return float64(e.Devices[1].Computation.Compute + e.Devices[1].Computation.Output + e.Devices[1].Footprint)
			}
			for name, cell := range map[string]struct {
				layers   uint64
				measured float64
			}{
				"4-layer offload": {4, tc.MeasuredPartial},
				"full offload":    {tc.FullOffloadLayers, tc.MeasuredFull},
			} {
				if got, want := estimate(cell.layers), (cell.measured-alignmentPaddingMiB)*mib; got < want {
					t.Errorf("%s: estimate %s falls below the measured %.2f MiB", name, GGUFBytesScalar(got), cell.measured)
				}
			}
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_ProjectorWarmupTokenCaps(t *testing.T) {
	ctx := context.Background()

	// Each family sizes its warm-up square from the image token cap it carries
	// in llama.cpp's own code, and the output tokens from the warm-up square's
	// grid; the references sit in the case comments below.
	cases := []struct {
		name string
		// repo and file hold the sampled mmproj.
		repo, file string
		// nEmbd and nHead size the encoder rows, nPositions the warm-up grid.
		nEmbd, nHead, nPositions uint64
		// tokens is the image-embed token count, projectionDim the row width.
		tokens, projectionDim uint64
	}{
		{
			// n_merge 3 pooling kernel, set_limit_image_tokens(70, 1120), and
			// set_default_max_tokens(280) put the square at 17 tokens per side
			// of 16*3 pixels, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L633-L651.
			name: "gemma4v", repo: "unsloth/gemma-4-26B-A4B-it-GGUF", file: "mmproj-F16.gguf",
			nEmbd: 1152, nHead: 16, nPositions: 51 * 51, tokens: 289, projectionDim: 2816,
		},
		{
			// dsv4_max_n_token 384 caps the whole token block, and the warm-up
			// square holds 20 tokens per side of 14*3 pixels, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L573-L595.
			name: "deepseek4v", repo: "unsloth/DeepSeek-V4-Flash-Vision-Exp-GGUF", file: "mmproj-F16.gguf",
			nEmbd: 1024, nHead: 16, nPositions: 60 * 60, tokens: 384, projectionDim: 4096,
		},
		{
			// The 46*46 default grid caps the declared 16384 max tokens down,
			// see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L718-L750.
			name: "lfm3vl", repo: "LiquidAI/LFM3-VL-2B-GGUF", file: "mmproj-LFM3-VL-2B-F16.gguf",
			nEmbd: 1024, nHead: 16, nPositions: 92 * 92, tokens: 2116, projectionDim: 2048,
		},
		{
			// No declared image size; the 46*46 default grid over the declared
			// 11289600 max pixels stands, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L513-L520.
			name: "dots_ocr", repo: "ggml-org/dots.ocr-GGUF", file: "mmproj-dots.ocr-f16.gguf",
			nEmbd: 1536, nHead: 12, nPositions: 92 * 92, tokens: 2116, projectionDim: 1536,
		},
		{
			// The declared 1016064 max pixels is 1296 tokens, below the
			// 46*46 default grid, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L523-L531.
			name: "dots3note_v", repo: "cdanis/dots3-note-prev-GGUF-mmproj", file: "mmproj-dots3-note-prev-f16.gguf",
			nEmbd: 1536, nHead: 24, nPositions: 72 * 72, tokens: 1296, projectionDim: 5120,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := ParseGGUFFileFromHuggingFace(ctx, tc.repo, tc.file, SkipLargeMetadata())
			if err != nil {
				t.Fatal(err)
				return
			}

			wantCompute := 4*GGMLTypeF32.RowSizeOf([]uint64{tc.nEmbd, tc.nPositions}) +
				GGMLTypeF32.RowSizeOf([]uint64{tc.nPositions, tc.nPositions, tc.nHead})
			if got := uint64(f.EstimateLLaMACppRun().Devices[1].Computation.Compute); got != wantCompute {
				t.Errorf("device compute at the token-capped warm-up: got %s, want %s",
					GGUFBytesScalar(got), GGUFBytesScalar(wantCompute))
			}

			wantFootprint := uint64(5*1024*1024) + uint64(f.Size-f.ModelSize) + tc.tokens*tc.projectionDim*4
			if got := uint64(f.EstimateLLaMACppRun().Devices[0].Footprint); got != wantFootprint {
				t.Errorf("image embedding footprint: got %s, want %s",
					GGUFBytesScalar(got), GGUFBytesScalar(wantFootprint))
			}
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_Yasa2PooledTokens(t *testing.T) {
	ctx := context.Background()

	// Reka's yasa2 pools its ConvNeXt feature map down to a fixed 8x8 grid of
	// 64 output tokens, however large the warm-up image is, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L4842-L4845.
	// The ConvNeXt graph builds no attention score matrix at all, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/models/yasa2.cpp#L81-L160.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"Vastined/reka-edge-2603-GGUF",
		"mmproj-reka-edge-2603-F16.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}
	a := f.Architecture()

	// The warm-up image is the declared 512 px square, patch size 4: the
	// encoder runs over 128*128 positions and the projector emits 64 tokens.
	nPositions := uint64(512 / 4 * 512 / 4)
	wantCompute := 4 * GGMLTypeF32.RowSizeOf([]uint64{a.ClipVisionEmbeddingLength, nPositions})
	if got := uint64(f.EstimateLLaMACppRun().Devices[1].Computation.Compute); got != wantCompute {
		t.Errorf("yasa2 device compute without attention: got %s, want %s",
			GGUFBytesScalar(got), GGUFBytesScalar(wantCompute))
	}

	wantFootprint := uint64(5*1024*1024) + uint64(f.Size-f.ModelSize) + 64*uint64(a.ClipVisionProjectionDim)*4
	if got := uint64(f.EstimateLLaMACppRun().Devices[0].Footprint); got != wantFootprint {
		t.Errorf("yasa2 image embedding footprint: got %s, want %s",
			GGUFBytesScalar(got), GGUFBytesScalar(wantFootprint))
	}
}

func TestGGUFFile_EstimateLLaMACppRun_InternVLTileCount(t *testing.T) {
	ctx := context.Background()

	// InternVL tiles its dynamic high-resolution path over at most
	// preproc_max_tiles image_size-sized tiles, 12 by default, plus the
	// overview, and master sizes out_embd from that whole token count, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L353-L362
	// and
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd.cpp#L2602-L2626.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"ggml-org/InternVL3-1B-Instruct-GGUF",
		"mmproj-InternVL3-1B-Instruct-f16.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}
	a := f.Architecture()

	// One 448 px tile at patch size 14 pools by the 2x2 scale factor into
	// 16*16 tokens, and mm.model.mlp.3.weight carries the row width.
	nPatches := (uint64(a.ClipVisionImageSize) / uint64(a.ClipVisionPatchSize))
	nPatches = nPatches * nPatches / 4
	projectionDim := uint64(1)
	if ti, ok := f.TensorInfos.Get("mm.model.mlp.3.weight"); ok {
		projectionDim = ti.dim(1)
	}

	want := uint64(5*1024*1024) + uint64(f.Size-f.ModelSize) + 13*nPatches*projectionDim*4
	if got := uint64(f.EstimateLLaMACppRun().Devices[0].Footprint); got != want {
		t.Errorf("internvl image embedding footprint: got %s, want %s",
			GGUFBytesScalar(got), GGUFBytesScalar(want))
	}
}

func TestGGUFFile_EstimateLLaMACppRun_MiniCPMVSliceCount(t *testing.T) {
	ctx := context.Background()

	// MiniCPM-V slices through the llava-uhd path: one overview image plus at
	// most max_slice_nums tiles, 9 by default, each through the resampler's
	// fixed query count, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-image.cpp#L594
	// and
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L4855-L4869.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"openbmb/MiniCPM-V-2_6-gguf",
		"mmproj-model-f16.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	// resampler.query holds the query count and the row width.
	nPatches := uint64(1)
	projectionDim := uint64(1)
	if ti, ok := f.TensorInfos.Get("resampler.query"); ok {
		nPatches = ti.dim(1)
		projectionDim = ti.Dimensions[0]
	}

	want := uint64(5*1024*1024) + uint64(f.Size-f.ModelSize) + 10*nPatches*projectionDim*4
	if got := uint64(f.EstimateLLaMACppRun().Devices[0].Footprint); got != want {
		t.Errorf("minicpmv image embedding footprint: got %s, want %s",
			GGUFBytesScalar(got), GGUFBytesScalar(want))
	}
}

func TestGGUFFile_EstimateLLaMACppRun_ProjectorGGMLContext(t *testing.T) {
	ctx := context.Background()

	// master loads a projector into one no-alloc ggml context sized for every
	// tensor header plus one spare, with no rope duplication term, see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L1545-L1550.
	// The compute metadata and the scheduler reservation keep their own terms,
	// see
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-subcontext.cpp#L178-L180
	// and
	// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L752-L767.
	f, err := ParseGGUFFileFromHuggingFace(
		ctx,
		"ggml-org/gemma-3-4b-it-GGUF",
		"mmproj-model-f16.gguf",
		SkipLargeMetadata())
	if err != nil {
		t.Fatal(err)
		return
	}

	const maxNodes = 8192
	want := GGMLTensorOverhead()*maxNodes + GGMLComputationGraphOverhead(maxNodes, false) +
		4*1024*1024 + GGMLTensorOverhead()*(uint64(len(f.TensorInfos))+1)
	if got := uint64(f.EstimateLLaMACppRun().Devices[0].Computation.Footprint); got != want {
		t.Errorf("projector computation footprint: got %s, want %s",
			GGUFBytesScalar(got), GGUFBytesScalar(want))
	}
}

// writeGGUFWithTensor writes a GGUF v3 file with the given metadata and one
// tensor, then returns its path. The tensor data is zero-filled.
func writeGGUFWithTensor(t *testing.T, kvs []GGUFMetadataKV, tensorName string, dims []uint64, tensorType GGMLType) string {
	t.Helper()
	bo := binary.LittleEndian
	var b []byte
	u32 := func(v uint32) { x := make([]byte, 4); bo.PutUint32(x, v); b = append(b, x...) }
	u64 := func(v uint64) { x := make([]byte, 8); bo.PutUint64(x, v); b = append(b, x...) }
	str := func(s string) { u64(uint64(len(s))); b = append(b, s...) }

	u32(0x46554747) // magic "GGUF"
	u32(3)          // version 3
	u64(1)          // tensorCount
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
		default:
			t.Fatalf("unsupported KV value type %T", kv.Value)
		}
	}
	// Tensor info.
	str(tensorName)
	u32(uint32(len(dims)))
	for _, d := range dims {
		u64(d)
	}
	u32(uint32(tensorType))
	u64(0) // offset

	// Pad to the 32-byte alignment general.alignment defaults to.
	for len(b)%32 != 0 {
		b = append(b, 0)
	}
	// Tensor data, zero-filled.
	elements := uint64(1)
	for _, d := range dims {
		elements *= d
	}
	tt, _ := tensorType.Trait()
	b = append(b, make([]byte, elements*tt.TypeSize)...)

	path := filepath.Join(t.TempDir(), "tensor.gguf")
	require.NoError(t, os.WriteFile(path, b, 0o644))
	return path
}

// TestGGUFFile_EstimateLLaMACppRun_TensorComputeSaturation covers E-F1 across
// the per-layer compute paths (non-flash, flash, host-boundary flash, measured
// families, recurrent mamba2, and vision projectors). Oversized metadata must
// saturate device compute instead of wrapping back to small numbers.
func TestGGUFFile_EstimateLLaMACppRun_TensorComputeSaturation(t *testing.T) {
	for _, tc := range []struct {
		name      string
		kvs       []GGUFMetadataKV
		tensor    string
		dims      []uint64
		opts      []GGUFRunEstimateOption
		wantInput bool
	}{
		{
			name: "non-flash attn_q",
			kvs: []GGUFMetadataKV{
				{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"},
				{Key: "llama.embedding_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
				{Key: "llama.context_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
				{Key: "llama.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
				{Key: "llama.attention.head_count", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(1 << 62)},
				{Key: "llama.attention.head_count_kv", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(8)},
				{Key: "llama.attention.key_length", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(128)},
				{Key: "llama.attention.value_length", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(128)},
				{Key: "llama.attention.causal", ValueType: GGUFMetadataValueTypeBool, Value: true},
			},
			tensor: "blk.0.attn_q.weight",
			dims:   []uint64{16, 16},
		},
		{
			name: "non-flash attn_qkv",
			kvs: []GGUFMetadataKV{
				{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"},
				{Key: "llama.embedding_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(1 << 63)},
				{Key: "llama.context_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
				{Key: "llama.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
				{Key: "llama.attention.head_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(8)},
				{Key: "llama.attention.head_count_kv", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(8)},
				{Key: "llama.attention.key_length", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(128)},
				{Key: "llama.attention.value_length", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(128)},
				{Key: "llama.attention.causal", ValueType: GGUFMetadataValueTypeBool, Value: true},
			},
			tensor: "blk.0.attn_qkv.weight",
			dims:   []uint64{16, 16},
		},
		{
			name: "flash attention head_count overflow",
			kvs: []GGUFMetadataKV{
				{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"},
				{Key: "llama.embedding_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
				{Key: "llama.context_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
				{Key: "llama.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
				{Key: "llama.attention.head_count", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(1 << 62)},
				{Key: "llama.attention.head_count_kv", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(8)},
				{Key: "llama.attention.key_length", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(128)},
				{Key: "llama.attention.value_length", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(128)},
				{Key: "llama.attention.causal", ValueType: GGUFMetadataValueTypeBool, Value: true},
			},
			tensor: "blk.0.attn_q.weight",
			dims:   []uint64{16, 16},
			opts:   []GGUFRunEstimateOption{WithFlashAttention()},
		},
		{
			name: "flash boundary stagedKV saturation",
			kvs: []GGUFMetadataKV{
				{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"},
				{Key: "llama.embedding_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
				{Key: "llama.context_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
				{Key: "llama.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
				{Key: "llama.attention.head_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(8)},
				{Key: "llama.attention.head_count_kv", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(1 << 34)},
				{Key: "llama.attention.key_length", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
				{Key: "llama.attention.value_length", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1 << 31)},
				{Key: "llama.attention.causal", ValueType: GGUFMetadataValueTypeBool, Value: true},
			},
			tensor: "blk.0.attn_q.weight",
			dims:   []uint64{16, 16},
			opts:   []GGUFRunEstimateOption{WithFlashAttention(), WithLLaMACppOffloadLayers(1)},
		},
		{
			name: "flash measured family plamo2 ssm saturation",
			kvs: []GGUFMetadataKV{
				{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "plamo2"},
				{Key: "plamo2.embedding_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
				{Key: "plamo2.context_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
				{Key: "plamo2.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
				{Key: "plamo2.feed_forward_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(1 << 60)},
				{Key: "plamo2.attention.head_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(8)},
				{Key: "plamo2.attention.head_count_kv", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(8)},
				{Key: "plamo2.ssm.inner_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(128)},
				{Key: "plamo2.attention.causal", ValueType: GGUFMetadataValueTypeBool, Value: true},
			},
			tensor: "blk.0.attn_q.weight",
			dims:   []uint64{16, 16},
			opts:   []GGUFRunEstimateOption{WithFlashAttention()},
		},
		{
			name: "mamba2 recurrent compute saturation",
			kvs: []GGUFMetadataKV{
				{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "mamba2"},
				{Key: "mamba2.embedding_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
				{Key: "mamba2.context_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
				{Key: "mamba2.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
				{Key: "mamba2.attention.head_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
				{Key: "mamba2.attention.causal", ValueType: GGUFMetadataValueTypeBool, Value: true},
				{Key: "mamba2.ssm.group_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(math.MaxUint32)},
				{Key: "mamba2.ssm.state_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(math.MaxUint32)},
				{Key: "mamba2.ssm.inner_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(12288)},
				{Key: "mamba2.ssm.conv_kernel", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(4)},
			},
			tensor: "blk.0.ssm_out.weight",
			dims:   []uint64{16, 16},
		},
		{
			name: "projector vision embedding overflow",
			kvs: []GGUFMetadataKV{
				{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "clip"},
				{Key: "clip.has_vision_encoder", ValueType: GGUFMetadataValueTypeBool, Value: true},
				{Key: "clip.projector_type", ValueType: GGUFMetadataValueTypeString, Value: "mlp"},
				{Key: "clip.vision.image_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(448)},
				{Key: "clip.vision.patch_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(14)},
				{Key: "clip.vision.embedding_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(1 << 63)},
			},
			wantInput: true,
		},
		{
			name: "projector lfm3vl spatial_merge_size wrap",
			kvs: []GGUFMetadataKV{
				{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "clip"},
				{Key: "clip.has_vision_encoder", ValueType: GGUFMetadataValueTypeBool, Value: true},
				{Key: "clip.projector_type", ValueType: GGUFMetadataValueTypeString, Value: "lfm3vl"},
				{Key: "clip.vision.image_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(448)},
				{Key: "clip.vision.patch_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(14)},
				{Key: "clip.vision.spatial_merge_size", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1 << 31)},
				{Key: "clip.vision.embedding_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(1024)},
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var path string
			if tc.tensor != "" {
				path = writeGGUFWithTensor(t, tc.kvs, tc.tensor, tc.dims, GGMLTypeF32)
			} else {
				path = writeProjectorGGUF(t, tc.kvs)
			}
			f, err := ParseGGUFFile(path)
			require.NoError(t, err)

			e := f.EstimateLLaMACppRun(tc.opts...)
			require.Greater(t, len(e.Devices), 1, "expected an offload device")
			assert.Equal(t, GGUFBytesScalar(math.MaxUint64), e.Devices[1].Computation.Compute, "compute wrapped back to a small value")
			if tc.wantInput {
				assert.Equal(t, GGUFBytesScalar(math.MaxUint64), e.Devices[1].Computation.Input, "input wrapped back to a small value")
			}
		})
	}
}

// TestGGUFFile_SummarizeItem_SubtractAfterSaturation covers F-02: the
// SummarizeItem NonUMA path must branch before summing, not subtract after
// saturating. An unused secondary GPU with a saturated compute or weight field
// must report its retained footprint (nonUMAVramFootprint + fp + kv), never
// collapsing to zero.
func TestGGUFFile_SummarizeItem_SubtractAfterSaturation(t *testing.T) {
	const nonUMAVram = uint64(256 << 20)
	e := LLaMACppRunEstimate{
		Devices: []LLaMACppRunDeviceUsage{
			{Footprint: GGUFBytesScalar(100)},
			{
				Position:        0,
				HandleLastLayer: 0,
				Footprint:       GGUFBytesScalar(200),
				Weight:          LLaMACppWeightMemoryUsage{Compute: GGUFBytesScalar(math.MaxUint64)},
				Computation:     LLaMACppComputationMemoryUsage{Compute: GGUFBytesScalar(math.MaxUint64)},
			},
			{
				Position:        1,
				HandleLastLayer: -1,
				Footprint:       GGUFBytesScalar(100),
				Weight:          LLaMACppWeightMemoryUsage{Compute: GGUFBytesScalar(math.MaxUint64)},
				KVCache:         LLaMACppKVCacheMemoryUsage{Key: GGUFBytesScalar(50)},
				Computation:     LLaMACppComputationMemoryUsage{Compute: GGUFBytesScalar(math.MaxUint64)},
			},
		},
	}

	emi := e.SummarizeItem(true, 150<<20, nonUMAVram)
	require.Len(t, emi.VRAMs, 2)
	assert.Equal(t, GGUFBytesScalar(math.MaxUint64), emi.VRAMs[0].NonUMA)
	assert.Equal(t, GGUFBytesScalar(nonUMAVram+100+50), emi.VRAMs[1].NonUMA)
}

// TestGGUFFile_SummarizeItem_UMARetainedWeights verifies the SummarizeItem UMA
// accounting keeps the retained-weight semantics while using saturating
// arithmetic. Without mmap and fully offloaded, llama.cpp keeps the output and
// overridden-compute tensors resident on the host, so they must be added back,
// not subtracted. In the mmap VRAM path a device retains the offloaded weights
// only when it is remote, holds a split layer, or is the projector; the
// retaining branch must count them exactly once, not twice.
func TestGGUFFile_SummarizeItem_UMARetainedWeights(t *testing.T) {
	t.Run("ram full offload without mmap adds retained weights", func(t *testing.T) {
		e := LLaMACppRunEstimate{
			FullOffloaded: true,
			Devices: []LLaMACppRunDeviceUsage{
				{
					Footprint: GGUFBytesScalar(100),
					Weight: LLaMACppWeightMemoryUsage{
						Compute:           GGUFBytesScalar(1000),
						Output:            GGUFBytesScalar(50),
						ComputeOverridden: GGUFBytesScalar(30),
					},
					KVCache:     LLaMACppKVCacheMemoryUsage{Key: GGUFBytesScalar(10), Value: GGUFBytesScalar(20)},
					Computation: LLaMACppComputationMemoryUsage{Compute: GGUFBytesScalar(5)},
				},
			},
		}

		emi := e.SummarizeItem(false, 0, 0)

		// fp + kv + cp + Output + ComputeOverridden = 100 + 30 + 5 + 50 + 30.
		assert.Equal(t, GGUFBytesScalar(215), emi.RAM.UMA)
	})

	t.Run("ram mmap with saturated footprint and weights stays saturated", func(t *testing.T) {
		e := LLaMACppRunEstimate{
			Devices: []LLaMACppRunDeviceUsage{
				{
					Footprint: GGUFBytesScalar(math.MaxUint64),
					Weight:    LLaMACppWeightMemoryUsage{Compute: GGUFBytesScalar(math.MaxUint64)},
				},
			},
		}

		emi := e.SummarizeItem(true, 150<<20, 0)

		assert.Equal(t, GGUFBytesScalar(math.MaxUint64), emi.RAM.UMA)
		assert.Equal(t, GGUFBytesScalar(math.MaxUint64), emi.RAM.NonUMA)
	})

	t.Run("vram mmap retaining device counts weights once", func(t *testing.T) {
		e := LLaMACppRunEstimate{
			Devices: []LLaMACppRunDeviceUsage{
				{Footprint: GGUFBytesScalar(1)},
				{
					Footprint: GGUFBytesScalar(10),
					Weight:    LLaMACppWeightMemoryUsage{Compute: GGUFBytesScalar(1000)},
					KVCache:   LLaMACppKVCacheMemoryUsage{Key: GGUFBytesScalar(10), Value: GGUFBytesScalar(20)},
					Remote:    true,
				},
			},
		}

		emi := e.SummarizeItem(true, 0, 0)

		require.Len(t, emi.VRAMs, 1)
		// fp + wg + kv = 10 + 1000 + 30, counted once.
		assert.Equal(t, GGUFBytesScalar(1040), emi.VRAMs[0].UMA)
	})

	t.Run("vram mmap dropping device excludes weights", func(t *testing.T) {
		e := LLaMACppRunEstimate{
			Devices: []LLaMACppRunDeviceUsage{
				{Footprint: GGUFBytesScalar(1)},
				{
					Footprint:       GGUFBytesScalar(10),
					Weight:          LLaMACppWeightMemoryUsage{Compute: GGUFBytesScalar(1000)},
					KVCache:         LLaMACppKVCacheMemoryUsage{Key: GGUFBytesScalar(10), Value: GGUFBytesScalar(20)},
					HandleLastLayer: -1,
				},
			},
		}

		emi := e.SummarizeItem(true, 0, 0)

		require.Len(t, emi.VRAMs, 1)
		// fp + kv = 10 + 30.
		assert.Equal(t, GGUFBytesScalar(40), emi.VRAMs[0].UMA)
	})

	t.Run("vram mmap dropping device with saturated footprint stays saturated", func(t *testing.T) {
		e := LLaMACppRunEstimate{
			Devices: []LLaMACppRunDeviceUsage{
				{Footprint: GGUFBytesScalar(1)},
				{
					Footprint:       GGUFBytesScalar(math.MaxUint64),
					Weight:          LLaMACppWeightMemoryUsage{Compute: GGUFBytesScalar(math.MaxUint64)},
					HandleLastLayer: -1,
				},
			},
		}

		emi := e.SummarizeItem(true, 0, 0)

		require.Len(t, emi.VRAMs, 1)
		assert.Equal(t, GGUFBytesScalar(math.MaxUint64), emi.VRAMs[0].UMA)
	})
}

func TestGGUFFile_EstimateLLaMACppRun_ContextLengthGuard(t *testing.T) {
	// A file declaring context_length >= 2^64-255 would wrap GGMLPadding.
	// After clamping to math.MaxInt32, the estimate must not collapse.
	f, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{
		{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"},
		{Key: "llama.embedding_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
		{Key: "llama.context_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(math.MaxUint64 - 100)},
		{Key: "llama.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
		{Key: "llama.attention.head_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(8)},
		{Key: "llama.attention.causal", ValueType: GGUFMetadataValueTypeBool, Value: true},
	}))
	require.NoError(t, err)

	e := f.EstimateLLaMACppRun()
	assert.Equal(t, uint64(1)<<31, e.ContextSize)
	require.Greater(t, len(e.Devices), 1)
	assert.NotZero(t, e.Devices[1].KVCache.Sum())
	assert.NotZero(t, e.Devices[0].Computation.Input)
}

func TestGGUFFile_EstimateLLaMACppRun_NaNGuard(t *testing.T) {
	cases := []struct {
		name string
		kvs  []GGUFMetadataKV
	}{
		{
			name: "zero embedding length",
			kvs: []GGUFMetadataKV{
				{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"},
				{Key: "llama.embedding_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(0)},
				{Key: "llama.context_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
				{Key: "llama.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
				{Key: "llama.attention.head_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
				{Key: "llama.attention.causal", ValueType: GGUFMetadataValueTypeBool, Value: true},
			},
		},
		{
			name: "zero context length",
			kvs: []GGUFMetadataKV{
				{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"},
				{Key: "llama.embedding_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
				{Key: "llama.context_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(0)},
				{Key: "llama.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
				{Key: "llama.attention.head_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(8)},
				{Key: "llama.attention.causal", ValueType: GGUFMetadataValueTypeBool, Value: true},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := ParseGGUFFile(writeProjectorGGUF(t, tc.kvs))
			require.NoError(t, err)

			e := f.EstimateLLaMACppRun(WithDeviceMetrics([]GGUFRunDeviceMetric{{FLOPS: 1000, UpBandwidth: 1000, DownBandwidth: 1000}}))
			assert.Nil(t, e.MaximumTokensPerSecond)
			_, err = json.Marshal(e.Summarize(true, 0, 0))
			require.NoError(t, err)
		})
	}
}

func TestGGUFFile_EstimateLLaMACppRun_EstimatorOverflow(t *testing.T) {
	t.Run("embedding_length saturates footprint and input", func(t *testing.T) {
		f, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{
			{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"},
			{Key: "llama.embedding_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(1 << 63)},
			{Key: "llama.context_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
			{Key: "llama.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
			{Key: "llama.attention.head_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(8)},
			{Key: "llama.attention.causal", ValueType: GGUFMetadataValueTypeBool, Value: true},
		}))
		require.NoError(t, err)

		e := f.EstimateLLaMACppRun()
		assert.Equal(t, GGUFBytesScalar(math.MaxUint64), e.Devices[0].Footprint)
		assert.Equal(t, GGUFBytesScalar(math.MaxUint64), e.Devices[0].Computation.Input)
	})

	t.Run("head_count_kv saturates f16 and quantized kv cache", func(t *testing.T) {
		f, err := ParseGGUFFile(writeProjectorGGUF(t, []GGUFMetadataKV{
			{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"},
			{Key: "llama.embedding_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
			{Key: "llama.context_length", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(4096)},
			{Key: "llama.block_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(1)},
			{Key: "llama.attention.head_count", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(8)},
			{Key: "llama.attention.head_count_kv", ValueType: GGUFMetadataValueTypeUint64, Value: uint64(1 << 62)},
			{Key: "llama.attention.key_length", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(128)},
			{Key: "llama.attention.value_length", ValueType: GGUFMetadataValueTypeUint32, Value: uint32(128)},
			{Key: "llama.attention.causal", ValueType: GGUFMetadataValueTypeBool, Value: true},
		}))
		require.NoError(t, err)

		e := f.EstimateLLaMACppRun()
		require.Greater(t, len(e.Devices), 1)
		assert.Equal(t, GGUFBytesScalar(math.MaxUint64), e.Devices[1].KVCache.Key)
		assert.Equal(t, GGUFBytesScalar(math.MaxUint64), e.Devices[1].KVCache.Value)

		eq := f.EstimateLLaMACppRun(
			WithFlashAttention(),
			WithLLaMACppCacheKeyType(GGMLTypeQ8_0),
			WithLLaMACppCacheValueType(GGMLTypeQ8_0),
		)
		assert.Equal(t, GGUFBytesScalar(math.MaxUint64), eq.Devices[1].KVCache.Key)
		assert.Equal(t, GGUFBytesScalar(math.MaxUint64), eq.Devices[1].KVCache.Value)
	})
}
