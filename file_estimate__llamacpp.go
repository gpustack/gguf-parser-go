package gguf_parser

import (
	"math"
	"math/bits"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/gpustack/gguf-parser-go/util/anyx"
	"github.com/gpustack/gguf-parser-go/util/ptr"
	"github.com/gpustack/gguf-parser-go/util/slicex"
)

// Types for LLaMACpp estimation.
type (
	// LLaMACppRunEstimate represents the estimated result of loading the GGUF file in llama.cpp.
	LLaMACppRunEstimate struct {
		// Type describes what type this GGUF file is.
		Type string `json:"type"`
		// Architecture describes what architecture this GGUF file implements.
		//
		// All lowercase ASCII.
		Architecture string `json:"architecture"`
		// ClipProjectorType is the type of the projector used in the clip model.
		//
		// Only used when Architecture is "clip".
		ClipProjectorType string `json:"clipProjectorType,omitempty"`
		// AdapterType is the type of the adapter.
		//
		// Only used when Architecture is "adapter".
		AdapterType string `json:"adapterType,omitempty"`
		// FlashAttention is the flag to indicate whether enable the flash attention,
		// true for enable.
		FlashAttention bool `json:"flashAttention"`
		// ContextSize is the size of the context.
		ContextSize uint64 `json:"contextSize"`
		// OffloadLayers is the number of offloaded layers.
		OffloadLayers uint64 `json:"offloadLayers"`
		// FullOffloaded is the flag to indicate whether the layers are fully offloaded,
		// false for partial offloaded or zero offloaded.
		FullOffloaded bool `json:"fullOffloaded"`
		// NoMMap is the flag to indicate whether support the mmap,
		// true for support.
		NoMMap bool `json:"noMMap"`
		// EmbeddingOnly is the flag to indicate whether the model is used for embedding only,
		// true for embedding only.
		EmbeddingOnly bool `json:"embeddingOnly"`
		// Reranking is the flag to indicate whether the model is used for reranking,
		// true for reranking.
		//
		// Only available when EmbeddingOnly is true.
		Reranking bool `json:"reranking"`
		// Decision is the flag to indicate whether the model is used for decision,
		// i.e. serving the "POST /v1/systemone" endpoint in llama-server,
		// true for decision.
		//
		// It is presence-based: any string-typed "<architecture>.decision.type"
		// metadata marks the model, mirroring common_get_decision_type in
		// llama.cpp. It outranks Reranking: a declared decision head carries
		// classifier tensors and rank pooling that would otherwise read as
		// reranking.
		Decision bool `json:"decision"`
		// Distributable is the flag to indicate whether the model is distributable,
		// true for distributable.
		Distributable bool `json:"distributable"`
		// LogicalBatchSize is the logical batch size.
		LogicalBatchSize int32 `json:"logicalBatchSize"`
		// PhysicalBatchSize is the physical batch size.
		PhysicalBatchSize int32 `json:"physicalBatchSize"`
		// Devices represents the usage for running the GGUF file,
		// the first device is the CPU, and the rest are GPUs.
		Devices []LLaMACppRunDeviceUsage `json:"devices"`
		// Drafter is the estimated result of drafter.
		Drafter *LLaMACppRunEstimate `json:"drafter,omitempty"`
		// Projector is the estimated result of multimodal projector.
		Projector *LLaMACppRunEstimate `json:"projector,omitempty"`
		// Adapters is the estimated result of adapters.
		Adapters []LLaMACppRunEstimate `json:"adapters,omitempty"`
		// MaximumTokensPerSecond represents the maximum tokens per second for running the GGUF file.
		MaximumTokensPerSecond *GGUFTokensPerSecondScalar `json:"maximumTokensPerSecond,omitempty"`
	}

	// LLaMACppRunDeviceUsage represents the usage for running the GGUF file in llama.cpp.
	LLaMACppRunDeviceUsage struct {
		// HandleLayers is the number of layers that the device can handle.
		HandleLayers uint64 `json:"handleLayers"`
		// HandleSWALayers is the number of layers that the device can handle in sliding window attention (SWA),
		// the non SWA layers is `HandleLayers - HandleSWALayers`.
		HandleSWALayers uint64 `json:"handleSWALayers"`
		// HandleLastLayer is the index of the last layer the device can handle,
		// -1 means the device does not handle the last layer.
		HandleLastLayer int `json:"handleLastLayer"`
		// HandleOutputLayer is the flag to indicate whether the device can handle the output layer,
		// true for handle.
		HandleOutputLayer bool `json:"handleOutputLayer"`
		// Remote is the flag to indicate whether the device is remote,
		// true for remote.
		Remote bool `json:"remote"`
		// Position is the relative position of the device,
		// starts from 0.
		//
		// If Remote is true, Position is the position of the remote devices,
		// Otherwise, Position is the position of the device in the local devices.
		Position int `json:"position"`
		// Endpoint is the endpoint of the remote device, empty for local devices.
		Endpoint string `json:"endpoint,omitempty"`
		// Footprint is the memory footprint for bootstrapping.
		Footprint GGUFBytesScalar `json:"footprint"`
		// Parameter is the running parameters that the device processes.
		Parameter LLaMACppParameterUsage `json:"parameter"`
		// Weight is the memory usage of weights that the device loads.
		Weight LLaMACppWeightMemoryUsage `json:"weight"`
		// KVCache is the memory usage of kv that the device caches.
		KVCache LLaMACppKVCacheMemoryUsage `json:"kvCache"`
		// Computation is the memory usage of computation that the device processes.
		Computation LLaMACppComputationMemoryUsage `json:"computation"`
	}

	// LLaMACppParameterUsage represents the parameter usage for running the GGUF file in llama.cpp.
	LLaMACppParameterUsage struct {
		// KVCache is the parameter usage for caching previous KV.
		KVCache GGUFParametersScalar `json:"kvCache"`
		// Input is the parameter usage for input tensors.
		Input GGUFParametersScalar `json:"input"`
		// Compute is the parameter usage for compute tensors.
		Compute GGUFParametersScalar `json:"compute"`
		// ComputeOverridden is the parameter usage for overridden compute tensors.
		ComputeOverridden GGUFParametersScalar `json:"computeOverridden"`
		// Output is the parameter usage for output tensors.
		Output GGUFParametersScalar `json:"output"`
	}

	// LLaMACppWeightMemoryUsage represents the memory usage of loading weights in llama.cpp.
	LLaMACppWeightMemoryUsage struct {
		// Input is the memory usage for loading input tensors.
		Input GGUFBytesScalar `json:"input"`
		// Compute is the memory usage for loading compute tensors.
		Compute GGUFBytesScalar `json:"compute"`
		// ComputeOverridden is the memory usage for loading overridden compute tensors.
		ComputeOverridden GGUFBytesScalar `json:"computeOverridden"`
		// Output is the memory usage for loading output tensors.
		Output GGUFBytesScalar `json:"output"`
	}

	// LLaMACppKVCacheMemoryUsage represents the memory usage of caching previous KV in llama.cpp.
	LLaMACppKVCacheMemoryUsage struct {
		// Key is the memory usage for caching previous keys.
		Key GGUFBytesScalar `json:"key"`
		// Value is the memory usage for caching previous values.
		Value GGUFBytesScalar `json:"value"`
	}

	// LLaMACppComputationMemoryUsage represents the memory usage of computation in llama.cpp.
	LLaMACppComputationMemoryUsage struct {
		// Footprint is the memory footprint for computation.
		Footprint GGUFBytesScalar `json:"footprint"`
		// Input is the memory usage for input.
		Input GGUFBytesScalar `json:"input"`
		// Compute is the memory usage for computation.
		Compute GGUFBytesScalar `json:"graph"`
		// Output is the memory usage for output.
		Output GGUFBytesScalar `json:"output"`
	}
)

// EstimateLLaMACppRun estimates the usages of the GGUF file in llama.cpp.
func (gf *GGUFFile) EstimateLLaMACppRun(opts ...GGUFRunEstimateOption) (e LLaMACppRunEstimate) {
	// Options
	var o _GGUFRunEstimateOptions
	for _, opt := range opts {
		opt(&o)
	}
	switch {
	case o.TensorSplitFraction == nil:
		o.TensorSplitFraction = []float64{1}
		o.MainGPUIndex = 0
	case o.MainGPUIndex < 0 || o.MainGPUIndex >= len(o.TensorSplitFraction):
		panic("main device index must be range of 0 to the length of tensor split fraction")
	}
	if len(o.DeviceMetrics) > 0 {
		for i, j := 0, len(o.DeviceMetrics)-1; i < len(o.TensorSplitFraction)-j; i++ {
			o.DeviceMetrics = append(o.DeviceMetrics, o.DeviceMetrics[j])
		}
		o.DeviceMetrics = o.DeviceMetrics[:len(o.TensorSplitFraction)+1]
	}
	if o.LMCCacheKeyType == nil {
		o.LMCCacheKeyType = ptr.To(GGMLTypeF16)
	}
	if o.LMCCacheValueType == nil {
		o.LMCCacheValueType = ptr.To(GGMLTypeF16)
	}
	if o.LMCOffloadKVCache == nil {
		o.LMCOffloadKVCache = ptr.To(true)
	}
	if o.LMCLogicalBatchSize == nil {
		o.LMCLogicalBatchSize = ptr.To(int32(2048))
	}
	if o.LMCPhysicalBatchSize == nil {
		o.LMCPhysicalBatchSize = ptr.To(int32(512))
	}
	if o.LMCSplitMode >= _LLAMACppSplitModeMax {
		panic("split mode must be less than max")
	}

	// Devices.
	e.Devices = make([]LLaMACppRunDeviceUsage, len(o.TensorSplitFraction)+1)
	for i := range e.Devices {
		e.Devices[i].HandleLastLayer = -1
	}
	for j := range e.Devices[1:] {
		e.Devices[j+1].Remote = j < len(o.RPCServers)
		if e.Devices[j+1].Remote {
			e.Devices[j+1].Position = j
			e.Devices[j+1].Endpoint = o.RPCServers[j]
		} else {
			e.Devices[j+1].Position = j - len(o.RPCServers)
		}
	}

	// Metadata.
	a := gf.Architecture()
	e.Type = a.Type
	e.Architecture = a.Architecture
	e.ClipProjectorType = a.ClipProjectorType
	e.AdapterType = a.AdapterType

	switch a.Type {
	case "model":
		t := gf.Tokenizer()
		gf.estimateLLaMACppRunInModel(&o, &a, &t, &e)
	case "projector":
		// For projector model,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-subcontext.cpp#L56-L98
		if ptr.Deref(o.LMCOffloadLayers, math.MaxUint64) != 0 {
			// Full offload.
			o.LMCOffloadLayers = ptr.To[uint64](math.MaxUint64)
		} else {
			// Zero offload.
			o.LMCOffloadLayers = ptr.To[uint64](0)
		}
		gf.estimateLLaMACppRunInProjector(&o, &a, &e)
	case "adapter":
		gf.estimateLLaMACppRunInAdapter(&o, &a, &e)
	case "imatrix":
		gf.estimateLLaMACppRunInIMatrix(&o, &a, &e)
	}

	return e
}

// llama.cpp runs a host layer's heavy nodes on a device once the physical batch
// reaches this size, see ggml_backend_cuda_device_offload_op.
const _LMCOffloadOpMinBatchSize = 32

// The measured rows. Each constant is a count of embedding-wide rows read from
// one GGML_ALLOCATOR_DEBUG replay of the file named beside it. None of them
// derives from the graph builder, so a change to that family's graph in
// llama.cpp silently invalidates it. Re-measure the family when its graph
// changes, and replace the constant with a derivation when one is found.
const (
	// rwkv7-g1c-13.3b: the rows alive at the peak, a dozen embedding-wide
	// rows and the six-way fused projection.
	_LMCMeasuredRWKV7PeakRows = 19
	// arwkv-qwen-r1-1b5: the qwen FFN rides beside the rwkv rows.
	_LMCMeasuredARWKV7PeakRows = 24
	// v6-Finch-7B: a similar but narrower set than rwkv7.
	_LMCMeasuredRWKV6PeakRows = 15
	// RWKV6QwQ-32B.
	_LMCMeasuredRWKV6Qwen2PeakRows = 20
	// granite-switch-4.1-3b-preview: the switch router keeps three extra rows
	// at the full-offload peak.
	_LMCMeasuredGraniteSwitchRouterRows = 3
	// moondream2 (phi2): the parallel residual holds one more row at both
	// moments.
	_LMCMeasuredPhi2ResidualRows = 1
	// Qwen3-VL-8B: the deepstack embedding rides beside the residual through
	// the whole graph, three rows wide.
	_LMCMeasuredQwen3VLDeepstackRows = 3
	// gemma-3n-E2B: the altup block holds the selected per-layer inputs in
	// nine rows before the attention node.
	_LMCMeasuredGemma3nAltupRows = 9
	// gemma-3n-E2B: the altup input count that stands in when the file
	// carries no altup_predict_coef tensor to read it from.
	_LMCMeasuredGemma3nAltupInputs = 4
	// NVIDIA-Nemotron-Nano-12B-v2 and plamo-2-translate: half of one zx row
	// strands beside the zx row at the recurrent peak, so the share divides
	// the row by this.
	_LMCMeasuredSSMFragmentedZxDivisor = 2
	// OLMoE-1B-7B and granite-3.1-3b-a800m: a host boundary stages four
	// weight and cache slots, the K and V cache, the attention weight, and
	// the gate and up weights, and each frees a slot that strands under the
	// activation stack by at most one activation row. The two FFN slots price
	// as the largest FFN weight.
	_LMCMeasuredStagedFFNSlots = 2
)

// clampInt32 narrows a declared count to the int32 range the run options hold.
// llama.cpp reads the same keys as uint32, so a file it loads declares at most
// 2^32 - 1, and the clamp keeps the estimate at the largest context the options
// can name rather than at a negative one.
func clampInt32(v uint64) int32 {
	return int32(min(v, math.MaxInt32))
}

var (
	// One transformer layer's attention weights, as llama.cpp names them.
	_LMCAttentionWeightRegex = regexp.MustCompile(`.*\.\d+\.attn_(q|k|v|output|qkv|q_a|q_b|kv_a_mqa|kv_b)\.weight`)
	// One transformer layer's feed-forward weights, dense or expert.
	_LMCFeedForwardWeightRegex = regexp.MustCompile(`.*\.\d+\.ffn_(gate|up|down)(_exps|_shexp)?\.weight`)
	// The expert up projection, shaped [n_embd, n_ff_exp, n_expert].
	_LMCExpertUpWeightRegex = regexp.MustCompile(`.*\.\d+\.ffn_up_exps\.weight`)
	// The dense gate projection; its absence marks a gateless MLP.
	_LMCGateWeightRegex = regexp.MustCompile(`.*\.\d+\.ffn_gate\.weight`)
	// The dense up projection; its output width is the activation row.
	_LMCUpWeightRegex = regexp.MustCompile(`.*\.\d+\.ffn_up\.weight`)
	// The compressed KV projection that marks a latent-attention graph.
	_LMCLatentAttentionRegex = regexp.MustCompile(`.*\.\d+\.attn_kv_a_mqa\.weight`)
	// Any transformer-layer weight tensor.
	_LMCLayerWeightRegex = regexp.MustCompile(`.*\.\d+\..*\.weight`)
	// The gemma3n altup prediction coefficients; their first dimension is n_altup.
	_LMCAltupPredictCoefRegex = regexp.MustCompile(`.*\.\d+\.altup_predict_coef\.weight`)
	// The relative attention bias that marks a KQ-biased graph (t5).
	_LMCRelativeBiasWeightRegex = regexp.MustCompile(`.*\.\d+\.attn_rel_b\.weight`)
	// The block index inside a tensor name.
	_LMCBlockIndexRegex = regexp.MustCompile(`\.(\d+)\.`)
	// The weights whose outputs the non-flash attention moment holds.
	_LMCAttentionNodeWeightRegex = regexp.MustCompile(`.*\.\d+\.attn_(norm|q|qkv|q_b)\.weight`)
	// The weights whose outputs the non-flash FFN moment holds.
	_LMCFeedForwardNodeWeightRegex = regexp.MustCompile(`.*\.\d+\.(attn_norm|ffn_norm|ffn_gate|ffn_up)\.weight`)
)

// estimateLLaMACppRecurrentComputeFloor floors a recurrent graph's device
// compute buffer at the rows the allocator holds at once, read from
// GGML_ALLOCATOR_DEBUG replays: rwkv7 keeps a dozen embedding-wide rows and
// its six-way fused projection, rwkv6 a similar but narrower set, and mamba2
// the fused zx projection with two convolution-width rows. Every recurrent
// graph strands two residual rows, and a host boundary stages one layer's
// largest weight.
func estimateLLaMACppRecurrentComputeFloor(
	a *GGUFArchitecture, tfLs GGUFLayerTensorInfos, nTokens, cp uint64, boundary bool,
) uint64 {
	embdRow := GGMLTypeF32.RowSizeOf([]uint64{a.EmbeddingLength, nTokens})
	floor := uint64(0)
	switch a.Architecture {
	case "rwkv7":
		floor = satMul(_LMCMeasuredRWKV7PeakRows, embdRow)
	case "arwkv7":
		floor = satMul(_LMCMeasuredARWKV7PeakRows, embdRow)
	case "rwkv6":
		floor = satMul(_LMCMeasuredRWKV6PeakRows, embdRow)
	case "rwkv6qwen2":
		floor = satMul(_LMCMeasuredRWKV6Qwen2PeakRows, embdRow)
	}
	if a.SSMInnerSize > 0 {
		zx, conv := a.ssmProjectionRows(nTokens)
		floor = max(floor, satAdd(zx,
			satMul(2, conv),    // the two convolution-width rows
			satMul(2, embdRow), // the stranded residual rows
			zx/_LMCMeasuredSSMFragmentedZxDivisor))
	}
	cp = satAdd(max(cp, floor), satMul(2, embdRow)) // every recurrent graph strands two residual rows
	if boundary {
		var w uint64
		for _, l := range tfLs[0].Search(_LMCLayerWeightRegex) {
			w = max(w, l.Bytes())
		}
		satAddTo(&cp, w)
	}
	return cp
}

// _LMCBackendUnholdableArchitectures lists the architectures the CUDA backend
// has no kernels for. llama.cpp assigns every layer of these to the CPU
// whatever the offload asks, then the batch offload path copies each layer's
// weights into the device compute buffer, and the graph allocator holds close
// to the whole model at once. Checked against llama.cpp c841aeeb8; refresh
// this set as llama.cpp gains kernels.
var _LMCBackendUnholdableArchitectures = []string{"nanbeige"}

// searchLastBlock returns the regex's matches for the highest-numbered block
// among the given layers. A per-block layout keeps one block per tf layer, so
// the last layer's matches come back as they are. A prefixed family like t5
// folds every enc block into one tf layer; there a search of the last matching
// layer spans every block, so only the last block's tensors are kept.
func searchLastBlock(tfLs GGUFLayerTensorInfos, re *regexp.Regexp) []GGUFTensorInfo {
	for i := len(tfLs) - 1; i >= 0; i-- {
		matches := tfLs[i].Search(re)
		if len(matches) == 0 {
			continue
		}
		maxBlk, blkOf := -1, make([]int, len(matches))
		for j := range matches {
			blkOf[j] = -1
			if sm := _LMCBlockIndexRegex.FindStringSubmatch(matches[j].Name); sm != nil {
				blkOf[j], _ = strconv.Atoi(sm[1])
			}
			maxBlk = max(maxBlk, blkOf[j])
		}
		out := matches[:0]
		for j := range matches {
			if blkOf[j] == maxBlk {
				out = append(out, matches[j])
			}
		}
		return out
	}
	return nil
}

// estimateLLaMACppFlashComputeMoments sizes the device compute buffer of a
// flash attention graph. The buffer peaks at one of a few moments of a single
// layer: its FLASH_ATTN_EXT node, its FFN block, or, on a hybrid, its
// recurrent block. With boundary set, the device also stages the host layer's
// K and V cache and its largest weights, one layer at a time, so the buffer is
// the same at every partial depth.
// _LMCFlashStagedSlots holds what a host boundary stages on the device for
// one layer: its K and V cache rows, its K and V rows staged a second time,
// and its largest attention and FFN weights. Without a boundary the weight
// slots stay zero.
type _LMCFlashStagedSlots struct {
	boundary            bool
	loadAttnInc         uint64
	stagedKV            uint64
	wAttnSlot           uint64
	wFfnSlot, wFfnSlot2 uint64
}

// strandedUnder is what the staged slots leave stranded under an activation
// stack of the given row: at most one activation row per slot, see
// _LMCMeasuredStagedFFNSlots.
func (s _LMCFlashStagedSlots) strandedUnder(act uint64) uint64 {
	return satAdd(
		min(s.loadAttnInc, act),
		min(s.wAttnSlot, act),
		satMul(_LMCMeasuredStagedFFNSlots, min(s.wFfnSlot, act)),
	)
}

// estimateLLaMACppFlashFFNActivations sizes the widest run of FFN activations
// in one flash attention layer, beside the slots a host boundary stages. It
// also returns the dense hole a mixture strands under its peak, and one
// activation row for the hybrid moment.
func estimateLLaMACppFlashFFNActivations(
	a *GGUFArchitecture, hostLayers, allLayers []IGGUFTensorInfos,
	nTokens, embdRow uint64, slots _LMCFlashStagedSlots, gated bool,
) (acts, strand, lastAct uint64) {
	if a.ExpertCount > 0 || a.ExpertUsedCount > 0 {
		satAddTo(&acts,
			GGMLTypeF32.RowSizeOf([]uint64{uint64(a.ExpertCount), a.EmbeddingLength}), // ffn_gate_input
			GGMLTypeF32.RowSizeOf([]uint64{uint64(a.ExpertCount), nTokens}))           // ffn_moe_logits
		nFFExp := a.ExpertFeedForwardLength
		if nFFExp == 0 {
			// Some files do not declare <arch>.expert_feed_forward_length.
			// Every layer counts: an interleaved mixture's block zero can be
			// dense, and a full offload references only that block here.
			for _, hl := range allLayers {
				for _, l := range hl.Search(_LMCExpertUpWeightRegex) {
					if l.NDimensions > 1 {
						nFFExp = l.Dimensions[1]
						break
					}
				}
			}
		}
		act := GGMLTypeF32.RowSizeOf([]uint64{nFFExp, uint64(a.ExpertUsedCount), nTokens})
		down := GGMLTypeF32.RowSizeOf([]uint64{a.EmbeddingLength, uint64(a.ExpertUsedCount), nTokens}) // ffn_moe_down
		lastAct = act
		stack := satMul(3, act)
		if a.ExpertSharedFeedForwardLength > 0 {
			// The shared expert runs beside the routed ones.
			satAddTo(&stack, satMul(3, GGMLTypeF32.RowSizeOf([]uint64{a.ExpertSharedFeedForwardLength, nTokens})))
		}
		if down > satMul(2, act) {
			// The down projection cannot reuse the hole the gate and up
			// activations free, so all four stages hold slots at once.
			satAddTo(&stack, down)
		}
		if slots.boundary {
			actsPhase := satAdd(stack, slots.strandedUnder(act))
			downMoment := satAdd(act, // the swiglu product
				slots.wFfnSlot,  // the staged expert weight
				slots.wAttnSlot, // the staged attention weight
				down,            // ffn_moe_down
				slots.stagedKV)  // the host layer's K and V rows
			satAddTo(&acts, max(actsPhase, downMoment))
		} else {
			satAddTo(&acts, stack)
		}
		// A mixture whose graph also holds dense blocks frees a dense-sized
		// hole between layers. When that hole is smaller than the mixture's
		// own activations, the live residual fragments it and the peak keeps
		// it as dead space.
		denseFF := uint64(0)
		if len(a.FeedForwardLength) > 0 {
			denseFF = a.FeedForwardLength[0]
		}
		if denseFF > 0 && denseFF != nFFExp {
			for _, hl := range hostLayers {
				if len(hl.Search(_LMCExpertUpWeightRegex)) == 0 {
					strand = satMul(3, GGMLTypeF32.RowSizeOf([]uint64{denseFF, nTokens}))
					break
				}
			}
		}
	} else {
		var nFFMeta uint64
		for _, v := range a.FeedForwardLength {
			nFFMeta = max(nFFMeta, v)
		}
		nFF := nFFMeta
		for _, tl := range allLayers {
			for _, l := range tl.Search(_LMCUpWeightRegex) {
				nFF = max(nFF, l.Dimensions[l.NDimensions-1])
			}
		}
		act := GGMLTypeF32.RowSizeOf([]uint64{nFF, nTokens})
		actStack := satAdd(act, embdRow) // a gateless MLP: the activation reuses the up slot, the down output rides beside it
		switch {
		case gated:
			actStack = satMul(3, act) // gate, up and the GLU product hold rows at once
		case nFFMeta > 0 && nFF >= satMul(2, nFFMeta):
			actStack = satAdd(act, act/2, embdRow) // fused GLU: the product holds half a row beside the up row
		}
		lastAct = act
		if slots.boundary {
			actsPhase := satAdd(actStack, slots.strandedUnder(act))
			downMoment := satAdd(act, // the up activation
				slots.wFfnSlot,  // the staged FFN weight
				slots.wAttnSlot, // the staged attention weight
				embdRow,         // ffn_out
				slots.stagedKV)  // the host layer's K and V rows
			if !gated {
				// Only the small down output follows, so the freed up-weight
				// hole strands under the peak.
				satAddTo(&downMoment, slots.wFfnSlot2)
			}
			satAddTo(&acts, max(actsPhase, downMoment))
		} else {
			satAddTo(&acts, actStack)
		}
	}
	return acts, strand, lastAct
}

func estimateLLaMACppFlashComputeMoments(
	o *_GGUFRunEstimateOptions, a *GGUFArchitecture,
	hostLayers, allLayers []IGGUFTensorInfos,
	nKV, nTokens, loadAttnInc uint64,
	boundary, gated bool,
) (attnInc, ffnInc uint64) {
	// One layer's working set around the attention node.
	embdRow := GGMLTypeF32.RowSizeOf([]uint64{a.EmbeddingLength, nTokens})
	attnQ := GGMLTypeF32.RowSizeOf([]uint64{satMul(uint64(a.AttentionKeyLength), a.AttentionHeadCount), nTokens})
	attnK := GGMLTypeF32.RowSizeOf([]uint64{satMul(uint64(a.AttentionKeyLength), a.AttentionHeadCountKV), nTokens})
	attnV := GGMLTypeF32.RowSizeOf([]uint64{satMul(uint64(a.AttentionValueLength), a.AttentionHeadCountKV), nTokens})
	kqMask := GGMLTypeF16.RowSizeOf([]uint64{nKV, nTokens})
	if a.AttentionSlidingWindow > 0 {
		// A sliding-window graph builds a windowed mask next to the full one.
		kqMask = satMul(kqMask, 2)
	}

	// A latent-attention graph decompresses K and V through low-rank rows that
	// ride beside every moment.
	archRows := uint64(0)
	for _, tl := range allLayers {
		if len(tl.Search(_LMCLatentAttentionRegex)) != 0 {
			archRows = satMul(2, embdRow)
			break
		}
	}

	// The largest weights of any host layer, staged on the device as split
	// inputs, one layer at a time. Every host layer counts: a mixture with
	// leading dense blocks keeps its expert tensors past block zero.
	slots := _LMCFlashStagedSlots{boundary: boundary, loadAttnInc: loadAttnInc, stagedKV: satAdd(attnK, attnV)}
	if a.buildsMemorylessGraph() {
		// A memoryless graph has no cache tensors to stage; only weights cross.
		slots.stagedKV = 0
	}
	if boundary {
		for _, hl := range hostLayers {
			for _, l := range hl.Search(_LMCAttentionWeightRegex) {
				slots.wAttnSlot = max(slots.wAttnSlot, l.Bytes())
			}
			for _, l := range hl.Search(_LMCFeedForwardWeightRegex) {
				if b := l.Bytes(); b > slots.wFfnSlot {
					slots.wFfnSlot, slots.wFfnSlot2 = b, slots.wFfnSlot
				} else {
					slots.wFfnSlot2 = max(slots.wFfnSlot2, b)
				}
			}
		}
	}

	// The FLASH_ATTN_EXT allocation. On CUDA and ROCm it is the f32 output plus
	// room to convert one layer's K and V to f16 when the cache is quantized,
	// see ggml_cuda_flash_attn_ext_get_alloc_size.
	faAlloc := GGMLTypeF32.RowSizeOf([]uint64{satMul(uint64(a.AttentionValueLength), a.AttentionHeadCount), nTokens})
	if *o.LMCCacheKeyType != GGMLTypeF16 {
		satAddTo(&faAlloc, GGMLTypeF16.RowSizeOf([]uint64{uint64(a.AttentionKeyLength), nKV, a.AttentionHeadCountKV}))
	}
	if *o.LMCCacheValueType != GGMLTypeF16 {
		satAddTo(&faAlloc, GGMLTypeF16.RowSizeOf([]uint64{uint64(a.AttentionValueLength), nKV, a.AttentionHeadCountKV}))
	}

	// The attention moment: the rows alive at the FLASH_ATTN_EXT node.
	attnInc = satAdd(archRows,
		embdRow, // l_out, the residual
		embdRow, // the norm output
		embdRow, // attn_out
		attnQ,   // Qcur
		attnK,   // Kcur
		attnV,   // Vcur
		kqMask,
		faAlloc)
	if boundary {
		satAddTo(&attnInc, loadAttnInc, // the host layer's K and V cache
			slots.wAttnSlot, // its largest attention weight
			slots.stagedKV)  // its K and V rows, staged a second time to cross the boundary
	}

	// The FFN moment: the slots the attention node stranded, the mask, the
	// FFN input, and the widest run of FFN activations.
	ffnInc = satAdd(archRows,
		embdRow, // l_out, the residual
		attnQ,   // the stranded Qcur slot
		embdRow, // ffn_inp
		embdRow, // the stranded norm slot
		embdRow, // the stranded attn_out slot
		kqMask)
	acts, strand, lastAct := estimateLLaMACppFlashFFNActivations(
		a, hostLayers, allLayers, nTokens, embdRow, slots, gated)
	satAddTo(&ffnInc, acts)
	strand = min(strand, faAlloc)
	satAddTo(&attnInc, strand)
	if boundary {
		satAddTo(&ffnInc, strand)
	}
	attnMeasured, ffnMeasured, ssmMeasured := estimateLLaMACppMeasuredFamilyRows(a, embdRow, lastAct, slots)
	satAddTo(&attnInc, attnMeasured)
	satAddTo(&ffnInc, ffnMeasured)
	if a.AttentionSlidingWindow > 0 {
		// An interleaved graph keeps the global layer's FLASH_ATTN_EXT scratch
		// alive under the windowed layer's FFN peak.
		satAddTo(&ffnInc, faAlloc)
	}
	// A hybrid's recurrent blocks hold their own moment: the fused zx
	// projection, two convolution-width rows, the residuals and a
	// fragmentation share, sized from the mamba2 graph.
	if a.SSMInnerSize > 0 {
		zx, conv := a.ssmProjectionRows(nTokens)
		ssm := satAdd(zx,
			satMul(2, conv),    // the two convolution-width rows
			satMul(4, embdRow), // the residual rows the block holds
			zx/_LMCMeasuredSSMFragmentedZxDivisor,
			kqMask,
			ssmMeasured)
		if boundary {
			satAddTo(&ssm, loadAttnInc, slots.wAttnSlot)
		}
		ffnInc = max(ffnInc, ssm)
	}
	return attnInc, ffnInc
}

// estimateLLaMACppMeasuredFamilyRows adds what one replay of one file showed
// beyond the derived moments, for the families that carry such a constant.
// See the measured rows above for what each one is and where it came from.
func estimateLLaMACppMeasuredFamilyRows(
	a *GGUFArchitecture, embdRow, lastAct uint64, slots _LMCFlashStagedSlots,
) (attnInc, ffnInc, ssmInc uint64) {
	switch a.Architecture {
	case "qwen3vl", "qwen3vlmoe":
		// The deepstack embedding rides beside the residual through the
		// whole graph, at both moments.
		attnInc = satMul(_LMCMeasuredQwen3VLDeepstackRows, embdRow)
		ffnInc = satMul(_LMCMeasuredQwen3VLDeepstackRows, embdRow)
	case "plamo2", "nemotron_h":
		// These blocks hold the ssm and FFN working sets together.
		ssmInc = satAdd(lastAct, embdRow)
	case "graniteswitch":
		ffnInc = satMul(_LMCMeasuredGraniteSwitchRouterRows, embdRow)
	case "mistral4":
		// Mistral-Small-4: two staged expert tensors overlap at a host boundary.
		if slots.boundary {
			ffnInc = slots.wFfnSlot2
		}
	case "nemotron_h_moe":
		// Nemotron-3.5-Lightning: the copies of two host layers' expert
		// tensors overlap at a host boundary.
		if slots.boundary {
			ffnInc = satAdd(slots.wFfnSlot, slots.wFfnSlot2)
		}
	case "phi2":
		attnInc = satMul(_LMCMeasuredPhi2ResidualRows, embdRow)
		ffnInc = satMul(_LMCMeasuredPhi2ResidualRows, embdRow)
	}
	return attnInc, ffnInc, ssmInc
}

// estimateLLaMACppGemma3nAltupMoment sizes the moment before the attention
// node of a gemma3n layer, where the altup block holds the selected per-layer
// inputs, one [n_embd, n_altup] row per altup projection, two masks, and at a
// host boundary the staged cache and FFN weight. Measured on gemma-3n-E2B.
func estimateLLaMACppGemma3nAltupMoment(
	a *GGUFArchitecture, ipLs, tfLs GGUFLayerTensorInfos,
	nKV, nTokens, loadAttnInc uint64, boundary bool,
) uint64 {
	embdRow := GGMLTypeF32.RowSizeOf([]uint64{a.EmbeddingLength, nTokens})
	am := satMul(_LMCMeasuredGemma3nAltupRows, embdRow)
	if l, ok := ipLs.Get("per_layer_model_proj.weight"); ok {
		satAddTo(&am, satMul(2, GGMLTypeF32.RowSizeOf([]uint64{l.Dimensions[l.NDimensions-1], nTokens})))
	}
	var nAltup uint64
	for _, l := range tfLs[0].Search(_LMCAltupPredictCoefRegex) {
		nAltup = l.Dimensions[0]
	}
	if nAltup == 0 {
		nAltup = _LMCMeasuredGemma3nAltupInputs
	}
	satAddTo(&am,
		satMul(4, nAltup, embdRow),
		satMul(2, GGMLTypeF16.RowSizeOf([]uint64{nKV, nTokens})),
	)
	if boundary {
		var wFfn uint64
		for _, l := range tfLs[0].Search(_LMCFeedForwardWeightRegex) {
			wFfn = max(wFfn, l.Bytes())
		}
		satAddTo(&am, loadAttnInc, wFfn)
	}
	return am
}

// estimateLLaMACppRunInModel estimates the usages of the GGUF file for model,
// including the usages of footprint, weight, KV cache, and computation.
func (gf *GGUFFile) estimateLLaMACppRunInModel(o *_GGUFRunEstimateOptions, a *GGUFArchitecture, t *GGUFTokenizer, e *LLaMACppRunEstimate) {
	ls := gf.Layers()
	ioLs, tfLs, _ := ls.Cut([]string{
		"position_*",
		"token_*",
		"cls.*",
		"output.*",
		"output_*",
		"rope_factors_*",
	})
	ipLs, opLs, _ := ioLs.Cut([]string{
		"position_*",
		"token_*",
	})

	if a.BlockCount == 0 {
		a.BlockCount = uint64(len(tfLs))
	}

	// Using sliding window attention.
	usingSWA := a.usesSlidingWindowAttention() && !o.LMCFullSizeSWACache

	// Full offload: nLoadLayers == 0 && isOffloadOutputLayer
	// Zero offload: nOffloadLayers == 0
	// Partial offload: !Full offload && !Zero offload
	var (
		nOffloadLayers       uint64
		nActualOffloadLayers uint64
		nLoadLayers          = a.BlockCount
		idxOutputDevice      int

		fullOffload, zeroOffload bool
		// Whether the output layer sits on an offload device. llama.cpp counts it
		// inside n_gpu_layers and fills from the end, so it is offloaded before
		// any block is, not after all of them.
		isOffloadOutputLayer bool

		// The device that holds each layer, as e.Devices is indexed:
		// 0 for the host, 1+N for the N-th offload device.
		// Bounded so a hostile block_count cannot size the allocation; the layers beyond
		// the bound fall back to the host device, see maxSaneBlockCount.
		layerDevices = make([]int, min(a.BlockCount, maxSaneBlockCount))
	)
	{
		switch v := o.LMCOffloadLayers; {
		case v == nil:
			o.LMCOffloadLayers = ptr.To(a.BlockCount + 1)
			nOffloadLayers = a.BlockCount
			isOffloadOutputLayer = true
		case *v != 0:
			// i_gpu_start = max(n_layer_all + 1 - n_gpu_layers, 0), so the count
			// spans the blocks plus the output layer and the output is the first
			// thing to land on the card. --gpu-layers 28 on a 28 block model puts
			// blocks 1..27 and the output on the device and leaves block 0 on the
			// host, which llama.cpp reports as "offloaded 28/29 layers".
			isOffloadOutputLayer = true
			nOffloadLayers = min(*v-1, a.BlockCount)
		}
		nActualOffloadLayers = nOffloadLayers
		if isOffloadOutputLayer {
			nActualOffloadLayers += 1
		}
		nLoadLayers -= nOffloadLayers

		fullOffload = nLoadLayers == 0 && isOffloadOutputLayer
		zeroOffload = nOffloadLayers == 0

		e.FullOffloaded = fullOffload
		e.OffloadLayers = nOffloadLayers

		for i, j, offloadStart := uint64(0), 0, a.BlockCount-nOffloadLayers; i < a.BlockCount; i++ {
			switch {
			case i < nLoadLayers:
				e.Devices[0].HandleLayers += 1
				e.Devices[0].HandleLastLayer = int(i)
				if usingSWA && a.isSWALayer(i) {
					e.Devices[0].HandleSWALayers += 1
				}
			case i >= offloadStart:
				x := float64(i-offloadStart) / float64(nActualOffloadLayers)
				j = slicex.UpperBound(o.TensorSplitFraction, x)
				if i < uint64(len(layerDevices)) {
					layerDevices[i] = j + 1
				}
				e.Devices[j+1].HandleLayers += 1
				e.Devices[j+1].HandleLastLayer = int(i)
				if usingSWA && a.isSWALayer(i) {
					e.Devices[j+1].HandleSWALayers += 1
				}
				if isOffloadOutputLayer && i == a.BlockCount-1 {
					idxOutputDevice = j + 1
				}
			}
		}

		// An offload that reaches the output layer but no block leaves the loop
		// above with nothing to key off, so name the first offload device here.
		if isOffloadOutputLayer && idxOutputDevice == 0 && len(e.Devices) > 1 {
			idxOutputDevice = 1
		}
		e.Devices[idxOutputDevice].HandleOutputLayer = true
	}

	// Flash attention.
	{
		// Grok is not compatible with flash attention,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L4522-L4525
		if a.Architecture == "grok" {
			o.FlashAttention = false
		}
		// Fallback to FP16 if the value type is quantized when disabling flash attention,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L4585-L4594
		if o.LMCCacheValueType.IsQuantized() && !o.FlashAttention {
			o.LMCCacheValueType = ptr.To(GGMLTypeF16)
		}

		e.FlashAttention = o.FlashAttention
	}

	// Decision, see common_get_decision_type in llama.cpp's common/common.cpp:
	// a string-typed "<arch>.decision.type" metadata marks a decision model
	// serving "POST /v1/systemone". The detection is presence-only and
	// independent of the attention direction: causal decision models read
	// logits, non-causal ones read embeddings.
	{
		v, found := gf.Header.MetadataKV.Get(a.Architecture + ".decision.type")
		e.Decision = found && v.ValueType == GGUFMetadataValueTypeString
	}

	// Embedding.
	if !a.AttentionCausal {
		ropeFrequencyBase := ptr.Deref(o.LMCRoPEFrequencyBase, a.RoPEFrequencyBase)
		ropeFrequencyScale := ptr.Deref(o.LMCRoPEFrequencyScale, a.RoPEFrequencyScale)
		ropeScalingType := ptr.Deref(o.LMCRoPEScalingType, a.RoPEScalingType)
		ropeScalingOriginalContextSize := ptr.Deref(o.LMCRoPEScalingOriginalContextSize, clampInt32(a.RoPEScalingOriginalContextLength))
		isRoPECustomized := ropeFrequencyBase != a.RoPEFrequencyBase ||
			ropeFrequencyScale != a.RoPEFrequencyScale ||
			ropeScalingType != a.RoPEScalingType ||
			(ropeScalingType == "yarn" && ropeScalingOriginalContextSize != clampInt32(a.RoPEScalingOriginalContextLength))

		e.EmbeddingOnly = true
		o.LMCContextSize = ptr.To(ptr.Deref(o.LMCContextSize, clampInt32(a.MaximumContextLength)))
		// Cap the context size to the training context size.
		if !isRoPECustomized {
			o.LMCContextSize = ptr.To(min(clampInt32(a.MaximumContextLength), *o.LMCContextSize))
		}
		// The batch sizes stay as configured: llama.cpp encodes in n_ubatch
		// slices whatever the context is, and sched_reserve prices the worst
		// graph over min(n_ctx, n_ubatch) tokens, see
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L769-L783
		// Reranking is outranked by a declared decision head: general backbones
		// (e.g. modern-bert) carry classifier tensors and rank pooling while
		// serving decisions.
		if !e.Decision {
			if _, found := gf.TensorInfos.Index([]string{"cls.bias", "cls.weight"}); found > 0 {
				e.Reranking = true
			}
			if !e.Reranking && a.PoolingType == 4 { // 0: None, 1: Mean, 2: Cls, 3: Last, 4: Rank
				e.Reranking = true
			}
		}
	}

	// Distributable,
	// fix by https://github.com/ggml-org/llama.cpp/pull/11047.
	e.Distributable = true

	// Init hyperparameters,
	// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-graph.cpp#L1761-L1812
	var (
		nContext uint64
		nTokens  uint64
		nBatch   uint64
		nOutputs uint64
		nSeq     uint64
		nKV      uint64
	)
	{
		nContext = a.MaximumContextLength
		if o.LMCContextSize != nil {
			nContext = uint64(*o.LMCContextSize)
		}
		if o.LMCInMaxContextSize {
			nContext = min(nContext, a.MaximumContextLength)
		}
		// Clamp the context length to math.MaxInt32 before GGMLPadding, so a
		// garbage value cannot wrap the padding to below 256 and collapse the
		// whole causal estimate. math.MaxInt32 matches clampInt32, which the
		// embedding-only path already uses, and GGMLPadding(math.MaxInt32, 256)
		// cannot wrap uint64.
		if nContext > math.MaxInt32 {
			nContext = math.MaxInt32
		}
		// Resolve the batches against the context: a causal model's logical
		// batch cannot exceed the context, and the physical batch follows the
		// logical one, see
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L319-L321.
		// llama.cpp deleted the 32-token floor it kept for GGML_KQ_MASK_PAD
		// (ggml PR #17910), so the batch sizes stay as given beyond it.
		if a.AttentionCausal && *o.LMCLogicalBatchSize > clampInt32(nContext) {
			o.LMCLogicalBatchSize = ptr.To(clampInt32(nContext))
		}
		o.LMCPhysicalBatchSize = ptr.To(min(*o.LMCPhysicalBatchSize, *o.LMCLogicalBatchSize))

		// Batch size.
		e.LogicalBatchSize = *o.LMCLogicalBatchSize
		e.PhysicalBatchSize = *o.LMCPhysicalBatchSize

		// Padding context size,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L394-L401.
		nContext = GGMLPadding(nContext, 256)

		// Correct token size,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L1051-L1067
		nTokens = min(nContext, uint64(*o.LMCPhysicalBatchSize))
		nBatch = nTokens
		nOutputs = nTokens
		nSeq = uint64(ptr.Deref(o.ParallelSize, 1))
		nKV = nContext
		if a.buildsMemorylessGraph() {
			// A memoryless graph attends over the ubatch only: there is no KV
			// cache, and build_attn_inp_no_cache sizes the attention mask rows
			// as GGML_PAD(n_tokens, 256), padded like the KV cache, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-graph.cpp#L3384-L3386.
			// A memoryless SWA graph would build a second [n_kv, n_tokens] mask
			// beside this one (self_attn_mask_swa), see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-graph.cpp#L3388-L3394;
			// no memoryless family declares a sliding window today, so the
			// estimator charges the one mask.
			nKV = GGMLPadding(nTokens, 256)
		}

		e.ContextSize = nContext
	}

	// Footprint.
	{
		// Bootstrap.
		e.Devices[0].Footprint = GGUFBytesScalar(5*1024*1024) /* model load */ + (gf.Size - gf.ModelSize) /* metadata */

		// Tokens,
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama.cpp#L354-L358
		fp := t.TokensLength * (4 /* token type */ + 4 /* token score*/)
		if t.Model == "gpt2" {
			fp += t.MergesLength * (48 /* key type */ + 56 /* value type */)
		}
		fp += t.TokensLength * (32 /* id to token vector */ + (24 + 32) /* token to id map*/)
		e.Devices[0].Footprint += GGUFBytesScalar(fp)

		// Output buffer,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L2654-L2813
		//
		// This is host memory whatever the offload. llama_context::output_reserve
		// allocates it from ggml_backend_cpu_buffer_type, or from the output
		// device's *host* buffer type when it has one, which is pinned system
		// memory chosen "for faster transfer to system memory" rather than VRAM:
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L2732-L2739
		// (llama_context::output_reserve, the buf_output allocation).
		// Charging it to the output device instead reported ~700 MiB of VRAM that
		// no card ever holds, which is enough to reject a model that fits.
		ob := satMul(a.EmbeddingLength, nOutputs, 4) /* float32 size */
		if a.AttentionCausal {
			satAddTo(&ob, satMul(a.VocabularyLength, nOutputs, 4)) /* float32 size */
		}
		// A speculator head scores every position it proposes, so llama.cpp reserves
		// the full vocabulary by batch tensor on the device that holds the head. The
		// host placement above is correct only for a decoder reserved with
		// n_outputs = 1, which is every other architecture.
		if fullOffload && a.emitsLogitsAtEveryPosition() {
			satAddTo(&e.Devices[idxOutputDevice].Footprint, GGUFBytesScalar(ob))
		} else {
			satAddTo(&e.Devices[0].Footprint, GGUFBytesScalar(ob))
		}
	}

	// Weight & Parameter.
	{
		filter := func(idx int) GGUFTensorInfoFilter {
			if len(o.OverriddenTensors) == 0 {
				return nil
			}
			return func(name string) bool {
				for _, ot := range o.OverriddenTensors {
					bt, bi := ot.ParseBufferType()
					switch {
					case bt == GGUFRunOverriddenTensorBufferTypeUnknown:
						continue
					case bt == GGUFRunOverriddenTensorBufferTypeCPU && idx == 0:
						continue
					case bt == GGUFRunOverriddenTensorBufferTypeGPU &&
						(e.Devices[idx].Remote || anyx.Number[int](bi)+1 != idx):
						continue
					case bt == GGUFRunOverriddenTensorBufferTypeRPC &&
						(!e.Devices[idx].Remote || e.Devices[idx].Endpoint != bi):
						continue
					}
					if ot.PatternRegex.MatchString(name) {
						return false
					}
				}
				return true
			}
		}

		// If overridden tensors are provided,
		// we need to search the tensors of the overridden pattern,
		// and place them in the correct device.
		if len(o.OverriddenTensors) != 0 {
			for _, ot := range o.OverriddenTensors {
				bt, bi := ot.ParseBufferType()
				if bt == GGUFRunOverriddenTensorBufferTypeUnknown {
					continue
				}
				var sls GGUFTensorInfos = ls.Search(ot.PatternRegex)
				if len(sls) == 0 {
					continue
				}
				switch bt {
				case GGUFRunOverriddenTensorBufferTypeCPU:
					e.Devices[0].Weight.ComputeOverridden += GGUFBytesScalar(sls.Bytes())
					e.Devices[0].Parameter.ComputeOverridden += GGUFParametersScalar(sls.Elements())
				case GGUFRunOverriddenTensorBufferTypeGPU:
					idx := anyx.Number[int](bi) + 1
					e.Devices[idx].Weight.ComputeOverridden += GGUFBytesScalar(sls.Bytes())
					e.Devices[idx].Parameter.ComputeOverridden += GGUFParametersScalar(sls.Elements())
				default:
					for i, d := range e.Devices[1:] {
						if d.Endpoint == bi {
							e.Devices[i+1].Weight.ComputeOverridden += GGUFBytesScalar(sls.Bytes())
							e.Devices[i+1].Parameter.ComputeOverridden += GGUFParametersScalar(sls.Elements())
							break
						}
					}
				}
			}
		}

		// Compute.
		for i, j, offloadStart := 0, 0, len(tfLs)-int(nOffloadLayers); i < len(tfLs); i++ {
			idx := 0
			if i >= offloadStart {
				x := float64(i-offloadStart) / float64(nActualOffloadLayers)
				j = slicex.UpperBound(o.TensorSplitFraction, x)
				idx = j + 1
			}
			f := filter(idx)
			e.Devices[idx].Weight.Compute += GGUFBytesScalar(tfLs[i].Bytes(f))
			e.Devices[idx].Parameter.Compute += GGUFParametersScalar(tfLs[i].Elements(f))
		}

		// IO,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L1949-L1974
		e.Devices[0].Weight.Input = GGUFBytesScalar(ipLs.Bytes())
		e.Devices[0].Parameter.Input = GGUFParametersScalar(ipLs.Elements())
		var (
			wg GGUFBytesScalar
			ps GGUFParametersScalar
		)
		if _, ok := opLs.Get("output.weight"); ok {
			wg = GGUFBytesScalar(opLs.Bytes())
			ps = GGUFParametersScalar(opLs.Elements())
		} else {
			wg = GGUFBytesScalar(opLs.Bytes()) + e.Devices[0].Weight.Input /* duplicate the input layer */
			ps = GGUFParametersScalar(opLs.Elements() + ipLs.Elements())
		}
		e.Devices[0].Weight.Output = wg
		if idxOutputDevice != 0 {
			e.Devices[idxOutputDevice].Weight.Output = wg
			e.Devices[idxOutputDevice].Parameter.Output = ps
		} else {
			e.Devices[0].Parameter.Output = ps
		}
	}

	// KV cache.
	if a.AttentionCausal {
		// Recurrent state per layer, context independent,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-hparams.cpp#L208-L274
		var r, s uint64
		switch {
		case a.RWKVHeadSize > 0:
			r = satMul(uint64(a.RWKVTokenShiftCount), a.EmbeddingLength)
			s = satMul(uint64(a.RWKVHeadSize), a.EmbeddingLength)
		case a.ShortConvLCache > 0:
			r = satMul(uint64(a.ShortConvLCache)-1, a.EmbeddingLength)
		case a.KDAHeadDim > 0:
			dConv := uint64(3)
			if a.SSMConvolutionKernel > 0 {
				dConv = uint64(a.SSMConvolutionKernel)
			}
			r = satMul(3, dConv-1, a.AttentionHeadCount, uint64(a.KDAHeadDim))
			s = satMul(uint64(a.KDAHeadDim), uint64(a.KDAHeadDim), a.AttentionHeadCount)
		default:
			r = a.ssmConvolutionStateSize()
			s = satMul(uint64(a.SSMStateSize), uint64(a.SSMInnerSize))
		}
		rps, sps := satMul(r, nSeq), satMul(s, nSeq)
		rrs, srs := GGMLTypeF32.RowSizeOf([]uint64{rps}), GGMLTypeF32.RowSizeOf([]uint64{sps})

		// Attention KV width per layer,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-hparams.cpp#L140-L166
		akl, avl := uint64(a.AttentionKeyLength), uint64(a.AttentionValueLength)
		if a.AttentionKeyLengthMLA > 0 && a.AttentionValueLengthMLA > 0 {
			akl, avl = uint64(a.AttentionKeyLengthMLA), uint64(a.AttentionValueLengthMLA)
		}
		headsKVOfLayer := func(i uint64) uint64 {
			if i < uint64(len(a.AttentionHeadCountKVs)) {
				return a.AttentionHeadCountKVs[i]
			}
			return a.AttentionHeadCountKV
		}

		// The sliding window layers may size their heads separately (Gemma 4).
		swaAkl, swaAvl := akl, avl
		if a.AttentionKeyLengthSWA > 0 {
			swaAkl = uint64(a.AttentionKeyLengthSWA)
		}
		if a.AttentionValueLengthSWA > 0 {
			swaAvl = uint64(a.AttentionValueLengthSWA)
		}

		// Sliding window attention size,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-kv-cache-iswa.cpp#L71-L81.
		//
		// The estimator models the unified cache: llama.cpp's kv_unified
		// defaults false, and the non-unified case differs only in the
		// per-stream ubatch term.
		swas := GGMLPadding(min(nKV, satAdd(satMul(a.AttentionSlidingWindow, nSeq), uint64(*o.LMCPhysicalBatchSize))), 256)

		// The main context cache holds the trunk layers for every family that
		// bounds its caches to the trunk: the generic dense-branch filter and the
		// explicit DSA, DSV4, GLM5-NEXT, and hybrid branches, with n_layer() the
		// trunk count,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3586-L3594
		// (the dense default filter) and its L3117-L3151 (GLM_DSA, DEEPSEEK32),
		// L3196-L3215 (GLM5_NEXT), L3304-L3341 (DOTS3NOTE, HY_V4_FLASH), and
		// L3356-L3381 (DEEPSEEK4/41),
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-kv-cache-dsv4.cpp#L966-L968,
		// and
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-hparams.cpp#L362-L364.
		// The nemotrons drop the NextN layer without a bound: their filter keys on
		// n_ff alone, and the MTP block's dense attention and MoE sides leave it in
		// neither cache,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3475-L3483
		// and https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/models/nemotron-h.cpp#L13-L18.
		// The families with no bound anywhere keep the charge: the graniteswitch
		// router layer repurposes n_layer_nextn for a layer the trunk attends, the
		// all-true-filter hybrids keep every layer, the hybrid default filters
		// split by recurrence alone over every layer, and the HY_V4 non-flash
		// caches filter nothing,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/models/granite-switch.cpp#L57-L67,
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3472-L3474,
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-memory-hybrid.cpp#L49-L67,
		// and https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3262-L3303.
		// A file that is entirely NextN layers has an empty trunk: the dense
		// default branch guards its filter with n_layer() > 0 and keeps every
		// layer, while the trunk-bounded branches above filter unconditionally
		// and cache nothing,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3586-L3594
		// (the guard) against
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3483-L3488
		// and its L3144-L3151 (the unbounded filters).
		// No MTP-context reservation: the draft cache exists only under speculative
		// decoding and sizes its layer from the SWA arm,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-kv-cache-iswa.cpp#L68-L81,
		// so the estimator models the spec-off default and under-reserves for a
		// speculative user.
		trunkBoundedCache := a.interleavesAttention() ||
			slices.Contains([]string{
				// The Qwen-hybrid branch and the DSA families: their filters bind
				// unconditionally, whatever the trunk.
				"step35",
				"hy-v3",
				"glm-dsa",
				"mimo2",
				"deepseek32",
				// The explicit trunk-bounding cases.
				"glm5-next",
				"dots3note",
				"hy_v4_flash",
				"deepseek4",
				"nemotron_h",
				"nemotron_h_moe",
			}, a.Architecture)
		nextNWithoutKV := a.NextNPredictLayers > 0 &&
			// A count beyond the block count wraps n_layer() huge, so every layer
			// stays cached; the parse guard refuses such a file, and this only
			// serves a post-parse mutation.
			uint64(a.NextNPredictLayers) <= a.BlockCount &&
			(trunkBoundedCache || a.BlockCount > uint64(a.NextNPredictLayers)) &&
			!slices.Contains([]string{
				// The router layer and the all-true-filter hybrids.
				"graniteswitch",
				"falcon-h1",
				"inkling2",
				"inkling2_loop",
				"zaya1",
				// The hybrid default-filter families and the HY_V4 non-flash,
				// which bound no cache to the trunk, and MOSHI, which builds its
				// window cache with no layer filter at all,
				// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3241-L3260.
				"jamba",
				"plamo2",
				"granitehybrid",
				"lfm2",
				"lfm2moe",
				"lfm3",
				"metis16",
				"kimi-linear",
				"kimi-k3",
				"bailingmoe3",
				"raon1",
				"hy_v4",
				"moshi",
			}, a.Architecture)

		charge := func(device int, key, value, parameter uint64) {
			satAddTo(&e.Devices[device].KVCache.Key, GGUFBytesScalar(key))
			satAddTo(&e.Devices[device].KVCache.Value, GGUFBytesScalar(value))
			satAddTo(&e.Devices[device].Parameter.KVCache, GGUFParametersScalar(parameter))
		}
		for i := uint64(0); i < a.BlockCount; i++ {
			if a.AttentionKVFromStartLayerCount > 0 && i >= uint64(a.AttentionKVFromStartLayerCount) {
				// The layer reuses the cache of a leading layer (Gemma3n/Gemma4),
				// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3576-L3580
				continue
			}
			if nextNWithoutKV && i+uint64(a.NextNPredictLayers) >= a.BlockCount {
				continue
			}
			device := 0
			if i < uint64(len(layerDevices)) {
				device = layerDevices[i]
			}
			if device > 0 && !*o.LMCOffloadKVCache {
				// The host holds the cache of every offloaded layer without KV offloading.
				device = 0
			}
			fullAttention, recurrent := a.memoryKindOfLayer(i)
			if recurrent {
				charge(device, rrs, srs, satAdd(rrs, srs))
			}
			if !fullAttention {
				continue
			}
			kGQA, vGQA := satMul(akl, headsKVOfLayer(i)), satMul(avl, headsKVOfLayer(i))
			n := nKV
			if usingSWA && a.isSWALayer(i) {
				kGQA, vGQA = satMul(swaAkl, headsKVOfLayer(i)), satMul(swaAvl, headsKVOfLayer(i))
				n = swas
			}
			if kGQA == 0 && vGQA == 0 {
				// Attention-free layer, a Deci-style dummy block.
				continue
			}
			kps, vps := satMul(kGQA, n), satMul(vGQA, n)
			charge(device,
				o.LMCCacheKeyType.RowSizeOf([]uint64{kps}),
				o.LMCCacheValueType.RowSizeOf([]uint64{vps}),
				satAdd(kps, vps))
		}
	}

	// Computation.
	{
		// See https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L2937-L2940
		maxNodes := max(1024, uint64(8*len(gf.TensorInfos)))

		// Bootstrap, compute metadata.
		cm := GGMLTensorOverhead()*maxNodes + GGMLComputationGraphOverhead(maxNodes, false)
		e.Devices[0].Computation.Footprint = GGUFBytesScalar(cm)

		// Scheduler overhead,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L752-L767
		e.Devices[0].Computation.Footprint += GGUFBytesScalar(4 * 1024 * 1024)

		// GGML context,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model-loader.cpp#L1221-L1250.
		// One context per buffer type sizes n_tensors + 1 duplicated output
		// tensor + 2 * n_layer() duplicated rope tensors, with n_layer() the
		// trunk count (BlockCount minus NextNPredictLayers), see
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-hparams.cpp#L362-L364.
		// The +n_layer()*256 variant applies only when a loader holds no file
		// list; the estimator always parses one, so it does not apply.
		gc := 2 /* buffer count */ * GGMLTensorOverhead() * (uint64(len(gf.TensorInfos)) + 1 + (a.BlockCount-uint64(a.NextNPredictLayers))*2)
		e.Devices[0].Computation.Footprint += GGUFBytesScalar(gc)

		// Tensor usage,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L752-L767
		//
		// First, get the usage of input layer,
		// see https://github.com/ggml-org/llama.cpp/blob/d6ef0e77dd25f54fb5856af47e3926cf6f36c281/llama.cpp#L2279-L2290.
		//
		// The graph inputs live on the host: llama.cpp assigns them to the CPU
		// backend, which uses the first device's host buffer type when devices
		// exist, that is, pinned system memory rather than VRAM (see
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L540-L554,
		// the backend_buft loop). A device that consumes an input gets one copy
		// at the real size in its own buffer (ggml/src/ggml-backend.cpp,
		// ggml_backend_sched_split_graph, pass 5), and the flash compute moments
		// below already price that copy, so the inputs charge the host only and
		// never multiply onto the split devices. The pipeline-parallel graph
		// duplication (GGML_SCHED_MAX_COPIES) is not modeled: it needs a specific
		// device conjunction (see llama-context.cpp, the pipeline_parallel
		// conjunction) and would multiply the whole compute buffer, not the
		// inputs alone.
		//
		// The attention mask follows the flash attention flag: llama.cpp types it
		// F16 whenever flash attention is on and F32 otherwise, see
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-graph.cpp#L33-L51
		// (build_attn_inp_kq_mask). The estimator cannot know a host's kernels,
		// so a device without flash attention support still allocates F32 there.
		kqMaskType := GGMLTypeF32
		if o.FlashAttention {
			kqMaskType = GGMLTypeF16
		}
		var (
			inpTokens = GGMLTypeI32.RowSizeOf([]uint64{nBatch})                    // I32 [n_batch]
			inpEmbd   = GGMLTypeF32.RowSizeOf([]uint64{a.EmbeddingLength, nBatch}) // F32 [n_embd, n_batch]
			inpPos    = GGMLTypeI32.RowSizeOf([]uint64{nBatch})                    // I32 [n_batch]
			inpOutIds = GGMLTypeI32.RowSizeOf([]uint64{nOutputs})                  // I32 [n_outputs],
			inpKQMask = kqMaskType.RowSizeOf([]uint64{nKV, nBatch})                // [n_kv, n_batch] at the mask type
		)
		// The recurrent state input gathers one row index per recurrent cache
		// slot: s_copy I32 [n_rs], with n_rs the cache's row count max(1,
		// n_seq_max) at the graph reserve, see
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-graph.h#L323-L364
		// and https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L3231.
		// The replay pair, rep_n I32 [n_seqs] and rep_cols I32 [n_conv, n_seqs],
		// appears only under rs_replay, which resolves off by default, see
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L185-L194,
		// so the estimator charges none of it.
		inpRs := GGMLTypeI32.RowSizeOf([]uint64{max(nSeq, 1)}) // I32 [n_rs]
		switch {
		// A hybrid architecture holding a KV cache above needs the inputs of its full (self-)attention
		// layers here as well, otherwise it silently loses `inpPos + inpKQMask`.
		//
		// TODO(thxCode): so does a hybrid architecture declaring no interleaving, like Falcon-H1,
		// but charging it here changes the estimate of architectures shipping today.
		case a.interleavesAttention():
			e.Devices[0].Computation.Input = GGUFBytesScalar(satAdd(inpTokens, inpEmbd, inpPos, inpKQMask, inpRs, inpOutIds))
		case a.AttentionRecurrent:
			e.Devices[0].Computation.Input = GGUFBytesScalar(satAdd(inpTokens, inpEmbd, inpRs, inpOutIds))
		default:
			e.Devices[0].Computation.Input = GGUFBytesScalar(satAdd(inpTokens, inpEmbd, inpPos, inpKQMask, inpOutIds))
		}
		// Since the steps between transformer layers are serial,
		// the allocated memory can be reused for the next layer.
		// So, we only consider the usage of the largest layer,
		// which is the last layer by default.
		switch {
		case len(tfLs) == 0:
			// A file with no transformer block holds nothing to size per layer.
			// llama.cpp refuses to load it for its missing blk.0 tensors, so the
			// device compute stays zero rather than reading past the layer list.
		case a.AttentionRecurrent && !a.AttentionHybrid:
			if a.RWKVHeadSize > 0 {
				attnInc := uint64(0)
				for _, l := range tfLs[len(tfLs)-1].Search(regexp.MustCompile(`.*\.\d+\.(attn_norm|attn_norm_2)\.weight`)) {
					satAddTo(&attnInc, GGMLTypeF32.RowSizeOf([]uint64{l.Dimensions[l.NDimensions-1], nBatch}))
				}
				ffnInc := uint64(0)
				for _, l := range tfLs[len(tfLs)-1].Search(regexp.MustCompile(`.*\.\d+\.time_mix_(lerp_x|receptance|decay_w2|key|value|gate|w2|output)\.weight`)) { // nolint: lll
					switch {
					case strings.HasSuffix(l.Name, ".time_mix_w2.weight"):
						// RWKV6 reshapes time_mix_w2 to [ne0, ne1, 1, 5] and multiplies the
						// five-way lerp stack, so the node is 4-D and its last dimension is
						// that fan-out, see
						// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/models/rwkv6-base.cpp#L56-L64
						// RWKV7 gives the same tensor name to a plain decay projection whose
						// node is [n_embd, n_tokens], see
						// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/models/rwkv7-base.cpp#L66-L68
						// Its last dimension is the embedding length, so the 4-D shape charges
						// the node n_embd times over.
						var rs uint64
						switch a.Architecture {
						case "rwkv7", "arwkv7":
							rs = GGMLTypeF32.RowSizeOf([]uint64{a.EmbeddingLength, nTokens})
						default:
							rs = GGMLTypeF32.RowSizeOf([]uint64{a.EmbeddingLength, 1, nTokens, l.Dimensions[l.NDimensions-1]})
						}
						satAddTo(&ffnInc, rs)
					case strings.HasSuffix(l.Name, ".time_mix_output.weight"):
						satAddTo(&ffnInc, GGMLTypeF32.RowSizeOf([]uint64{a.EmbeddingLength, satAdd(nBatch, satMul(uint64(a.RWKVHeadSize), nSeq))}))
					default:
						satAddTo(&ffnInc, GGMLTypeF32.RowSizeOf([]uint64{l.Dimensions[l.NDimensions-1], nBatch}))
					}
				}
				cp := GGUFBytesScalar(satAdd(attnInc, ffnInc))
				cp = GGUFBytesScalar(estimateLLaMACppRecurrentComputeFloor(
					a, tfLs, nTokens, uint64(cp), !fullOffload && nTokens >= _LMCOffloadOpMinBatchSize))
				for i := range e.Devices[1:] {
					e.Devices[i+1].Computation.Compute = cp
				}
			} else {
				r := a.ssmConvolutionStateSize()
				convInc := GGMLTypeF32.RowSizeOf([]uint64{r, nSeq}) // F32 [n_embd_key_gqa, nSeq] reshape
				for _, l := range tfLs[len(tfLs)-1].Search(regexp.MustCompile(`.*\.\d+\.(attn_norm|ssm_in|ssm_conv1d)\.weight`)) {
					if !strings.HasSuffix(l.Name, ".ssm_conv1d.weight") {
						satAddTo(&convInc, GGMLTypeF32.RowSizeOf([]uint64{l.Dimensions[l.NDimensions-1], nTokens}))
						continue
					}
					// The convolution input is the concatenation of the cached state
					// columns with the new tokens, per sequence, and its output row is a
					// separate allocation: {d_conv - 1 + n_seq_tokens, d_inner, n_seqs}
					// and {n_seq_tokens, d_inner, n_seqs}, where n_seq_tokens is the
					// per-sequence token count n_tokens / n_seqs, never the batch total,
					// see
					// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/models/mamba-base.cpp#L53-L78
					// and the per-sequence ubatch split that produces it, see
					// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-memory-hybrid-iswa.cpp#L71-L84.
					convStateCols := max(uint64(a.SSMConvolutionKernel), 1) - 1
					nSeqTokens := nTokens / max(nSeq, 1)
					satAddTo(&convInc,
						GGMLTypeF32.RowSizeOf([]uint64{convStateCols + nSeqTokens, uint64(a.SSMInnerSize), nSeq}),
						GGMLTypeF32.RowSizeOf([]uint64{nSeqTokens, uint64(a.SSMInnerSize), nSeq}))
				}
				ssmInc := uint64(0)
				for _, l := range tfLs[len(tfLs)-1].Search(regexp.MustCompile(`.*\.\d+\.ssm_(dt\.weight|a)`)) {
					if !strings.HasSuffix(l.Name, ".ssm_a") {
						satAddTo(&ssmInc, GGMLTypeF32.RowSizeOf([]uint64{l.Dimensions[l.NDimensions-1], nTokens}))
						continue
					}
					// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/models/mamba-base.cpp#L118-L125
					stateDim := satAdd(
						satMul(uint64(a.SSMInnerSize), nTokens),
						satMul(uint64(a.SSMStateSize), uint64(a.SSMInnerSize), nSeq),
					)
					satAddTo(&ssmInc, GGMLTypeF32.RowSizeOf([]uint64{stateDim}))
				}
				cp := GGUFBytesScalar(satAdd(convInc, ssmInc))
				cp = GGUFBytesScalar(estimateLLaMACppRecurrentComputeFloor(
					a, tfLs, nTokens, uint64(cp), !fullOffload && nTokens >= _LMCOffloadOpMinBatchSize))
				for i := range e.Devices[1:] {
					e.Devices[i+1].Computation.Compute = cp
				}
			}
		default:
			loadAttnInc, offloadAttnInc := uint64(0), uint64(0)
			// A memoryless graph has no KV cache rows to stage across a host
			// boundary.
			if !a.buildsMemorylessGraph() {
				loadAttnInc = satAdd(
					o.LMCCacheKeyType.RowSizeOf([]uint64{uint64(a.AttentionKeyLength), nKV, a.AttentionHeadCountKV}),     // k-?
					o.LMCCacheValueType.RowSizeOf([]uint64{uint64(a.AttentionValueLength), nKV, a.AttentionHeadCountKV})) // v-?
			}
			// A graph that adds a relative attention bias prices the quadratic
			// attention whatever the flag says: build_attn_mha declines the
			// flash path unless kq_b is null, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-graph.cpp#L3231-L3232
			kqBias := false
			for _, tl := range tfLs {
				if len(tl.Search(_LMCRelativeBiasWeightRegex)) != 0 {
					kqBias = true
					break
				}
			}
			flashPricing := o.FlashAttention && !kqBias
			// The non-flash path keeps sizing the offload device from ffnInc below.
			offloadFfnInc := uint64(0)
			if flashPricing {
				boundary := !fullOffload && nTokens >= _LMCOffloadOpMinBatchSize
				hostLayers := tfLs[:min(nLoadLayers, uint64(len(tfLs)))]
				if len(hostLayers) == 0 {
					// Every block is on the device, so block zero stands in for
					// the shapes; only the output layer can still hold a boundary.
					hostLayers = tfLs[:1]
				}
				// Gating is a property of the architecture's FFN; a hybrid's
				// first block can be a recurrent one with no FFN at all.
				gated := false
				for _, tl := range tfLs {
					if len(tl.Search(_LMCGateWeightRegex)) != 0 {
						gated = true
						break
					}
				}
				offloadAttnInc, offloadFfnInc = estimateLLaMACppFlashComputeMoments(
					o, a, hostLayers, tfLs, nKV, nTokens, loadAttnInc, boundary, gated)
				if a.Architecture == "gemma3n" {
					offloadAttnInc = max(offloadAttnInc,
						estimateLLaMACppGemma3nAltupMoment(a, ipLs, tfLs, nKV, nTokens, loadAttnInc, boundary))
				}
			} else {
				offloadAttnInc = uint64(0)
				for _, l := range searchLastBlock(tfLs, _LMCAttentionNodeWeightRegex) {
					var rs uint64
					switch {
					default: // norm.
						satAddTo(&offloadAttnInc, GGMLTypeF32.RowSizeOf([]uint64{l.Dimensions[l.NDimensions-1], nTokens}))
					case strings.HasSuffix(l.Name, ".attn_q.weight"):
						rs = GGMLTypeF32.RowSizeOf([]uint64{l.Dimensions[0], nTokens})
						satAddTo(&offloadAttnInc,
							satMul(rs, 2), // Qcur.
							GGMLTypeF32.RowSizeOf([]uint64{nKV, nTokens, a.AttentionHeadCount})) // kq.
						if !zeroOffload && !fullOffload {
							satAddTo(&offloadAttnInc, loadAttnInc)
						}
					case strings.HasSuffix(l.Name, ".attn_qkv.weight"):
						rs = GGMLTypeF32.RowSizeOf([]uint64{l.Dimensions[0], nTokens})
						satAddTo(&offloadAttnInc,
							satMul(rs, 2), // Qcur.
							GGMLTypeF32.RowSizeOf([]uint64{nKV, nTokens, a.AttentionHeadCount}),              // kq.
							GGMLTypeF32.RowSizeOf([]uint64{a.EmbeddingLength, satMul(a.EmbeddingLength, 3)})) // wqkv.
						if !zeroOffload && !fullOffload {
							satAddTo(&offloadAttnInc, loadAttnInc)
						}
					case strings.HasSuffix(l.Name, ".attn_q_b.weight"):
						rs = GGMLTypeF32.RowSizeOf([]uint64{l.Dimensions[l.NDimensions-1], nTokens})
						satAddTo(&offloadAttnInc,
							satMul(rs, 2), // q-?
							GGMLTypeF32.RowSizeOf([]uint64{nKV, nTokens, a.AttentionHeadCount})) // kq.
					}
				}
				if kqBias {
					// build_pos_bias holds three kq-sized rows beside the kq
					// node: the gathered bias rows, their contiguous
					// permutation, and the biased kq sum.
					rs := GGMLTypeF32.RowSizeOf([]uint64{nKV, nTokens, a.AttentionHeadCount})
					satAddTo(&offloadAttnInc, satMul(rs, 3))
				}
			}
			ffnInc := uint64(0)
			for _, l := range searchLastBlock(tfLs, _LMCFeedForwardNodeWeightRegex) {
				satAddTo(&ffnInc, GGMLTypeF32.RowSizeOf([]uint64{l.Dimensions[l.NDimensions-1], nTokens}))
			}
			if a.ExpertCount > 0 || a.ExpertUsedCount > 0 {
				satAddTo(&ffnInc,
					GGMLTypeF32.RowSizeOf([]uint64{uint64(a.ExpertCount), a.EmbeddingLength}),              // ffn_gate_input
					GGMLTypeF32.RowSizeOf([]uint64{uint64(a.ExpertCount), nTokens}),                        // ffn_moe_logits
					GGMLTypeF32.RowSizeOf([]uint64{a.EmbeddingLength, uint64(a.ExpertUsedCount), nTokens})) // ffn_moe_down
			}
			if !zeroOffload {
				e.Devices[0].Computation.Compute = GGUFBytesScalar(satAdd(loadAttnInc, ffnInc))
			} else {
				e.Devices[0].Computation.Compute = GGUFBytesScalar(loadAttnInc)
			}
			{
				cp := GGUFBytesScalar(max(offloadAttnInc, ffnInc))
				if flashPricing {
					// The flash path stages the boundary copies inside its own moments.
					cp = GGUFBytesScalar(max(offloadAttnInc, offloadFfnInc))
				}
				if slices.Contains(_LMCBackendUnholdableArchitectures, a.Architecture) &&
					nTokens >= _LMCOffloadOpMinBatchSize {
					// Every layer stays on the CPU, and the batch offload path
					// streams each layer's weights through the device compute
					// buffer. The allocator holds close to the whole model, so
					// the buffer floors at the summed layer weights beside the
					// moments above. Measured on Nanbeige4.2-3B-Q4_K_M: the
					// buffer is 1854.23 MiB at every offload depth.
					var ws uint64
					for _, tl := range tfLs {
						for _, l := range tl.Search(_LMCLayerWeightRegex) {
							satAddTo(&ws, l.Bytes())
						}
					}
					satAddTo(&cp, GGUFBytesScalar(ws))
				}
				for i := range e.Devices[1:] {
					e.Devices[i+1].Computation.Compute = cp
				}
				if !flashPricing && nLoadLayers > 1 {
					for i := range e.Devices[1:] {
						if e.Devices[i+1].Remote {
							continue
						}
						satAddTo(&e.Devices[i+1].Computation.Compute, GGUFBytesScalar(loadAttnInc))
						break
					}
				}
			}
		}
		// Finally, get the usage of output layer.
		if a.AttentionCausal {
			var outInc uint64
			if a.AttentionRecurrent {
				satAddTo(&outInc, inpRs)
			}
			if l, ok := opLs.Get("output_norm.weight"); ok {
				satAddTo(&outInc, GGMLTypeF32.RowSizeOf([]uint64{l.Dimensions[l.NDimensions-1], nTokens}))
			}
			if l, ok := opLs.Get("output.weight"); ok {
				satAddTo(&outInc, GGMLTypeF32.RowSizeOf([]uint64{l.Dimensions[l.NDimensions-1], nTokens}))
			} else if l, ok := ipLs.Get("token_embd.weight"); ok {
				satAddTo(&outInc, GGMLTypeF32.RowSizeOf([]uint64{l.Dimensions[l.NDimensions-1], nTokens}))
			}
			// Host, for the same reason as the output buffer above: what the output
			// projection produces is logits, and llama_context::output_reserve keeps
			// them in system memory whatever the offload. Charging them to the output
			// device counted the same bytes a second time, on a card that never holds
			// them.
			//
			// A speculator head is the exception. llama.cpp reserves the graph with
			// n_outputs = 1 for a normal decoder, so the logits never reach the card,
			// but a draft head emits logits at every position and the projection runs
			// on the device that holds it.
			outDev := 0
			if a.emitsLogitsAtEveryPosition() {
				outDev = idxOutputDevice
			}
			satAddTo(&e.Devices[outDev].Computation.Output, GGUFBytesScalar(outInc))
		}
	}

	// Drafter.
	e.Drafter = o.LMCDrafter

	// Projector.
	e.Projector = o.LMCProjector

	// Adapters.
	e.Adapters = o.LMCAdapters

	// Maximum tokens per second.
	if ds, dmss := e.Devices, o.DeviceMetrics; len(dmss) != 0 {
		ltss := make([]float64, len(dmss))
		bs := anyx.Number[float64](*o.LMCLogicalBatchSize) / float64(nBatch)
		for i, dm := range dmss {
			fl, upbw, dwbw := float64(max(dm.FLOPS, 1)), float64(max(dm.UpBandwidth, 1)), float64(max(dm.DownBandwidth, 1))
			cmpops := float64(ds[i].Parameter.Compute+ds[i].Parameter.ComputeOverridden)*2 /* FMA */ *bs + float64(ds[i].Parameter.Input) + float64(ds[i].Parameter.Output) // nolint: lll
			cmps := float64(ds[i].Weight.Sum())
			cmplat := max(cmpops/fl, cmps/upbw)
			kvcops := float64(ds[i].Parameter.KVCache) * 2 /* FMA */ * bs
			kvcs := float64(ds[i].KVCache.Sum()) * bs
			kvclat := max(kvcops/fl, kvcs/upbw)
			ffs := float64(GGMLTypeF32.RowSizeOf([]uint64{a.EmbeddingLength, nBatch}))
			ffslat := ffs / dwbw
			lays := float64(ds[i].HandleLayers)
			if ds[i].HandleOutputLayer {
				lays += 1
			}
			ltss[i] = (cmplat + kvclat + ffslat) * lays / float64(a.BlockCount+2)
		}
		lt := float64(0)
		ltmax := slices.Max(ltss)
		for i := range ltss {
			lt += ltss[i] / ltmax * ltss[i]
		}
		// Guard against a degenerate latency model: lt is NaN (0/0 when all
		// latencies are zero) or +Inf (nBatch == 0). A NaN MaximumTokensPerSecond
		// breaks json.Marshal downstream; nil is the honest signal.
		if !math.IsNaN(lt) && !math.IsInf(lt, 0) && lt > 0 {
			tps := 1 / lt
			if !math.IsNaN(tps) && !math.IsInf(tps, 0) && tps > 0 {
				e.MaximumTokensPerSecond = ptr.To(GGUFTokensPerSecondScalar(tps))
			}
		}
	}
}

// estimateLLaMACppRunInProjector estimates the usages of the GGUF file for projector.
func (gf *GGUFFile) estimateLLaMACppRunInProjector(o *_GGUFRunEstimateOptions, a *GGUFArchitecture, e *LLaMACppRunEstimate) {
	ls := gf.Layers()
	ioLs, tfLs, _ := ls.Cut([]string{
		"mm.*",
		// Vision specific IO layers.
		"v.patch_embd.*",
		"v.class_embd",
		"v.position_embd.*",
		"v.pre_ln.*",
		"v.post_ln.*",
		"model.*",
		"resampler.*",
		// Audio specific IO layers.
		"a.position_embd.*",
		"a.conv1d.*",
		"a.post_ln.*",
	})
	ipLs, opLs, _ := ioLs.Cut([]string{
		// Vision specific Input layers.
		"v.patch_embd.*",
		"v.class_embd",
		"v.position_embd.*",
		"v.pre_ln.*",
		"model.*",
		// Audio specific Input layers.
		"a.position_embd.*",
		"a.conv1d.*",
	})

	// Block count.
	if a.ClipHasVisionEncoder && a.ClipVisionBlockCount == 0 {
		if len(tfLs) == 1 {
			if ntfLs, ok := tfLs[0].(*GGUFNamedTensorInfos); ok && slices.Contains([]string{"v"}, ntfLs.Name) {
				a.ClipVisionBlockCount = uint64(len(ntfLs.GGUFLayerTensorInfos))
			}
		}
		if a.ClipVisionBlockCount == 0 {
			a.ClipVisionBlockCount = uint64(len(tfLs))
		}
	}
	if a.ClipHasAudioEncoder && a.ClipAudioBlockCount == 0 {
		if len(tfLs) == 1 {
			if ntfLs, ok := tfLs[0].(*GGUFNamedTensorInfos); ok && slices.Contains([]string{"a"}, ntfLs.Name) {
				a.ClipAudioBlockCount = uint64(len(ntfLs.GGUFLayerTensorInfos))
			}
		}
		if a.ClipAudioBlockCount == 0 {
			a.ClipAudioBlockCount = uint64(len(tfLs))
		}
	}

	// Offload layers.
	if *o.LMCOffloadLayers == math.MaxUint64 {
		e.FullOffloaded = true
		e.OffloadLayers = a.ClipVisionBlockCount + a.ClipAudioBlockCount
		o.LMCOffloadLayers = ptr.To(e.OffloadLayers)
	} else {
		e.FullOffloaded = false
		e.OffloadLayers = 0
	}

	// Flash attention.
	e.FlashAttention = o.FlashAttention

	// Footprint.
	{
		// Bootstrap.
		e.Devices[0].Footprint = GGUFBytesScalar(5*1024*1024) /* model load */ + (gf.Size - gf.ModelSize) /* metadata */
	}

	idx := 0 // Default to the main host's RAM.
	if e.FullOffloaded {
		for i := 1; i < len(e.Devices); i++ {
			if !e.Devices[i].Remote {
				idx = i
				break
			}
		}
	}

	// Weight & Parameter.
	{
		// Compute.
		e.Devices[idx].HandleLayers = *o.LMCOffloadLayers
		e.Devices[idx].HandleLastLayer = int(e.Devices[idx].HandleLayers - 1)
		e.Devices[idx].Weight.Compute = GGUFBytesScalar(tfLs.Bytes())
		e.Devices[idx].Parameter.Compute = GGUFParametersScalar(tfLs.Elements())

		// IO.
		e.Devices[idx].Weight.Input = GGUFBytesScalar(ipLs.Bytes())
		e.Devices[idx].Parameter.Input = GGUFParametersScalar(ipLs.Elements())
		e.Devices[idx].Weight.Output = GGUFBytesScalar(opLs.Bytes())
		e.Devices[idx].Parameter.Output = GGUFParametersScalar(opLs.Elements())
	}

	if a.ClipHasVisionEncoder {
		// Init hyperparameters,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-graph.cpp#L18-L44
		var (
			heightMaxSize uint64 // y
			widthMaxSize  uint64 // x
			// See https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L4825-L4830
			nPatches       uint64
			patchesMaxSize uint64
			// nPatchesMerged is how many patches the projector merges into one output token.
			//
			// The vision encoder attends over the patches before the merge,
			// so nPatches counts the projector's output tokens while the encoder's positions
			// are nPatches scaled back up by this factor.
			nPatchesMerged uint64 = 1
			// See https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L5234-L5392
			projectionDim uint64 // NB(thxCode): do not sure if there is the correct name.
		)
		// See https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L4825-L5206,
		//     https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L5234-L5392
		heightMaxSize = uint64(a.ClipVisionImageSize)
		widthMaxSize = heightMaxSize
		nPatchSize := uint64(a.ClipVisionPatchSize)
		// A dynamic-resolution projector reserves its graph for one square warm-up
		// image whose side master derives from the image token count it caps the
		// family at: ceil(sqrt(n_max_tokens)) tokens per side of patch_size *
		// n_merge pixels, see
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.h#L296-L312.
		// A declared clip.vision.image_max_pixels below the cap shrinks the
		// square for the families that read the pixel keys.
		// That one image is what the graph is reserved from, see
		// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-subcontext.cpp#L173-L194
		warmupSized := false
		warmup, hasWarmup := _GGUFClipWarmupImages[a.ClipProjectorType]
		if !hasWarmup && a.ClipHasQwen2VLMerger {
			// A legacy qwen2vl merger file that names no merger type follows the
			// family's warm-up derivation.
			warmup, hasWarmup = _GGUFClipWarmupImages["qwen2vl_merger"]
		}
		if hasWarmup && o.LMCVisualMaxImageSize == nil && nPatchSize > 0 {
			merge := warmup.MergeDefault
			if a.ClipVisionSpatialMergeSize > 0 {
				merge = uint64(a.ClipVisionSpatialMergeSize)
			}
			if warmup.MergeFromScaleFactor && a.ClipVisionProjectorScaleFactor > 0 {
				// The family reads clip.vision.projector.scale_factor as its merge,
				// see for example the dots_ocr case at
				// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L513-L520.
				merge = uint64(a.ClipVisionProjectorScaleFactor)
			}
			tokensMax := warmup.TokensMax
			if warmup.ReadsImageMaxPixels && a.ClipVisionImageMaxPixels > 0 {
				// The declared pixel bound converts to tokens over the merged
				// patch area, which a huge merge would wrap to zero, so the
				// division only runs on a product that fits.
				if patchArea, safe := clipMergedPatchArea(nPatchSize, merge); safe {
					if declared := uint64(a.ClipVisionImageMaxPixels) / patchArea; declared < tokensMax {
						tokensMax = declared
					}
				}
			}
			tokensPerSide := uint64(math.Ceil(math.Sqrt(float64(tokensMax))))
			heightMaxSize = satMul(tokensPerSide, nPatchSize, merge)
			widthMaxSize = heightMaxSize
			warmupSized = true
		}
		// A caller's own maximum still wins over every warm-up square, the way
		// "--image-max-tokens" does, but only on the dynamic-resolution paths:
		// the fixed-tile families reserve their declared sizes, as llama.cpp does.
		if o.LMCVisualMaxImageSize != nil && !warmupSized && !a.fixedTilesProjector() {
			heightMaxSize = uint64(*o.LMCVisualMaxImageSize)
			widthMaxSize = heightMaxSize
		}
		nPatchesHeight := heightMaxSize / nPatchSize
		nPatchesWidth := widthMaxSize / nPatchSize
		nPatches = satMul(nPatchesHeight, nPatchesWidth)
		patchesMaxSize = 1
		switch {
		case a.ClipProjectorType == "internvl":
			// InternVL tiles its dynamic high-resolution path over at most
			// preproc_max_tiles image_size-sized tiles plus the overview, 12 by
			// default, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L353-L362
			// and
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L4648-L4661.
			tiles := uint64(12)
			if a.ClipVisionPreprocMaxTiles > 0 {
				tiles = uint64(a.ClipVisionPreprocMaxTiles)
			}
			patchesMaxSize = 1 + tiles
		case a.ClipHasLLaVAProjector ||
			a.ClipProjectorType == "mlp" ||
			a.ClipProjectorType == "mlp_norm" ||
			a.ClipProjectorType == "ldp" ||
			a.ClipProjectorType == "ldpv2":
			// The llava-uhd preprocessor carries one overview image plus at most
			// max_slice_nums tiles, 9 by default, or the tile grid of the pinpoints
			// it declares, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-image.cpp#L533-L580
			// and
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-image.cpp#L594.
			if a.ClipVisionMMPatchMergeType != "flat" {
				patchesMaxSize = a.clipLLaVAUHDEntryCount()
			}
		case a.ClipHasMiniCPMVProjector ||
			a.ClipProjectorType == "resampler":
			// MiniCPM-V slices through the same llava-uhd path, so the same
			// overview-plus-tiles bound covers its resampler outputs.
			patchesMaxSize = a.clipLLaVAUHDEntryCount()
		}

		if o.LMCMaxProjectedCache != nil {
			patchesMaxSize += uint64(*o.LMCMaxProjectedCache)
		}

		switch a.ClipProjectorType {
		case "ldp":
			nPatches /= 4
			if ti, ok := gf.TensorInfos.Get("mm.model.mb_block.1.block.2.1.bias"); ok {
				projectionDim = ti.Dimensions[0]
			}
		case "ldpv2":
			nPatches /= 4
			if ti, ok := gf.TensorInfos.Get("mm.model.peg.0.bias"); ok {
				projectionDim = ti.Dimensions[0]
			}
		case "mlp":
			if ti, ok := gf.TensorInfos.Get("mm.2.bias"); ok {
				projectionDim = ti.Dimensions[0]
			}
		case "mlp_norm":
			if ti, ok := gf.TensorInfos.Get("mm.3.bias"); ok {
				projectionDim = ti.Dimensions[0]
			}
		case "resampler":
			if ti, ok := gf.TensorInfos.Get("resampler.query"); ok {
				nPatches = ti.dim(1)
				projectionDim = ti.Dimensions[0]
			}
		case "adapter":
			nPatches /= 4
			nPatches += 2
			if ti, ok := gf.TensorInfos.Get("adapter.linear.dense_4h_to_h.weight"); ok {
				projectionDim = ti.dim(1)
			}
		case "qwen2vl_merger", "qwen2.5vl_merger", "qwen2.5o":
			nSizePatch := 2 * uint64(a.ClipVisionPatchSize)
			heightPatchSize := heightMaxSize / nSizePatch
			if heightMaxSize%nSizePatch > 0 {
				heightPatchSize++
			}
			widthPatchSize := widthMaxSize / nSizePatch
			if widthMaxSize%nSizePatch > 0 {
				widthPatchSize++
			}
			nPatches = satMul(heightPatchSize, widthPatchSize)
			if ti, ok := gf.TensorInfos.Get("mm.2.bias"); ok {
				projectionDim = ti.Dimensions[0]
			}
		case "gemma3":
			nPerSide := uint64(a.ClipVisionImageSize) / uint64(a.ClipVisionPatchSize)
			nPerSide2DPool := nPerSide / uint64(a.ClipVisionProjectorScaleFactor)
			nPatches = nPerSide2DPool * nPerSide2DPool
			// The average pooling runs after the vision transformer, so nPatches counts
			// the projector's output tokens while the encoder still attends over the
			// whole patch grid, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/models/siglip.cpp#L18-L39
			if sf := uint64(a.ClipVisionProjectorScaleFactor); sf > 1 {
				nPatchesMerged = sf * sf
			}
			if ti, ok := gf.TensorInfos.Get("mm.input_projection.weight"); ok {
				projectionDim = ti.Dimensions[0]
			}
		case "idefics3", "llama4":
			nPatches /= uint64(a.ClipVisionProjectorScaleFactor) * uint64(a.ClipVisionProjectorScaleFactor)
			if ti, ok := gf.TensorInfos.Get("mm.model.fc.weight"); ok {
				projectionDim = ti.dim(1)
			}
		case "pixtral":
			heightPatchSize := heightMaxSize / uint64(a.ClipVisionPatchSize)
			if a.ClipVisionSpatialMergeSize > 0 {
				heightPatchSize /= uint64(a.ClipVisionSpatialMergeSize)
			}
			widthPatchSize := widthMaxSize / uint64(a.ClipVisionPatchSize)
			if a.ClipVisionSpatialMergeSize > 0 {
				widthPatchSize /= uint64(a.ClipVisionSpatialMergeSize)
			}
			nPatches = heightPatchSize*widthPatchSize + heightPatchSize - 1 /* [IMG_BREAK] per row */
			if ti, ok := gf.TensorInfos.Get("mm.2.bias"); ok {
				projectionDim = ti.Dimensions[0]
			}
		case "internvl":
			nPatches /= uint64(a.ClipVisionProjectorScaleFactor) * uint64(a.ClipVisionProjectorScaleFactor)
			if ti, ok := gf.TensorInfos.Get("mm.model.mlp.3.weight"); ok {
				projectionDim = ti.dim(1)
			}
		case "gemma3nv":
			// MobileNetV5 is a convolutional encoder that always outputs a fixed 16x16 token grid
			// regardless of the input size; its patch size is a convolution stride,
			// not a transformer patch. image_size/patch_size is llama.cpp's own expression for
			// the TOTAL token count of that grid (768/3 = 256 = 16x16), not a per-side count,
			// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L4929-L4934
			nPatches = uint64(a.ClipVisionImageSize) / nPatchSize
			projectionDim = uint64(a.ClipVisionProjectionDim)
		case "yasa2":
			// Reka's ConvNeXt encoder adaptive-average-pools its feature map to a
			// fixed 8x8 grid of output tokens however large the warm-up image is,
			// see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L4842-L4845.
			// The encoder still runs over the whole patch grid, so the merge
			// counts the positions behind one output token.
			nPatches = 64
			if grid := satMul(nPatchesHeight, nPatchesWidth); grid >= nPatches {
				nPatchesMerged = grid / nPatches
			}
			projectionDim = uint64(a.ClipVisionProjectionDim)
		case "deepseek4v":
			// The deepseek4v resize solver caps the whole LLM token block at the
			// 384 dsv4_max_n_token the family carries, so no image embeds more
			// tokens than that, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L573-L595
			// and
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-image.cpp#L1521-L1531.
			nPatches = 384
			projectionDim = uint64(a.ClipVisionProjectionDim)
		default:
			if !a.ClipHasQwen2VLMerger && !a.ClipHasLLaVAProjector && !a.ClipHasMiniCPMVProjector {
				// Approximate a projector type without a special case above from what the GGUF declares,
				// so that new llama.cpp projector types (lightonocr, paddleocr, dots_ocr, kimivl, ...)
				// degrade to a rough estimate rather than an inflated one,
				// see https://github.com/gpustack/gguf-parser-go/issues/21.
				//
				// Cap the image tokens like master caps the dynamic-resolution families it
				// adds: set_default_max_tokens() bounds the encoder at 46*46*4 patches, so a
				// token cap over the merged patch area stands in for the flat pixel cap the
				// approximation kept, see
				// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.h#L288-L312.
				// A declared clip.vision.image_max_pixels below the cap shrinks it, the
				// way the pixel-reading families take the smaller bound, and a smaller
				// native image size stays unfixed.
				// A projector declaring no image size at all is dynamic resolution
				// (dots_ocr does this); assume the cap rather than zero-pixel images,
				// which would charge nothing for the encoder.
				if !warmupSized && o.LMCVisualMaxImageSize == nil && nPatchSize > 0 {
					merge := uint64(1)
					if a.ClipVisionSpatialMergeSize > 1 {
						merge = uint64(a.ClipVisionSpatialMergeSize)
					} else if a.ClipVisionProjectorScaleFactor > 1 {
						merge = uint64(a.ClipVisionProjectorScaleFactor)
					}
					// A merge whose square wraps uint64 bounds nothing, so the
					// cap falls to zero with the warm-up square.
					tokensMax := uint64(0)
					if merge < 1<<32 {
						tokensMax = 46 * 46 * 4 / (merge * merge)
					}
					// The pixel bound converts to tokens over the merged patch area,
					// which a huge merge would wrap to zero, so the division only
					// runs on a product that fits.
					if patchArea, safe := clipMergedPatchArea(nPatchSize, merge); safe && a.ClipVisionImageMaxPixels > 0 {
						if declared := uint64(a.ClipVisionImageMaxPixels) / patchArea; declared < tokensMax {
							tokensMax = declared
						}
					}
					tokensPerSide := uint64(math.Ceil(math.Sqrt(float64(tokensMax))))
					side := satMul(tokensPerSide, nPatchSize, merge)
					if heightMaxSize > 0 && heightMaxSize < side {
						side = heightMaxSize
					}
					heightMaxSize = side
					widthMaxSize = side
				}
				heightPatchSize := satCeilDiv(heightMaxSize, nPatchSize)
				widthPatchSize := satCeilDiv(widthMaxSize, nPatchSize)
				// Honor the patch reduction the metadata declares,
				// like llama.cpp does for every projector type carrying it,
				// rounding up so the estimate never undercounts.
				//
				// This reduces the projector's output tokens, not the encoder's positions:
				// the merge happens after the vision transformer.
				merge := uint64(1)
				if a.ClipVisionSpatialMergeSize > 1 {
					merge = uint64(a.ClipVisionSpatialMergeSize)
				} else if a.ClipVisionProjectorScaleFactor > 1 {
					merge = uint64(a.ClipVisionProjectorScaleFactor)
				}
				if merge > 1 {
					heightPatchSize = satCeilDiv(heightPatchSize, merge)
					widthPatchSize = satCeilDiv(widthPatchSize, merge)
					nPatchesMerged = satMul(merge, merge)
				}
				nPatches = satMul(heightPatchSize, widthPatchSize)
				if _, ok := gf.TensorInfos.Get("v.token_embd.img_break"); ok && heightPatchSize > 0 {
					satAddTo(&nPatches, heightPatchSize-1) /* [IMG_BREAK] per row */
				}
				projectionDim = uint64(a.ClipVisionProjectionDim)
			}
		}

		// Footprint
		{
			// Image Embed,
			// master sizes the buffer from the image's own token count,
			// out_embd.resize(n_embd_out * n_tokens_out), so the worst case is the
			// slice count of per-slice tokens rather than a buffer multiplier, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd.cpp#L2602-L2610.
			imageEmbed := satMul(patchesMaxSize, nPatches, projectionDim, 4) /* float32 size */
			satAddTo(&e.Devices[0].Footprint, GGUFBytesScalar(imageEmbed))
		}

		// Computation.
		{
			// See https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-subcontext.h#L202
			var maxNodes uint64 = 8192

			// Bootstrap, compute metadata.
			cm := GGMLTensorOverhead()*maxNodes + GGMLComputationGraphOverhead(maxNodes, false)
			e.Devices[0].Computation.Footprint += GGUFBytesScalar(cm)

			// Scheduler overhead,
			// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L752-L767
			e.Devices[0].Computation.Footprint += GGUFBytesScalar(4 * 1024 * 1024)

			// GGML context,
			// master loads a projector into one no-alloc context holding every
			// tensor header plus one spare, with no rope duplication term, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L1545-L1550.
			gc := GGMLTensorOverhead() * (uint64(len(gf.TensorInfos)) + 1)
			e.Devices[0].Computation.Footprint += GGUFBytesScalar(gc)

			// Tensor usage.
			var (
				hasClassEmbd bool
				nPositions   uint64
				nBatch       uint64
				nEmbd        uint64
				nHead        uint64
			)
			{
				_, hasClassEmbd = ipLs.Get("v.class_embd")
				nPositions = nPatches
				if hasClassEmbd {
					satAddTo(&nPositions, 1)
				}
				switch {
				case a.ClipProjectorType == "deepseek4v":
					// The output tokens carry the solver's cap rather than a grid division,
					// so the encoder's positions come from the warm-up square's own patch
					// count, the aligner grid the block layout is built from, see
					// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L4947-L4953.
					nPositions = satMul(nPatchesHeight, nPatchesWidth)
				case a.ClipHasQwen2VLMerger ||
					a.ClipProjectorType == "qwen2vl_merger" ||
					a.ClipProjectorType == "qwen2.5vl_merger" ||
					a.ClipProjectorType == "qwen2.5o":
					nPositions = satMul(nPositions, 4)
				case nPatchesMerged > 1:
					// The merged patch count is what the projector emits;
					// the encoder attends over the patches before the merge.
					// The class embedding, if any, is a single position and is not merged.
					nPositions = satMul(nPatches, nPatchesMerged)
					if hasClassEmbd {
						satAddTo(&nPositions, 1)
					}
				}
				nBatch = 1
				nEmbd = a.ClipVisionEmbeddingLength
				nHead = a.ClipVisionAttentionHeadCount
			}
			// First, get the usage of input layer.
			{
				var (
					inpRaw     = GGMLTypeF32.RowSizeOf([]uint64{widthMaxSize, heightMaxSize, 3, nBatch}) // F32 [img_width, img_height, 3, n_batch]
					inpRawCnt  = GGMLTypeF32.RowSizeOf([]uint64{nPatches, nEmbd, nBatch})                // I32 [n_patches, n_embd, n_batch]
					inpEmbd    = GGMLTypeF32.RowSizeOf([]uint64{nEmbd, nPositions, nBatch})              // F32 [n_embd, n_positions, n_batch]
					inpPosEmbd = GGMLTypeF32.RowSizeOf([]uint64{projectionDim, nPatches, nBatch})        // F32 [mmproj, n_patches, n_batch]
					inpPos     = GGMLTypeI32.RowSizeOf([]uint64{nPositions})                             // I32 [n_positions]
					inpPatches = GGMLTypeI32.RowSizeOf([]uint64{nPatches})                               // I32 [n_patches]
				)
				satAddTo(&e.Devices[idx].Computation.Input,
					GGUFBytesScalar(satAdd(inpRaw, inpRawCnt, inpPos, inpPatches)))
				if a.ClipHasMiniCPMVProjector ||
					a.ClipProjectorType == "resampler" {
					satAddTo(&e.Devices[idx].Computation.Input, GGUFBytesScalar(inpPosEmbd))
				}
				if hasClassEmbd {
					satAddTo(&e.Devices[idx].Computation.Input, GGUFBytesScalar(inpEmbd))
				}
				if a.ClipVisionWindowAttentionPattern > 0 { // Qwen2.5 VL
					inpWindowIndex := GGMLTypeI32.RowSizeOf([]uint64{nPatches})              // I32 [n_patches]
					inpWindowMask := GGMLTypeI32.RowSizeOf([]uint64{nPositions, nPositions}) // I32 [n_positions, n_positions]
					satAddTo(&e.Devices[idx].Computation.Input,
						GGUFBytesScalar(satAdd(inpWindowIndex, inpWindowMask)))
				}
			}
			// Since the steps between transformer layers are serial,
			// the allocated memory can be reused for the next layer.
			// So, we only consider the usage of a certain layer.
			{
				compNorm := satMul(GGMLTypeF32.RowSizeOf([]uint64{nEmbd, nPositions}), 2)
				compVcur := GGMLTypeF32.RowSizeOf([]uint64{nEmbd, nPositions})
				compKcur := GGMLTypeF32.RowSizeOf([]uint64{nEmbd, nPositions})
				compKQcur := GGMLTypeF32.RowSizeOf([]uint64{nPositions, nPositions, nHead})
				if a.ClipProjectorType == "yasa2" {
					// The ConvNeXt encoder builds no attention at all: its graph carries
					// convolution stages and pointwise matmuls only, see
					// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/models/yasa2.cpp#L81-L160.
					// The norm, V, and K rows above stay as the bound over the stage
					// feature maps the encoder really materializes.
					compKQcur = 0
				} else if o.FlashAttention && nHead > 0 {
					// The attention score matrix is not materialized with flash attention,
					// the largest quadratic tensor left is the F16-cast mask,
					// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-graph.cpp#L583-L597
					//
					// A projector declaring no attention head count is not charged for attention at all,
					// so flash attention must not add a buffer here either.
					compKQcur = GGMLTypeF16.RowSizeOf([]uint64{nPositions, nPositions})
				}
				satAddTo(&e.Devices[idx].Computation.Compute,
					GGUFBytesScalar(satAdd(compNorm, compVcur, compKcur, compKQcur)))
			}
		}
	}

	if a.ClipHasAudioEncoder {
		// See https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-audio.cpp#L571-L598
		var projectionDim uint64 // NB(thxCode): do not sure if there is the correct name.
		{
			if ti, ok := gf.TensorInfos.Get("a.position_embd.weight"); ok {
				projectionDim = ti.dim(1)
			}
		}

		// Computation.
		{
			// See https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-subcontext.h#L202
			var maxNodes uint64 = 8192

			// Bootstrap, compute metadata.
			cm := GGMLTensorOverhead()*maxNodes + GGMLComputationGraphOverhead(maxNodes, false)
			e.Devices[0].Computation.Footprint += GGUFBytesScalar(cm)

			// Scheduler overhead,
			// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-context.cpp#L752-L767
			e.Devices[0].Computation.Footprint += GGUFBytesScalar(4 * 1024 * 1024)

			// GGML context,
			// master loads a projector into one no-alloc context holding every
			// tensor header plus one spare, with no rope duplication term, see
			// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L1545-L1550.
			gc := GGMLTensorOverhead() * (uint64(len(gf.TensorInfos)) + 1)
			e.Devices[0].Computation.Footprint += GGUFBytesScalar(gc)

			// Tensor usage.
			var (
				nPositions uint64
				nBatch     uint64
				nEmbd      uint64
				nHead      uint64
				// The conformer families carry the mel frame count and the position
				// embedding rows their graph derives from it.
				conformer        bool
				conformerFrames  uint64
				conformerPosRows uint64
			)
			{
				nPositions = projectionDim
				// The encoder attends over one audio chunk, not the position table's whole
				// capacity; the two coincide for the whisper family (30s chunks, 1500-row
				// tables), see
				// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L967-L972.
				// The conformer families LFM2A and D1OMNI_A run fixed 30-second chunks
				// (mtmd_graph_conformer::max_chunk_seconds) whatever table they declare,
				// see
				// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L1316-L1327
				// and
				// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/models/models.h#L211,
				// https://github.com/gpustack/gguf-parser-go/issues/26.
				// One second of 16 kHz audio at hop length 160 is 100 mel frames, and the
				// centered padding of the warm-up chunk adds one frame over.
				switch a.ClipAudioProjectorType {
				case "lfm2a", "d1omni_a":
					// The conformer graph derives every sequence from the mel frame count
					// itself: three stride-2 convolutions subsample the frames into the
					// attention sequence, and the relative position embedding covers twice
					// that sequence minus one row, see
					// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/models/conformer.cpp#L5-L9.
					conformer = true
					conformerFrames = 30*16000/160 + 1
					nPositions = (conformerFrames + 1) / 2
					nPositions = (nPositions + 1) / 2
					nPositions = (nPositions + 1) / 2
					conformerPosRows = 2*nPositions - 1
				default:
					if chunkPositions := uint64(30) * 100; nPositions > chunkPositions {
						nPositions = chunkPositions
					}
				}
				nBatch = 1
				nEmbd = a.ClipAudioEmbeddingLength
				nHead = a.ClipAudioAttentionHeadCount
			}
			// First, get the usage of input layer.
			{
				inpEmbd := GGMLTypeF32.RowSizeOf([]uint64{nEmbd, nPositions, nBatch}) // F32 [n_embed, n_positions, n_batch]
				if conformer {
					// The raw mel input is [frames, n_mel] and the position embedding
					// input is [512, pos rows], the width master's graph fixes, see
					// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-graph.cpp#L354-L358
					// and
					// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/models/conformer.cpp#L7-L9.
					inpEmbd = satAdd(
						GGMLTypeF32.RowSizeOf([]uint64{conformerFrames, uint64(a.ClipAudioNumMelBins)}),
						GGMLTypeF32.RowSizeOf([]uint64{512, conformerPosRows}))
				}
				satAddTo(&e.Devices[idx].Computation.Input, GGUFBytesScalar(inpEmbd))
			}
			// Since the steps between transformer layers are serial,
			// the allocated memory can be reused for the next layer.
			// So, we only consider the usage of a certain layer.
			{
				compNorm := GGMLTypeF32.RowSizeOf([]uint64{nEmbd, nPositions})
				compVcur := GGMLTypeF32.RowSizeOf([]uint64{nEmbd, nPositions})
				compKcur := GGMLTypeF32.RowSizeOf([]uint64{nEmbd, nPositions})
				compKQcur := GGMLTypeF32.RowSizeOf([]uint64{nPositions, nPositions, nHead})
				if !conformer && o.FlashAttention && nHead > 0 {
					// The audio encoder shares the clip attention graph,
					// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-graph.cpp#L558-L628
					// The conformer builds its own relative-position attention and
					// cannot take the flash path, see
					// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/models/conformer.cpp#L112-L115.
					compKQcur = GGMLTypeF16.RowSizeOf([]uint64{nPositions, nPositions})
				}
				compConformer := uint64(0)
				if conformer {
					// The pre-encode subsampler dominates the graph: the first stride-2
					// convolution emits [ceil(n_mel/2), ceil(frames/2), channels] and its
					// bias and relu continuation doubles it, with the transposed raw
					// input alive through it, see
					// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/models/conformer.cpp#L11-L46.
					// The channel count comes from the convolution weights, 256 in every
					// conformer family shipped so far.
					channels := uint64(256)
					if ti, ok := gf.TensorInfos.Get("a.conv1d.0.weight"); ok && len(ti.Dimensions) == 4 {
						channels = ti.Dimensions[3]
					}
					nMel := uint64(a.ClipAudioNumMelBins)
					compConformer = satAdd(
						GGMLTypeF32.RowSizeOf([]uint64{conformerFrames, nMel}),
						satMul(2, GGMLTypeF32.RowSizeOf([]uint64{(nMel + 1) / 2, (conformerFrames + 1) / 2, channels})),
						// The relative-position attention adds the rel-shift matrix, the
						// sequence twice over, and the per-layer position projection, see
						// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/models/conformer.cpp#L112-L133.
						satMul(2, GGMLTypeF32.RowSizeOf([]uint64{conformerPosRows, nPositions, nHead})),
						GGMLTypeF32.RowSizeOf([]uint64{nEmbd, conformerPosRows}))
				}
				satAddTo(&e.Devices[idx].Computation.Compute,
					GGUFBytesScalar(satAdd(compNorm, compVcur, compKcur, compKQcur, compConformer)))
			}
		}
	}
}

// estimateLLaMACppRunInAdapter estimates the usages of the GGUF file for adapter.
func (gf *GGUFFile) estimateLLaMACppRunInAdapter(o *_GGUFRunEstimateOptions, a *GGUFArchitecture, e *LLaMACppRunEstimate) {
	ls := gf.Layers()
	ioLs, tfLs, _ := ls.Cut([]string{
		"position_*",
		"token_*",
		"cls.*",
		"output.*",
		"output_*",
	})
	ipLs, opLs, _ := ioLs.Cut([]string{
		"position_*",
		"token_*",
	})

	if a.BlockCount == 0 {
		a.BlockCount = uint64(len(tfLs))
	}

	// Full offload: nLoadLayers == 0 && isOffloadOutputLayer
	// Zero offload: nOffloadLayers == 0
	// Partial offload: !Full offload && !Zero offload
	var (
		nOffloadLayers       uint64
		nActualOffloadLayers uint64
		nLoadLayers          = a.BlockCount
		idxOutputDevice      int

		fullOffload bool
	)
	{
		var isOffloadOutputLayer bool

		switch v := o.LMCOffloadLayers; {
		case v == nil:
			o.LMCOffloadLayers = ptr.To(a.BlockCount)
			nOffloadLayers = a.BlockCount
			isOffloadOutputLayer = true
		case *v != 0:
			nOffloadLayers = *v
			if nOffloadLayers > a.BlockCount {
				isOffloadOutputLayer = true
				nOffloadLayers = a.BlockCount
			}
		}
		nActualOffloadLayers = nOffloadLayers
		if isOffloadOutputLayer {
			nActualOffloadLayers += 1
		}
		nLoadLayers -= nOffloadLayers

		fullOffload = nLoadLayers == 0 && isOffloadOutputLayer

		e.FullOffloaded = fullOffload
		e.OffloadLayers = nOffloadLayers

		for i, j, offloadStart := 0, 0, len(tfLs)-int(nOffloadLayers); i < len(tfLs); i++ {
			switch {
			case i < int(nLoadLayers):
				e.Devices[0].HandleLayers += 1
				e.Devices[0].HandleLastLayer = i
			case i >= offloadStart:
				x := float64(i-offloadStart) / float64(nActualOffloadLayers)
				j = slicex.UpperBound(o.TensorSplitFraction, x)
				e.Devices[j+1].HandleLayers += 1
				e.Devices[j+1].HandleLastLayer = i
				if fullOffload && i == len(tfLs)-1 {
					idxOutputDevice = j + 1
				}
			}
		}

		e.Devices[idxOutputDevice].HandleOutputLayer = true
	}

	// Distributable.
	e.Distributable = false

	// Footprint.
	{
		// Bootstrap.
		e.Devices[0].Footprint = GGUFBytesScalar(5*1024*1024) /* model load */ + (gf.Size - gf.ModelSize) /* metadata */
	}

	// Weight & Parameter.
	{
		// Compute.
		for i, j, offloadStart := 0, 0, len(tfLs)-int(nOffloadLayers); i < len(tfLs); i++ {
			idx := 0
			if i >= offloadStart {
				x := float64(i-offloadStart) / float64(nActualOffloadLayers)
				j = slicex.UpperBound(o.TensorSplitFraction, x)
				idx = j + 1
			}
			e.Devices[idx].Weight.Compute += GGUFBytesScalar(tfLs[i].Bytes())
			e.Devices[idx].Parameter.Compute += GGUFParametersScalar(tfLs[i].Elements())
		}

		// IO,
		// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/src/llama-model.cpp#L1949-L1974
		e.Devices[0].Weight.Input = GGUFBytesScalar(ipLs.Bytes())
		e.Devices[0].Parameter.Input = GGUFParametersScalar(ipLs.Elements())
		var (
			wg GGUFBytesScalar
			ps GGUFParametersScalar
		)
		if _, ok := opLs.Get("output.weight"); ok {
			wg = GGUFBytesScalar(opLs.Bytes())
			ps = GGUFParametersScalar(opLs.Elements())
		} else {
			wg = GGUFBytesScalar(opLs.Bytes()) + e.Devices[0].Weight.Input /* duplicate the input layer */
			ps = GGUFParametersScalar(opLs.Elements() + ipLs.Elements())
		}
		e.Devices[0].Weight.Output = wg
		if fullOffload {
			e.Devices[idxOutputDevice].Weight.Output = wg
			e.Devices[idxOutputDevice].Parameter.Output = ps
		} else {
			e.Devices[0].Parameter.Output = ps
		}
	}
}

// estimateLLaMACppRunInIMatrix estimates the usages of the GGUF file for imatrix.
func (gf *GGUFFile) estimateLLaMACppRunInIMatrix(_ *_GGUFRunEstimateOptions, a *GGUFArchitecture, e *LLaMACppRunEstimate) {
	ls := gf.Layers()

	if a.BlockCount == 0 {
		a.BlockCount = uint64(len(ls))
	}

	// Distributable.
	e.Distributable = false

	// Footprint.
	{
		// Bootstrap.
		e.Devices[0].Footprint = GGUFBytesScalar(5*1024*1024) /* model load */ + (gf.Size - gf.ModelSize) /* metadata */
	}

	// Weight & Parameter.
	{
		var (
			wg GGUFBytesScalar
			ps GGUFParametersScalar
		)
		wg = GGUFBytesScalar(ls.Bytes())
		ps = GGUFParametersScalar(ls.Elements())
		e.Devices[0].Weight.Compute = wg
		e.Devices[0].Parameter.Compute = ps
	}
}

// Types for LLaMACpp estimated summary.
type (
	// LLaMACppRunEstimateSummary represents the summary of the usage for loading the GGUF file in llama.cpp.
	LLaMACppRunEstimateSummary struct {
		/* Basic */

		// Items
		Items []LLaMACppRunEstimateSummaryItem `json:"items"`

		/* Appendix */

		// Type describes what type this GGUF file is.
		Type string `json:"type"`
		// Architecture describes what architecture this GGUF file implements.
		//
		// All lowercase ASCII.
		Architecture string `json:"architecture"`
		// ClipProjectorType is the type of the projector used in the clip model.
		//
		// Only used when Architecture is "clip".
		ClipProjectorType string `json:"clipProjectorType,omitempty"`
		// AdapterType is the type of the adapter.
		//
		// Only used when Architecture is "adapter".
		AdapterType string `json:"adapterType,omitempty"`
		// ContextSize is the size of the context.
		ContextSize uint64 `json:"contextSize"`
		// FlashAttention is the flag to indicate whether enable the flash attention,
		// true for enable.
		FlashAttention bool `json:"flashAttention"`
		// NoMMap is the flag to indicate whether the file must be loaded without mmap,
		// true for total loaded.
		NoMMap bool `json:"noMMap"`
		// EmbeddingOnly is the flag to indicate whether the model is used for embedding only,
		// true for embedding only.
		EmbeddingOnly bool `json:"embeddingOnly"`
		// Reranking is the flag to indicate whether the model is used for reranking,
		// true for reranking.
		//
		// Only available when EmbeddingOnly is true.
		Reranking bool `json:"reranking"`
		// Decision is the flag to indicate whether the model is used for decision,
		// i.e. serving the "POST /v1/systemone" endpoint in llama-server,
		// true for decision.
		//
		// It is presence-based: any string-typed "<architecture>.decision.type"
		// metadata marks the model, mirroring common_get_decision_type in
		// llama.cpp. It outranks Reranking: a declared decision head carries
		// classifier tensors and rank pooling that would otherwise read as
		// reranking.
		Decision bool `json:"decision"`
		// Distributable is the flag to indicate whether the model is distributable,
		// true for distributable.
		Distributable bool `json:"distributable"`
		// LogicalBatchSize is the logical batch size.
		LogicalBatchSize int32 `json:"logicalBatchSize"`
		// PhysicalBatchSize is the physical batch size.
		PhysicalBatchSize int32 `json:"physicalBatchSize"`
	}

	// LLaMACppRunEstimateSummaryItem represents one summary item for loading the GGUF file in llama.cpp.
	LLaMACppRunEstimateSummaryItem struct {
		// OffloadLayers is the number of offloaded layers.
		OffloadLayers uint64 `json:"offloadLayers"`
		// FullOffloaded is the flag to indicate whether the layers are fully offloaded,
		// false for partial offloaded or zero offloaded.
		FullOffloaded bool `json:"fullOffloaded"`
		// MaximumTokensPerSecond is the maximum tokens per second for running the GGUF file.
		MaximumTokensPerSecond *GGUFTokensPerSecondScalar `json:"maximumTokensPerSecond,omitempty"`
		// RAM is the memory usage for loading the GGUF file in RAM.
		RAM LLaMACppRunEstimateMemory `json:"ram"`
		// VRAMs is the memory usage for loading the GGUF file in VRAM per device.
		VRAMs []LLaMACppRunEstimateMemory `json:"vrams"`
	}

	// LLaMACppRunEstimateMemory represents the memory usage for loading the GGUF file in llama.cpp.
	LLaMACppRunEstimateMemory struct {
		// HandleLayers is the number of layers that the device can handle.
		HandleLayers uint64 `json:"handleLayers"`
		// HandleLastLayer is the index of the last layer the device can handle.
		HandleLastLayer int `json:"handleLastLayer"`
		// HandleOutputLayer is the flag to indicate whether the device can handle the output layer,
		// true for handle.
		HandleOutputLayer bool `json:"handleOutputLayer"`
		// Remote is the flag to indicate whether the device is remote,
		// true for remote.
		Remote bool `json:"remote"`
		// Position is the relative position of the device,
		// starts from 0.
		//
		// If Remote is true, Position is the position of the remote devices,
		// Otherwise, Position is the position of the device in the local devices.
		Position int `json:"position"`
		// UMA represents the usage of Unified Memory Architecture.
		UMA GGUFBytesScalar `json:"uma"`
		// NonUMA represents the usage of Non-Unified Memory Architecture.
		NonUMA GGUFBytesScalar `json:"nonuma"`
	}
)

// SummarizeItem returns the corresponding LLaMACppRunEstimateSummaryItem with the given options.
func (e LLaMACppRunEstimate) SummarizeItem(mmap bool, nonUMARamFootprint, nonUMAVramFootprint uint64) (emi LLaMACppRunEstimateSummaryItem) {
	emi.OffloadLayers, emi.FullOffloaded = e.OffloadLayers, e.FullOffloaded
	if emi.FullOffloaded {
		emi.OffloadLayers++ // The output layer is offloaded.
	}
	emi.MaximumTokensPerSecond = e.MaximumTokensPerSecond

	// RAM.
	{
		fp := e.Devices[0].Footprint
		wg := e.Devices[0].Weight.Sum()
		kv := e.Devices[0].KVCache.Sum()
		cp := e.Devices[0].Computation.Sum()

		emi.RAM.HandleLayers = e.Devices[0].HandleLayers
		emi.RAM.HandleLastLayer = e.Devices[0].HandleLastLayer
		emi.RAM.HandleOutputLayer = e.Devices[0].HandleOutputLayer

		// UMA.
		emi.RAM.UMA = satAdd(fp, wg, kv, cp)
		if !e.NoMMap && (mmap || e.FullOffloaded) {
			// The weights are offloaded. Without mmap the output and overridden-compute
			// tensors stay resident on the host, so they must still be counted.
			if !mmap {
				emi.RAM.UMA = satAdd(fp, kv, cp, e.Devices[0].Weight.Output, e.Devices[0].Weight.ComputeOverridden)
			} else {
				emi.RAM.UMA = satAdd(fp, kv, cp)
			}
		}

		// NonUMA.
		emi.RAM.NonUMA = satAdd(GGUFBytesScalar(nonUMARamFootprint), emi.RAM.UMA)
	}

	// VRAMs.
	emi.VRAMs = make([]LLaMACppRunEstimateMemory, len(e.Devices)-1)
	{
		for i, d := range e.Devices[1:] {
			fp := d.Footprint
			wg := d.Weight.Sum()
			kv := d.KVCache.Sum()
			cp := d.Computation.Sum()

			emi.VRAMs[i].HandleLayers = d.HandleLayers
			emi.VRAMs[i].HandleLastLayer = d.HandleLastLayer
			emi.VRAMs[i].HandleOutputLayer = d.HandleOutputLayer
			emi.VRAMs[i].Remote = d.Remote
			emi.VRAMs[i].Position = d.Position

			// UMA.
			emi.VRAMs[i].UMA = satAdd(fp, wg, kv)
			if !e.NoMMap && mmap {
				if !(d.Remote || d.Position > 0 && d.HandleLastLayer >= 0 || e.Type == "projector") {
					// This device does not retain the offloaded weights; drop them from the estimate.
					emi.VRAMs[i].UMA = satAdd(fp, kv)
				}
			}

			// NonUMA.
			if !d.Remote && d.Position > 0 && d.HandleLastLayer < 0 {
				emi.VRAMs[i].NonUMA = satAdd(GGUFBytesScalar(nonUMAVramFootprint), fp, kv)
			} else {
				emi.VRAMs[i].NonUMA = satAdd(GGUFBytesScalar(nonUMAVramFootprint), fp, wg, kv, cp)
			}
		}
	}

	// Add drafter's usage.
	if e.Drafter != nil {
		emi.add(e.Drafter.SummarizeItem(mmap, 0, 0))
	}

	// Add projector's usage.
	if e.Projector != nil {
		emi.add(e.Projector.SummarizeItem(mmap, 0, 0))
	}

	// Add adapters' usage.
	for i := range e.Adapters {
		emi.add(e.Adapters[i].SummarizeItem(false, 0, 0))
	}

	return emi
}

// add accumulates another summary item's RAM and per-device VRAM usage into
// emi using saturating arithmetic.
func (emi *LLaMACppRunEstimateSummaryItem) add(other LLaMACppRunEstimateSummaryItem) {
	satAddTo(&emi.RAM.UMA, other.RAM.UMA)
	satAddTo(&emi.RAM.NonUMA, other.RAM.NonUMA)
	for i, v := range other.VRAMs {
		satAddTo(&emi.VRAMs[i].UMA, v.UMA)
		satAddTo(&emi.VRAMs[i].NonUMA, v.NonUMA)
	}
}

// Summarize returns the corresponding LLaMACppRunEstimateSummary with the given options.
func (e LLaMACppRunEstimate) Summarize(mmap bool, nonUMARamFootprint, nonUMAVramFootprint uint64) (es LLaMACppRunEstimateSummary) {
	// Items.
	es.Items = []LLaMACppRunEstimateSummaryItem{
		e.SummarizeItem(mmap, nonUMARamFootprint, nonUMAVramFootprint),
	}

	// Just copy from the original estimate.
	es.Type = e.Type
	es.Architecture = e.Architecture
	es.ClipProjectorType = e.ClipProjectorType
	es.AdapterType = e.AdapterType
	es.ContextSize = e.ContextSize
	es.FlashAttention = e.FlashAttention
	es.NoMMap = e.NoMMap
	es.EmbeddingOnly = e.EmbeddingOnly
	es.Reranking = e.Reranking
	es.Decision = e.Decision
	es.LogicalBatchSize = e.LogicalBatchSize
	es.PhysicalBatchSize = e.PhysicalBatchSize
	es.Distributable = e.Distributable

	return es
}

func (u LLaMACppWeightMemoryUsage) Sum() GGUFBytesScalar {
	return satAdd(u.Input, u.Compute, u.ComputeOverridden, u.Output)
}

func (u LLaMACppKVCacheMemoryUsage) Sum() GGUFBytesScalar {
	return satAdd(u.Key, u.Value)
}

func (u LLaMACppComputationMemoryUsage) Sum() GGUFBytesScalar {
	return satAdd(u.Footprint, u.Input, max(u.Compute, u.Output))
}

// ClipAligning returns the aligned value of x to the nearest multiple of n,
// see https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-impl.h#L536-L537
func ClipAligning(x, n uint64) uint64 {
	return ((x + n - 1) / n) * n
}

// clipLLaVAUHDEntryCount returns how many image entries one llava-uhd image
// carries at worst: the overview plus the tile count. A file that declares
// image grid pinpoints slices its best-fit resolution into
// (width/image_size)*(height/image_size) tiles, so the largest declared pair
// bounds them, while a file without pinpoints caps the tiles at
// max_slice_nums, 9 by default, see
// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-image.cpp#L533-L620
// and
// https://github.com/ggml-org/llama.cpp/blob/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12/tools/mtmd/mtmd-model.cpp#L186-L187.
// fixedTilesProjector reports whether the projector builds its graph from
// declared fixed image sizes — the LLaVA and MiniCPM-V tile families and the
// MLP-style and glm-edge projectors — so a caller's image-size maximum does
// not shrink it.
func (ga GGUFArchitecture) fixedTilesProjector() bool {
	return ga.ClipHasLLaVAProjector ||
		ga.ClipHasMiniCPMVProjector ||
		ga.ClipProjectorType == "mlp" ||
		ga.ClipProjectorType == "mlp_norm" ||
		ga.ClipProjectorType == "ldp" ||
		ga.ClipProjectorType == "ldpv2" ||
		ga.ClipProjectorType == "resampler" ||
		ga.ClipProjectorType == "adapter"
}

func (ga *GGUFArchitecture) clipLLaVAUHDEntryCount() uint64 {
	if pins := ga.ClipVisionImageGridPinpoints; len(pins) >= 2 && len(pins)%2 == 0 && ga.ClipVisionImageSize > 0 {
		slice := uint64(ga.ClipVisionImageSize)
		maxTiles := uint64(0)
		for i := 0; i+1 < len(pins); i += 2 {
			w := ClipAligning(uint64(pins[i]), slice) / slice
			h := ClipAligning(uint64(pins[i+1]), slice) / slice
			if tiles := w * h; tiles > maxTiles {
				maxTiles = tiles
			}
		}
		return 1 + maxTiles
	}
	maxSlices := uint64(9)
	if ga.ClipVisionMaxSliceNums > 0 {
		maxSlices = uint64(ga.ClipVisionMaxSliceNums)
	}
	return 1 + maxSlices
}

// clipMergedPatchArea returns patch_size^2 * merge^2, or false when the
// product wraps: a huge merge squares past uint64 and a wrapped zero divisor
// would panic the token conversion that divides by the area.
func clipMergedPatchArea(patch, merge uint64) (uint64, bool) {
	if patch == 0 || merge == 0 {
		return 0, false
	}
	patchSq := patch * patch
	if patchSq/patch != patch {
		return 0, false
	}
	mergeSq := merge * merge
	if mergeSq/merge != merge {
		return 0, false
	}
	hi, area := bits.Mul64(patchSq, mergeSq)
	if hi != 0 {
		return 0, false
	}
	return area, true
}
