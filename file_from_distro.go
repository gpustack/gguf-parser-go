package gguf_parser

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"sync/atomic"
	"time"

	"github.com/gpustack/gguf-parser-go/util/httpx"
)

var (
	ErrOllamaInvalidModel      = errors.New("ollama invalid model")
	ErrOllamaBaseLayerNotFound = errors.New("ollama base layer not found")
)

// ParseGGUFFileFromOllama parses a GGUF file from Ollama model's base layer,
// and returns a GGUFFile, or an error if any.
func ParseGGUFFileFromOllama(ctx context.Context, model string, opts ...GGUFReadOption) (*GGUFFile, error) {
	return ParseGGUFFileFromOllamaModel(ctx, ParseOllamaModel(model), opts...)
}

// ParseGGUFFileFromOllamaModel is similar to ParseGGUFFileFromOllama,
// but inputs an OllamaModel instead of a string.
//
// The given OllamaModel will be completed(fetching MediaType, Config and Layers) after calling this function.
func ParseGGUFFileFromOllamaModel(ctx context.Context, model *OllamaModel, opts ...GGUFReadOption) (gf *GGUFFile, err error) {
	if model == nil {
		return nil, ErrOllamaInvalidModel
	}

	opts = append(opts[:len(opts):len(opts)], SkipRangeDownloadDetection())

	var o _GGUFReadOptions
	for _, opt := range opts {
		opt(&o)
	}

	// Cache.
	{
		c := o.parsedFileCache("ollama")

		// Get from cache.
		if gf, err = c.Get(model.String(), o.CacheExpiration); err == nil {
			return gf, nil
		}

		// Put to cache.
		defer func() {
			if err == nil {
				_ = c.Put(model.String(), gf)
			}
		}()
	}

	ctx, cancel := o.remoteReadContext(ctx)
	defer cancel()

	// The token host that the authorization refused, for the error of the request.
	var refusedTokenHost atomic.Value
	defer func() {
		if h, ok := refusedTokenHost.Load().(string); ok && err != nil {
			err = fmt.Errorf("%w: the registry names the token service %+q, which is not allowed; "+
				"allow it with UseOllamaTokenHosts", err, h)
		}
	}()

	cli := o.HTTPClient
	if cli == nil {
		cli = httpx.Client(
			httpx.ClientOptions().
				WithUserAgent(OllamaUserAgent()).
				If(o.Debug, func(x *httpx.ClientOption) *httpx.ClientOption {
					return x.WithDebug()
				}).
				WithTimeout(0).
				WithRetryBackoff(1*time.Second, 5*time.Second, 10).
				WithRetryIf(func(resp *http.Response, err error) bool {
					if httpx.DefaultRetry(resp, err) {
						return true
					}
					retry, refused := ollamaRegistryAuthorizeRetry(resp, cli, o.OllamaTokenHosts)
					if refused != "" {
						refusedTokenHost.Store(refused)
					}
					return retry
				}).
				WithTransport(
					httpx.TransportOptions().
						WithoutKeepalive().
						TimeoutForDial(10*time.Second).
						TimeoutForTLSHandshake(5*time.Second).
						If(o.SkipProxy, func(x *httpx.TransportOption) *httpx.TransportOption {
							return x.WithoutProxy()
						}).
						If(o.ProxyURL != nil, func(x *httpx.TransportOption) *httpx.TransportOption {
							return x.WithProxy(http.ProxyURL(o.ProxyURL))
						}).
						If(o.SkipTLSVerification, func(x *httpx.TransportOption) *httpx.TransportOption {
							return x.WithoutInsecureVerify()
						}).
						If(o.RejectPrivateIPs, func(x *httpx.TransportOption) *httpx.TransportOption {
							return x.RejectPrivateAddresses()
						}).
						If(o.SkipDNSCache, func(x *httpx.TransportOption) *httpx.TransportOption {
							return x.WithoutDNSCache()
						})))
	}

	var ml OllamaModelLayer
	{
		// The given client governs every network operation, so it also
		// takes over the manifest request, which a pre-set
		// OllamaModel.Client would otherwise keep.
		if o.HTTPClient != nil {
			model.Client = cli
		}

		err := model.Complete(ctx, cli)
		if err != nil {
			return nil, fmt.Errorf("complete ollama model: %w", err)
		}

		var ok bool
		ml, ok = model.GetLayer("application/vnd.ollama.image.model")
		if !ok {
			return nil, ErrOllamaBaseLayerNotFound
		}
	}

	return parseGGUFFileFromRemote(ctx, cli, ml.BlobURL().String(), o)
}
