package gguf_parser

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/gpustack/gguf-parser-go/util/httpx"
)

// tokenDown is a token endpoint status that closes the connection without a response.
const tokenDown = -1

// authRegistry is a local registry that serves a manifest and refuses every blob.
type authRegistry struct {
	*httptest.Server

	tokenRequests atomic.Int32
}

// newAuthRegistry starts an authRegistry. The token endpoint answers tokenStatus,
// and a refused request carries the given challenge. An empty challenge means a
// Bearer challenge for the token endpoint.
func newAuthRegistry(t *testing.T, tokenStatus int, challenge string) *authRegistry {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", t.TempDir())

	r := &authRegistry{}
	mux := http.NewServeMux()
	mux.HandleFunc("/token", func(w http.ResponseWriter, _ *http.Request) {
		r.tokenRequests.Add(1)
		if tokenStatus == tokenDown {
			panic(http.ErrAbortHandler)
		}
		w.WriteHeader(tokenStatus)
		_, _ = w.Write([]byte(`{"token":"test-token"}`))
	})
	mux.HandleFunc("/v2/library/model/manifests/latest", func(w http.ResponseWriter, _ *http.Request) {
		layers := make([]map[string]any, 0, 5)
		for _, kind := range []string{"params", "license", "template", "system", "messages"} {
			layers = append(layers, map[string]any{
				"mediaType": "application/vnd.ollama.image." + kind,
				"digest":    "sha256:" + kind,
			})
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"schemaVersion": 2, "layers": layers})
	})
	mux.HandleFunc("/v2/library/model/blobs/", func(w http.ResponseWriter, _ *http.Request) {
		h := challenge
		if h == "" {
			h = `Bearer realm="` + r.URL + `/token",service="registry",scope="repository:library/model:pull"`
		}
		w.Header().Set("WWW-Authenticate", h)
		w.WriteHeader(http.StatusUnauthorized)
		// Valid JSON, so that only the status tells a refusal from a value.
		_, _ = w.Write([]byte(`{"errors":[]}`))
	})
	r.Server = httptest.NewServer(mux)
	t.Cleanup(r.Close)
	return r
}

// authorizingClient returns a client that authorizes a refused request, as the parser does.
func authorizingClient() *http.Client {
	var cli *http.Client
	cli = httpx.Client(httpx.ClientOptions().WithRetryIf(func(resp *http.Response, err error) bool {
		return OllamaRegistryAuthorizeRetry(resp, cli)
	}))
	return cli
}

func TestOllamaRegistryAuthorizeRetry(t *testing.T) {
	cases := []struct {
		name          string
		status        int
		challenge     string
		noRequest     bool
		tokenStatus   int
		expected      bool
		tokenRequests int32
	}{
		{name: "token issued", status: http.StatusUnauthorized, tokenStatus: http.StatusOK, expected: true, tokenRequests: 1},
		{name: "status 200", status: http.StatusOK, tokenStatus: http.StatusOK},
		{name: "status 404", status: http.StatusNotFound, tokenStatus: http.StatusOK},
		{name: "response without a request", status: http.StatusUnauthorized, noRequest: true},
		{name: "status 200 with an unusable challenge", status: http.StatusOK, challenge: `Basic realm="x"`},
		{name: "unusable challenge", status: http.StatusUnauthorized, challenge: `Basic realm="x"`},
		{name: "refused key", status: http.StatusUnauthorized, tokenStatus: http.StatusUnauthorized, tokenRequests: 1},
		{name: "forbidden key", status: http.StatusUnauthorized, tokenStatus: http.StatusForbidden, tokenRequests: 1},
		{name: "token service down", status: http.StatusUnauthorized, tokenStatus: tokenDown, tokenRequests: 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			registry := newAuthRegistry(t, tc.tokenStatus, "")
			challenge := tc.challenge
			if challenge == "" {
				challenge = `Bearer realm="` + registry.URL + `/token",service="registry",scope="repository:library/model:pull"`
			}

			req, err := httpx.NewGetRequestWithContext(context.Background(), registry.URL)
			require.NoError(t, err)
			resp := &http.Response{StatusCode: tc.status, Header: http.Header{}, Request: req}
			resp.Header.Set("WWW-Authenticate", challenge)
			if tc.noRequest {
				resp.Request = nil
			}

			actual := OllamaRegistryAuthorizeRetry(resp, &http.Client{})

			assert.Equal(t, tc.expected, actual)
			assert.Equal(t, tc.tokenRequests, registry.tokenRequests.Load())
		})
	}
}

func TestParseGGUFFileFromOllamaModelRefused(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", t.TempDir())
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("WWW-Authenticate", `Basic realm="x"`)
		w.WriteHeader(http.StatusUnauthorized)
	}))
	t.Cleanup(registry.Close)

	model := ParseOllamaModel("model", SetOllamaModelBaseURL(registry.URL))
	_, err := ParseGGUFFileFromOllamaModel(context.Background(), model, SkipCache())

	assert.ErrorContains(t, err, "status code 401")
}

func TestOllamaModelRefusedBlob(t *testing.T) {
	reads := map[string]func(context.Context, *OllamaModel, *http.Client) error{
		"params": func(ctx context.Context, om *OllamaModel, cli *http.Client) error {
			_, err := om.Params(ctx, cli)
			return err
		},
		"license": func(ctx context.Context, om *OllamaModel, cli *http.Client) error {
			_, err := om.License(ctx, cli)
			return err
		},
		"template": func(ctx context.Context, om *OllamaModel, cli *http.Client) error {
			_, err := om.Template(ctx, cli)
			return err
		},
		"system": func(ctx context.Context, om *OllamaModel, cli *http.Client) error {
			_, err := om.System(ctx, cli)
			return err
		},
		"messages": func(ctx context.Context, om *OllamaModel, cli *http.Client) error {
			_, err := om.Messages(ctx, cli)
			return err
		},
	}
	clients := map[string]struct {
		tokenStatus int
		client      func() *http.Client
	}{
		"plain client":           {tokenStatus: http.StatusOK, client: func() *http.Client { return &http.Client{} }},
		"refused key on a retry": {tokenStatus: http.StatusUnauthorized, client: authorizingClient},
	}
	for clientName, c := range clients {
		for readName, read := range reads {
			t.Run(clientName+"/"+readName, func(t *testing.T) {
				registry := newAuthRegistry(t, c.tokenStatus, "")
				cli := c.client()
				model := ParseOllamaModel("model", SetOllamaModelBaseURL(registry.URL))
				require.NoError(t, model.Complete(context.Background(), cli))

				err := read(context.Background(), model, cli)

				assert.ErrorContains(t, err, "status code 401")
			})
		}
	}
}
