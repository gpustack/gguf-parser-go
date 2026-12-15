package gguf_parser

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// descriptionGGUFBytes builds a minimal GGUF file whose general.description
// holds the given string, for exercising remote reads without a model file.
func descriptionGGUFBytes(description string) []byte {
	var b []byte
	b = append(b, "GGUF"...)
	b = binary.LittleEndian.AppendUint32(b, 3) // version
	b = binary.LittleEndian.AppendUint64(b, 0) // tensor count
	b = binary.LittleEndian.AppendUint64(b, 1) // metadata count
	k := "general.description"
	b = binary.LittleEndian.AppendUint64(b, uint64(len(k)))
	b = append(b, k...)
	b = binary.LittleEndian.AppendUint32(b, 8) // GGUFValueTypeString
	b = binary.LittleEndian.AppendUint64(b, uint64(len(description)))
	b = append(b, description...)
	return b
}

// serveGGUF serves data on every path with range request support.
func serveGGUF(t *testing.T, data []byte) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.ServeContent(w, r, "model.gguf", time.Time{}, bytes.NewReader(data))
	}))
}

// countingTransport counts the requests that pass through to the underlying transport.
type countingTransport struct {
	rt    http.RoundTripper
	count *int32
}

func (c countingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	atomic.AddInt32(c.count, 1)
	return c.rt.RoundTrip(req)
}

// failingTransport fails every request.
type failingTransport struct{}

func (failingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	return nil, errors.New("failing transport")
}

// serveOllamaRegistry serves a minimal Ollama registry whose model layer
// resolves to the given GGUF bytes.
func serveOllamaRegistry(t *testing.T, data []byte) *httptest.Server {
	t.Helper()
	sum := sha256.Sum256(data)
	digest := "sha256:" + hex.EncodeToString(sum[:])
	configSum := sha256.Sum256([]byte("{}"))
	mux := http.NewServeMux()
	mux.HandleFunc("/v2/library/fakemodel/manifests/latest", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/vnd.docker.distribution.manifest.v2+json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"schemaVersion": 2,
			"mediaType":     "application/vnd.docker.distribution.manifest.v2+json",
			"config": map[string]any{
				"mediaType": "application/vnd.ollama.image.config",
				"size":      2,
				"digest":    "sha256:" + hex.EncodeToString(configSum[:]),
			},
			"layers": []any{map[string]any{
				"mediaType": "application/vnd.ollama.image.model",
				"size":      len(data),
				"digest":    digest,
			}},
		})
	})
	mux.HandleFunc("/v2/library/fakemodel/blobs/", func(w http.ResponseWriter, r *http.Request) {
		http.ServeContent(w, r, "blob", time.Time{}, bytes.NewReader(data))
	})
	return httptest.NewServer(mux)
}

func TestParseGGUFFileRemoteUseHTTPClient(t *testing.T) {
	ctx := context.Background()

	t.Run("requests go through the given client", func(t *testing.T) {
		srv := serveGGUF(t, descriptionGGUFBytes("via-given-client"))
		t.Cleanup(srv.Close)
		var count int32
		cli := &http.Client{Transport: countingTransport{rt: http.DefaultTransport, count: &count}}

		gf, err := ParseGGUFFileRemote(ctx, srv.URL+"/model.gguf", SkipCache(), UseHTTPClient(cli))

		require.NoError(t, err)
		assert.Equal(t, "via-given-client", gf.Metadata().Description)
		assert.Positive(t, count)
	})

	t.Run("caller redirect policy is enforced", func(t *testing.T) {
		target := serveGGUF(t, descriptionGGUFBytes("redirected"))
		t.Cleanup(target.Close)
		redir := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, target.URL+"/model.gguf", http.StatusFound)
		}))
		t.Cleanup(redir.Close)
		sentinel := errors.New("redirect refused by caller policy")
		cli := &http.Client{CheckRedirect: func(req *http.Request, via []*http.Request) error {
			return sentinel
		}}

		_, err := ParseGGUFFileRemote(ctx, redir.URL+"/r", SkipCache(), UseHTTPClient(cli))

		require.Error(t, err)
		assert.ErrorContains(t, err, "redirect refused by caller policy")
	})
}

func TestParseGGUFFileRemoteRejectPrivateIPs(t *testing.T) {
	ctx := context.Background()

	t.Run("loopback destination refused", func(t *testing.T) {
		srv := serveGGUF(t, descriptionGGUFBytes("secret"))
		t.Cleanup(srv.Close)

		_, err := ParseGGUFFileRemote(ctx, srv.URL+"/model.gguf", SkipCache(), RejectPrivateIPs())

		require.Error(t, err)
		assert.ErrorContains(t, err, "private address")
	})

	t.Run("ollama registry on loopback refused", func(t *testing.T) {
		srv := serveOllamaRegistry(t, descriptionGGUFBytes("ollama-secret"))
		t.Cleanup(srv.Close)
		om := ParseOllamaModel(srv.URL + "/library/fakemodel:latest")
		require.NotNil(t, om)

		_, err := ParseGGUFFileFromOllamaModel(ctx, om, SkipCache(), RejectPrivateIPs())

		require.Error(t, err)
		assert.ErrorContains(t, err, "private address")
	})
}

func TestParseGGUFFileRemoteFollowsRedirectsByDefault(t *testing.T) {
	ctx := context.Background()

	// Restriction stays opt-in: without RejectPrivateIPs or a caller client,
	// a redirect is followed and the file parses.
	target := serveGGUF(t, descriptionGGUFBytes("via-redirect"))
	t.Cleanup(target.Close)
	redir := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.URL+"/model.gguf", http.StatusFound)
	}))
	t.Cleanup(redir.Close)

	gf, err := ParseGGUFFileRemote(ctx, redir.URL+"/r", SkipCache())

	require.NoError(t, err)
	assert.Equal(t, "via-redirect", gf.Metadata().Description)
}

func TestParseGGUFFileRemoteTLSVerificationExplicitOnly(t *testing.T) {
	ctx := context.Background()
	tlsSrv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.ServeContent(w, r, "model.gguf", time.Time{}, bytes.NewReader(descriptionGGUFBytes("tls")))
	}))
	t.Cleanup(tlsSrv.Close)
	redir := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, tlsSrv.URL+"/model.gguf", http.StatusFound)
	}))
	t.Cleanup(redir.Close)

	t.Run("direct https with untrusted certificate fails", func(t *testing.T) {
		_, err := ParseGGUFFileRemote(ctx, tlsSrv.URL+"/model.gguf", SkipCache())

		require.Error(t, err)
		assert.ErrorContains(t, err, "certificate")
	})

	t.Run("redirect to https with untrusted certificate fails", func(t *testing.T) {
		_, err := ParseGGUFFileRemote(ctx, redir.URL+"/r", SkipCache())

		require.Error(t, err)
		assert.ErrorContains(t, err, "certificate")
	})

	t.Run("explicit SkipTLSVerification succeeds across the hop", func(t *testing.T) {
		gf, err := ParseGGUFFileRemote(ctx, redir.URL+"/r", SkipCache(), SkipTLSVerification())

		require.NoError(t, err)
		assert.Equal(t, "tls", gf.Metadata().Description)
	})
}

func TestParseGGUFFileFromHuggingFaceSegments(t *testing.T) {
	ctx := context.Background()
	srv := serveGGUF(t, descriptionGGUFBytes("hf"))
	t.Cleanup(srv.Close)
	t.Setenv("HF_ENDPOINT", srv.URL)

	t.Run("valid repository and file", func(t *testing.T) {
		gf, err := ParseGGUFFileFromHuggingFace(ctx, "org/model-GGUF", "model-Q4_K_M.gguf", SkipCache())

		require.NoError(t, err)
		assert.Equal(t, "hf", gf.Metadata().Description)
	})

	// Adjacent dots inside a name are not traversal; only whole "." and
	// ".." segments are.
	t.Run("name with adjacent dots", func(t *testing.T) {
		gf, err := ParseGGUFFileFromHuggingFace(ctx, "org/model..v2", "model..q4.gguf", SkipCache())

		require.NoError(t, err)
		assert.Equal(t, "hf", gf.Metadata().Description)
	})

	for _, c := range []struct {
		name, repo, file string
	}{
		{"path traversal in repository", "a/../../b", "c.gguf"},
		{"path traversal in file", "org/model", "../escape.gguf"},
		{"query in repository", "org?x=1", "c.gguf"},
		{"query in file", "org/model", "c.gguf?x=1"},
		{"fragment in repository", "org#f", "c.gguf"},
		{"fragment in file", "org/model", "c.gguf#f"},
		{"authority separator in repository", "user@host", "c.gguf"},
		{"authority separator in file", "org/model", "c@host"},
		{"leading slash in repository", "/abs", "c.gguf"},
		{"leading slash in file", "org/model", "/c.gguf"},
		{"control character in repository", "org\x01model", "c.gguf"},
		{"control character in file", "org/model", "c\x7f.gguf"},
		{"empty repository", "", "c.gguf"},
		{"empty file", "org/model", ""},
		{"percent-encoded traversal in repository", "%2e%2e", "f.gguf"},
		{"percent-encoded traversal in file", "org/model", "%2e%2e/%2e%2e/private.gguf"},
		{"percent-encoded leading slash in file", "org/model", "%2ff.gguf"},
		{"percent-encoded separator in file", "org/model", "f%3fx.gguf"},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, err := ParseGGUFFileFromHuggingFace(ctx, c.repo, c.file, SkipCache())

			require.Error(t, err)
			assert.ErrorContains(t, err, "invalid")
		})
	}

	// ModelScope shares the validation.
	_, err := ParseGGUFFileFromModelScope(ctx, "a/../../b", "c.gguf", SkipCache())

	require.Error(t, err)
	assert.ErrorContains(t, err, "invalid")
}

func TestParseGGUFFileFromOllamaUseHTTPClient(t *testing.T) {
	ctx := context.Background()
	srv := serveOllamaRegistry(t, descriptionGGUFBytes("ollama-secret"))
	t.Cleanup(srv.Close)
	om := ParseOllamaModel(srv.URL + "/library/fakemodel:latest")
	require.NotNil(t, om)

	// A pre-set model client must not keep the given client off the
	// manifest request.
	om.Client = &http.Client{Transport: failingTransport{}}

	var count int32
	cli := &http.Client{Transport: countingTransport{rt: http.DefaultTransport, count: &count}}

	gf, err := ParseGGUFFileFromOllamaModel(ctx, om, UseHTTPClient(cli), SkipCache())

	require.NoError(t, err)
	assert.Equal(t, "ollama-secret", gf.Metadata().Description)
	assert.GreaterOrEqual(t, count, int32(2)) // the manifest and the blob requests
}
