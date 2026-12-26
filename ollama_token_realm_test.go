package gguf_parser

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// fakeHosts serves requests for any scheme and host name without a network,
// and records each request URL that it receives.
type fakeHosts struct {
	handler http.HandlerFunc
	seen    []string
}

func (f *fakeHosts) RoundTrip(req *http.Request) (*http.Response, error) {
	f.seen = append(f.seen, req.URL.Scheme+"://"+req.URL.Host+req.URL.Path)
	rec := httptest.NewRecorder()
	f.handler(rec, req)
	resp := rec.Result()
	resp.Request = req
	return resp, nil
}

func realmChallenge(realm string) string {
	return `Bearer realm="` + realm + `",service="registry",scope="repository:library/model:pull"`
}

func TestOllamaRegistryAuthorizeRetryRealm(t *testing.T) {
	cases := []struct {
		name     string
		registry string
		realm    string
		hosts    []string
		expected bool
		refused  string
	}{
		{name: "another host", registry: "https://registry.example", realm: "https://tokens.example/token", refused: "tokens.example"},
		{name: "another port", registry: "https://registry.example", realm: "https://registry.example:8443/token", refused: "registry.example:8443"},
		{name: "https to http", registry: "https://registry.example", realm: "http://registry.example/token"},
		{name: "relative realm", registry: "http://registry.example", realm: "/token"},
		{name: "known token host of another registry", registry: "https://registry.example", realm: "https://ollama.com/token", refused: "ollama.com"},
		{name: "known token host over http", registry: "https://registry.ollama.ai", realm: "http://ollama.com/token"},
		{name: "known registry over http to ollama token host", registry: "http://registry.ollama.ai", realm: "https://ollama.com/token", refused: "ollama.com"},
		{name: "known registry over http to hf token host", registry: "http://hf.co", realm: "https://huggingface.co/token", refused: "huggingface.co"},
		{name: "unparseable realm", registry: "https://registry.example", realm: "https://%zz/token"},
		{name: "host that ends like the registry", registry: "https://registry.example", realm: "https://evilregistry.example/token", refused: "evilregistry.example"},
		{name: "dotted capital I in the realm", registry: "https://registry.example", realm: "https://reg\u0130stry.example/token", refused: "reg\u0130stry.example"},
		{name: "Kelvin sign in the realm", registry: "https://k.example", realm: "https://\u212A.example/token", refused: "\u212A.example"},
		{name: "dotted capital I in the registry", registry: "https://hugg\u0130ngface.co", realm: "https://huggingface.co/token", refused: "huggingface.co"},
		{name: "dotted capital I in a known registry", registry: "https://reg\u0130stry.ollama.ai", realm: "https://ollama.com/token", refused: "ollama.com"},
		{name: "Kelvin sign in the registry", registry: "https://\u212A.example", realm: "https://k.example/token", refused: "k.example"},
		{name: "host of the caller", registry: "https://registry.example", realm: "https://auth.example/token", hosts: []string{"AUTH.example"}, expected: true},
		{name: "host of the caller with the default port", registry: "https://registry.example", realm: "https://auth.example/token", hosts: []string{"auth.example:443"}, expected: true},
		{name: "host of the caller and realm with the default port", registry: "https://registry.example", realm: "https://auth.example:443/token", hosts: []string{"auth.example:443"}, expected: true},
		{name: "host of the caller with another port", registry: "https://registry.example", realm: "https://auth.example/token", hosts: []string{"auth.example:8443"}, refused: "auth.example"},
		{name: "host of the caller inside another host", registry: "https://registry.example", realm: "https://auth.example.evil/token", hosts: []string{"auth.example"}, refused: "auth.example.evil"},
		{name: "default port of http", registry: "http://registry.example", realm: "http://registry.example:80/token", expected: true},
		{name: "same host", registry: "https://registry.example", realm: "https://registry.example/token", expected: true},
		{name: "same host with the default port", registry: "https://registry.example", realm: "https://Registry.example:443/token", expected: true},
		{name: "same host and port", registry: "http://registry.example:5000", realm: "http://registry.example:5000/token", expected: true},
		{name: "http to https", registry: "http://registry.example", realm: "https://registry.example/token", expected: true},
		{name: "ollama library", registry: "https://registry.ollama.ai", realm: "https://ollama.com/token", expected: true},
		{name: "hugging face", registry: "https://hf.co", realm: "https://huggingface.co/token", expected: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("HOME", t.TempDir())
			t.Setenv("USERPROFILE", t.TempDir())
			hosts := &fakeHosts{handler: func(w http.ResponseWriter, r *http.Request) {
				if strings.HasSuffix(r.URL.Path, "/token") {
					_, _ = w.Write([]byte(`{"token":"test-token"}`))
					return
				}
				w.Header().Set("WWW-Authenticate", realmChallenge(tc.realm))
				w.WriteHeader(http.StatusUnauthorized)
			}}
			cli := &http.Client{Transport: hosts}
			resp, err := cli.Get(tc.registry + "/v2/")
			require.NoError(t, err)
			defer resp.Body.Close()

			actual, refused := ollamaRegistryAuthorizeRetry(resp, cli, tc.hosts)

			assert.Equal(t, tc.expected, actual)
			assert.Equal(t, tc.refused, refused)
			assert.Equal(t, tc.expected, len(hosts.seen) == 2, "requests: %v", hosts.seen)
		})
	}
}

// The request that gets the challenge after a redirect also gets the token.
func TestOllamaRegistryAuthorizeRetryAfterRedirect(t *testing.T) {
	cases := []struct {
		name     string
		registry string
		location string
		second   string
		realm    string
		expected bool
	}{
		{
			name:     "another host with its own realm",
			registry: "https://registry.example",
			location: "https://cdn.example/v2/",
			realm:    "https://cdn.example/token",
		},
		{
			name:     "another host with the realm of the registry",
			registry: "https://registry.example",
			location: "https://cdn.example/v2/",
			realm:    "https://registry.example/token",
		},
		{
			name:     "https to http",
			registry: "https://registry.example",
			location: "http://registry.example/v2/",
			realm:    "https://registry.example/token",
		},
		{
			name:     "two redirects on another host",
			registry: "https://registry.example",
			location: "https://cdn.example/v2/",
			second:   "https://cdn.example/v2/other",
			realm:    "https://cdn.example/token",
		},
		{
			name:     "token host of the registry",
			registry: "https://hf.co",
			location: "https://huggingface.co/v2/",
			realm:    "https://huggingface.co/token",
			expected: true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("HOME", t.TempDir())
			t.Setenv("USERPROFILE", t.TempDir())
			hosts := &fakeHosts{}
			hosts.handler = func(w http.ResponseWriter, r *http.Request) {
				switch {
				case strings.HasSuffix(r.URL.Path, "/token"):
					_, _ = w.Write([]byte(`{"token":"test-token"}`))
				case len(hosts.seen) == 1:
					http.Redirect(w, r, tc.location, http.StatusTemporaryRedirect)
				case len(hosts.seen) == 2 && tc.second != "":
					http.Redirect(w, r, tc.second, http.StatusTemporaryRedirect)
				default:
					w.Header().Set("WWW-Authenticate", realmChallenge(tc.realm))
					w.WriteHeader(http.StatusUnauthorized)
				}
			}
			cli := &http.Client{Transport: hosts}
			resp, err := cli.Get(tc.registry + "/v2/")
			require.NoError(t, err)
			defer resp.Body.Close()

			actual := OllamaRegistryAuthorizeRetry(resp, cli)

			assert.Equal(t, tc.expected, actual)
			tokenRequested := strings.HasSuffix(strings.Join(hosts.seen, " "), "/token")
			assert.Equal(t, tc.expected, tokenRequested, "requests: %v", hosts.seen)
		})
	}
}

func TestOllamaRegistryAuthorizeTokenRedirect(t *testing.T) {
	cases := []struct {
		name     string
		location string
		expected []string
	}{
		{
			name:     "same host",
			location: "https://registry.example/other",
			expected: []string{"https://registry.example/token", "https://registry.example/other"},
		},
		{
			name:     "another host",
			location: "https://tokens.example/token",
			expected: []string{"https://registry.example/token"},
		},
		{
			name:     "https to http",
			location: "http://registry.example/other",
			expected: []string{"https://registry.example/token"},
		},
		{
			name:     "dotted capital I",
			location: "https://reg\u0130stry.example/token",
			expected: []string{"https://registry.example/token"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("HOME", t.TempDir())
			t.Setenv("USERPROFILE", t.TempDir())
			hosts := &fakeHosts{handler: func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/token" && r.URL.Host == "registry.example" {
					http.Redirect(w, r, tc.location, http.StatusTemporaryRedirect)
					return
				}
				_, _ = w.Write([]byte(`{"token":"test-token"}`))
			}}

			_, _ = OllamaRegistryAuthorize(context.Background(), &http.Client{Transport: hosts},
				`realm="https://registry.example/token",service="registry",scope="repository:library/model:pull"`)

			assert.Equal(t, tc.expected, hosts.seen)
		})
	}
}

// redirectingTokenService serves a registry whose token endpoint always redirects to location.
func redirectingTokenService(t *testing.T, location string) *fakeHosts {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", t.TempDir())
	return &fakeHosts{handler: func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/token" {
			http.Redirect(w, r, location, http.StatusTemporaryRedirect)
			return
		}
		w.Header().Set("WWW-Authenticate", realmChallenge("https://registry.example/token"))
		w.WriteHeader(http.StatusUnauthorized)
	}}
}

// The realm is on the registry, and it redirects to another token service.
func TestOllamaRegistryAuthorizeRetryRefusedTokenRedirect(t *testing.T) {
	hosts := redirectingTokenService(t, "https://tokens.example/token")
	cli := &http.Client{Transport: hosts}
	resp, err := cli.Get("https://registry.example/v2/")
	require.NoError(t, err)
	defer resp.Body.Close()

	actual := OllamaRegistryAuthorizeRetry(resp, cli)

	assert.False(t, actual)
	assert.Equal(t, []string{"https://registry.example/v2/", "https://registry.example/token"}, hosts.seen)
}

func TestOllamaRegistryAuthorizeRedirectPolicy(t *testing.T) {
	cases := []struct {
		name     string
		policy   func(*http.Request, []*http.Request) error
		requests int
	}{
		{name: "default limit", requests: 10},
		{
			name:     "policy of the client",
			policy:   func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
			requests: 1,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			hosts := redirectingTokenService(t, "https://registry.example/token")

			_, err := OllamaRegistryAuthorize(context.Background(), &http.Client{Transport: hosts, CheckRedirect: tc.policy},
				`realm="https://registry.example/token",service="registry",scope="repository:library/model:pull"`)

			assert.Error(t, err)
			assert.Len(t, hosts.seen, tc.requests)
		})
	}
}

// The limit is relative to the first token request, which the registry of the user started on http.
func TestOllamaRegistryAuthorizeTokenRedirectFromHTTP(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", t.TempDir())
	hosts := &fakeHosts{handler: func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/token":
			http.Redirect(w, r, "https://registry.example/second", http.StatusTemporaryRedirect)
		case "/second":
			http.Redirect(w, r, "http://registry.example/third", http.StatusTemporaryRedirect)
		default:
			_, _ = w.Write([]byte(`{"token":"test-token"}`))
		}
	}}

	_, err := OllamaRegistryAuthorize(context.Background(), &http.Client{Transport: hosts},
		`realm="http://registry.example/token",service="registry",scope="repository:library/model:pull"`)

	require.NoError(t, err)
	assert.Len(t, hosts.seen, 3)
}

// The manifest must not choose the registry of the blob requests.
func TestOllamaModelCompleteKeepsRegistry(t *testing.T) {
	cases := map[string]string{
		"schema":           `"schema":"http"`,
		"registry":         `"registry":"other.example"`,
		"registry in caps": `"Registry":"other.example"`,
		"namespace":        `"namespace":"other"`,
		"repository":       `"repository":"other"`,
		"tag":              `"tag":"other"`,
	}
	for name, field := range cases {
		t.Run(name, func(t *testing.T) {
			hosts := &fakeHosts{handler: func(w http.ResponseWriter, _ *http.Request) {
				_, _ = w.Write([]byte(`{` + field + `,"layers":[{"digest":"sha256:aa"}]}`))
			}}
			model := ParseOllamaModel("model", SetOllamaModelBaseURL("https://registry.example"))

			err := model.Complete(context.Background(), &http.Client{Transport: hosts})

			require.NoError(t, err)
			assert.Equal(t, "registry.example/library/model:latest", model.String())
			require.Len(t, model.Layers, 1)
			assert.Equal(t, "https://registry.example/v2/library/model/blobs/sha256:aa", model.Layers[0].BlobURL().String())
		})
	}
}

// otherHostRegistry starts a registry on 127.0.0.1 which names a token service on localhost,
// for every request or, with an open manifest, for every other request,
// and returns the registry URL, the token host and the count of token requests.
func otherHostRegistry(t *testing.T, openManifest bool) (registryURL, tokenHost string, tokenRequests *int) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", t.TempDir())

	tokenRequests = new(int)
	tokens := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		*tokenRequests++
		_, _ = w.Write([]byte(`{"token":"test-token"}`))
	}))
	t.Cleanup(tokens.Close)
	tokensURL := strings.Replace(tokens.URL, "127.0.0.1", "localhost", 1)

	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if openManifest && strings.Contains(r.URL.Path, "/manifests/") {
			_, _ = w.Write([]byte(`{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:aa"}]}`))
			return
		}
		if r.Header.Get("Authorization") == "" {
			w.Header().Set("WWW-Authenticate", realmChallenge(tokensURL+"/token"))
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		http.NotFound(w, r)
	}))
	t.Cleanup(registry.Close)

	return registry.URL, strings.TrimPrefix(tokensURL, "http://"), tokenRequests
}

func TestParseGGUFFileFromOllamaModelOtherTokenHost(t *testing.T) {
	for name, openManifest := range map[string]bool{"manifest request": false, "blob request": true} {
		t.Run(name, func(t *testing.T) {
			registryURL, tokenHost, tokenRequests := otherHostRegistry(t, openManifest)
			model := ParseOllamaModel("model", SetOllamaModelBaseURL(registryURL))

			_, err := ParseGGUFFileFromOllamaModel(context.Background(), model, SkipCache())

			assert.ErrorContains(t, err, "401")
			assert.ErrorContains(t, err, `the registry names the token service "`+tokenHost+`", `+
				`which is not allowed; allow it with UseOllamaTokenHosts`)
			assert.Zero(t, *tokenRequests)
		})
	}
}
