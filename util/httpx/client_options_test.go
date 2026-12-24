package httpx

import (
	"net/http"
	"net/http/httptest"
	"net/url"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// serveWeb starts a forward proxy that answers for every plain HTTP host.
// It redirects each URL of the chain to the next one,
// and returns the headers of the requests it received, in order.
func serveWeb(t *testing.T, chain []string) (*url.URL, func() []http.Header) {
	t.Helper()

	next := map[string]string{}
	for i := 0; i+1 < len(chain); i++ {
		next[chain[i]] = chain[i+1]
	}

	var (
		mu   sync.Mutex
		seen []http.Header
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seen = append(seen, r.Header.Clone())
		mu.Unlock()
		if to, ok := next[r.URL.String()]; ok {
			http.Redirect(w, r, to, http.StatusFound)
		}
	}))
	t.Cleanup(srv.Close)

	u, err := url.Parse(srv.URL)
	require.NoError(t, err)
	return u, func() []http.Header {
		mu.Lock()
		defer mu.Unlock()
		return seen
	}
}

// getThrough sends the request the given number of times with a client built from opts.
func getThrough(t *testing.T, proxy *url.URL, opts *ClientOption, rawURL string, times int) {
	t.Helper()

	cli := Client(opts.WithTransport(TransportOptions().WithoutKeepalive().WithProxy(http.ProxyURL(proxy))))
	req, err := NewGetRequest(rawURL)
	require.NoError(t, err)
	for i := 0; i < times; i++ {
		require.NoError(t, Do(cli, req, nil))
	}
}

func TestClientCredentialOptionsOnRedirect(t *testing.T) {
	options := []struct {
		name   string
		option func(*ClientOption) *ClientOption
		header string
		value  string
	}{
		{
			name:   "bearer auth",
			option: func(o *ClientOption) *ClientOption { return o.WithBearerAuth("secret") },
			header: "Authorization",
			value:  "Bearer secret",
		},
		{
			name:   "basic auth",
			option: func(o *ClientOption) *ClientOption { return o.WithBasicAuth("user", "secret") },
			header: "Authorization",
			value:  "Basic dXNlcjpzZWNyZXQ=",
		},
		{
			name:   "sensitive header",
			option: func(o *ClientOption) *ClientOption { return o.WithHeader("cookie", "secret") },
			header: "Cookie",
			value:  "secret",
		},
		{
			name: "custom header",
			option: func(o *ClientOption) *ClientOption {
				return o.WithHeaders(map[string]string{"X-Api-Key": "secret"})
			},
			header: "X-Api-Key",
			value:  "secret",
		},
	}
	chains := []struct {
		name  string
		chain []string
		want  []bool
	}{
		{
			name:  "plain request has it",
			chain: []string{"http://hub.example/a"},
			want:  []bool{true},
		},
		{
			name:  "same host keeps it",
			chain: []string{"http://hub.example/a", "http://hub.example/b"},
			want:  []bool{true, true},
		},
		{
			name:  "other host does not get it",
			chain: []string{"http://hub.example/a", "http://cdn.example/b"},
			want:  []bool{true, false},
		},
	}
	for _, o := range options {
		for _, c := range chains {
			t.Run(o.name+"/"+c.name, func(t *testing.T) {
				proxy, seen := serveWeb(t, c.chain)
				getThrough(t, proxy, o.option(ClientOptions()), c.chain[0], 1)

				var got []string
				for _, h := range seen() {
					got = append(got, h.Get(o.header))
				}
				want := make([]string, len(c.want))
				for i := range c.want {
					if c.want[i] {
						want[i] = o.value
					}
				}
				assert.Equal(t, want, got)
			})
		}
	}
}

func TestClientCredentialsFollowTheFirstDomain(t *testing.T) {
	cases := []struct {
		name  string
		chain []string
		want  []bool
	}{
		{
			name:  "subdomain keeps them",
			chain: []string{"http://hub.example/a", "http://cdn.hub.example/b", "http://hub.example/c"},
			want:  []bool{true, true, true},
		},
		{
			name:  "another port keeps them",
			chain: []string{"http://hub.example/a", "http://hub.example:8080/b"},
			want:  []bool{true, true},
		},
		{
			name:  "letter case keeps them",
			chain: []string{"http://hub.example/a", "http://HUB.example/b"},
			want:  []bool{true, true},
		},
		{
			name:  "parent domain does not get them",
			chain: []string{"http://cdn.hub.example/a", "http://hub.example/b"},
			want:  []bool{true, false},
		},
		{
			name:  "lookalike suffix does not get them",
			chain: []string{"http://hub.example/a", "http://evilhub.example/b"},
			want:  []bool{true, false},
		},
		{
			name:  "return to the first host does not restore them",
			chain: []string{"http://hub.example/a", "http://cdn.example/b", "http://hub.example/c"},
			want:  []bool{true, false, false},
		},
		{
			name:  "second foreign hop does not get them",
			chain: []string{"http://hub.example/a", "http://cdn.example/b", "http://cdn.example/c"},
			want:  []bool{true, false, false},
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			proxy, seen := serveWeb(t, c.chain)
			getThrough(t, proxy, ClientOptions().WithBearerAuth("secret"), c.chain[0], 1)

			var got []bool
			for _, h := range seen() {
				got = append(got, h.Get("Authorization") != "")
			}
			assert.Equal(t, c.want, got)
		})
	}
}

func TestClientContentHeadersFollowEveryRedirect(t *testing.T) {
	for _, header := range []string{"User-Agent", "Accept"} {
		t.Run(header, func(t *testing.T) {
			chain := []string{"http://hub.example/a", "http://cdn.example/b"}
			proxy, seen := serveWeb(t, chain)
			getThrough(t, proxy, ClientOptions().WithHeader(header, "custom"), chain[0], 1)

			got := seen()
			require.Len(t, got, 2)
			assert.Equal(t, "custom", got[1].Get(header))
		})
	}
}

func TestClientReusedRequestKeepsCredentialsOnTheFirstHost(t *testing.T) {
	chain := []string{"http://hub.example/a", "http://cdn.example/b"}
	proxy, seen := serveWeb(t, chain)
	getThrough(t, proxy, ClientOptions().WithHeader("X-Api-Key", "secret"), chain[0], 2)

	got := make([]string, 0, 4)
	for _, h := range seen() {
		got = append(got, h.Get("X-Api-Key"))
	}
	assert.Equal(t, []string{"secret", "", "secret", ""}, got)
}

func TestClientReusedRequestDropsTheValueOfAnotherClient(t *testing.T) {
	chain := []string{"http://hub.example/a", "http://cdn.example/b"}
	proxy, seen := serveWeb(t, chain)
	req, err := NewGetRequest(chain[0])
	require.NoError(t, err)
	for _, value := range []string{"old", "new"} {
		cli := Client(ClientOptions().
			WithHeader("X-Api-Key", value).
			WithTransport(TransportOptions().WithoutKeepalive().WithProxy(http.ProxyURL(proxy))))
		require.NoError(t, Do(cli, req, nil))
	}

	got := make([]string, 0, 4)
	for _, h := range seen() {
		got = append(got, h.Get("X-Api-Key"))
	}
	assert.Equal(t, []string{"old", "", "new", ""}, got)
}

func TestClientCredentialsOnSchemeChange(t *testing.T) {
	cases := []struct {
		name     string
		firstTLS bool
		want     string
	}{
		{name: "upgrade to https keeps them", firstTLS: false, want: "Bearer secret"},
		{name: "downgrade to http does not get them", firstTLS: true, want: ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var got []string
			record := func(r *http.Request) { got = append(got, r.Header.Get("Authorization")) }

			start := func(tls bool, h http.HandlerFunc) *httptest.Server {
				if tls {
					return httptest.NewTLSServer(h)
				}
				return httptest.NewServer(h)
			}
			second := start(!c.firstTLS, func(_ http.ResponseWriter, r *http.Request) { record(r) })
			t.Cleanup(second.Close)
			first := start(c.firstTLS, func(w http.ResponseWriter, r *http.Request) {
				record(r)
				http.Redirect(w, r, second.URL, http.StatusFound)
			})
			t.Cleanup(first.Close)

			cli := Client(ClientOptions().
				WithBearerAuth("secret").
				WithTransport(TransportOptions().WithoutProxy().WithoutInsecureVerify()))
			req, err := NewGetRequest(first.URL)
			require.NoError(t, err)
			require.NoError(t, Do(cli, req, nil))

			assert.Equal(t, []string{"Bearer secret", c.want}, got)
		})
	}
}

func TestIsTrustedHop(t *testing.T) {
	redirect := func(from *http.Request, to string) *http.Request {
		u, err := url.Parse(to)
		require.NoError(t, err)
		return &http.Request{URL: u, Response: &http.Response{Request: from}}
	}
	first := &http.Request{URL: &url.URL{Scheme: "https", Host: "k.example"}}
	plain := &http.Request{URL: &url.URL{Scheme: "http", Host: "k.example"}}

	cases := []struct {
		name string
		req  *http.Request
		want bool
	}{
		{name: "first request", req: first, want: true},
		{name: "IPv6 zone is not a subdomain", req: redirect(first, "https://[fe80::1%25.k.example]/"), want: false},
		{name: "letter outside ASCII is another host", req: redirect(first, "https://\u212A.example/"), want: false},
		{name: "unknown first request", req: redirect(nil, "https://k.example/"), want: false},
		{name: "https to https on one host", req: redirect(first, "https://k.example/next"), want: true},
		{
			name: "http to https to http on one host",
			req:  redirect(redirect(plain, "https://k.example/"), "http://k.example/"),
			want: false,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, isTrustedHop(c.req))
		})
	}
}
