package gguf_parser

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestParseGGUFFileRemoteRedirectToOtherHostSendsNoCredentials(t *testing.T) {
	data := descriptionGGUFBytes("redirected")

	type request struct {
		host, method, authorization, apiKey string
	}
	var (
		mu   sync.Mutex
		seen []request
	)
	// A forward proxy stands for both hosts.
	web := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seen = append(seen, request{r.Host, r.Method, r.Header.Get("Authorization"), r.Header.Get("X-Api-Key")})
		mu.Unlock()
		if r.Host == "hub.example" {
			http.Redirect(w, r, "http://cdn.example/blob", http.StatusFound)
			return
		}
		http.ServeContent(w, r, "model.gguf", time.Time{}, bytes.NewReader(data))
	}))
	t.Cleanup(web.Close)
	proxy, err := url.Parse(web.URL)
	require.NoError(t, err)

	f, err := ParseGGUFFileRemote(context.Background(), "http://hub.example/model.gguf",
		UseProxy(proxy),
		UseBearerAuth("secret"),
		UseHeaders(map[string]string{"X-Api-Key": "secret"}))
	require.NoError(t, err)
	kv, ok := f.Header.MetadataKV.Get("general.description")
	require.True(t, ok)
	assert.Equal(t, "redirected", kv.ValueString())

	mu.Lock()
	defer mu.Unlock()
	methods := map[string]bool{}
	for _, r := range seen {
		want := request{host: r.host, method: r.method}
		if r.host == "hub.example" {
			want.authorization, want.apiKey = "Bearer secret", "secret"
		}
		assert.Equal(t, want, r)
		methods[r.host+" "+r.method] = true
	}
	assert.Equal(t, map[string]bool{
		"hub.example HEAD": true, "hub.example GET": true,
		"cdn.example HEAD": true, "cdn.example GET": true,
	}, methods)
}
