package gguf_parser

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"

	"golang.org/x/crypto/ssh"

	"github.com/gpustack/gguf-parser-go/util/httpx"
	"github.com/gpustack/gguf-parser-go/util/osx"
	"github.com/gpustack/gguf-parser-go/util/stringx"
)

const (
	httpHeaderWWWAuthenticate = "WWW-Authenticate"
	httpHeaderAuthorization   = "Authorization"
)

// OllamaUserAgent returns the user agent string for Ollama,
// since llama3.1, the user agent is required to be set,
// otherwise the request will be rejected by 412.
func OllamaUserAgent() string {
	return fmt.Sprintf("ollama/9.9.9 (%s %s) Go/%s", runtime.GOARCH, runtime.GOOS, runtime.Version())
}

// OllamaRegistryAuthorizeRetry returns true if the request should be retried with authorization.
//
// OllamaRegistryAuthorizeRetry leverages OllamaRegistryAuthorize to obtain an authorization token,
// and configures the request with the token.
//
// The token request is signed, so the realm of the challenge must be on the host and port of the registry,
// on the token host that a known registry uses, or on one of the given tokenHosts, as "host" or "host:port".
// The registry is the host of the first request, before any redirect.
// The token goes on the request that got the challenge, so after a redirect that request
// must be on the host of the registry or of the realm.
func OllamaRegistryAuthorizeRetry(resp *http.Response, cli *http.Client, tokenHosts ...string) bool {
	retry, _ := ollamaRegistryAuthorizeRetry(resp, cli, tokenHosts)
	return retry
}

// ollamaRegistryAuthorizeRetry is OllamaRegistryAuthorizeRetry which also returns the token host
// that it refused, when the caller can allow that host.
func ollamaRegistryAuthorizeRetry(resp *http.Response, cli *http.Client, tokenHosts []string) (retry bool, refusedHost string) {
	if resp == nil || cli == nil {
		return false, ""
	}

	if resp.StatusCode != http.StatusUnauthorized || resp.Request == nil {
		// Not unauthorized, return.
		return false, ""
	}

	req := resp.Request
	if req.Header.Get(httpHeaderAuthorization) != "" {
		// Already authorized, return.
		return false, ""
	}

	const tokenPrefix = "Bearer "
	authnToken := strings.TrimPrefix(resp.Header.Get(httpHeaderWWWAuthenticate), tokenPrefix)
	if authnToken == "" {
		// No authentication token, return.
		return false, ""
	}
	realm, _, _, err := parseOllamaAuthnToken(authnToken)
	registry := firstRequest(req).URL
	if err != nil {
		return false, ""
	}
	if !isOllamaTokenRealmTrusted(registry, realm, tokenHosts) {
		// An allowed host does not permit a change of scheme, so name the host only if it would help.
		if isOllamaTokenRealmTrusted(registry, realm, []string{realm.Host}) {
			return false, hostWithoutDefaultPort(realm)
		}
		return false, ""
	}
	if !mayReceiveOllamaToken(req.URL, registry, realm) {
		return false, ""
	}
	authzToken, err := OllamaRegistryAuthorize(req.Context(), cli, authnToken)
	if err != nil {
		// The caller gets the response of the registry.
		return false, ""
	}
	req.Header.Set(httpHeaderAuthorization, tokenPrefix+authzToken)
	return true, ""
}

// ollamaKnownTokenHosts maps a public registry to the host of its token service.
var ollamaKnownTokenHosts = map[string]string{
	"registry.ollama.ai": "ollama.com",
	"hf.co":              "huggingface.co",
}

// isOllamaTokenRealmTrusted reports whether the registry may name the realm for a signed token request.
func isOllamaTokenRealmTrusted(registry, realm *url.URL, tokenHosts []string) bool {
	if registry.Scheme == "https" && realm.Scheme != "https" {
		return false
	}
	reg, host := hostWithoutDefaultPort(registry), hostWithoutDefaultPort(realm)
	if host == "" {
		return false
	}
	return host == reg || (registry.Scheme == "https" && host == ollamaKnownTokenHosts[reg]) ||
		slices.ContainsFunc(tokenHosts, func(h string) bool {
			return host == hostWithoutDefaultPort(&url.URL{Scheme: realm.Scheme, Host: h})
		})
}

// mayReceiveOllamaToken reports whether a request to target may carry the token from the realm.
func mayReceiveOllamaToken(target, registry, realm *url.URL) bool {
	if registry.Scheme == "https" && target.Scheme != "https" {
		return false
	}
	host := hostWithoutDefaultPort(target)
	return host == hostWithoutDefaultPort(registry) || host == hostWithoutDefaultPort(realm)
}

// hostWithoutDefaultPort returns the lower case host and port of the URL, without the default port of its scheme.
func hostWithoutDefaultPort(u *url.URL) string {
	port := ":443"
	if u.Scheme == "http" {
		port = ":80"
	}
	return strings.TrimSuffix(toLowerASCII(u.Host), port)
}

// toLowerASCII leaves other letters as they are, so that they cannot fold into another host name.
func toLowerASCII(s string) string {
	return strings.Map(func(r rune) rune {
		if 'A' <= r && r <= 'Z' {
			return r + 'a' - 'A'
		}
		return r
	}, s)
}

// firstRequest returns the request that started the redirects which lead to req.
func firstRequest(req *http.Request) *http.Request {
	for req.Response != nil && req.Response.Request != nil {
		req = req.Response.Request
	}
	return req
}

// stayOnHost returns a copy of cli which does not follow a redirect to another host, or from https to http.
func stayOnHost(cli *http.Client) *http.Client {
	c := *cli
	c.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		first := via[0].URL
		if hostWithoutDefaultPort(req.URL) != hostWithoutDefaultPort(first) || first.Scheme == "https" && req.URL.Scheme != "https" {
			return http.ErrUseLastResponse
		}
		if cli.CheckRedirect != nil {
			return cli.CheckRedirect(req, via)
		}
		// The limit of the default policy of net/http.
		if len(via) >= 10 {
			return errors.New("stopped after 10 redirects")
		}
		return nil
	}
	return &c
}

// parseOllamaAuthnToken returns the realm, service and scope of the given authentication token.
func parseOllamaAuthnToken(authnToken string) (realm *url.URL, service, scope string, err error) {
	ss := strings.Split(authnToken, ",")
	if len(ss) < 3 {
		return nil, "", "", errors.New("invalid authn token")
	}

	var rawRealm string
	for _, s := range ss {
		sp := strings.SplitN(s, "=", 2)
		if len(sp) < 2 {
			continue
		}
		sp[1] = strings.TrimFunc(sp[1], func(r rune) bool {
			return r == '"' || r == '\''
		})
		switch sp[0] {
		case "realm":
			rawRealm = sp[1]
		case "service":
			service = sp[1]
		case "scope":
			scope = sp[1]
		}
	}

	realm, err = url.Parse(rawRealm)
	if err != nil {
		return nil, "", "", fmt.Errorf("parse realm: %w", err)
	}
	return realm, service, scope, nil
}

// OllamaRegistryAuthorize authorizes the request with the given authentication token,
// and returns the authorization token.
//
// It does not know the registry, so it signs a request for any realm. The caller checks the realm.
// It does not follow a redirect of the token request to another host.
func OllamaRegistryAuthorize(ctx context.Context, cli *http.Client, authnToken string) (string, error) {
	priKey, err := OllamaSingKeyLoad()
	if err != nil {
		return "", fmt.Errorf("load sign key: %w", err)
	}

	var authzUrl string
	{
		u, service, scope, err := parseOllamaAuthnToken(authnToken)
		if err != nil {
			return "", err
		}

		qs := u.Query()
		qs.Add("service", service)
		for _, s := range strings.Split(scope, " ") {
			qs.Add("scope", s)
		}
		qs.Add("ts", strconv.FormatInt(time.Now().Unix(), 10))
		qs.Add("nonce", stringx.RandomBase64(16))
		u.RawQuery = qs.Encode()

		authzUrl = u.String()
	}

	var authnData string
	{
		pubKey := ssh.MarshalAuthorizedKey(priKey.PublicKey())
		pubKeyp := bytes.Split(pubKey, []byte(" "))
		if len(pubKeyp) < 2 {
			return "", errors.New("malformed public key")
		}

		nc := base64.StdEncoding.EncodeToString([]byte(stringx.SumBytesBySHA256(nil)))
		py := []byte(fmt.Sprintf("%s,%s,%s", http.MethodGet, authzUrl, nc))
		sd, err := priKey.Sign(rand.Reader, py)
		if err != nil {
			return "", fmt.Errorf("signing data: %w", err)
		}
		authnData = fmt.Sprintf("%s:%s", bytes.TrimSpace(pubKeyp[1]), base64.StdEncoding.EncodeToString(sd.Blob))
	}

	req, err := httpx.NewGetRequestWithContext(ctx, authzUrl)
	if err != nil {
		return "", fmt.Errorf("new request: %w", err)
	}
	req.Header.Add(httpHeaderAuthorization, authnData)

	var authzToken string
	err = httpx.Do(stayOnHost(cli), req, func(resp *http.Response) error {
		if resp.StatusCode != http.StatusOK {
			return fmt.Errorf("status code %d", resp.StatusCode)
		}
		var tok struct {
			Token string `json:"token"`
		}
		if err = json.NewDecoder(resp.Body).Decode(&tok); err != nil {
			return err
		}
		if tok.Token == "" {
			return errors.New("empty token")
		}
		authzToken = tok.Token
		return nil
	})
	if err != nil {
		return "", fmt.Errorf("do request %s: %w", authzUrl, err)
	}

	return authzToken, nil
}

// OllamaSingKeyLoad loads the signing key for Ollama,
// and generates a new key if not exists.
func OllamaSingKeyLoad() (ssh.Signer, error) {
	hd := filepath.Join(osx.UserHomeDir(), ".ollama")

	priKeyPath := filepath.Join(hd, "id_ed25519")
	if !osx.ExistsFile(priKeyPath) {
		// Generate key if not exists.
		pubKey, priKey, err := ed25519.GenerateKey(rand.Reader)
		if err != nil {
			return nil, fmt.Errorf("generate key: %w", err)
		}

		priKeyPem, err := ssh.MarshalPrivateKey(priKey, "")
		if err != nil {
			return nil, fmt.Errorf("marshal private key: %w", err)
		}
		priKeyBs := pem.EncodeToMemory(priKeyPem)

		sshPubKey, err := ssh.NewPublicKey(pubKey)
		if err != nil {
			return nil, fmt.Errorf("new public key: %w", err)
		}
		pubKeyBs := ssh.MarshalAuthorizedKey(sshPubKey)

		if err = osx.WriteFile(priKeyPath, priKeyBs, 0o600); err != nil {
			return nil, fmt.Errorf("write private key: %w", err)
		}
		if err = osx.WriteFile(priKeyPath+".pub", pubKeyBs, 0o644); err != nil {
			_ = os.Remove(priKeyPath)
			return nil, fmt.Errorf("write public key: %w", err)
		}
	}

	priKeyBs, err := os.ReadFile(priKeyPath)
	if err != nil {
		return nil, fmt.Errorf("read private key: %w", err)
	}
	priKey, err := ssh.ParsePrivateKey(priKeyBs)
	if err != nil {
		return nil, fmt.Errorf("parse private key: %w", err)
	}
	return priKey, nil
}
