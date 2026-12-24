package httpx

import (
	"encoding/base64"
	"errors"
	"math"
	"net/http"
	"strconv"
	"strings"
	"time"
)

type ClientOption struct {
	*TransportOption

	timeout       time.Duration
	debug         bool
	retryIf       RetryFunc
	retryBackoff  func(attemptNum int, resp *http.Response) (wait time.Duration, ok bool)
	roundTrippers []func(req *http.Request) error
}

func ClientOptions() *ClientOption {
	return &ClientOption{
		TransportOption: TransportOptions().WithoutKeepalive(),
		timeout:         30 * time.Second,
		retryIf:         DefaultRetry,
		retryBackoff:    createRetryBackoff(100*time.Millisecond, 5*time.Second, 5),
	}
}

// WithTransport sets the TransportOption.
func (o *ClientOption) WithTransport(opt *TransportOption) *ClientOption {
	if o == nil || opt == nil {
		return o
	}
	o.TransportOption = opt
	return o
}

// WithTimeout sets the request timeout.
//
// This timeout controls the sum of [network dial], [tls handshake], [request], [response header reading] and [response body reading].
//
// Use 0 to disable timeout.
func (o *ClientOption) WithTimeout(timeout time.Duration) *ClientOption {
	if o == nil || timeout < 0 {
		return o
	}
	o.timeout = timeout
	return o
}

// WithDebug sets the debug mode.
func (o *ClientOption) WithDebug() *ClientOption {
	if o == nil {
		return o
	}
	o.debug = true
	return o
}

type RetryFunc func(resp *http.Response, err error) (retry bool)

// WithRetryIf specifies the if-condition of retry operation for request,
// or stops retrying if setting with `nil`.
func (o *ClientOption) WithRetryIf(retryIf RetryFunc) *ClientOption {
	if o == nil {
		return o
	}
	o.retryIf = retryIf
	return o
}

// WithRetryBackoff specifies the retry-backoff mechanism for request.
func (o *ClientOption) WithRetryBackoff(waitMin, waitMax time.Duration, attemptMax int) *ClientOption {
	if o == nil || waitMin < 0 || waitMax < 0 || waitMax < waitMin || attemptMax <= 0 {
		return o
	}
	o.retryBackoff = createRetryBackoff(waitMin, waitMax, attemptMax)
	return o
}

// WithUserAgent sets the user agent.
func (o *ClientOption) WithUserAgent(ua string) *ClientOption {
	return o.WithRoundTripper(func(req *http.Request) error {
		req.Header.Set("User-Agent", ua)
		return nil
	})
}

// WithBearerAuth sets the bearer token.
// On a redirect, it follows the rules of WithHeaders.
func (o *ClientOption) WithBearerAuth(token string) *ClientOption {
	return o.WithHeader("Authorization", "Bearer "+token)
}

// WithBasicAuth sets the basic authentication.
// On a redirect, it follows the rules of WithHeaders.
func (o *ClientOption) WithBasicAuth(username, password string) *ClientOption {
	return o.WithHeader("Authorization", "Basic "+base64.StdEncoding.EncodeToString([]byte(username+":"+password)))
}

// WithHeader sets the header.
// On a redirect, it follows the rules of WithHeaders.
func (o *ClientOption) WithHeader(key, value string) *ClientOption {
	return o.WithHeaders(map[string]string{key: value})
}

// WithHeaders sets the headers.
//
// The headers can hold credentials, so they follow a redirect only to the first host
// or a subdomain of it, and never from https to another scheme.
// Once a redirect chain breaks that rule, the later hops do not get them either.
// User-Agent and Accept follow every redirect.
func (o *ClientOption) WithHeaders(headers map[string]string) *ClientOption {
	return o.WithRoundTripper(func(req *http.Request) error {
		trusted := isTrustedHop(req)
		for k, v := range headers {
			switch ck := http.CanonicalHeaderKey(k); {
			case trusted || ck == "User-Agent" || ck == "Accept":
				req.Header.Set(k, v)
			case req.Header.Get(k) == v:
				// A reused request carries the value from an earlier round trip.
				req.Header.Del(k)
			}
		}
		return nil
	})
}

// isTrustedHop reports whether the redirect chain that leads to req stays on the
// first host or its subdomains, and never leaves https.
// It is true for a request that is not a redirect.
func isTrustedHop(req *http.Request) bool {
	first := req
	for first.Response != nil {
		if first.Response.Request == nil {
			return false
		}
		first = first.Response.Request
	}

	host := toLowerASCII(first.URL.Hostname())
	for r := req; r != first; r = r.Response.Request {
		if r.Response.Request.URL.Scheme == "https" && r.URL.Scheme != "https" {
			return false
		}
		if !isDomainOrSubdomain(toLowerASCII(r.URL.Hostname()), host) {
			return false
		}
	}
	return true
}

// isDomainOrSubdomain is the rule of net/http for sensitive headers on a redirect.
func isDomainOrSubdomain(sub, parent string) bool {
	if sub == parent {
		return true
	}
	// An IPv6 address or zone is not a subdomain.
	return !strings.ContainsAny(sub, ":%") && strings.HasSuffix(sub, "."+parent)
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

// WithRoundTripper sets the round tripper.
func (o *ClientOption) WithRoundTripper(rt func(req *http.Request) error) *ClientOption {
	if o == nil || rt == nil {
		return o
	}
	o.roundTrippers = append(o.roundTrippers, rt)
	return o
}

// If is a conditional option,
// which receives a boolean condition to trigger the given function or not.
func (o *ClientOption) If(condition bool, then func(*ClientOption) *ClientOption) *ClientOption {
	if condition {
		return then(o)
	}
	return o
}

// DefaultRetry is the default retry condition,
// inspired by https://github.com/hashicorp/go-retryablehttp/blob/40b0cad1633fd521cee5884724fcf03d039aaf3f/client.go#L68-L86.
func DefaultRetry(resp *http.Response, respErr error) bool {
	if respErr != nil {
		switch errMsg := respErr.Error(); {
		case strings.Contains(errMsg, `redirects`):
			return false
		case strings.Contains(errMsg, `unsupported protocol scheme`):
			return false
		case strings.Contains(errMsg, `certificate is not trusted`):
			return false
		case strings.Contains(errMsg, `invalid header`):
			return false
		case strings.Contains(errMsg, `failed to verify certificate`):
			return false
		case errors.Is(respErr, ErrPrivateAddress):
			return false
		}

		// Retry if receiving connection closed.
		return true
	}

	// Retry if receiving rate-limited of server.
	if resp.StatusCode == http.StatusTooManyRequests {
		return true
	}

	// Retry if receiving unexpected responses.
	if resp.StatusCode == 0 || (resp.StatusCode >= 500 && resp.StatusCode != http.StatusNotImplemented) {
		return true
	}

	return false
}

// createRetryBackoff creates a backoff function for retry operation.
func createRetryBackoff(waitMin, waitMax time.Duration, attemptMax int) func(int, *http.Response) (time.Duration, bool) {
	return func(attemptNum int, resp *http.Response) (wait time.Duration, ok bool) {
		if attemptNum > attemptMax {
			return 0, false
		}

		if resp != nil && (resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode == http.StatusServiceUnavailable) {
			if retryAfter := resp.Header.Get("Retry-After"); retryAfter != "" {
				if seconds, err := strconv.Atoi(retryAfter); err == nil {
					return time.Duration(seconds) * time.Second, true
				}
			}
		}

		wait = time.Duration(math.Pow(2, float64(attemptNum)) * float64(waitMin))
		return min(wait, waitMax), true
	}
}
