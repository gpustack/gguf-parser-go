package httpx

import (
	"net"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestIsPrivateAddress(t *testing.T) {
	for _, c := range []struct {
		ip     string
		expect bool
	}{
		{"127.0.0.1", true},
		{"127.8.9.10", true},
		{"::1", true},
		{"10.0.0.1", true},
		{"172.16.0.1", true},
		{"192.168.1.1", true},
		{"169.254.169.254", true}, // cloud metadata
		{"fd00::1", true},
		{"fe80::1", true},
		{"0.0.0.0", true},
		{"::ffff:127.0.0.1", true}, // IPv4-mapped IPv6
		{"8.8.8.8", false},
		{"1.1.1.1", false},
		{"2606:4700::1111", false},
	} {
		assert.Equal(t, c.expect, isPrivateAddress(net.ParseIP(c.ip)), c.ip)
	}
}

func TestRejectPrivateAddressesControl(t *testing.T) {
	require.ErrorContains(t,
		rejectPrivateAddressesControl("tcp", "127.0.0.1:443", nil), "private address")
	require.ErrorContains(t,
		rejectPrivateAddressesControl("tcp", "[::1]:443", nil), "private address")
	require.ErrorContains(t,
		rejectPrivateAddressesControl("tcp", "169.254.169.254:80", nil), "private address")

	require.NoError(t, rejectPrivateAddressesControl("tcp", "8.8.8.8:443", nil))
	// Non-IP networks and unparseable hosts are allowed: the guard only
	// classifies IP dials.
	require.NoError(t, rejectPrivateAddressesControl("unix", "/tmp/sock", nil))
}

func TestRejectPrivateAddresses(t *testing.T) {
	srv := httptest.NewServer(nil)
	t.Cleanup(srv.Close)

	cli := &http.Client{Transport: Transport(TransportOptions().RejectPrivateAddresses())}

	_, err := cli.Get(srv.URL)

	require.Error(t, err)
	assert.ErrorContains(t, err, "private address")
}
