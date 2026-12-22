package gguf_parser

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestSatAdd(t *testing.T) {
	cases := []struct {
		name string
		xs   []uint64
		want uint64
	}{
		{name: "empty", xs: nil, want: 0},
		{name: "single", xs: []uint64{42}, want: 42},
		{name: "exact sum", xs: []uint64{10, 20, 30}, want: 60},
		{name: "boundary max", xs: []uint64{math.MaxUint64 - 1, 1}, want: math.MaxUint64},
		{name: "overflow pair", xs: []uint64{math.MaxUint64, 1}, want: math.MaxUint64},
		{name: "overflow mid-chain", xs: []uint64{1 << 63, 1 << 63, 7}, want: math.MaxUint64},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, satAdd(tc.xs...))
		})
	}

	assert.Equal(t, GGUFBytesScalar(math.MaxUint64), satAdd(GGUFBytesScalar(math.MaxUint64), GGUFBytesScalar(1)))
	assert.Equal(t, GGUFParametersScalar(30), satAdd(GGUFParametersScalar(10), GGUFParametersScalar(20)))
}

func TestSatAddTo(t *testing.T) {
	dst := GGUFBytesScalar(10)
	satAddTo(&dst, GGUFBytesScalar(20), GGUFBytesScalar(30))
	assert.Equal(t, GGUFBytesScalar(60), dst)

	satAddTo(&dst, GGUFBytesScalar(math.MaxUint64), GGUFBytesScalar(5))
	assert.Equal(t, GGUFBytesScalar(math.MaxUint64), dst)
}

func TestSatMul(t *testing.T) {
	cases := []struct {
		name string
		xs   []uint64
		want uint64
	}{
		{name: "empty", xs: nil, want: 0},
		{name: "single", xs: []uint64{7}, want: 7},
		{name: "exact multi-factor", xs: []uint64{2, 3, 4, 5}, want: 120},
		{name: "overflow saturates", xs: []uint64{1 << 62, 1 << 62}, want: math.MaxUint64},
		{name: "zero after overflow returns zero", xs: []uint64{math.MaxUint64, 2, 0}, want: 0},
		{name: "zero before overflow returns zero", xs: []uint64{0, math.MaxUint64, 2}, want: 0},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, satMul(tc.xs...))
		})
	}
}

func TestSatMulDiv(t *testing.T) {
	cases := []struct {
		name    string
		a, b, d uint64
		want    uint64
	}{
		{name: "in-range 64-bit", a: 4, b: 1024, d: 1, want: 4096},
		{name: "in-range 128-bit quotient", a: 292, b: 1 << 63, d: 256, want: 292 * (1 << 55)},
		{name: "overflowing quotient saturates", a: 292, b: math.MaxUint64, d: 256, want: math.MaxUint64},
		{name: "exact boundary", a: 144, b: math.MaxUint64, d: 256, want: 10376293541461622783},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, satMulDiv(tc.a, tc.b, tc.d))
		})
	}
}

func TestSatCeilDiv(t *testing.T) {
	cases := []struct {
		name string
		a, d uint64
		want uint64
	}{
		{name: "zero", a: 0, d: 14, want: 0},
		{name: "exact multiple", a: 28, d: 14, want: 2},
		{name: "rounds up", a: 29, d: 14, want: 3},
		{name: "max uint64 by 1", a: math.MaxUint64, d: 1, want: math.MaxUint64},
		{name: "max uint64 by 14 does not wrap", a: math.MaxUint64, d: 14, want: (math.MaxUint64-1)/14 + 1},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, satCeilDiv(tc.a, tc.d))
		})
	}
}
