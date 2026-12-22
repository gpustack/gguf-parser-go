package gguf_parser

import (
	"math"
	"math/bits"
)

// satAdd returns the saturating sum of all arguments in any uint64-backed
// scalar type, clamping to math.MaxUint64 on overflow.
func satAdd[T ~uint64](xs ...T) T {
	var sum uint64
	for _, x := range xs {
		v := uint64(x)
		if sum > math.MaxUint64-v {
			return T(uint64(math.MaxUint64))
		}
		sum += v
	}
	return T(sum)
}

// satAddTo accumulates xs into *dst with uint64 saturation.
func satAddTo[T ~uint64](dst *T, xs ...T) {
	sum := uint64(*dst)
	for _, x := range xs {
		v := uint64(x)
		if sum > math.MaxUint64-v {
			*dst = T(uint64(math.MaxUint64))
			return
		}
		sum += v
	}
	*dst = T(sum)
}

// satMul returns the saturating product of all arguments in any uint64-backed
// scalar type, clamping to math.MaxUint64 on overflow. It returns 0 when
// called with no arguments or when any factor is 0.
func satMul[T ~uint64](xs ...T) T {
	if len(xs) == 0 {
		return 0
	}
	prod := uint64(xs[0])
	for _, x := range xs[1:] {
		v := uint64(x)
		if prod == 0 || v == 0 {
			return 0
		}
		hi, lo := bits.Mul64(prod, v)
		if hi != 0 {
			prod = math.MaxUint64
			continue
		}
		prod = lo
	}
	return T(prod)
}

// satMulDiv returns floor(a * b / d) computed in 128-bit arithmetic,
// saturating to math.MaxUint64 when the quotient exceeds uint64.
// Callers must pass d > 0.
func satMulDiv(a, b, d uint64) uint64 {
	hi, lo := bits.Mul64(a, b)
	if hi >= d {
		return math.MaxUint64
	}
	q, _ := bits.Div64(hi, lo, d)
	return q
}

// satCeilDiv returns ceil(a / d) without overflowing a + d - 1.
// Callers must pass d > 0.
func satCeilDiv(a, d uint64) uint64 {
	if a == 0 {
		return 0
	}
	return (a-1)/d + 1
}
