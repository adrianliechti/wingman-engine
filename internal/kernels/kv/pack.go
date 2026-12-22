// Package kv stores and reads key and value cache rows.
package kv

import "math"

// Pack writes 32 input values per group, with a float scale followed by
// four or eight words of codes. The length of x must be a multiple of 32.
func Pack(dst, x []float32, bits int) {
	zero := 1<<(bits-1) - 1
	per := 32 / bits
	for len(x) > 0 {
		var peak float32
		for _, v := range x[:32] {
			peak = max(peak, v, -v)
		}
		scale := peak / float32(zero)
		dst[0] = scale
		for word := range bits {
			var q uint32
			for k := range per {
				v := zero
				if scale != 0 {
					v = int(x[word*per+k]/scale + float32(zero) + 0.5)
				}
				q |= uint32(v) << (k * bits)
			}
			dst[1+word] = math.Float32frombits(q)
		}
		dst = dst[bits+1:]
		x = x[32:]
	}
}

// Value reads one channel by its unpacked index. Zero bits means FP32.
func Value(data []float32, i, bits int) float32 {
	if bits == 0 {
		return data[i]
	}
	base := i / 32 * (bits + 1)
	word := math.Float32bits(data[base+1+i%32*bits/32])
	q := int(word>>(i*bits%32)) & (1<<bits - 1)
	return float32(q-(1<<(bits-1)-1)) * data[base]
}
