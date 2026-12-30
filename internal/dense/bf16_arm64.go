//go:build cgo

package dense

/*
#include <arm_neon.h>
#include <stdint.h>

// For single-token decoding and short encoder blocks, reuse each group
// of BF16 weights directly from the checkpoint across the active rows.
// Keep the input, accumulators and output in full FP32 precision.
static inline float32x4_t wm_expand(uint16x4_t v) {
	return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(v),16));
}

static inline void wm_bf16_product(float *dst, const float *x, const uint16_t *w, int rows, int n, int k, int stride) {
	for (int i=0; i<n; ++i) {
		float32x4_t sums[6][4] = {0};
		for (int p=0; p<k; p+=16) {
			uint16x8_t a=vld1q_u16(w+p), b=vld1q_u16(w+p+8);
			float32x4_t v[4]={wm_expand(vget_low_u16(a)),wm_expand(vget_high_u16(a)),
			                 wm_expand(vget_low_u16(b)),wm_expand(vget_high_u16(b))};
			for (int r=0; r<rows; ++r) {
				for (int j=0; j<4; ++j)
					sums[r][j]=vfmaq_f32(sums[r][j],v[j],vld1q_f32(x+r*k+p+j*4));
			}
		}
		for (int r=0;r<rows;++r) {
			float32x4_t a=vaddq_f32(sums[r][0],sums[r][1]);
			float32x4_t b=vaddq_f32(sums[r][2],sums[r][3]);
			dst[r*stride+i]=vaddvq_f32(vaddq_f32(a,b));
		}
		w+=k;
	}
}

static void wm_bf16_rows(float *dst, const float *x, const uint16_t *w, int rows, int n, int k, int stride) {
	// Revisit a small tile of weights while it is still in cache. Each
	// input row uses four vector accumulators, so process six at a time.
	for (int i=0; i<n; i+=32) {
		int tile=n-i<32?n-i:32;
		for (int r=0; r<rows; r+=6) {
			float *d=dst+i+r*stride;
			const float *a=x+r*k;
			const uint16_t *b=w+i*k;
			switch (rows-r) {
				case 1: wm_bf16_product(d,a,b,1,tile,k,stride); break;
				case 2: wm_bf16_product(d,a,b,2,tile,k,stride); break;
				case 3: wm_bf16_product(d,a,b,3,tile,k,stride); break;
				case 4: wm_bf16_product(d,a,b,4,tile,k,stride); break;
				case 5: wm_bf16_product(d,a,b,5,tile,k,stride); break;
				default: wm_bf16_product(d,a,b,6,tile,k,stride); break;
			}
		}
	}
}
*/
import "C"

import "unsafe"

// BF16Rows projects a small batch against contiguous BF16 output rows.
// Return false for shapes handled by the general projection kernel.
func BF16Rows(dst, x []float32, w []byte, rows, n, k int) bool {
	if rows < 1 || rows > 32 || k <= 0 || k%16 != 0 || n <= 0 ||
		len(w) < 2*n*k || len(x) < rows*k || len(dst) < rows*n {
		return false
	}
	parts := min(n, 12)
	Parallel(parts, n*k/parts, func(i int) {
		start, end := i*n/parts, (i+1)*n/parts
		C.wm_bf16_rows((*C.float)(&dst[start]), (*C.float)(&x[0]), (*C.uint16_t)(unsafe.Pointer(&w[2*start*k])), C.int(rows), C.int(end-start), C.int(k), C.int(n))
	})
	return true
}
